import math

import torch

from .terrain import MAP_DX, MAP_ORIGIN, MAP_SHAPE, rotate_xy


def uniform(like, low, high, *shape):
    return low + (high - low) * torch.rand(shape, device=like.device)


class TerrainSensors:
    """Ray-march the same height field used by Genesis and count the returned points."""

    def __init__(self, terrain, lidar_rays=20_000, depth_shape=(64, 40)):
        self.terrain = terrain
        self.lidar_rays = lidar_rays
        z, y = torch.meshgrid(
            torch.linspace(-1, 1, depth_shape[1], device=terrain.device),
            torch.linspace(-1, 1, depth_shape[0], device=terrain.device),
            indexing="ij",
        )
        rays = torch.stack(
            (torch.ones_like(y), y * math.tan(math.radians(43)), z * math.tan(math.radians(29))), -1
        ).flatten(0, 1)
        self.depth_rays = torch.nn.functional.normalize(rays, dim=-1)
        self.distances = torch.linspace(0.20, 1.0, 32, device=terrain.device).square() * 5.0

    def directions(self, pose, phases):
        index = (torch.arange(self.lidar_rays, device=pose.device)[None, :] + phases[:, None]).double()
        azimuth = index * (math.pi * (3 - math.sqrt(5)))
        elevation = -0.22 + 0.52 * torch.sin(index * 0.1319) * torch.cos(index * 0.0731)
        lidar = torch.stack(
            (azimuth.cos() * elevation.cos(), azimuth.sin() * elevation.cos(), elevation.sin()), -1
        ).to(dtype=pose.dtype)
        return lidar, self.depth_rays[None].expand(len(pose), -1, -1)

    def returns(self, pose, motion, rays, mount, pitch, moving, noise, depth):
        device = pose.device
        n = len(pose)
        distances = self.distances
        points, masks = [], []
        mount_noise = uniform(pose, -0.02, 0.02, n, 3) * noise
        attitude = uniform(pose, -0.035, 0.035, n, 2) * noise
        pitch = torch.full((n, 1), pitch, device=device) + attitude[:, :1]
        mount = pose.new_tensor(mount) + mount_noise
        dropout = uniform(pose, 0, 0.10, n, 1) * noise
        range_noise = uniform(pose, 0.01, 0.03, n, 1) * noise
        for start in range(0, rays.shape[1], 384):
            local = rays[:, start : start + 384]
            count = local.shape[1]
            fraction = torch.linspace(start, start + count - 1, count, device=device) / rays.shape[1] - 0.5
            motion_fraction = fraction[None, :, None] * motion[:, None] * moving
            heading = pose[:, None, 2] + motion_fraction[..., 2] + attitude[:, 1:2]
            forward, lateral, vertical = local.unbind(-1)
            direction = torch.stack(
                (
                    forward * pitch.cos() + vertical * pitch.sin(),
                    lateral,
                    -forward * pitch.sin() + vertical * pitch.cos(),
                ),
                -1,
            )
            origin_xy = pose[:, None, :2] + rotate_xy(
                mount[:, None, :2] + motion_fraction[..., :2], pose[:, None, 2]
            )
            origin_z = pose[:, 3:4] + mount[:, 2:3] + motion_fraction[..., 3]
            direction_xy = rotate_xy(direction[..., :2], heading)
            samples = origin_xy[..., None, :] + direction_xy[..., None, :] * distances[None, None, :, None]
            delta = origin_z[..., None] + direction[..., 2:3] * distances - self.terrain.heights(samples)
            hit = delta <= 0
            next_index = hit.to(torch.int32).argmax(-1, keepdim=True)
            prev_index = (next_index - 1).clamp_min(0)
            lo, hi = delta.gather(-1, prev_index), delta.gather(-1, next_index)
            fraction_hit = (lo / (lo - hi).clamp_min(1e-6)).clamp(0, 1)
            distance = torch.lerp(distances[prev_index], distances[next_index], fraction_hit).squeeze(-1)
            # Approximate stereo disparity error with noise that grows quadratically with range.
            std = range_noise + 0.004 * distance.square() * depth * noise
            distance += torch.randn_like(distance) * std
            xy = origin_xy + direction_xy * distance[..., None]
            z = origin_z + direction[..., 2] * distance
            local_xy = rotate_xy(xy - pose[:, None, :2], -pose[:, None, 2])
            points.append(torch.cat((local_xy, (z - pose[:, 3:4])[..., None]), -1))
            masks.append(hit.any(-1) & (direction[..., 2] < -0.035) & (torch.rand_like(distance) >= dropout))
        return torch.cat(points, 1), torch.cat(masks, 1)

    @torch.no_grad()
    def voxels(self, pose, motion, phases, *, moving=True, noise=True):
        lidar, depth = self.directions(pose, phases)
        results = (
            self.returns(pose, motion, lidar, (0.03, 0.0, 1.26), 0.0, moving, noise, False),
            self.returns(pose, motion, depth, (0.08, 0.0, 1.22), 0.62, False, noise, True),
        )
        nx, ny = MAP_SHAPE
        voxels = torch.zeros(len(pose), 40 * nx * ny, device=pose.device)
        for points, mask in results:
            ix = ((points[..., 0] - MAP_ORIGIN[0]) / MAP_DX + 0.5).floor().long()
            iy = ((points[..., 1] - MAP_ORIGIN[1]) / MAP_DX + 0.5).floor().long()
            iz = ((points[..., 2] + 0.8) / 0.05).floor().long()
            valid = mask & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < 40)
            index = torch.where(valid, (iz * nx + ix) * ny + iy, 0)
            voxels.scatter_add_(1, index, valid.float())
        return voxels.reshape(len(pose), 40, nx, ny).log1p()
