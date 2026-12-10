import math
import sys

import torch

from .terrain import MAP_DX, MAP_ORIGIN, MAP_SHAPE, rotate_xy

LIDAR_PHASE_COUNT = 10_000


def uniform(like, low, high, *shape):
    return low + (high - low) * torch.rand(shape, device=like.device)


class TerrainSensors:
    """Ray-march the same height field used by Genesis and count the returned points."""

    def __init__(self, terrain, lidar_rays=20_000, depth_shape=(64, 40), *, lidar_sweeps=None):
        self.terrain = terrain
        self.lidar_rays = lidar_rays
        device = torch.device(terrain.device)
        self.trace_cuda = None
        if (
            device.type == "cuda"
            and sys.platform == "linux"
            and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device)[0] >= 8
        ):
            from .cuda_raycast import trace_heightfield

            self.trace_cuda = trace_heightfield
        self.lidar_table = None
        if lidar_sweeps is not None and device.type == "cuda":
            # Training chooses its initial scan phase from a fixed, bounded range.
            indices = torch.arange(lidar_sweeps * lidar_rays + LIDAR_PHASE_COUNT, device=device)
            self.lidar_table = self.lidar_directions(indices).float()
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

    @staticmethod
    def lidar_directions(index):
        index = index.double()
        azimuth = index * (math.pi * (3 - math.sqrt(5)))
        elevation = -0.22 + 0.52 * torch.sin(index * 0.1319) * torch.cos(index * 0.0731)
        return torch.stack(
            (azimuth.cos() * elevation.cos(), azimuth.sin() * elevation.cos(), elevation.sin()), -1
        )

    def directions(self, pose, phases):
        index = torch.arange(self.lidar_rays, device=pose.device)[None, :] + phases[:, None]
        lidar = self.lidar_directions(index) if self.lidar_table is None else self.lidar_table[index]
        return lidar.to(dtype=pose.dtype), self.depth_rays[None].expand(len(pose), -1, -1)

    def trace_torch(self, origin_xy, origin_z, direction_xy, direction_z):
        distances = self.distances
        samples = origin_xy[..., None, :] + direction_xy[..., None, :] * distances[None, None, :, None]
        delta = origin_z[..., None] + direction_z[..., None] * distances - self.terrain.heights(samples)
        hit = delta <= 0
        high = hit.to(torch.int32).argmax(-1, keepdim=True)
        low = (high - 1).clamp_min(0)
        lo, hi = delta.gather(-1, low), delta.gather(-1, high)
        fraction = (lo / (lo - hi).clamp_min(1e-6)).clamp(0, 1)
        return torch.lerp(distances[low], distances[high], fraction).squeeze(-1), hit.any(-1)

    def returns(self, pose, motion, rays, mount, pitch, moving, noise, depth):
        device = pose.device
        n = len(pose)
        points, masks = [], []
        mount_noise = uniform(pose, -0.02, 0.02, n, 3) * noise
        attitude = uniform(pose, -0.035, 0.035, n, 2) * noise
        pitch = torch.full((n, 1), pitch, device=device) + attitude[:, :1]
        mount = pose.new_tensor(mount) + mount_noise
        dropout = uniform(pose, 0, 0.10, n, 1) * noise
        range_noise = uniform(pose, 0.01, 0.03, n, 1) * noise
        if self.trace_cuda is not None:
            chunk_size = rays.shape[1]
        else:
            # Bound temporary ray samples on the PyTorch path.
            chunk_size = max(1, min(4096, 32_768 // max(n, 1))) if pose.is_cuda else 384
        headings = pose[:, 2:3]
        origin_xy_static = pose[:, None, :2] + rotate_xy(mount[:, None, :2], headings)
        origin_z_static = pose[:, 3:4] + mount[:, 2:3]
        heading_static = headings + attitude[:, 1:2]
        cos_pitch, sin_pitch = pitch.cos(), pitch.sin()
        for start in range(0, rays.shape[1], chunk_size):
            local = rays[:, start : start + chunk_size]
            origin_xy, origin_z, heading = origin_xy_static, origin_z_static, heading_static
            if moving:
                count = local.shape[1]
                fraction = torch.arange(start, start + count, device=device) / rays.shape[1] - 0.5
                motion_fraction = fraction[None, :, None] * motion[:, None]
                heading = heading + motion_fraction[..., 2]
                origin_xy = origin_xy + rotate_xy(motion_fraction[..., :2], headings)
                origin_z = origin_z + motion_fraction[..., 3]
            forward, lateral, vertical = local.unbind(-1)
            direction_xy = rotate_xy(
                torch.stack((forward * cos_pitch + vertical * sin_pitch, lateral), -1), heading
            )
            direction_z = -forward * sin_pitch + vertical * cos_pitch
            if self.trace_cuda is None:
                distance, hit = self.trace_torch(origin_xy, origin_z, direction_xy, direction_z)
            else:
                origins = torch.cat((origin_xy, origin_z[..., None]), -1).expand_as(local)
                directions = torch.cat((direction_xy, direction_z[..., None]), -1)
                distance, hit = self.trace_cuda(
                    origins, directions, self.terrain.height_map, self.distances, self.terrain.spacing
                )
            # Approximate stereo disparity error with noise that grows quadratically with range.
            std = range_noise + 0.004 * distance.square() * depth * noise
            distance += torch.randn_like(distance) * std
            xy = origin_xy + direction_xy * distance[..., None]
            z = origin_z + direction_z * distance
            local_xy = rotate_xy(xy - pose[:, None, :2], -pose[:, None, 2])
            points.append(torch.cat((local_xy, (z - pose[:, 3:4])[..., None]), -1))
            masks.append(hit & (direction_z < -0.035) & (torch.rand_like(distance) >= dropout))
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
