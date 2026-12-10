import torch
from torch import nn
from torch.nn import functional as F

from .affordance import nominal_touchdown
from .terrain import MAP_DX, MAP_ORIGIN, MAP_SHAPE, grid_xy, rotate_xy


def sample_map(image, xy, *, padding_mode="border"):
    extent = xy.new_tensor(MAP_SHAPE) - 1
    grid = (xy - xy.new_tensor(MAP_ORIGIN)) / (MAP_DX * extent) * 2 - 1
    shape = xy.shape[1:-1]
    result = F.grid_sample(
        image, grid.flip(-1).reshape(len(xy), 1, -1, 2), padding_mode=padding_mode, align_corners=True
    )
    return result.squeeze(2).transpose(1, 2).reshape(len(xy), *shape, image.shape[1])


def conv_block(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1),
        nn.SiLU(),
    )


class ConvGRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gates = nn.Conv2d(2 * width, 2 * width, 3, padding=1)
        self.candidate = nn.Conv2d(2 * width, width, 3, padding=1)

    def forward(self, scan, memory):
        reset, update = self.gates(torch.cat((scan, memory), 1)).sigmoid().chunk(2, 1)
        candidate = self.candidate(torch.cat((scan, reset * memory), 1)).tanh()
        return memory.lerp(candidate.to(memory.dtype), update.to(memory.dtype))


class Encoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.width = width
        self.stem = conv_block(40, width)
        self.memory = ConvGRU(width)
        self.motion = nn.Sequential(
            nn.Conv2d(width * 2, width, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * width, 4),
        )
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)
        self.height_shift = nn.Linear(1, width, bias=False)
        self.down1 = conv_block(width, 2 * width)
        self.down2 = conv_block(2 * width, 4 * width)
        self.up1 = conv_block(6 * width, 2 * width)
        self.up2 = conv_block(3 * width, width)
        self.height = nn.Conv2d(width, 2, 1)
        self.affordance = nn.Sequential(nn.Linear(width + 7, width), nn.SiLU(), nn.Linear(width, 1))
        self.register_buffer("grid", grid_xy(MAP_SHAPE, MAP_DX, MAP_ORIGIN, "cpu"), persistent=False)

    def warp(self, memory, motion):
        xy = rotate_xy(self.grid[None], motion[:, None, None, 2]) + motion[:, None, None, :2]
        shifted = sample_map(memory, xy, padding_mode="zeros").movedim(-1, 1)
        return shifted + self.height_shift(motion[:, 3:4])[:, :, None, None]

    def decode(self, memory):
        middle = self.down1(F.avg_pool2d(memory, 2))
        coarse = self.down2(F.avg_pool2d(middle, 2))
        up = self.up1(torch.cat((middle, F.interpolate(coarse, scale_factor=2, mode="nearest")), 1))
        return self.up2(torch.cat((memory, F.interpolate(up, scale_factor=2, mode="nearest")), 1))

    def forward(self, voxels, memory, gyro_yaw):
        scan = self.stem(voxels)
        motion = torch.stack((gyro_yaw * 0, gyro_yaw * 0, gyro_yaw, gyro_yaw * 0), -1)
        for _ in range(2):
            warped = self.warp(memory, motion)
            motion = motion + 0.15 * self.motion(torch.cat((scan, warped), 1)).tanh()
        memory = self.memory(scan, self.warp(memory, motion))
        features = self.decode(memory)
        height, log_variance = self.height(features).unbind(1)
        return memory, motion, height, log_variance.clamp(-10, 4), features

    def logits(self, features, yaw, touchdown):
        condition = torch.cat((yaw.cos()[..., None], yaw.sin()[..., None], touchdown), -1)
        return self.affordance(torch.cat((features, condition), -1)).squeeze(-1)

    def policy_map(self, height, log_variance, features):
        yaw = torch.zeros_like(height)
        touchdown = nominal_touchdown(height).expand(height.shape + (5,))
        affordance = self.logits(features.movedim(1, -1), yaw, touchdown).sigmoid()
        return torch.stack((height, (log_variance * 0.5).exp(), affordance), 1)


def relative_motion(previous_pose, pose):
    xy = rotate_xy(pose[:, :2] - previous_pose[:, :2], -previous_pose[:, 2])
    yaw = pose[:, 2] - previous_pose[:, 2]
    dz = pose[:, 3] - previous_pose[:, 3]
    return torch.cat((xy, torch.atan2(yaw.sin(), yaw.cos())[:, None], dz[:, None]), -1)
