import torch
from torch import nn

from .common import mlp
from .encoder import sample_map
from .rotations import mv3
from .terrain import MAP_DX, MAP_ORIGIN, MAP_SHAPE, gaussian_blur, grid_xy, rotate_xy

HISTORY_LENGTH = 10
PROPRIO_DIM = 29 * 3 + 6


def proprioception(state, last_action, default_joint_pos):
    _, base_rot_mat_w, _, base_ang_vel_w, joint_pos, joint_vel = state
    return torch.cat(
        (
            joint_pos - default_joint_pos,
            joint_vel * 0.1,
            mv3(base_rot_mat_w.transpose(-1, -2), base_ang_vel_w) * 0.25,
            -base_rot_mat_w[..., 2, :],
            last_action,
        ),
        -1,
    )


def update_history(history, observation):
    return torch.cat((history[:, 1:], observation[:, None]), 1)


def map_blurs(maps):
    height = maps[:, :1]
    return torch.cat([gaussian_blur(height, sigma / MAP_DX) for sigma in (0.05, 0.15, 0.40)], 1)


class Actor(nn.Module):
    def __init__(self, *, compact=False):
        super().__init__()
        proprio_dim = HISTORY_LENGTH * PROPRIO_DIM
        query_width = [64, 32] if compact else [512, 320]
        map_width = [64, 32] if compact else [512, 256]
        policy_width = [64, 32] if compact else [1024, 512, 256]
        self.query_head = mlp(proprio_dim + 3 + 17 * 11, query_width, 16, activation=nn.SiLU)
        self.map_head = mlp(252, map_width, 32, activation=nn.SiLU)
        self.policy = mlp(proprio_dim + 32, policy_width, 29, activation=nn.SiLU)
        nn.init.uniform_(self.policy[-1].weight, -0.003, 0.003)
        nn.init.zeros_(self.policy[-1].bias)
        self.register_buffer("coarse", grid_xy((17, 11), 0.1, (-0.4, -0.5), "cpu"), persistent=False)
        self.register_buffer(
            "stencil", torch.tensor(((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))) * 0.05, persistent=False
        )
        self.register_buffer(
            "patch", grid_xy((5, 5), 0.05, (-0.1, -0.1), "cpu").flatten(0, 1), persistent=False
        )

    def forward(self, history, command, maps, blurs, map_age, map_motion=None, *, heights_only=False):
        def in_map(xy):
            if map_motion is None:
                return xy
            shape = (len(xy),) + (1,) * (xy.ndim - 2)
            return rotate_xy(xy, map_motion[:, 2].reshape(shape)) + map_motion[:, :2].reshape(shape + (2,))

        def heights(xy, subtract_stance):
            xy = in_map(xy)
            if torch.is_grad_enabled():
                sharp = sample_map(maps[:, :1], xy.detach()).squeeze(-1)
                smooth = sample_map(blurs, xy).mean(-1)
                values = sharp + (smooth - smooth.detach())
            else:
                values = sample_map(maps[:, :1], xy).squeeze(-1)
            if map_motion is not None and subtract_stance:
                values = values - map_motion[:, 3].reshape((len(xy),) + (1,) * (xy.ndim - 2))
            return values

        proprio = history.flatten(1)
        coarse_xy = self.coarse[None].expand(len(history), -1, -1, -1)
        coarse = heights(coarse_xy, True).flatten(1)
        queries = self.query_head(torch.cat((proprio, command, coarse), -1)).reshape(-1, 8, 2).tanh()
        queries = queries * queries.new_tensor((0.8, 0.55)) + queries.new_tensor((0.4, 0.0))

        stencil = heights(queries[:, :, None] + self.stencil, True)
        query_map = in_map(queries)
        blurred = sample_map(blurs[:, :1], query_map)
        if map_motion is not None:
            blurred = blurred - map_motion[:, None, 3:4]
        uncertainty = sample_map(maps[:, 1:2], query_map)
        bounds = query_map.new_tensor(MAP_ORIGIN)
        upper = bounds + MAP_DX * (query_map.new_tensor(MAP_SHAPE) - 1)
        coverage = ((query_map >= bounds) & (query_map <= upper)).all(dim=-1, keepdim=True).float()
        glimpse = torch.cat((queries, stencil, blurred, uncertainty, coverage), -1)

        patch_xy = queries[:, :2, None] + self.patch
        patch_height = heights(patch_xy, True)
        patch_values = sample_map(maps[:, 1:], in_map(patch_xy))
        sigma, affordance = patch_values.unbind(-1)
        if heights_only:
            affordance = torch.zeros_like(affordance)
        best_value, best_index = affordance.topk(3, dim=-1)
        best = torch.cat((self.patch[best_index], best_value[..., None]), -1)
        if heights_only:
            best = torch.zeros_like(best)
        patch = torch.cat((patch_height, sigma, affordance, best.flatten(-2)), -1)
        inputs = torch.cat((glimpse.flatten(1), patch.flatten(1), command, map_age[:, None]), -1)
        action = self.policy(torch.cat((proprio, self.map_head(inputs)), -1)).tanh()
        return action, queries
