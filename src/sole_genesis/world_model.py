import torch
from torch import nn

from .common import RunningNorm, mlp
from .rotations import mv3, so3_exp, so3_log, yaw_mat
from .terrain import grid_xy


class WorldModel(nn.Module):
    """Predict local-frame state increments from proprioception, terrain, and dynamics inputs."""

    def __init__(self, robot, terrain, hidden_dims=(2048, 2048, 2048)):
        super().__init__()
        self.robot, self.terrain = robot, terrain
        self.register_buffer(
            "terrain_samples",
            grid_xy((9, 7), 0.15, (-0.45, -0.45), terrain.device).flatten(0, 1),
            persistent=False,
        )
        self.input_dim = 9 + 2 * 29 + 10 + 4 + len(self.terrain_samples) + 2 * 29 + 8 + 3
        self.output_dim = 12 + 2 * 29
        self.input_normalizer = RunningNorm(self.input_dim)
        self.output_normalizer = RunningNorm(self.output_dim, epsilon=1e-4)
        self.network = mlp(
            self.input_dim, list(hidden_dims), self.output_dim, activation=nn.SiLU, layer_norm=True
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def features(self, state):
        base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
        heading = yaw_mat(base_rot_mat_w)
        _, _, sole_points, legs = self.robot.kinematics(state)
        points = torch.cat((sole_points.flatten(-3, -2), legs), -2)
        clearances = points[..., 2] - self.terrain.heights(points[..., :2])
        xy = base_pos_w[..., None, :2] + mv3(heading[..., None, :2, :2], self.terrain_samples)
        base_clearances = base_pos_w[..., 2:3] - self.terrain.heights(xy)
        to_base = base_rot_mat_w.transpose(-1, -2)
        return torch.cat(
            (
                -base_rot_mat_w[..., 2, :],
                mv3(to_base, base_lin_vel_w),
                mv3(to_base, base_ang_vel_w),
                joint_pos - self.robot.default_joint_pos,
                joint_vel,
                clearances,
                base_clearances,
            ),
            -1,
        )

    def inputs(self, state, action, previous_action, parameters, push):
        heading = yaw_mat(state[1])
        return torch.cat(
            (
                self.features(state),
                action,
                previous_action,
                parameters,
                mv3(heading.transpose(-1, -2), push) / 200,
            ),
            -1,
        )

    @staticmethod
    def increments(state, next_state):
        base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
        next_pos_w, next_rot_mat_w, next_lin_vel_w, next_ang_vel_w, next_joint_pos, next_joint_vel = (
            next_state
        )
        world_to_heading = yaw_mat(base_rot_mat_w).transpose(-1, -2)
        world_to_base = base_rot_mat_w.transpose(-1, -2)
        return torch.cat(
            (
                mv3(world_to_heading, next_pos_w - base_pos_w),
                so3_log(world_to_base @ next_rot_mat_w),
                mv3(world_to_base, next_lin_vel_w - base_lin_vel_w),
                mv3(world_to_base, next_ang_vel_w - base_ang_vel_w),
                next_joint_pos - joint_pos,
                next_joint_vel - joint_vel,
            ),
            -1,
        )

    def step(self, state, action, previous_action, parameters, push):
        model_input = self.inputs(state, action, previous_action, parameters, push)
        output = self.network(self.input_normalizer(model_input))
        increments = output * self.output_normalizer.std() + self.output_normalizer.mean
        delta_pos, delta_rot, delta_lin, delta_ang, delta_joint_pos, delta_joint_vel = increments.split(
            (3, 3, 3, 3, 29, 29),
            -1,
        )
        base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
        return (
            base_pos_w + mv3(yaw_mat(base_rot_mat_w), delta_pos),
            base_rot_mat_w @ so3_exp(delta_rot),
            base_lin_vel_w + mv3(base_rot_mat_w, delta_lin),
            base_ang_vel_w + mv3(base_rot_mat_w, delta_ang),
            joint_pos + delta_joint_pos,
            joint_vel + delta_joint_vel,
        )
