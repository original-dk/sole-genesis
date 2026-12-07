import math

import torch

from .actor import HISTORY_LENGTH, proprioception, update_history
from .affordance import label_logits, nominal_touchdown
from .encoder import relative_motion
from .robot import NOMINAL_BASE_HEIGHT
from .sim_genesis import CONTROL_DT, DECIMATION, yaw_from_mat
from .terrain import MAP_SHAPE, rotate_xy


def scan_pose(state):
    base_pos_w, base_rot_mat_w, *_ = state
    return torch.cat(
        (base_pos_w[:, :2], yaw_from_mat(base_rot_mat_w)[:, None], base_pos_w[:, 2:3] - NOMINAL_BASE_HEIGHT),
        -1,
    )


def termination_threshold(iteration):
    return 0.2 + 0.3 * min(1.0, max(0.0, (iteration - 2000) / 8000))


def physical_failure(terrain, state):
    base_pos_w, base_rot_mat_w, *_ = state
    xy = base_pos_w[:, :2]
    ground = terrain.heights(xy)
    min_clearance = torch.where(terrain.is_pit(xy), 0.65, 0.3)
    return (base_rot_mat_w[:, 2, 2] < math.cos(math.radians(70))) | (
        base_pos_w[:, 2] < ground + min_clearance
    )


def contact_geometry(robot, terrain, state):
    foot_pos, foot_rot, sole_points, _ = robot.kinematics(state)
    clearance = (sole_points[..., 2] - terrain.heights(sole_points[..., :2])).amin(-1)
    return foot_pos, yaw_from_mat(foot_rot), clearance


def foot_logits(model, terrain, state, foot_pos, foot_yaw):
    stance_height = state[0][:, 2:3] - NOMINAL_BASE_HEIGHT
    return label_logits(
        model, terrain, foot_pos[..., :2], foot_yaw, stance_height, nominal_touchdown(foot_pos)
    )


def reward_and_termination(
    robot,
    terrain,
    label,
    state,
    next_state,
    action,
    previous_action,
    command,
    contact,
    previous_contact,
    previous_lead,
    symmetry,
    threshold,
    heights_only,
):
    foot_pos, foot_yaw, clearance = contact_geometry(robot, terrain, next_state)
    previous_foot_pos = robot.kinematics(state)[0]
    foot_vel = (foot_pos - previous_foot_pos) / CONTROL_DT
    soft_contact = ((0.04 - clearance) * 80).sigmoid()
    touchdown = contact & ~previous_contact
    base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = next_state
    yaw = yaw_from_mat(base_rot_mat_w)
    body_velocity = rotate_xy(base_lin_vel_w[:, :2], -yaw)
    velocity_error = (body_velocity - command[:, :2]).square().sum(-1)
    yaw_error = (base_ang_vel_w[:, 2] - command[:, 2]).square()
    reward = 2 * (-velocity_error / 0.25).exp() + (-yaw_error / 0.25).exp() + 0.25
    limits = robot.joint_limits
    target = robot.default_joint_pos + action * robot.action_scale
    torque = robot.kp * (target - joint_pos) - robot.kd * joint_vel
    reward -= (
        0.25 * (1 - base_rot_mat_w[:, 2, 2]).square()
        + 0.07 * base_lin_vel_w[:, 2].square()
        + 0.02 * base_ang_vel_w[:, :2].square().sum(-1)
        + 0.18 * (action - previous_action).square().mean(-1)
        + 0.1 * ((limits[:, 0] - joint_pos).relu() + (joint_pos - limits[:, 1]).relu()).sum(-1)
        + 0.02 * (torque / robot.effort_limit).square().mean(-1)
        + 0.12 * (joint_pos[:, 12:] - robot.default_joint_pos[12:]).square().mean(-1)
        + 0.08 * (foot_vel[:, :, :2].square().sum(-1).clamp(max=10) * soft_contact).sum(-1)
        + 0.12 * ((0.14 - (foot_pos[:, 0, :2] - foot_pos[:, 1, :2]).norm(dim=-1)).relu() / 0.14)
        + 0.2 * (0.55 - (base_pos_w[:, 2] - terrain.heights(base_pos_w[:, :2]))).relu()
        + 0.2 * (clearance.clamp_min(0) * (command.norm(dim=-1) < 0.05)[:, None]).sum(-1)
    )
    # Encourage clearance during swing where the foot is moving forward.
    reward -= 0.2 * ((0.05 - clearance).relu() * (1 - soft_contact) * foot_vel[..., :2].norm(dim=-1)).sum(-1)
    failed = physical_failure(terrain, next_state)
    if not heights_only:
        logits = foot_logits(label, terrain, next_state, foot_pos, foot_yaw)
        reward -= (((2 - logits) / 8).clamp(0, 1) * soft_contact).sum(-1)
        failed = failed | (touchdown & (logits.detach().sigmoid() < threshold)).any(-1)

    delta_xy = rotate_xy(foot_pos[:, 0, :2] - foot_pos[:, 1, :2], -yaw)
    lead = torch.stack((delta_xy[:, 0], -delta_xy[:, 0]), -1)
    lead_error = ((lead - previous_lead.flip(-1)) / 0.08).square()
    straight_walk = (command[:, 0] > 0.2) & (command[:, 1:].abs().amax(-1) < 0.15) & symmetry
    gait_penalty = 0.3 * ((1 - (-lead_error).exp()) * touchdown).sum(-1) * straight_walk
    return (
        reward * CONTROL_DT - gait_penalty - failed.float() * 0.25,
        failed,
        torch.where(
            touchdown,
            lead,
            previous_lead,
        ),
    )


class LocomotionEnv:
    def __init__(self, sim, encoder, sensors, label, terrain, args, *, training):
        self.sim, self.encoder, self.sensors, self.label, self.terrain = sim, encoder, sensors, label, terrain
        self.robot, self.device, self.num_envs = sim.robot_description, terrain.device, sim.num_envs
        self.training, self.heights_only = training, args.heights_only
        self.levels_per_kind = len(args.levels)
        self.randomization = "full" if training else args.dr
        self.sensor_noise = not args.clean_sensors
        self.max_steps = args.episode_steps
        self.sensor_batch = args.sensor_batch
        self.iteration = self.step_index = 0
        self.env_indices = torch.arange(self.num_envs, device=self.device)
        if training:
            self.kind_number = self.env_indices % (len(terrain.origins) // self.levels_per_kind)
            self.level = torch.zeros_like(self.env_indices)
        else:
            cells = self.env_indices // args.episodes_per_cell
            self.kind_number, self.level = cells // self.levels_per_kind, cells % self.levels_per_kind
        self.position_start = torch.zeros(self.num_envs, 2, device=self.device)
        self.command = torch.zeros(self.num_envs, 3, device=self.device)
        self.travel_heading = torch.zeros(self.num_envs, device=self.device)
        self.uncertainty_scale = torch.ones(self.num_envs, device=self.device)
        self.parameters = torch.zeros(self.num_envs, 8, device=self.device)
        self.next_push = torch.zeros_like(self.env_indices)
        self.push_timer = torch.zeros_like(self.env_indices)
        self.push_velocity = torch.zeros(self.num_envs, 3, device=self.device)
        self.episode_steps = torch.zeros_like(self.env_indices)
        self.episode = torch.zeros_like(self.env_indices)
        self.contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.lead = torch.zeros_like(self.contact, dtype=torch.float32)
        self.actions = torch.zeros(self.num_envs, 3, 29, device=self.device)
        self.history = torch.zeros(
            self.num_envs, HISTORY_LENGTH, self.actions.shape[-1] * 3 + 6, device=self.device
        )
        self.memory = torch.zeros(self.num_envs, encoder.width, *MAP_SHAPE, device=self.device)
        self.maps = torch.zeros(self.num_envs, 3, *MAP_SHAPE, device=self.device)
        self.map_age = torch.full((self.num_envs,), 0.16, device=self.device)
        self.scan_latency = torch.ones_like(self.env_indices)
        self.previous_pose = torch.zeros(self.num_envs, 4, device=self.device)
        self.last_scan_step = torch.full_like(self.env_indices, -100)
        self.pending_scan = None
        self.eval_speed = args.speed if not training else None
        self.reset(self.env_indices)

    def tile_index(self):
        return self.kind_number * self.levels_per_kind + self.level

    def reset(self, env_indices):
        n = len(env_indices)
        if n == 0:
            return

        def uniform(low, high, *shape):
            return torch.rand(n, *shape, device=self.device) * (high - low) + low

        tile = self.terrain.origins[self.tile_index()[env_indices]]
        xy = tile + torch.stack((uniform(0.85, 1.05), uniform(2.35, 2.65)), -1)
        yaw = uniform(-0.15, 0.15) if self.training else uniform(0, 0)
        eye = torch.eye(3, device=self.device).expand(n, 3, 3).clone()
        eye[:, 0, 0] = eye[:, 1, 1] = yaw.cos()
        eye[:, 0, 1], eye[:, 1, 0] = -yaw.sin(), yaw.sin()
        self.command[env_indices] = (
            torch.stack((uniform(0.25, 1.1), uniform(-0.10, 0.10), uniform(-0.3, 0.3)), -1)
            if self.training
            else self.command.new_tensor((self.eval_speed, 0, 0))
        )
        if self.training:
            stand = uniform(0, 1) < 0.1
            self.command[env_indices[stand]] = 0
        self.travel_heading[env_indices] = yaw + torch.atan2(
            self.command[env_indices, 1], self.command[env_indices, 0]
        )
        self.uncertainty_scale[env_indices] = uniform(0.6, 1.6) if self.training else 1
        self.position_start[env_indices] = xy
        joint_pos = self.robot.default_joint_pos.expand(n, -1)
        base_z = self.terrain.heights(xy) + NOMINAL_BASE_HEIGHT
        pos = torch.cat((xy, base_z[:, None]), -1)
        zeros = torch.zeros_like(pos)
        state = (pos, eye, zeros, zeros, joint_pos, torch.zeros_like(joint_pos))
        self.sim.reset(env_indices, state)
        parameters = pos.new_tensor((1, 1, 0, 0, 0, 0, 1, 0)).expand(n, 8).clone()
        if self.randomization in {"matched", "full"}:
            parameters[:, 0] = uniform(0.85, 1.15)
            parameters[:, 2] = uniform(-1, 3)
        if self.randomization == "full":
            parameters[:, 1] = uniform(0.8, 1.2)
            parameters[:, 3:6] = uniform(-1, 1, 3) * pos.new_tensor((0.025, 0.025, 0.05))
            parameters[:, 6] = uniform(0.3, 1.2)
            parameters[:, 7] = torch.randint(0, 3, (n,), device=self.device)
        elif self.randomization == "matched":
            parameters[:, 7] = torch.randint(0, 2, (n,), device=self.device) * 0.25
        self.parameters[env_indices] = parameters
        self.sim.randomize(env_indices, parameters)
        self.episode_steps[env_indices] = 0
        self.episode[env_indices] += 1
        self.contact[env_indices] = False
        self.lead[env_indices] = 0
        self.actions[env_indices] = 0
        self.history[env_indices] = proprioception(
            state, self.actions[env_indices, 0], self.robot.default_joint_pos
        )[:, None]
        self.memory[env_indices] = 0
        self.maps = self.maps.clone()
        self.maps[env_indices] = 0
        self.previous_pose[env_indices] = scan_pose(state)
        self.last_scan_step[env_indices] = -100
        self.map_age[env_indices] = 0.16
        self.scan_latency[env_indices] = torch.randint(1, 5, (n,), device=self.device)
        self.next_push[env_indices] = (uniform(3, 8) / CONTROL_DT).long()
        self.push_timer[env_indices] = 0
        self.push_velocity[env_indices] = 0

    def update_map(self, state):
        age = self.step_index % 5
        if age == 0:
            pose = scan_pose(state)
            motion = relative_motion(self.previous_pose, pose)
            phase = self.env_indices * 317 + self.step_index * self.sensors.lidar_rays
            gyro = motion[:, 2] + torch.randn_like(motion[:, 2]) * 0.01 * self.sensor_noise
            maps = torch.empty_like(self.maps)
            for start in range(0, self.num_envs, self.sensor_batch):
                batch = slice(start, start + self.sensor_batch)
                voxels = self.sensors.voxels(
                    pose[batch], motion[batch], phase[batch], noise=self.sensor_noise
                )
                memory, _, height, log_variance, features = self.encoder(
                    voxels, self.memory[batch], gyro[batch]
                )
                self.memory[batch] = memory
                maps[batch] = self.encoder.policy_map(height, log_variance, features)
            self.previous_pose = pose
            maps[:, 1] *= self.uncertainty_scale[:, None, None]
            self.pending_scan = (maps, self.episode.clone(), self.step_index)
        if self.pending_scan is not None and age:
            maps, episode, timestamp = self.pending_scan
            publish = (episode == self.episode) & (self.scan_latency == age)
            self.maps = torch.where(publish[:, None, None, None], maps, self.maps)
            self.last_scan_step = torch.where(publish, timestamp, self.last_scan_step)
        self.map_age = ((self.step_index - self.last_scan_step) * CONTROL_DT).clamp(0.02, 0.16)

    def step(self, action):
        push_now = (self.episode_steps == self.next_push) & (self.randomization == "full")
        if self.randomization == "full":
            heading = torch.rand(self.num_envs, device=self.device) * 2 * torch.pi
            force = torch.rand_like(heading) * 200
            push = torch.stack((heading.cos() * force, heading.sin() * force, force * 0), -1)
            self.push_velocity = torch.where(push_now[:, None], push, self.push_velocity)
            self.push_timer = torch.where(push_now, 5, self.push_timer)
            interval = (torch.rand_like(force) * 5 + 3) / CONTROL_DT
            self.next_push += interval.long() * push_now
        push = self.push_velocity * (self.push_timer > 0)[:, None]
        self.push_timer -= 1
        action_queue = torch.cat((action[:, None], self.actions[:, :2]), 1)
        delay = self.parameters[:, 7]
        lag = delay.long()
        applied = action_queue[self.env_indices, lag]
        previous = action_queue[self.env_indices, (lag + 1).clamp(max=2)]
        target = self.robot.default_joint_pos + applied * self.robot.action_scale
        previous_target = self.robot.default_joint_pos + previous * self.robot.action_scale
        delay_steps = ((delay - lag) * DECIMATION).round().long()
        next_state, contact = self.sim.step(target, previous_target, delay_steps, push)
        self.episode_steps += 1
        self.step_index += 1
        progress = rotate_xy(next_state[0][:, :2] - self.position_start, -self.travel_heading)[:, 0]
        self.actions = action_queue
        self.history = update_history(
            self.history, proprioception(next_state, action, self.robot.default_joint_pos)
        )
        return next_state, contact, push, progress
