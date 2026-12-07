import json
from collections import deque
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .actor import Actor, map_blurs, proprioception, update_history
from .checkpoints import load_checkpoint, save_checkpoint
from .common import mlp
from .encoder import relative_motion
from .sim_genesis import CONTROL_DT, yaw_from_mat
from .task import contact_geometry, reward_and_termination, scan_pose, termination_threshold
from .terrain import rotate_xy
from .world_model import WorldModel


@dataclass
class Transition:
    state: tuple
    next_state: tuple
    history: torch.Tensor
    maps: torch.Tensor
    map_age: torch.Tensor
    command: torch.Tensor
    parameters: torch.Tensor
    action: torch.Tensor
    previous_action: torch.Tensor
    contact: torch.Tensor
    touchdown: torch.Tensor
    lead: torch.Tensor
    symmetry: torch.Tensor
    push: torch.Tensor
    foot_pos: torch.Tensor
    episode: torch.Tensor
    done: torch.Tensor


def select(frames, field, times, envs):
    selected = getattr(frames[0], field)
    if isinstance(selected, tuple):
        outputs = tuple(tensor.new_empty((len(envs), *tensor.shape[1:])) for tensor in selected)
    else:
        outputs = (selected.new_empty((len(envs), *selected.shape[1:])),)
    for time in times.unique().tolist():
        ids = (times == time).nonzero().flatten().to(envs.device)
        value = getattr(frames[time], field)
        values = value if isinstance(value, tuple) else (value,)
        for output, tensor in zip(outputs, values, strict=True):
            output[ids] = tensor[envs[ids]]
    return outputs if isinstance(selected, tuple) else outputs[0]


class Trainer:
    def __init__(self, env, args):
        self.env, self.args = env, args
        self.robot, self.terrain = env.robot, env.terrain
        self.actor = Actor(compact=args.compact).to(args.device)
        self.world_model = WorldModel(
            self.robot, self.terrain, (128, 128) if args.compact else (2048,) * 3
        ).to(args.device)
        critic_size = self.world_model.input_dim - 2 * 29 - 3 + 3
        self.critic = mlp(
            critic_size, [64, 32] if args.compact else [512, 256, 128], 1, activation=torch.nn.SiLU
        ).to(args.device)
        self.optimizers = tuple(
            torch.optim.AdamW(module.parameters(), lr=rate)
            for module, rate in ((self.world_model, 3e-4), (self.actor, 2e-4), (self.critic, 3e-4))
        )
        self.replay = deque(maxlen=args.replay_steps)
        self.first_iteration = 0
        if args.resume:
            saved = load_checkpoint(args.resume, "policy", args.device)
            if args.compact != saved["compact"] or args.heights_only != saved["heights_only"]:
                raise ValueError("Resume requires matching --compact and --heights-only settings")
            self.world_model.load_state_dict(saved["world_model"])
            self.actor.load_state_dict(saved["actor"])
            self.critic.load_state_dict(saved["critic"])
            for optimizer, state in zip(self.optimizers, saved["optimizers"], strict=True):
                optimizer.load_state_dict(state)
            self.first_iteration = saved["iteration"]

    @torch.no_grad()
    def collect(self, steps):
        env = self.env
        for _ in range(steps):
            state = env.sim.state()
            env.update_map(state)
            maps, map_age, command = env.maps, env.map_age, env.command.clone()
            previous_action, history = env.actions[:, 0], env.history
            parameters, contact, lead = env.parameters.clone(), env.contact, env.lead
            symmetry = env.terrain.symmetry[env.tile_index()]
            action, _ = self.actor(
                history, command, maps, map_blurs(maps), map_age, heights_only=env.heights_only
            )
            exploration = 0.12 - 0.08 * min(1.0, env.iteration / 10000)
            action = (action + torch.randn_like(action) * exploration).clamp(-1, 1)
            next_state, next_contact, push, progress = env.step(action)
            _, failed, env.lead = reward_and_termination(
                self.robot,
                self.terrain,
                env.label,
                state,
                next_state,
                action,
                previous_action,
                command,
                next_contact,
                contact,
                lead,
                symmetry,
                termination_threshold(env.iteration),
                env.heights_only,
            )
            done = failed | (env.episode_steps >= env.max_steps) | (progress > 5.5)
            foot_pos = self.robot.kinematics(next_state)[0]
            self.replay.append(
                Transition(
                    state,
                    next_state,
                    history,
                    maps.half() if maps.is_cuda else maps,
                    map_age,
                    command,
                    parameters,
                    action,
                    previous_action,
                    contact.clone(),
                    next_contact & ~contact,
                    lead,
                    symmetry,
                    push,
                    foot_pos,
                    env.episode.clone(),
                    done,
                )
            )
            env.contact = next_contact
            resets = done.nonzero().flatten()
            success = (progress[resets] >= 3.5) & (command[resets, 0] > 0.2)
            regress = (progress[resets] < 1.0) & failed[resets] & (command[resets, 0] > 0.2)
            env.level[resets] = (env.level[resets] + success.long() - regress.long()).clamp(
                0, env.levels_per_kind - 1
            )
            env.reset(resets)

    def sample(self, count, windows):
        times = torch.randint(len(self.replay) - windows + 1, (count,))
        envs = torch.randint(self.env.num_envs, (count,), device=self.env.device)
        return list(self.replay), times, envs

    def update_world_model(self):
        num_steps = self.args.wm_window
        frames, times, envs = self.sample(self.args.batch, num_steps)
        model = self.world_model
        state = select(frames, "state", times, envs)
        alive = torch.ones(len(envs), device=envs.device, dtype=torch.bool)
        losses = []
        for offset in range(num_steps):
            index = times + offset
            real_state, next_state, action, previous_action, parameters, push, done = (
                select(frames, field, index, envs)
                for field in (
                    "state",
                    "next_state",
                    "action",
                    "previous_action",
                    "parameters",
                    "push",
                    "done",
                )
            )
            with torch.no_grad():
                model.input_normalizer.update(
                    model.inputs(real_state, action, previous_action, parameters, push)[alive]
                )
                model.output_normalizer.update(model.increments(real_state, next_state)[alive])
            state = model.step(state, action, previous_action, parameters, push)
            error = model.increments(next_state, state) / model.output_normalizer.std()
            losses.append(
                (F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(-1) * alive).sum()
                / alive.sum().clamp_min(1)
            )
            alive = alive & ~done
            if not alive.any():
                break
        loss = torch.stack(losses).mean()
        optimizer = self.optimizers[0]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach())

    def value(self, state, parameters, command):
        return self.critic(torch.cat((self.world_model.features(state), parameters, command), -1)).squeeze(-1)

    def hindsight_loss(self, frames, times, envs):
        frame = select(frames, "state", times, envs)
        episode = select(frames, "episode", times, envs)
        history, command, maps, age = (
            select(frames, key, times, envs) for key in ("history", "command", "maps", "map_age")
        )
        maps = maps.float()
        _, queries = self.actor(
            history, command, maps, map_blurs(maps), age, heights_only=self.env.heights_only
        )
        target = torch.zeros_like(queries[:, :4])
        valid = torch.zeros_like(target[..., 0], dtype=torch.bool)
        counts = torch.zeros_like(valid[:, :2], dtype=torch.long)
        with torch.no_grad():
            for offset in range(min(self.args.hindsight, len(frames))):
                time = times + offset
                indices = time.clamp(max=len(frames) - 1)
                touchdown = (
                    select(frames, "touchdown", indices, envs)
                    & (select(frames, "episode", indices, envs) == episode)[:, None]
                    & (time < len(frames)).to(envs.device)[:, None]
                )
                foot = select(frames, "foot_pos", indices, envs)[..., :2]
                xy = rotate_xy(foot - frame[0][:, None, :2], -yaw_from_mat(frame[1])[:, None])
                for event in range(2):
                    matched = touchdown & (counts == event)
                    target[:, event * 2 : (event + 1) * 2] += torch.where(matched[..., None], xy, 0.0)
                    valid[:, event * 2 : (event + 1) * 2] |= matched
                counts += touchdown
        error = F.smooth_l1_loss(queries[:, :4], target, reduction="none").mean(-1)
        return (error * valid).sum() / valid.sum().clamp_min(1)

    def update_actor_critic(self):
        frames, times, envs = self.sample(self.args.batch, 1)
        env = self.env
        state = select(frames, "state", times, envs)
        history, command, maps, map_age, parameters, action, contact, lead, symmetry = (
            select(frames, field, times, envs)
            for field in (
                "history",
                "command",
                "maps",
                "map_age",
                "parameters",
                "previous_action",
                "contact",
                "lead",
                "symmetry",
            )
        )
        maps = maps.float()
        blurs = map_blurs(maps)
        start_pose = scan_pose(state)
        scan_age = map_age
        scan_motion = torch.zeros_like(start_pose)
        angle = torch.rand(len(envs), device=envs.device) * 2 * torch.pi
        force = torch.rand_like(angle) * 200 * (torch.rand_like(angle) < 0.3)
        push = torch.stack((angle.cos() * force, angle.sin() * force, force * 0), -1)
        push_start = torch.randint(self.args.horizon, (len(envs),), device=envs.device)
        alive = torch.ones(len(envs), device=envs.device, dtype=torch.bool)
        rewards, values, done_flags, masks, critic_states = [], [], [], [], []
        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        for step in range(self.args.horizon):
            previous_action = action
            due = scan_age >= 0.10
            scan_motion = torch.where(
                due[:, None], relative_motion(start_pose, scan_pose(state)), scan_motion
            )
            scan_age = torch.where(due, 0.02, scan_age)
            action, _ = self.actor(
                history, command, maps, blurs, scan_age, scan_motion, heights_only=env.heights_only
            )
            applied_push = push * ((step >= push_start) & (step < push_start + 5))[:, None]
            next_state = self.world_model.step(state, action, previous_action, parameters, applied_push)
            next_contact = contact_geometry(self.robot, self.terrain, next_state)[2] < 0.035
            reward, failed, lead = reward_and_termination(
                self.robot,
                self.terrain,
                env.label,
                state,
                next_state,
                action,
                previous_action,
                command,
                next_contact,
                contact,
                lead,
                symmetry,
                termination_threshold(env.iteration),
                env.heights_only,
            )
            critic_states.append(tuple(item.detach() for item in state))
            values.append(self.value(next_state, parameters, command))
            rewards.append(reward)
            done_flags.append(failed)
            masks.append(alive)
            alive = alive & ~failed
            history = update_history(
                history, proprioception(next_state, action, self.robot.default_joint_pos)
            )
            state, contact = next_state, next_contact
            scan_age = scan_age + CONTROL_DT
        discount, td_lambda = 0.99, 0.95
        returns = []
        target = values[-1]
        for reward, value, failed in reversed(list(zip(rewards, values, done_flags, strict=True))):
            target = reward + discount * (~failed) * ((1 - td_lambda) * value + td_lambda * target)
            returns.append(target)
        returns = torch.stack(list(reversed(returns)))
        hindsight = self.hindsight_loss(frames, times, envs)
        rollout_return = sum(
            (discount**step) * reward * mask
            for step, (reward, mask) in enumerate(zip(rewards, masks, strict=True))
        )
        rollout_return += (discount**self.args.horizon) * alive * values[-1]
        actor_loss = -rollout_return.mean() + 3.0 * hindsight
        actor_optimizer, critic_optimizer = self.optimizers[1:]
        actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 2.0, error_if_nonfinite=True)
        actor_optimizer.step()
        self.world_model.requires_grad_(True)
        self.critic.requires_grad_(True)
        with torch.no_grad():
            features = torch.stack([self.world_model.features(state) for state in critic_states])
        params = torch.cat((parameters, command), -1).expand(len(critic_states), -1, -1)
        estimates = self.critic(torch.cat((features, params), -1)).squeeze(-1)
        mask = torch.stack(masks)
        critic_loss = ((estimates - returns.detach()).square() * mask).sum() / mask.sum().clamp_min(1)
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0, error_if_nonfinite=True)
        critic_optimizer.step()
        return float(actor_loss.detach()), float(critic_loss.detach()), float(hindsight.detach())

    def run(self):
        args = self.args
        difficulty_levels = torch.tensor(args.levels, device=self.env.device)
        self.collect(args.wm_window)
        for iteration in range(self.first_iteration, self.first_iteration + args.iterations):
            self.env.iteration = iteration
            self.collect(args.collect_steps or (2 + iteration % 2))
            self.optimizers[1].param_groups[0]["lr"] = 2e-4 * (1 - 0.9 * min(iteration / 26000, 1))
            wm = self.update_world_model()
            for _ in range(args.actor_updates):
                actor, critic, hindsight = self.update_actor_critic()
            if (
                iteration == self.first_iteration
                or (iteration + 1) % args.save_every == 0
                or (iteration + 1 == self.first_iteration + args.iterations)
            ):
                print(
                    json.dumps(
                        dict(
                            iteration=iteration + 1,
                            wm=wm,
                            actor=actor,
                            critic=critic,
                            touchdown_query=hindsight,
                            level=float(difficulty_levels[self.env.level].float().mean()),
                        )
                    ),
                    flush=True,
                )
                save_checkpoint(
                    args.out,
                    "policy",
                    actor=self.actor.state_dict(),
                    world_model=self.world_model.state_dict(),
                    critic=self.critic.state_dict(),
                    optimizers=[optimizer.state_dict() for optimizer in self.optimizers],
                    compact=args.compact,
                    heights_only=args.heights_only,
                    iteration=iteration + 1,
                )
