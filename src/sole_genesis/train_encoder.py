import json
from itertools import accumulate
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .affordance import binary_metrics, label_logits, label_model, nominal_touchdown
from .checkpoints import load_checkpoint, save_checkpoint
from .encoder import Encoder, relative_motion, sample_map
from .sensors import LIDAR_PHASE_COUNT, TerrainSensors, uniform
from .terrain import MAP_SHAPE, rotate_xy


def load_drops(paths):
    arrays = [np.load(path, mmap_mode="r") for path in paths]
    if any(array.ndim != 2 or array.shape[1] != 38 or len(array) == 0 for array in arrays):
        raise ValueError("Expected nonempty drop files with 38 columns from collect-drops")
    return arrays


def fit_labels(args):
    model = label_model().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    datasets = load_drops(args.drops)
    ends = np.array(list(accumulate(map(len, datasets))))
    starts = np.r_[0, ends[:-1]]
    for epoch in range(args.epochs):
        losses = []
        indices = torch.randperm(int(ends[-1])).numpy()
        for batch in np.array_split(indices, (len(indices) + args.batch - 1) // args.batch):
            rows = np.concatenate(
                [
                    data[batch[(batch >= start) & (batch < end)] - start]
                    for data, start, end in zip(datasets, starts, ends, strict=True)
                ]
            )
            rows = torch.as_tensor(rows, device=args.device)
            rows[:, :28] = (rows[:, :28] + uniform(rows, -0.05, 0.05, len(rows), 1)).clamp(-0.5, 0.5)
            logits = model(rows[:, :33]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, (rows[:, 33] == 0).float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        print(f"epoch={epoch + 1} bce={torch.stack(losses).mean().item():.6f}", flush=True)
        save_checkpoint(args.out, "labels", model=model.state_dict(), epoch=epoch + 1)


def load_labels(path, device):
    model = label_model().to(device)
    model.load_state_dict(load_checkpoint(path, "labels", device)["model"])
    return model.eval().requires_grad_(False)


@torch.no_grad()
def evaluate_labels(args):
    model = load_labels(args.label, args.device)
    all_logits, all_holds = [], []
    for data in load_drops(args.drops):
        for start in range(0, len(data), args.batch):
            rows = torch.tensor(data[start : start + args.batch], device=args.device)
            if not args.actual_touchdown:
                rows[:, 28:33] = nominal_touchdown(rows)
            all_logits.append(model(rows[:, :33]).flatten().cpu())
            all_holds.append((rows[:, 33] == 0).float().cpu())
    print(json.dumps(binary_metrics(torch.cat(all_logits), torch.cat(all_holds))))


def make_walk(terrain, batch, steps, sites=None, stance_height=None):
    if sites is None:
        tiles = terrain.origins[torch.randint(len(terrain.origins), (batch,), device=terrain.device)]
        xy = tiles + torch.stack((uniform(tiles, 2.3, 5.3, batch), uniform(tiles, 1.65, 3.35, batch)), -1)
        offsets = xy[:, None] + uniform(tiles, -0.5, 0.5, batch, 8, 2)
        candidates_height = terrain.heights(offsets)
        center_height = terrain.heights(xy)
        edges = (candidates_height - center_height[:, None]).abs()
        pick = edges.argmax(-1)
        edge = offsets[torch.arange(batch, device=terrain.device), pick]
        xy = torch.where((uniform(tiles, 0, 1, batch) < 0.5)[:, None], edge, xy)
    else:
        xy = sites
    yaw = uniform(xy, -torch.pi, torch.pi, batch)
    if sites is not None:
        xy = xy - rotate_xy(xy.new_tensor((0.35, 0.0)), yaw)
    speed = uniform(xy, 0.25, 0.85, batch)
    turn = uniform(xy, -0.4, 0.4, batch)
    walk = []
    for step in range(steps):
        time = 0.1 * (step - steps + 1)
        heading = yaw + turn * time
        offset = torch.stack((speed * time, turn * speed * time**2 / 2), -1)
        pos = xy + rotate_xy(offset, yaw)
        stance_offsets = xy.new_tensor(((0.0, 0.0), (0.17, 0.08), (-0.17, -0.08), (0.0, 0.18), (0.0, -0.18)))
        stance = terrain.heights(pos[:, None] + rotate_xy(stance_offsets, heading[:, None])).median(-1).values
        if walk:
            stance = stance.clamp(walk[-1][:, 3] - 0.16, walk[-1][:, 3] + 0.16)
        if stance_height is not None and step == steps - 1:
            stance = stance_height
        walk.append(torch.cat((pos, heading[:, None], stance[:, None]), -1))
    return walk


def sequence_loss(encoder, label, terrain, sensors, batch, steps, moving, num_queries, *, bf16=False):
    poses = make_walk(terrain, batch, steps)
    memory = torch.zeros(batch, encoder.width, *MAP_SHAPE, device=terrain.device)
    phases = torch.randint(0, LIDAR_PHASE_COUNT, (batch,), device=terrain.device)
    losses = []
    for index, pose in enumerate(poses):
        motion = relative_motion(poses[max(0, index - 1)], pose)
        voxels = sensors.voxels(pose, motion, phases + index * sensors.lidar_rays, moving=moving)
        gyro = motion[:, 2] + torch.randn_like(motion[:, 2]) * 0.01
        with torch.autocast(terrain.device.type, dtype=torch.bfloat16, enabled=bf16):
            memory, predicted_motion, height, log_variance, features = checkpoint(
                encoder,
                voxels,
                memory,
                gyro,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        with torch.no_grad():
            xy = pose[:, None, None, :2] + rotate_xy(encoder.grid[None], pose[:, None, None, 2])
            height_target = (terrain.heights(xy) - pose[:, None, None, 3]).clamp(-1, 1)
            indices = torch.randint(0, height[0].numel(), (num_queries,), device=terrain.device)
            yaw = uniform(pose, -torch.pi, torch.pi, batch, num_queries)
            touchdown = torch.stack(
                tuple(
                    uniform(pose, lo, hi, batch, num_queries)
                    for lo, hi in ((-0.2, 0.5), (-0.2, 0.2), (-0.6, -0.05), (-0.15, 0.15), (-0.15, 0.15))
                ),
                -1,
            )
            sites = xy.flatten(1, 2)[:, indices]
            target = label_logits(
                label, terrain, sites, yaw + pose[:, 2:3], pose[:, 3:4], touchdown
            ).sigmoid()
        with torch.autocast(terrain.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = encoder.logits(features.flatten(2).transpose(1, 2)[:, indices], yaw, touchdown)
        height, log_variance, logits = height.float(), log_variance.float(), logits.float()
        squared_error = (height.detach() - height_target).square()
        uncertainty_loss = 0.5 * (squared_error * (-log_variance).exp() + log_variance).mean()
        loss = (
            F.smooth_l1_loss(height, height_target)
            + 0.1 * uncertainty_loss
            + F.binary_cross_entropy_with_logits(logits, target)
            + 0.1 * F.smooth_l1_loss(predicted_motion, motion)
        )
        losses.append(loss)
    return torch.stack(losses).mean()


def train_encoder(args, terrain):
    label = load_labels(args.label, args.device)
    sensors = TerrainSensors(terrain, args.lidar_rays, args.depth_shape, lidar_sweeps=args.sweeps)
    encoder = Encoder(args.width).to(args.device)
    bf16 = (
        args.precision == "auto"
        and args.device.type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    if bf16:
        encoder.to(memory_format=torch.channels_last)
    phase = 2 if args.resume else 1
    if args.resume:
        previous = load_checkpoint(args.resume, "encoder", args.device)
        if previous["width"] != args.width or previous["phase"] != 1:
            raise ValueError("Encoder phase 2 needs a phase 1 checkpoint with the same width")
        encoder.load_state_dict(previous["model"])
    lr = args.lr if args.lr is not None else (3e-4 if args.resume else 1e-3)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
    print(
        f"encoder phase={phase} device={args.device} steps={args.steps} batch={args.batch} "
        f"micro_batch={args.micro_batch} sweeps={args.sweeps} lidar_rays={args.lidar_rays} "
        f"raycast={'triton' if sensors.trace_cuda is not None else 'torch'} precision={'bf16' if bf16 else 'fp32'} "
        f"log_every={args.log_every} save_every={args.save_every}",
        flush=True,
    )
    started = last_log = monotonic()
    for step in range(1, args.steps + 1):
        step_started = monotonic()
        optimizer.zero_grad(set_to_none=True)
        mean_loss = 0.0
        for start in range(0, args.batch, args.micro_batch):
            now = monotonic()
            if now - last_log >= 30:
                print(
                    f"encoder phase={phase} step={step}/{args.steps} running "
                    f"trajectories_dispatched={start}/{args.batch} elapsed_s={now - started:.1f}",
                    flush=True,
                )
                last_log = now
            batch = min(args.micro_batch, args.batch - start)
            loss = sequence_loss(
                encoder,
                label,
                terrain,
                sensors,
                batch,
                args.sweeps,
                bool(args.resume),
                args.queries,
                bf16=bf16,
            )
            weighted_loss = loss * batch / args.batch
            weighted_loss.backward()
            mean_loss += weighted_loss.detach()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps or monotonic() - last_log >= 30:
            loss_value = mean_loss.item()
            last_log = monotonic()
            elapsed = last_log - started
            print(
                f"encoder phase={phase} step={step}/{args.steps} loss={loss_value:.6f} "
                f"step_s={last_log - step_started:.2f} "
                f"elapsed_s={elapsed:.1f} avg_s_per_step={elapsed / step:.2f}",
                flush=True,
            )
        if step == 1 or step % args.save_every == 0 or step == args.steps:
            save_checkpoint(
                args.out,
                "encoder",
                model=encoder.state_dict(),
                width=args.width,
                phase=phase,
                step=step,
            )


def load_encoder(path, device):
    state = load_checkpoint(path, "encoder", device)
    encoder = Encoder(state["width"]).to(device)
    encoder.load_state_dict(state["model"])
    return encoder.eval().requires_grad_(False)


@torch.no_grad()
def evaluate_encoder(args, terrain):
    encoder = load_encoder(args.encoder, args.device)
    sensors = TerrainSensors(terrain, args.lidar_rays, args.depth_shape)
    data = load_drops([args.drops])[0]
    indices = torch.randperm(len(data))[: args.samples].numpy()
    logits, holds, errors = [], [], []
    near = encoder.grid.norm(dim=-1) <= 1
    for start in range(0, len(indices), args.batch):
        rows = torch.as_tensor(data[indices[start : start + args.batch]], device=args.device)
        sites, yaw = rows[:, 34:36], rows[:, 36]
        poses = make_walk(terrain, len(rows), args.sweeps, sites, rows[:, 37])
        memory = torch.zeros(len(rows), encoder.width, *MAP_SHAPE, device=args.device)
        phases = torch.arange(len(rows), device=args.device) * 317 + start
        for index, pose in enumerate(poses):
            motion = relative_motion(poses[max(0, index - 1)], pose)
            voxels = sensors.voxels(pose, motion, phases + index * args.lidar_rays)
            memory, _, height, _, features = encoder(voxels, memory, motion[:, 2])
        local = rotate_xy(sites - pose[:, :2], -pose[:, 2])
        feature = sample_map(features, local[:, None]).squeeze(1)
        touchdown = rows[:, 28:33] if args.actual_touchdown else nominal_touchdown(rows).expand(len(rows), -1)
        value = encoder.logits(feature, yaw - pose[:, 2], touchdown)
        scores = (
            terrain.heights(pose[:, None, :2] + rotate_xy(encoder.grid[near][None], pose[:, None, 2]))
            - pose[:, 3:4]
        ).clamp(-1, 1)
        errors.append((height[:, near] - scores).abs().mean(dim=-1).cpu())
        logits.append(value.cpu())
        holds.append((rows[:, 33] == 0).float().cpu())
    metrics = binary_metrics(torch.cat(logits), torch.cat(holds))
    metrics["height_mae_cm"] = float(torch.cat(errors).mean() * 100)
    print(json.dumps(metrics))
