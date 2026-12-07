import json

import torch

from .actor import Actor, map_blurs
from .checkpoints import load_checkpoint
from .robot import G1, G1Sim
from .sensors import TerrainSensors
from .task import LocomotionEnv, physical_failure
from .terrain import HARD_TERRAINS, HELD_OUT_TERRAINS, Terrain
from .train_encoder import load_encoder


@torch.no_grad()
def evaluate_policy(args):
    saved = load_checkpoint(args.policy, "policy", args.device)
    args.heights_only = saved["heights_only"]
    actor = Actor(compact=saved["compact"]).to(args.device).eval()
    actor.load_state_dict(saved["actor"])
    encoder = load_encoder(args.encoder, args.device)
    robot = G1(args.robot, args.device)
    entries = []
    for seed in args.terrain_seeds:
        for kind in args.terrain:
            terrain = Terrain((kind,), args.levels, seed, args.device, args.terrain_spacing)
            envs = len(args.levels) * args.episodes_per_cell
            sim = G1Sim(robot, terrain, envs)
            sensors = TerrainSensors(terrain, args.lidar_rays, args.depth_shape)
            env = LocomotionEnv(sim, encoder, sensors, None, terrain, args, training=False)
            running = torch.ones(envs, dtype=torch.bool, device=args.device)
            success = torch.zeros_like(running)
            failures = torch.zeros_like(running)
            distance = torch.zeros(envs, device=args.device)
            for _ in range(args.episode_steps):
                state = sim.state()
                env.update_map(state)
                action, _ = actor(
                    env.history,
                    env.command,
                    env.maps,
                    map_blurs(env.maps),
                    env.map_age,
                    heights_only=env.heights_only,
                )
                next_state, _, _, progress = env.step(action)
                failed = physical_failure(terrain, next_state)
                reached = running & (progress >= 3.5) & ~failed
                failures |= running & failed
                success |= reached
                distance = torch.where(running, progress, distance)
                running &= ~failed & ~reached
                if not running.any():
                    break
            for cell, level in enumerate(args.levels):
                subset = slice(cell * args.episodes_per_cell, (cell + 1) * args.episodes_per_cell)
                entry = dict(
                    terrain=kind,
                    level=level,
                    seed=seed,
                    episodes=args.episodes_per_cell,
                    success=int(success[subset].sum()),
                    falls=int(failures[subset].sum()),
                    timeouts=int(running[subset].sum()),
                    mean_distance_m=float(distance[subset].mean()),
                )
                entries.append(entry)
                print(json.dumps(entry), flush=True)
            sim.scene.destroy()
            del env, sim, sensors, terrain

    def success_rate(rows):
        total = sum(row["episodes"] for row in rows)
        return sum(row["success"] for row in rows) / total if total else None

    summary = dict(
        dr=args.dr,
        all=success_rate(entries),
        held_out=success_rate([entry for entry in entries if entry["terrain"] in HELD_OUT_TERRAINS]),
        hard=success_rate(
            [entry for entry in entries if entry["terrain"] in HARD_TERRAINS and entry["level"] >= 9]
        ),
        cells=entries,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "cells"}))
