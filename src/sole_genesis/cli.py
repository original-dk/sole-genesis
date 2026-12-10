import argparse
from pathlib import Path

import numpy as np
import torch

from .terrain import HARD_TERRAINS, HELD_OUT_TERRAINS, TRAIN_TERRAINS, Terrain

DEFAULT_ROBOT = Path(__file__).resolve().parent / "assets" / "g1_description" / "g1_29dof.xml"


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def terrain_names(value):
    groups = {
        "train": TRAIN_TERRAINS,
        "held-out": HELD_OUT_TERRAINS,
        "hard": HARD_TERRAINS,
        "all": TRAIN_TERRAINS + HELD_OUT_TERRAINS,
    }
    kinds = tuple(dict.fromkeys(kind for key in value.split(",") for kind in groups.get(key, (key,))))
    if any(kind not in TRAIN_TERRAINS + HELD_OUT_TERRAINS for kind in kinds):
        raise argparse.ArgumentTypeError(f"unknown terrain in {value!r}")
    return kinds


def ints(value):
    try:
        values = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    return values


def parser():
    main = argparse.ArgumentParser(description="Three-stage SOLE reproduction in Genesis")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    common.add_argument("--seed", type=int, default=7)
    common.add_argument("--threads", type=positive, default=4, help="PyTorch CPU threads")
    terrains = argparse.ArgumentParser(add_help=False)
    terrains.add_argument("--terrain", type=terrain_names, default="flat")
    terrains.add_argument("--levels", type=ints, default="1")
    terrains.add_argument("--terrain-seed", type=int)
    terrains.add_argument("--terrain-spacing", type=float, default=0.025)
    sensor = argparse.ArgumentParser(add_help=False)
    sensor.add_argument("--lidar-rays", type=positive, default=20_000)
    sensor.add_argument("--depth-shape", type=ints, default="64,40")
    policy = argparse.ArgumentParser(add_help=False)
    policy.add_argument("--robot", type=Path, default=DEFAULT_ROBOT, help="Unitree G1 29-DoF MJCF")
    policy.add_argument("--encoder", type=Path, required=True)
    policy.add_argument("--episode-steps", type=positive, default=1000)
    policy.add_argument("--sensor-batch", type=positive, default=32, help="Environments per perception batch")
    policy.add_argument("--clean-sensors", action="store_true")

    commands = main.add_subparsers(dest="command", required=True)
    drops = commands.add_parser(
        "collect-drops", parents=[common, terrains], help="1a. Simulate labeled foot drops"
    )
    drops.add_argument("--samples", type=positive, default=1_000_000)
    drops.add_argument("--envs", type=positive, default=4096)
    drops.add_argument("--out", type=Path, required=True)

    fit = commands.add_parser("train-label", parents=[common], help="1b. Fit the affordance MLP")
    fit.add_argument("--drops", type=Path, nargs="+", required=True)
    fit.add_argument("--epochs", type=positive, default=30)
    fit.add_argument("--batch", type=positive, default=8192)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--out", type=Path, required=True)

    labels = commands.add_parser(
        "eval-label", parents=[common], help="Evaluate against physical drop outcomes"
    )
    labels.add_argument("--label", type=Path, required=True)
    labels.add_argument("--drops", type=Path, nargs="+", required=True)
    labels.add_argument("--batch", type=positive, default=8192)
    labels.add_argument("--actual-touchdown", action="store_true")

    encoder = commands.add_parser(
        "train-encoder",
        parents=[common, terrains, sensor],
        help="2. Train the recurrent height and affordance encoder",
    )
    encoder.add_argument("--label", type=Path, required=True)
    encoder.add_argument("--out", type=Path, required=True)
    encoder.add_argument(
        "--resume", type=Path, help="Phase 1 encoder checkpoint for motion-distorted phase 2"
    )
    encoder.add_argument("--steps", type=positive)
    encoder.add_argument("--sweeps", type=positive, default=20)
    encoder.add_argument("--batch", type=positive, default=32)
    encoder.add_argument("--micro-batch", type=positive, default=4)
    encoder.add_argument("--queries", type=positive, default=512)
    encoder.add_argument("--width", type=positive, default=32)
    encoder.add_argument(
        "--precision", choices=("auto", "fp32"), default="auto", help="Auto uses native CUDA BF16"
    )
    encoder.add_argument(
        "--log-every", type=positive, default=10, help="Optimizer steps between progress logs"
    )
    encoder.add_argument(
        "--save-every", type=positive, default=250, help="Optimizer steps between checkpoints"
    )
    encoder.add_argument("--lr", type=float)

    ev_encoder = commands.add_parser(
        "eval-encoder",
        parents=[common, terrains, sensor],
        help="Measure map height error and affordance AUROC",
    )
    ev_encoder.add_argument("--encoder", type=Path, required=True)
    ev_encoder.add_argument("--drops", type=Path, required=True)
    ev_encoder.add_argument("--samples", type=positive, default=8192)
    ev_encoder.add_argument("--batch", type=positive, default=8)
    ev_encoder.add_argument("--sweeps", type=positive, default=20)
    ev_encoder.add_argument("--actual-touchdown", action="store_true")

    train = commands.add_parser(
        "train-policy",
        parents=[common, terrains, sensor, policy],
        help="3. Train the actor, critic and world model with a frozen encoder",
    )
    train.add_argument("--label", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--iterations", type=positive, default=26_000)
    train.add_argument("--envs", type=positive, default=8192)
    train.add_argument("--batch", type=positive, default=256)
    train.add_argument("--replay-steps", type=positive, default=56)
    train.add_argument("--collect-steps", type=positive)
    train.add_argument("--wm-window", type=positive, default=8)
    train.add_argument("--horizon", type=positive, default=32)
    train.add_argument("--hindsight", type=positive, default=48)
    train.add_argument("--actor-updates", type=positive, default=2)
    train.add_argument("--save-every", type=positive, default=250)
    train.add_argument("--compact", action="store_true", help="Use small MLPs for a short CPU smoke test")
    train.add_argument(
        "--heights-only", action="store_true", help="Disable the actor's and trainer's affordance inputs"
    )

    ev_policy = commands.add_parser(
        "eval-policy", parents=[common, terrains, sensor, policy], help="Genesis traversal benchmark"
    )
    ev_policy.add_argument("--policy", type=Path, required=True)
    ev_policy.add_argument("--out", type=Path)
    ev_policy.add_argument("--episodes-per-cell", type=positive, default=8)
    ev_policy.add_argument("--terrain-seeds", type=ints)
    ev_policy.add_argument("--speed", type=float, default=0.8)
    ev_policy.add_argument("--dr", choices=("nominal", "matched", "full"), default="nominal")
    return main


def main():
    command_parser = parser()
    args = command_parser.parse_args()
    args.device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if args.device.type not in {"cpu", "cuda"}:
        command_parser.error("--device must be cpu or cuda")
    if args.device.type == "cuda":
        if not torch.cuda.is_available():
            command_parser.error("CUDA is unavailable in this PyTorch installation")
        if args.device.index is not None:
            torch.cuda.set_device(args.device.index)
        args.device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if hasattr(args, "levels") and (
        len(set(args.levels)) != len(args.levels) or any(not 1 <= level <= 10 for level in args.levels)
    ):
        command_parser.error("--levels must contain distinct levels in 1..10")
    if hasattr(args, "terrain_spacing") and not 0.01 <= args.terrain_spacing <= 0.15:
        command_parser.error("--terrain-spacing must be between 0.01 and 0.15 metres")
    if hasattr(args, "depth_shape") and (len(args.depth_shape) != 2 or min(args.depth_shape) < 1):
        command_parser.error("--depth-shape must contain positive width,height")
    if hasattr(args, "robot") and not args.robot.is_file():
        command_parser.error(
            f"Cannot find G1 MJCF {args.robot}. Supply --robot with the Unitree G1 29-DoF MJCF path."
        )
    if args.command == "train-policy" and args.replay_steps < args.wm_window:
        command_parser.error("--replay-steps must be at least --wm-window")

    from .train_encoder import (
        evaluate_encoder,
        evaluate_labels,
        fit_labels,
        load_encoder,
        load_labels,
        train_encoder,
    )

    if args.command == "train-label":
        fit_labels(args)
        return
    if args.command == "eval-label":
        evaluate_labels(args)
        return
    if args.command == "eval-policy":
        from .evaluate import evaluate_policy

        if args.terrain_seed is not None and args.terrain_seeds is not None:
            command_parser.error("Choose either --terrain-seed or --terrain-seeds")
        args.terrain_seeds = args.terrain_seeds or (
            (args.terrain_seed,) if args.terrain_seed is not None else (7401, 7402)
        )
        evaluate_policy(args)
        return

    terrain_seed = 7 if args.terrain_seed is None else args.terrain_seed
    terrain = Terrain(args.terrain, args.levels, terrain_seed, args.device, args.terrain_spacing)
    if args.command == "collect-drops":
        from .foot_drops import collect_drops

        collect_drops(args, terrain)
    elif args.command == "train-encoder":
        args.steps = args.steps or (6000 if args.resume else 16000)
        train_encoder(args, terrain)
    elif args.command == "eval-encoder":
        evaluate_encoder(args, terrain)
    elif args.command == "train-policy":
        from .robot import G1, G1Sim
        from .sensors import TerrainSensors
        from .task import LocomotionEnv
        from .trainer import Trainer

        label = load_labels(args.label, args.device)
        encoder = load_encoder(args.encoder, args.device)
        sim = G1Sim(G1(args.robot, args.device), terrain, args.envs)
        sensors = TerrainSensors(terrain, args.lidar_rays, args.depth_shape)
        env = LocomotionEnv(sim, encoder, sensors, label, terrain, args, training=True)
        Trainer(env, args).run()


if __name__ == "__main__":
    main()
