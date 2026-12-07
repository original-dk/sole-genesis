import os
from pathlib import Path

import torch

PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION


def make_scene(device, *, batch_dofs=False):
    cache = Path(".genesis-cache").resolve()
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("GS_CACHE_FILE_PATH", str(cache / "genesis"))
    os.environ.setdefault("QD_OFFLINE_CACHE_FILE_PATH", str(cache / "quadrants"))
    import genesis as gs

    if not gs._initialized:
        gs.init(backend=gs.cuda if device.type == "cuda" else gs.cpu, logging_level="warning")
    if gs.device != device:
        raise ValueError(f"Genesis uses {gs.device}, but {device} was requested")
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=PHYSICS_DT, substeps=1),
        rigid_options=gs.options.RigidOptions(
            batch_links_info=True,
            batch_dofs_info=batch_dofs,
            max_contacts=128,
            enable_self_collision=True,
        ),
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
    )
    return gs, scene


def configure_drives(robot, indices, kp, kd, effort, armature):
    robot.set_dofs_kp(kp, indices)
    robot.set_dofs_kv(kd, indices)
    robot.set_dofs_force_range(-effort, effort, indices)
    robot.set_dofs_armature(armature, indices)


def yaw_from_mat(rotation):
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
