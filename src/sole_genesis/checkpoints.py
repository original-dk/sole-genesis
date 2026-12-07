from pathlib import Path

import torch


def save_checkpoint(path, stage, **state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(stage=stage, **state), temporary)
    temporary.replace(path)


def load_checkpoint(path, stage, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("stage") != stage:
        raise ValueError(f"{path}: expected a {stage!r} checkpoint, found {checkpoint.get('stage')!r}")
    return checkpoint
