import torch
from torch.nn import functional as F

from .common import mlp
from .terrain import grid_xy, rotate_xy


def label_model():
    return mlp(33, [128, 128, 64], 1, activation=torch.nn.SiLU)


def nominal_touchdown(like):
    return like.new_tensor((0.15, 0.0, -0.3, 0.0, 0.0))


def label_inputs(terrain, xy, yaw, stance_height, touchdown):
    sole = grid_xy((7, 4), 0.04, (-0.12, -0.06), xy.device).reshape(28, 2)
    positions = xy[..., None, :] + rotate_xy(sole, yaw[..., None])
    heights = (terrain.heights(positions, blurred=True) - stance_height[..., None]).clamp(-0.5, 0.5)
    return torch.cat((heights, touchdown.expand(heights.shape[:-1] + (5,))), -1)


def label_logits(model, terrain, xy, yaw, stance_height, touchdown):
    return model(label_inputs(terrain, xy, yaw, stance_height, touchdown)).squeeze(-1)


def binary_metrics(logits, holds):
    probabilities = logits.sigmoid()
    order = logits.argsort()
    sorted_logits, sorted_holds = logits[order], holds[order]
    _, counts = sorted_logits.unique_consecutive(return_counts=True)
    total = sorted_holds.cumsum(0)
    end = counts.cumsum(0) - 1
    positives = total[end].diff(prepend=total.new_zeros(1))
    negatives = counts - positives
    wins = (positives * (negatives.cumsum(0) - 0.5 * negatives)).sum()
    pairs = positives.sum() * negatives.sum()
    return {
        "auroc": float(wins / pairs) if pairs > 0 else None,
        "bce": float(F.binary_cross_entropy_with_logits(logits, holds)),
        "accuracy": float(((probabilities >= 0.5) == holds.bool()).float().mean()),
        "hold_rate": float(holds.mean()),
    }
