import math

import numpy as np
import torch
from torch.nn import functional as F

TERRAIN_DX = 0.025
TERRAIN_DZ = 0.005
TILE_SIZE = (8.0, 5.0)
MAP_DX = 0.04
MAP_SHAPE = (80, 80)
MAP_ORIGIN = (-0.98, -1.58)

TRAIN_TERRAINS = (
    "flat",
    "rough",
    "slopes",
    "rubble",
    "ridges",
    "stairs_up",
    "stairs_down",
    "irregular_stairs",
    "random_stairs",
    "gaps",
    "random_gaps",
    "hurdles",
    "boulders",
    "scatter",
    "stones",
    "random_stones",
    "rocks",
    "beams",
    "slats",
    "patchwork",
    "mixed",
)
HELD_OUT_TERRAINS = (
    "waves",
    "ame2_rough",
    "climb_up",
    "climb_down",
    "consecutive",
    "ame2_boxes",
    "wide_gaps",
    "concentric_gaps",
    "obstacles",
    "ame2_stones",
    "balance_beam",
    "wys_pallets",
    "ame2_pallets",
)
HARD_TERRAINS = (
    "stones",
    "random_stones",
    "ame2_stones",
    "rocks",
    "beams",
    "balance_beam",
    "slats",
    "wys_pallets",
    "ame2_pallets",
    "climb_up",
    "climb_down",
    "hurdles",
)
SYMMETRY_TERRAINS = (
    "flat",
    "rough",
    "slopes",
    "rubble",
    "stairs_up",
    "stairs_down",
    "irregular_stairs",
    "random_stairs",
)
PIT_TERRAINS = (
    "gaps",
    "random_gaps",
    "wide_gaps",
    "concentric_gaps",
    "beams",
    "balance_beam",
    "slats",
    "stones",
    "random_stones",
    "ame2_stones",
    "rocks",
    "boulders",
    "wys_pallets",
    "ame2_pallets",
    "patchwork",
    "mixed",
)


def rotate_xy(xy, yaw):
    x, y = xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def grid_xy(shape, spacing, origin, device):
    return torch.stack(
        torch.meshgrid(
            torch.arange(shape[0], device=device) * spacing + origin[0],
            torch.arange(shape[1], device=device) * spacing + origin[1],
            indexing="ij",
        ),
        -1,
    )


def gaussian_blur(image, sigma):
    radius = math.ceil(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    weights = (-0.5 * (offsets / sigma).square()).softmax(0)
    image = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="replicate"), weights[None, None, None])
    return F.conv2d(F.pad(image, (0, 0, radius, radius), mode="replicate"), weights[None, None, :, None])


def terrain_tile(kind, level, rng, spacing):
    difficulty = rng.uniform((level - 1) / 10, level / 10)

    def scale(low, high):
        return low + (high - low) * difficulty

    x, y = np.meshgrid(*(np.arange(round(length / spacing)) * spacing for length in TILE_SIZE), indexing="ij")
    y = y - TILE_SIZE[1] / 2
    start = 1.5
    run = np.maximum(0, x - start)
    height = np.zeros_like(x)

    if kind in {"rough", "rubble", "scatter", "obstacles", "ame2_rough", "ame2_boxes"}:
        cell = {"rough": 0.10, "ame2_rough": 0.10, "ame2_boxes": 1.0}.get(kind, 0.25)
        i, j = (x / cell).astype(int), ((y + TILE_SIZE[1] / 2) / cell).astype(int)
        amplitude = scale(0.01, 0.05)
        if kind in {"rubble", "scatter", "obstacles", "ame2_boxes"}:
            amplitude = scale(0.05, 0.30)
        height = rng.uniform(-amplitude, amplitude, (i.max() + 1, j.max() + 1))[i, j]
        if kind in {"rubble", "scatter", "obstacles"}:
            height *= rng.random((i.max() + 1, j.max() + 1))[i, j] < 0.2
        if kind == "ame2_rough":
            height += np.sin(run * 2) * scale(0.0, 0.18)
    elif kind in {"slopes", "waves", "ridges"}:
        if kind == "slopes":
            height = rng.choice((-1, 1)) * np.minimum(run, 2.7) * np.tan(np.deg2rad(scale(5, 25)))
        elif kind == "waves":
            height = np.sin(run * (2 * np.pi / 7.5)) * scale(0.05, 0.25)
        else:
            height = np.sin(run * (2 * np.pi / scale(1.2, 0.5))) * scale(0.025, 0.16)
    elif kind in {
        "stairs_up",
        "stairs_down",
        "irregular_stairs",
        "random_stairs",
        "consecutive",
        "climb_up",
        "climb_down",
    }:
        up = kind not in {"stairs_down", "climb_down"}
        if kind in {"climb_up", "climb_down"}:
            height += (run > 0.8) * (scale(0.10, 0.65) if up else -scale(0.20, 0.88))
        elif kind == "consecutive":
            height = np.minimum(np.floor(run / 0.65), np.maximum(0, 4 - np.floor(run / 0.65)))
            height *= scale(0.05, 0.35)
        else:
            edge, riser = 0.0, scale(0.04, 0.26)
            while edge < run.max():
                random = kind in {"irregular_stairs", "random_stairs"}
                rise = riser * (rng.uniform(0.6, 1.2) if random else 1)
                height += (run > edge) * (rise if up else -rise)
                edge += rng.uniform(scale(0.32, 0.20), scale(0.40, 0.28)) if random else 0.36
    elif kind in {
        "gaps",
        "random_gaps",
        "wide_gaps",
        "concentric_gaps",
        "hurdles",
        "slats",
        "beams",
        "balance_beam",
        "ame2_pallets",
    }:
        width = scale(0.08, 0.55)
        if kind == "wide_gaps":
            mask = (run > 0.6) & (run < 0.6 + scale(0.18, 0.80))
        elif kind == "concentric_gaps":
            radius = np.hypot(run - 2.1, y)
            mask = radius % scale(0.8, 0.65) < scale(0.20, 0.35)
        elif kind == "balance_beam":
            radius = np.hypot(run - 2.2, y)
            angle = np.arctan2(y, run - 2.2)
            mask = (
                (radius > 0.5)
                & (radius < 1.9)
                & (
                    np.abs(np.sin((angle + np.pi / 12) % (np.pi / 6) - np.pi / 12)) * radius
                    > scale(0.25, 0.085)
                )
            )
        elif kind == "beams":
            mask = abs(y) > scale(0.225, 0.075)
        elif kind == "slats":
            mask = run % scale(0.20, 0.30) < scale(0.05, 0.17)
        elif kind == "ame2_pallets":
            gap = scale(0.16, 0.24)
            mask = run % (gap + scale(0.4, 0.16)) < gap
        elif kind == "random_gaps":
            mask = np.zeros_like(height, dtype=bool)
            edge = 0.2
            while edge < run.max():
                gap = width * rng.uniform(0.4, 1.0)
                mask |= (run > edge) & (run < edge + gap)
                edge += gap + rng.uniform(scale(0.5, 0.25), 1.0)
        else:
            mask = (run + 0.45) % (width + 0.75) < (0.12 if kind == "hurdles" else width)
        height[mask] = scale(0.05, 0.30) if kind == "hurdles" else -0.75
    elif kind in {"stones", "random_stones", "ame2_stones", "rocks", "boulders", "wys_pallets"}:
        side, gap = scale(0.60, 0.25), scale(0.04, 0.35)
        if kind == "ame2_stones":
            side, gap = scale(0.55, 0.17), scale(0.16, 0.24)
        if kind == "wys_pallets":
            side, gap = scale(0.5, 0.25), 0.05
        period = side + gap
        local_x, local_y = (run + period / 2) % period - period / 2, (y + period / 2) % period - period / 2
        i = ((run + period / 2) / period).astype(int)
        j = np.floor((y + period / 2) / period).astype(int)
        j -= j.min()
        shape = (i.max() + 1, j.max() + 1)
        if kind != "stones":
            local_x += rng.uniform(-0.15, 0.15, shape)[i, j] * side
            local_y += rng.uniform(-0.15, 0.15, shape)[i, j] * side
        spread = scale(0, 0.04 if kind == "stones" else 0.12)
        top = rng.uniform(-spread, spread, shape)[i, j]
        if kind in {"rocks", "boulders"}:
            radius = np.hypot(local_x, local_y) / (side * 0.64)
            height = np.where(radius < 1, top + scale(0.04, 0.20) * (1 - radius), -0.75)
        else:
            height = np.where((abs(local_x) < side / 2) & (abs(local_y) < side / 2), top, -0.75)
    elif kind in {"mixed", "patchwork"}:
        choices = ("rough", "rubble", "hurdles", "gaps", "stones", "ridges", "slats")
        for band in range(7):
            mask = (run >= band * 0.95) & (run < (band + 1) * 0.95)
            height[mask] = terrain_tile(rng.choice(choices), level, rng, spacing)[mask]
    elif kind != "flat":
        raise ValueError(f"Unknown terrain {kind!r}")

    height[x <= start] = 0
    return np.rint(height / TERRAIN_DZ).astype(np.int16)


class Terrain:
    def __init__(self, kinds, levels, seed, device, spacing=TERRAIN_DX):
        self.spacing = spacing
        rng = np.random.default_rng(seed)
        tiles = [(kind, level) for kind in kinds for level in levels]
        columns = math.ceil(math.sqrt(len(tiles)))
        rows = math.ceil(len(tiles) / columns)
        tile_length, tile_width = (round(size / spacing) for size in TILE_SIZE)
        self.height_field = np.zeros((rows * tile_length + 1, columns * tile_width + 1), np.int16)
        pit_cells = np.zeros_like(self.height_field, dtype=bool)
        origins = []
        for index, (kind, level) in enumerate(tiles):
            i, j = divmod(index, columns)
            x, y = i * tile_length, j * tile_width
            tile = terrain_tile(kind, level, rng, spacing)
            cell = np.s_[x : x + tile_length, y : y + tile_width]
            self.height_field[cell] = tile
            if kind in PIT_TERRAINS:
                pit_cells[cell] = tile == round(-0.75 / TERRAIN_DZ)
            origins.append((x * spacing, y * spacing))
        self.origins = torch.tensor(origins, device=device)
        self.symmetry = torch.tensor([kind in SYMMETRY_TERRAINS for kind, _ in tiles], device=device)
        self.height_map = torch.as_tensor(self.height_field, device=device).float() * TERRAIN_DZ
        self.pit_cells = torch.as_tensor(pit_cells, device=device)
        self.label_map = gaussian_blur(self.height_map[None, None], 0.02 / spacing)[0, 0]
        self.device = device

    def is_pit(self, xy):
        i, j = (xy / self.spacing).round().long().unbind(-1)
        nx, ny = self.pit_cells.shape
        return self.pit_cells[i.clamp(0, nx - 1), j.clamp(0, ny - 1)]

    def add_to_scene(self, scene, gs):
        if not self.height_field.any():
            return scene.add_entity(
                gs.morphs.Plane(visualization=False), material=gs.materials.Rigid(friction=0.3)
            )
        return scene.add_entity(
            gs.morphs.Terrain(
                height_field=self.height_field,
                horizontal_scale=self.spacing,
                vertical_scale=TERRAIN_DZ,
                visualization=False,
            ),
            material=gs.materials.Rigid(friction=0.3),
        )

    def heights(self, xy, *, blurred=False):
        height_map = self.label_map if blurred else self.height_map
        nx, ny = height_map.shape
        u, v = (xy / self.spacing).unbind(-1)
        u, v = u.clamp(0, nx - 1), v.clamp(0, ny - 1)
        i, j = u.long().clamp(max=nx - 2), v.long().clamp(max=ny - 2)
        u, v = u - i, v - j
        z00, z10 = height_map[i, j], height_map[i + 1, j]
        z01, z11 = height_map[i, j + 1], height_map[i + 1, j + 1]
        return torch.where(
            u + v <= 1,
            z00 + u * (z10 - z00) + v * (z01 - z00),
            z11 + (1 - u) * (z01 - z11) + (1 - v) * (z10 - z11),
        )
