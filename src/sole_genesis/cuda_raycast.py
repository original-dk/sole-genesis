import torch
import triton
from triton import language as tl


@triton.jit
def _first_hit(
    origins,
    directions,
    height_map,
    distances,
    ranges,
    hits,
    num_rays: tl.constexpr,
    nx: tl.constexpr,
    ny: tl.constexpr,
    inverse_spacing: tl.constexpr,
    samples_per_ray: tl.constexpr,
    rays_per_block: tl.constexpr,
):
    ray = tl.program_id(0) * rays_per_block + tl.arange(0, rays_per_block)
    sample = tl.arange(0, samples_per_ray)
    in_bounds = ray < num_rays
    z_direction = tl.load(directions + ray * 3 + 2, in_bounds, other=0.0)
    ray_valid = in_bounds & (z_direction < -0.035)
    x_origin = tl.load(origins + ray * 3, ray_valid, other=0.0)
    y_origin = tl.load(origins + ray * 3 + 1, ray_valid, other=0.0)
    z_origin = tl.load(origins + ray * 3 + 2, ray_valid, other=0.0)
    x_direction = tl.load(directions + ray * 3, ray_valid, other=0.0)
    y_direction = tl.load(directions + ray * 3 + 1, ray_valid, other=0.0)
    distance = tl.load(distances + sample)

    # Match the two triangles per cell used by Terrain.heights().
    u = tl.clamp((x_origin[:, None] + x_direction[:, None] * distance[None, :]) * inverse_spacing, 0, nx - 1)
    v = tl.clamp((y_origin[:, None] + y_direction[:, None] * distance[None, :]) * inverse_spacing, 0, ny - 1)
    i = tl.minimum(u.to(tl.int32), nx - 2)
    j = tl.minimum(v.to(tl.int32), ny - 2)
    u, v = u - i, v - j
    cell = i * ny + j
    z00 = tl.load(height_map + cell, ray_valid[:, None], other=0.0)
    z10 = tl.load(height_map + cell + ny, ray_valid[:, None], other=0.0)
    z01 = tl.load(height_map + cell + 1, ray_valid[:, None], other=0.0)
    z11 = tl.load(height_map + cell + ny + 1, ray_valid[:, None], other=0.0)
    height = tl.where(
        u + v <= 1,
        z00 + u * (z10 - z00) + v * (z01 - z00),
        z11 + (1 - u) * (z01 - z11) + (1 - v) * (z10 - z11),
    )
    delta = z_origin[:, None] + z_direction[:, None] * distance[None, :] - height
    first = tl.min(tl.where((delta <= 0) & ray_valid[:, None], sample[None, :], samples_per_ray), axis=1)
    hit = first < samples_per_ray
    high = tl.where(hit, first, 0)
    low = tl.maximum(high - 1, 0)
    lo = tl.sum(tl.where(sample[None, :] == low[:, None], delta, 0.0), axis=1)
    hi = tl.sum(tl.where(sample[None, :] == high[:, None], delta, 0.0), axis=1)
    fraction = tl.clamp(lo / tl.maximum(lo - hi, 1.0e-6), 0.0, 1.0)
    start = tl.load(distances + low)
    end = tl.load(distances + high)
    tl.store(ranges + ray, start + (end - start) * fraction, in_bounds)
    tl.store(hits + ray, hit, in_bounds)


def trace_heightfield(origins, directions, height_map, distances, spacing):
    ranges = origins.new_empty(origins.shape[:-1])
    hits = torch.empty_like(ranges, dtype=torch.bool)
    rays_per_block = 16
    _first_hit[(triton.cdiv(ranges.numel(), rays_per_block),)](
        origins.contiguous(),
        directions.contiguous(),
        height_map,
        distances,
        ranges,
        hits,
        num_rays=ranges.numel(),
        nx=height_map.shape[0],
        ny=height_map.shape[1],
        inverse_spacing=1.0 / spacing,
        samples_per_ray=distances.numel(),
        rays_per_block=rays_per_block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return ranges, hits
