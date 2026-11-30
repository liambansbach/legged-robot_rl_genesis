from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import genesis as gs
import torch

from robot_gym.utils.helpers import class_to_dict


GENESIS_SUBTERRAINS = [
    "flat_terrain",
    "fractal_terrain",
    "random_uniform_terrain",
    "sloped_terrain",
    "pyramid_sloped_terrain",
    "discrete_obstacles_terrain",
    "wave_terrain",
    "stairs_terrain",
    "pyramid_stairs_terrain",
    "stepping_stones_terrain",
]


@dataclass
class TerrainSpec:
    terrain_type: str
    morph: Any
    surface: Any
    subterrain_types: Optional[List[List[str]]] = None
    metadata: Optional[Dict[str, Any]] = None
    spawn_centers: Optional[Dict[str, Tuple[float, float]]] = None
    spawn_probabilities: Optional[List[float]] = None
    spawn_half_widths: Optional[List[Tuple[float, float]]] = None


MILD_PATCHES = ("flat", "uneven", "uphill", "downhill", "left_high", "right_high")


def mild_heightfield(cfg):
    """Build the connected strips and return their spawn centers in world XY."""
    spacing = float(cfg.horizontal_scale)
    length, width = getattr(cfg, "patch_size_m", (32., 48.))  # Implicit dimensions of saved schema-4 mild fields.
    if not (spacing > 0 and length / 4 >= spacing and width / 6 >= spacing
            and np.isfinite([length, width, cfg.relief_m]).all() and cfg.relief_m >= 0 and 0 <= cfg.ramp_degrees < 45):
        raise ValueError("Invalid mild terrain patch size, grid spacing, relief or ramp angle")
    uneven, ridge = length, 2 * length
    ramp_end = ridge + length / 2
    # Even on wide fields the transition to the cross-slope stays within the requested grade.
    blend_length = max(.75 * length, np.pi * width / 8)
    cross = ramp_end + blend_length + length / 4
    origin = (-.75 * length, -.5 * width, 0.)
    x = np.arange(origin[0], cross + .75 * length + spacing / 2, spacing)[:, None]
    y = np.arange(origin[1], origin[1] + width + spacing / 2, spacing)[None, :]
    centers = ((0., 0.), (uneven, 0.), (ridge - length / 4, 0.), (ridge + length / 4, 0.),
               (cross, -width / 6), (cross, width / 6))
    slope = np.tan(np.deg2rad(cfg.ramp_degrees))
    # Taper the ends of the uneven strip so every patch joins at the same elevation.
    taper = np.clip((length / 2 - abs(x - uneven)) / (length / 16), 0, 1)
    wavelengths = getattr(cfg, "wavelength_range_m", None)
    if wavelengths is None:  # Published mild fields.
        height = cfg.relief_m * taper * (.6 * np.sin(1.1*x + .6*y) + .4 * np.cos(.7*x - 1.2*y))
    else:
        short, long = wavelengths
        if not 2 * spacing <= short <= long or not 0 < cfg.relief_rms_m <= cfg.relief_m:
            raise ValueError("Mild relief needs resolved wavelengths and positive RMS below the peak")
        # Fixed surface across runs; individual resets explore different parts of it.
        rng = np.random.default_rng(42)
        height = np.zeros((len(x), y.shape[1]))
        for wavelength in np.geomspace(short, long, 12):
            direction, phase = rng.uniform(0., 2 * np.pi, 2)
            distance = np.cos(direction) * x + np.sin(direction) * y
            height += np.cos(2 * np.pi / wavelength * distance + phase)
        interior = height[taper[:, 0] == 1]
        height = (height - interior.mean()) * (cfg.relief_rms_m / interior.std())
        height = taper * np.clip(height, -cfg.relief_m, cfg.relief_m)
    height += slope * np.maximum(length / 2 - abs(x - ridge), 0)
    blend = np.sin(np.clip((x - ramp_end) / blend_length, 0, 1) * np.pi/2)
    height += slope * blend * (width / 4 - abs(y))
    return height.astype(np.float32), origin, dict(zip(MILD_PATCHES, centers))


def heightfield_surface(xy, heights, origin, spacing):
    """Height and unit normal of Genesis' actual collision triangle at each XY.

    The collider divides each cell along (1,0) to (0,1). Edge clamping keeps
    queries finite during the last step before an out-of-bounds reset.
    """
    grid = (xy - origin[:2]) / spacing
    u = grid[..., 0].clamp(0, heights.shape[0] - 1)
    v = grid[..., 1].clamp(0, heights.shape[1] - 1)
    i = u.long().clamp_max(heights.shape[0] - 2)
    j = v.long().clamp_max(heights.shape[1] - 2)
    u, v = u - i, v - j
    a, b = heights[i, j], heights[i + 1, j]
    c, d = heights[i, j + 1], heights[i + 1, j + 1]
    lower = u + v <= 1
    dx = torch.where(lower, b - a, d - c)
    dy = torch.where(lower, c - a, d - b)
    height = torch.where(lower, a + u*dx + v*dy, d + (u-1)*dx + (v-1)*dy)
    normal = torch.stack((-dx / spacing, -dy / spacing, torch.ones_like(dx)), dim=-1)
    return height + origin[2], torch.nn.functional.normalize(normal, dim=-1)


def _normalize_probs(options: List[str], probs: List[float]) -> np.ndarray:
    """Normalizes a list of probabilities and checks for validity.
    """
    if len(options) == 0:
        raise ValueError("cfg.terrain.options must not be empty when mode='random'.")

    if len(probs) == 0:
        return np.ones(len(options), dtype=np.float64) / float(len(options))

    if len(options) != len(probs):
        raise ValueError(
            f"terrain.options and terrain.probs must have same length, got "
            f"{len(options)} and {len(probs)}."
        )

    p = np.asarray(probs, dtype=np.float64)
    if np.any(p < 0.0):
        raise ValueError("terrain.probs must be non-negative.")
    s = p.sum()
    if s <= 0.0:
        raise ValueError("terrain.probs must sum to a positive value.")
    return p / s


def _resolve_top_level_terrain_type(cfg) -> str:
    """Resolves the top-level terrain type based on cfg.terrain.mode.
    If mode is 'random', it randomly selects one terrain type from cfg.terrain.options using probabilities from cfg.terrain.probs.
    If mode is not 'random', it returns mode directly (after checking for validity).
    """
    mode = str(cfg.mode)

    if mode == "random":
        options = list(cfg.options)
        probs = _normalize_probs(options, list(cfg.probs))
        selected = str(np.random.choice(options, p=probs))
        return selected

    return mode


def _get_global_terrain_params(cfg) -> Dict[str, Dict]:
    """
    Reads cfg.terrain.terrain_kwargs.<terrain_name> nested classes
    and converts them into the dict format expected by Genesis.
    """
    terrain_kwargs = {}

    if not hasattr(cfg, "terrain_kwargs"):
        return terrain_kwargs
    if isinstance(cfg.terrain_kwargs, dict):
        return cfg.terrain_kwargs

    for terrain_name in GENESIS_SUBTERRAINS:
        if hasattr(cfg.terrain_kwargs, terrain_name):
            terrain_kwargs[terrain_name] = class_to_dict(
                getattr(cfg.terrain_kwargs, terrain_name)
            )

    return terrain_kwargs


def _build_single_type_grid(
    terrain_type: str,
    n_subterrains: Tuple[int, int],
) -> List[List[str]]:
    """
    Builds a grid of subterrains of a single type.
    """
    n_x, n_y = n_subterrains
    return [[terrain_type for _ in range(n_y)] for _ in range(n_x)]


def _build_mixed_grid(cfg) -> List[List[str]]:
    """
    Tile-wise random terrain selection.
    Useful when cfg.mode == "mixed".
    """
    n_x, n_y = cfg.n_subterrains
    mixed = class_to_dict(cfg.mixed)
    options = list(mixed["options"])
    probs = _normalize_probs(options, list(mixed["probs"]))

    grid: List[List[str]] = []
    for _ in range(n_x):
        row = [str(np.random.choice(options, p=probs)) for _ in range(n_y)]
        grid.append(row)
    return grid


def _apply_spawn_flat_zone(
    grid: List[List[str]],
    spawn_flat_radius_sub: int,
) -> None:
    """
    Replaces center tiles by flat terrain.
    radius 0 -> only center tile
    radius 1 -> 3x3 center area
    """
    if spawn_flat_radius_sub < 0:
        return

    n_x = len(grid)
    n_y = len(grid[0]) if n_x > 0 else 0
    c_x, c_y = n_x // 2, n_y // 2

    for i in range(n_x):
        for j in range(n_y):
            di = abs(i - c_x)
            dj = abs(j - c_y)
            if max(di, dj) <= spawn_flat_radius_sub:
                grid[i][j] = "flat_terrain"


def _apply_border_flat(grid: List[List[str]]) -> None:
    """
    Replaces border tiles by flat terrain.
    """
    n_x = len(grid)
    n_y = len(grid[0]) if n_x > 0 else 0
    if n_x == 0 or n_y == 0:
        return

    for j in range(n_y):
        grid[0][j] = "flat_terrain"
        grid[n_x - 1][j] = "flat_terrain"

    for i in range(n_x):
        grid[i][0] = "flat_terrain"
        grid[i][n_y - 1] = "flat_terrain"


def _compute_centered_terrain_pos(
    n_subterrains: Tuple[int, int],
    subterrain_size: Tuple[float, float],
) -> Tuple[float, float, float]:
    """
    center the terrain, so the flat patch is actually centered around world origin
    """
    n_x, n_y = n_subterrains
    sx, sy = subterrain_size
    total_x = n_x * sx
    total_y = n_y * sy
    return (-0.5 * total_x, -0.5 * total_y, 0.0)


def _build_subterrain_grid(cfg, selected_type: str) -> List[List[str]]:
    if selected_type == "mixed":
        grid = _build_mixed_grid(cfg)
    elif selected_type in GENESIS_SUBTERRAINS:
        grid = _build_single_type_grid(selected_type, cfg.n_subterrains)
    else:
        raise ValueError(
            f"Unsupported terrain type '{selected_type}'. "
            f"Supported: 'plane', 'mixed', or one of {GENESIS_SUBTERRAINS}"
        )

    if getattr(cfg, "spawn_flat_radius_sub", -1) >= 0:
        _apply_spawn_flat_zone(grid, int(cfg.spawn_flat_radius_sub))

    if getattr(cfg, "border_flat", False):
        _apply_border_flat(grid)

    return grid


def build_terrain_spec(cfg) -> TerrainSpec:
    """
    Main entry point used by LeggedRobot.
    """
    selected_type = _resolve_top_level_terrain_type(cfg)

    color = tuple(getattr(cfg, "color", (0.5, 0.5, 0.5)))
    compact_mesh = selected_type == "mild" and getattr(cfg, "wavelength_range_m", None) is not None
    # Genesis losslessly simplifies the closed mesh. Apply uniform color afterwards
    # to avoid its quadratic UV remapping pass for a texture that needs no UVs.
    ground_surface = gs.surfaces.Default(double_sided=True) if compact_mesh else gs.surfaces.Default(color=color)

    if selected_type == "mild":
        fractions = list(cfg.spawn_fractions)
        if len(fractions) != 3 or min(fractions) < 0 or not np.isclose(sum(fractions), 1.):
            raise ValueError("Expected flat, uneven and ramp reset fractions summing to one")
        heights, pos, centers = mild_heightfield(cfg)
        morph = gs.morphs.Terrain(height_field=heights, horizontal_scale=cfg.horizontal_scale,
                                  vertical_scale=1., pos=pos, name=None)
        flat, uneven, ramp = fractions
        jitter = getattr(cfg, "spawn_jitter_fraction", 0.)
        half_widths = None
        if jitter:
            if not 0 < jitter < 1:
                raise ValueError("spawn_jitter_fraction must be between zero and one")
            length, width = cfg.patch_size_m
            bounds = [(length/2, width/2), (7*length/16, width/2), (length/4, width/2),
                      (length/4, width/2), (length/4, width/6), (length/4, width/6)]
            half_widths = [(jitter * dx, jitter * dy) for dx, dy in bounds]
        metadata = {"mode": "mild", "pos": pos}
        if compact_mesh:
            # Genesis terrain contacts read the height field directly. Limit the auxiliary mesh SDF.
            metadata["sdf_max_res"] = 32
            metadata["mesh_color"] = color if len(color) == 4 else (*color, 1.)
        return TerrainSpec("mild", morph, ground_surface, metadata=metadata,
                           spawn_centers=centers, spawn_probabilities=[flat, uneven] + [ramp / 4] * 4,
                           spawn_half_widths=half_widths)

    # ------------------------------------------------------------------
    # 1) Simple infinite plane
    # ------------------------------------------------------------------
    if selected_type == "plane":
        return TerrainSpec(
            terrain_type="plane",
            morph=gs.morphs.Plane(),
            surface=ground_surface,
            metadata={"mode": "plane"},
        )

    # ------------------------------------------------------------------
    # 2) User-provided height field
    # ------------------------------------------------------------------
    if selected_type == "heightfield":
        if not hasattr(cfg, "heightfield") or cfg.heightfield is None:
            raise ValueError("cfg.terrain.mode='heightfield' but cfg.terrain.heightfield is None.")

        pos = getattr(cfg, "pos", None)
        if pos is None:
            pos = (0.0, 0.0, 0.0)

        morph = gs.morphs.Terrain(
            height_field=cfg.heightfield,
            horizontal_scale=float(cfg.horizontal_scale),
            vertical_scale=float(cfg.vertical_scale),
            pos=tuple(pos),
            name=getattr(cfg, "name", None),
        )

        return TerrainSpec(
            terrain_type="heightfield",
            morph=morph,
            surface=ground_surface,
            metadata={"mode": "heightfield"},
        )

    # ------------------------------------------------------------------
    # 3) Procedural Genesis terrain
    # ------------------------------------------------------------------
    if selected_type not in GENESIS_SUBTERRAINS and selected_type != "mixed":
        raise ValueError(
            f"Unknown terrain mode/type '{selected_type}'. "
            f"Use 'plane', 'heightfield', 'mixed', 'random', or a Genesis terrain type."
        )

    subterrain_types = _build_subterrain_grid(cfg, selected_type)

    pos = getattr(cfg, "pos", None)
    if pos is None:
        pos = _compute_centered_terrain_pos(cfg.n_subterrains, cfg.subterrain_size)

    morph = gs.morphs.Terrain(
        pos=tuple(pos),
        n_subterrains=tuple(cfg.n_subterrains),
        subterrain_size=tuple(cfg.subterrain_size),
        horizontal_scale=float(cfg.horizontal_scale),
        vertical_scale=float(cfg.vertical_scale),
        subterrain_types=subterrain_types,
        randomize=bool(getattr(cfg, "randomize", False)),
        name=getattr(cfg, "name", None),
        subterrain_parameters=_get_global_terrain_params(cfg),
    )

    centers = None
    widths = None
    probabilities = None
    jitter = getattr(cfg, "spawn_jitter_fraction", 0.)
    if jitter:
        nx, ny = cfg.n_subterrains
        sx, sy = cfg.subterrain_size
        centers = {f"{i},{j}": (pos[0] + (i+.5)*sx, pos[1] + (j+.5)*sy)
                   for i in range(nx) for j in range(ny)}
        widths = [(jitter * sx/2, jitter * sy/2)] * len(centers)
        probabilities = [1 / len(centers)] * len(centers)
    return TerrainSpec(
        terrain_type=selected_type,
        morph=morph,
        surface=ground_surface,
        subterrain_types=subterrain_types,
        spawn_centers=centers, spawn_half_widths=widths, spawn_probabilities=probabilities,
        metadata={
            "mode": selected_type,
            "n_subterrains": tuple(cfg.n_subterrains),
            "subterrain_size": tuple(cfg.subterrain_size),
            "horizontal_scale": float(cfg.horizontal_scale),
            "vertical_scale": float(cfg.vertical_scale),
            "pos": tuple(pos),
        },
    )
