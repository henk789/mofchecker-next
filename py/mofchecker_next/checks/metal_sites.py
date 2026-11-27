"""Metal-centred rules: unexpected terminal oxo, geometric exposure, open metal sites."""

from __future__ import annotations

import numpy as np
from element_coder.encode import encode_many
from libconeangle import cone_angle

NO_TERMINAL_OXO_METALS = frozenset(
    "Li Na K Rb Cs Fr Be Mg Ca Sr Ba Ra Sc Y La Ac Ti Zr Hf Mn Fe Co Ni Cu Ag Zn Cd Al Ga In Tl".split()
)
EXPOSED_OPEN_ANGLE_THRESHOLD = 150.0
EXPOSED_MAX_COORDINATION = 6


class NoMetalError(ValueError):
    """Open-metal-site detection is undefined for a structure without metals."""


def suspicious_terminal_oxo(context) -> list[int]:
    """Metals of a no-oxo element bonded to a terminal O (one entry per such bond)."""
    flagged = []
    for index in context.metal_indices:
        if context.species[index] not in NO_TERMINAL_OXO_METALS:
            continue
        for neighbor in context.connected_sites(index):
            oxygen_neighbors = context.connected_sites(neighbor.index)
            if len(oxygen_neighbors) == 1 and context.species[neighbor.index] == "O":
                flagged.append(oxygen_neighbors[0].index)
    return flagged


def geometrically_exposed_metals(context) -> list[int]:
    return [
        index for index in context.metal_indices
        if open_angle(context, index) > EXPOSED_OPEN_ANGLE_THRESHOLD
        and context.coordination_numbers[index] < EXPOSED_MAX_COORDINATION
    ]


def open_angle(context, index: int) -> float:
    """360 degrees minus the cone angle spanned by the site's bonded neighbors."""
    neighbors = context.connected_sites(index)
    coords = np.array([context.structure[index].coords] + [site.site.coords for site in neighbors], dtype=float)
    species = [context.species[index]] + [context.species[site.index] for site in neighbors]
    radii = np.array(encode_many(species, "van_der_waals_radius"), dtype=float)
    try:
        angle, _, _ = cone_angle(coords, radii, 0)
    except ValueError:
        return _degenerate_open_angle(coords)
    return 360 - angle


def _degenerate_open_angle(coords) -> float:
    centered = np.unique(coords, axis=0)
    centered -= centered.mean(axis=0)
    return 180 if np.linalg.matrix_rank(centered) <= 2 else np.nan


def open_metal_sites(context, *, requires_metal: bool) -> list[int]:
    if requires_metal and not context.metal_indices:
        raise NoMetalError("This structure does not contain a metal")
    return [index for index in context.metal_indices if _is_open_metal_site(context, index)]


def _is_open_metal_site(context, index: int) -> bool:
    from mofchecker_next._rust import oms_is_open
    from mofchecker_next.checks.voronoi_shell import voronoi_neighbor_coords

    return bool(oms_is_open(
        context.coordination_numbers[index],
        context.structure[index].coords.tolist(),
        voronoi_neighbor_coords(context.structure, index),
    ))
