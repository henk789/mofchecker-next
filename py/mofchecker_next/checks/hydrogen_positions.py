"""Candidate hydrogen positions for undercoordinated C/N sites.

Port of MOFChecker 0.9.6's ``checks/local_structure/geometry.py`` placement
helpers (MIT, Copyright (c) 2021 Kevin Jablonka). The reference picks a random
orthogonal vector for terminal sp3 sites; this port picks a deterministic one,
which only rotates the three candidates about the bond axis.
"""

from __future__ import annotations

import numpy as np

TERMINAL_SP3_HALF_ANGLE = np.deg2rad(71)


def _direction(start, end, length: float | None = None):
    vector = end - start
    if length is not None:
        vector = vector / np.linalg.norm(vector) * length
    return vector


def sp_hydrogen(site, neighbors, length: float = 1.0):
    return site.coords + _direction(site.coords, neighbors[0].site.coords, length)


def sp2_hydrogen(site, neighbors, length: float = 1.0):
    summed = _direction(neighbors[0].site.coords, site.coords) + _direction(neighbors[1].site.coords, site.coords)
    return site.coords + summed / np.linalg.norm(summed) * length


def sp3_hydrogen(site, neighbors, length: float = 1.0):
    first = _direction(neighbors[0].site.coords, site.coords)
    second = _direction(neighbors[1].site.coords, site.coords)
    summed = first / np.linalg.norm(first) + second / np.linalg.norm(second)
    return site.coords + summed / np.linalg.norm(summed) * length


def sp3_hydrogens_on_terminal_atom(site, neighbors, length: float = 1.0):
    """Three H on a cone around the single bond, completing a tetrahedron."""
    axis = _direction(neighbors[0].site.coords, site.coords)
    center = site.coords + axis / np.linalg.norm(axis) * length * np.cos(TERMINAL_SP3_HALF_ANGLE)
    radial = _orthogonal_unit_vector(axis) * length * np.sin(TERMINAL_SP3_HALF_ANGLE)
    return [center + _rotation_matrix(axis, np.deg2rad(turn)) @ radial for turn in (0, 120, 240)]


def _orthogonal_unit_vector(vector):
    least_aligned_axis = np.eye(3)[np.argmin(np.abs(vector))]
    orthogonal = np.cross(least_aligned_axis, vector)
    return orthogonal / np.linalg.norm(orthogonal)


def _rotation_matrix(axis, theta: float):
    """Counterclockwise rotation by ``theta`` about ``axis`` (Euler-Rodrigues)."""
    axis = axis / np.linalg.norm(axis)
    a = np.cos(theta / 2.0)
    b, c, d = -axis * np.sin(theta / 2.0)
    return np.array([
        [a * a + b * b - c * c - d * d, 2 * (b * c + a * d), 2 * (b * d - a * c)],
        [2 * (b * c - a * d), a * a + c * c - b * b - d * d, 2 * (c * d + a * b)],
        [2 * (b * d + a * c), 2 * (c * d - a * b), a * a + d * d - b * b - c * c],
    ])
