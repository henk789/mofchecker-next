"""Voronoi neighbour shells for open-metal-site detection."""

from __future__ import annotations

import numpy as np

INITIAL_CUTOFF = 13.0
_CELL_DIAGONALS = ([1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1])


def voronoi_neighbor_coords(structure, site_index: int) -> list[list[float]]:
    """Coordinates of the neighbours pymatgen's ``VoronoiNN(tol=0)`` finds.

    Follows ``VoronoiNN.get_voronoi_polyhedra`` as 0.9.6's ``MOFOMS`` calls it:
    tessellate the sites within 13 A and, when qhull fails or the centre cell
    is unbounded, retry with a doubled cutoff up to the longest cell diagonal.
    """
    from mofchecker_next._rust import voronoi_center_neighbors

    center = structure[site_index].coords
    lattice = structure.lattice
    max_cutoff = max(np.linalg.norm(lattice.get_cartesian_coords(diagonal)) for diagonal in _CELL_DIAGONALS) + 0.01
    cutoff = INITIAL_CUTOFF
    while True:
        shell = sorted(structure.get_sites_in_sphere(center, cutoff), key=lambda neighbor: neighbor[1])
        coords = [site.coords.tolist() for site, *_ in shell]
        try:
            return [coords[index] for index in voronoi_center_neighbors(coords)]
        except RuntimeError:
            if cutoff >= max_cutoff:
                raise
            cutoff = min(cutoff * 2, max_cutoff + 0.001)
