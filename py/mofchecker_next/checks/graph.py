"""Bond-graph construction (MOFChecker's tuned VESTA cutoffs by default)."""

from __future__ import annotations

import warnings

import numpy as np

NEIGHBOR_TOLERANCE = 1e-8


def build_structure_graph(structure, method: str = "vesta", distance_scale: float = 1.0):
    """Build the pymatgen ``StructureGraph`` all graph checks share.

    For cutoff-table methods the graph is built directly (see ``cutoff_graph``) and is
    identical to ``structuregraph_helpers.create.get_structure_graph``, edge order
    included. ``distance_scale`` multiplies every bond cutoff; ``1.0`` reproduces
    MOFChecker. Scaling is only defined for cutoff-table methods (``vesta``, ``atr``, ``li``).
    """
    from structuregraph_helpers.create import get_local_env_method

    strategy = get_local_env_method(method)
    cutoffs = getattr(strategy, "cut_off_dict", None)
    if cutoffs:
        scaled = {pair: distance * distance_scale for pair, distance in cutoffs.items()}
        return cutoff_graph(structure, scaled)
    if distance_scale != 1.0:
        raise ValueError(
            f"distance_scale={distance_scale!r} needs a cutoff-table method (vesta/atr/li), got {method!r}"
        )
    return _reference_graph(structure, strategy)


def _reference_graph(structure, strategy):
    import networkx as nx
    from pymatgen.analysis.graphs import StructureGraph

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*with_local_env_strategy is deprecated.*")
        graph = StructureGraph.from_local_env_strategy(structure, strategy)
    nx.set_node_attributes(graph.graph, dict(enumerate(range(len(graph)))), "idx")
    return graph


def cutoff_graph(structure, cut_off_dict):
    """``StructureGraph.from_local_env_strategy(structure, CutOffDictNN(cut_off_dict))``.

    pymatgen runs one neighbor search per site and wraps every neighbor in Python
    objects. This calls the same ``find_points_in_spheres`` kernel with the same
    arguments per site (so neighbors, distances and their order are identical) and
    applies ``StructureGraph.add_edge``'s normalisation and duplicate rule directly.
    Structures with coincident sites, where pymatgen's self-exclusion rules decide,
    go through pymatgen itself.
    """
    from pymatgen.analysis.local_env import CutOffDictNN

    strategy = CutOffDictNN(cut_off_dict=cut_off_dict)
    if not structure.is_ordered or has_coincident_sites(structure):
        return _reference_graph(structure, strategy)

    from pymatgen.analysis.graphs import StructureGraph

    graph = StructureGraph.from_empty_graph(structure, name="bonds")
    multigraph = graph.graph
    lookup = strategy._lookup_dict
    species = [site.species_string for site in structure]
    search = NeighborSearch(structure)
    for index in range(len(structure)):
        cutoffs = lookup.get(species[index], {})
        for neighbor, image, distance in search.around(index, strategy._max_dist):
            if distance < cutoffs.get(species[neighbor], 0.0):
                _add_bond(multigraph, index, neighbor, image)
    for node in multigraph.nodes:
        multigraph.nodes[node]["idx"] = node
    return graph


def _add_bond(multigraph, start: int, end: int, image) -> None:
    """``StructureGraph.add_edge(start, end, (0, 0, 0), image, warn_duplicates=False)``."""
    if end < start:
        start, end, image = end, start, (-image[0], -image[1], -image[2])
    if start == end:
        if image == (0, 0, 0):
            return
        if next(value for value in image if value != 0) < 0:
            image = (-image[0], -image[1], -image[2])
    existing = multigraph.get_edge_data(start, end)
    if existing and any(data["to_jimage"] == image for data in existing.values()):
        return
    multigraph.add_edge(start, end, to_jimage=image)


def has_coincident_sites(structure) -> bool:
    """Any two sites (or a site and an image of itself) within the neighbor tolerance."""
    centers, points, images, distances = structure.get_neighbor_list(0.01, exclude_self=False)
    close = distances <= NEIGHBOR_TOLERANCE
    self_pairs = (centers == points) & np.all(images == 0, axis=1)
    return bool(np.any(close & ~self_pairs))


class NeighborSearch:
    """``structure.get_neighbors(structure[index], radius)`` as plain tuples.

    Calls pymatgen's ``find_points_in_spheres`` kernel exactly as
    ``Structure.get_neighbor_list(sites=[site])`` does, so neighbors, distances and
    their order are identical, without building a ``PeriodicNeighbor`` per result.
    Only valid without coincident sites (see ``has_coincident_sites``), where the
    one excluded result is the site itself.
    """

    def __init__(self, structure):
        self._structure = structure
        self._cart_coords = np.ascontiguousarray(structure.cart_coords, dtype=float)
        self._lattice = np.ascontiguousarray(structure.lattice.matrix, dtype=float)
        self._pbc = np.ascontiguousarray(structure.pbc, dtype=np.int64)

    def around(self, index: int, radius: float) -> list[tuple[int, tuple[int, int, int], float]]:
        from pymatgen.optimization.neighbors import find_points_in_spheres

        _, neighbors, images, distances = find_points_in_spheres(
            self._cart_coords, np.ascontiguousarray([self._structure[index].coords], dtype=float),
            r=radius, pbc=self._pbc, lattice=self._lattice, tol=NEIGHBOR_TOLERANCE,
        )
        return [
            (neighbor, (int(image[0]), int(image[1]), int(image[2])), distance)
            for neighbor, image, distance in zip(neighbors.tolist(), images.tolist(), distances.tolist())
            if not (neighbor == index and distance <= NEIGHBOR_TOLERANCE)
        ]
