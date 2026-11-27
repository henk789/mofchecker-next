"""Per-structure state shared by all checks: graph, species keys, neighbor cache."""

from __future__ import annotations

from functools import cached_property

import numpy as np

from mofchecker_next.chemistry import species_key


class StructureContext:
    """Lazily built, cached views of one structure under one profile.

    Checks receive this object instead of a bare structure so that the graph,
    the species lookup keys and the connected-site lists are computed once.
    """

    def __init__(self, structure, *, metals, species_keying: str, build_graph):
        self.structure = structure
        self.metals = metals
        self._species_keying = species_keying
        self._build_graph = build_graph
        self._connected_sites: dict[int, list] = {}

    @cached_property
    def graph(self):
        return self._build_graph(self.structure)

    @cached_property
    def species(self) -> tuple[str, ...]:
        return tuple(species_key(site, self._species_keying) for site in self.structure)

    @cached_property
    def is_metal(self) -> tuple[bool, ...]:
        return tuple(key in self.metals for key in self.species)

    @cached_property
    def coordination_numbers(self) -> tuple[int, ...]:
        """MOFChecker's CN: connected sites, counting each periodic image bond."""
        counts = [0] * len(self.structure)
        for start, end in self.graph.graph.edges():
            counts[start] += 1
            counts[end] += 1
        return tuple(counts)

    @cached_property
    def has_coincident_sites(self) -> bool:
        from mofchecker_next.checks.graph import has_coincident_sites

        return has_coincident_sites(self.structure)

    @cached_property
    def neighbor_search(self):
        from mofchecker_next.checks.graph import NeighborSearch

        return NeighborSearch(self.structure)

    def connected_sites(self, index: int) -> list:
        """``StructureGraph.get_connected_sites(index)``, cached."""
        if index not in self._connected_sites:
            self._connected_sites[index] = connected_sites(self.graph, index)
        return self._connected_sites[index]

    def indices_of(self, key: str) -> list[int]:
        return [index for index, species in enumerate(self.species) if species == key]

    @cached_property
    def metal_indices(self) -> list[int]:
        return [index for index, metal in enumerate(self.is_metal) if metal]


class NeighborSite:
    """The parts of a neighbor's ``PeriodicSite`` the checks read.

    Hashes like ``PeriodicSite`` (sum of atomic numbers), so a set of
    ``ConnectedSite`` tuples iterates in the same order as pymatgen's.
    """

    __slots__ = ("species", "frac_coords", "_lattice", "_coords")

    def __init__(self, species, frac_coords, lattice):
        self.species = species
        self.frac_coords = frac_coords
        self._lattice = lattice
        self._coords = None

    @property
    def specie(self):
        return next(iter(self.species))

    @property
    def coords(self):
        if self._coords is None:
            self._coords = self._lattice.get_cartesian_coords(self.frac_coords)
        return self._coords

    def __hash__(self) -> int:
        return sum(element.Z for element in self.species)


def connected_sites(structure_graph, index: int) -> list:
    """``StructureGraph.get_connected_sites(index)`` without building ``PeriodicSite``s.

    Same edges, the same float operations for coordinates and distances, and the
    same set-then-sort ordering (ties keep pymatgen's set iteration order).
    """
    from pymatgen.analysis.graphs import ConnectedSite

    structure, lattice = structure_graph.structure, structure_graph.structure.lattice
    graph = structure_graph.graph
    found: set = set()
    seen_images: set = set()
    bonds = [(u, v, data, False) for u, v, data in graph.out_edges(index, data=True)]
    bonds += [(u, v, data, True) for u, v, data in graph.in_edges(index, data=True)]
    for start, end, data, incoming in bonds:
        image = data["to_jimage"]
        if incoming:
            start, end = end, start
            image = (-image[0], -image[1], -image[2])
        image = (int(image[0]), int(image[1]), int(image[2]))
        if (end, image) in seen_images:
            continue
        neighbor = structure[end]
        site = NeighborSite(neighbor.species, np.add(neighbor.frac_coords.tolist(), image), lattice)
        distance = lattice.get_distance_and_image(structure[start].frac_coords, neighbor.frac_coords, jimage=image)[0]
        found.add(ConnectedSite(site=site, jimage=image, index=end, weight=data.get("weight"), dist=distance))
        seen_images.add((end, image))
    ordered = list(found)
    ordered.sort(key=lambda connected: connected.dist)
    return ordered
