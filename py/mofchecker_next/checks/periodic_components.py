"""Connected components of the periodic bond graph: finite molecules and dimensionality.

Two finite-component tests are provided, selected by the profile:

``supercell`` (MOFChecker 0.9.6 and 2.0)
    Emulation of ``structuregraph_helpers.get_subgraphs_as_molecules``
    (``return_unique=False``), which builds a 3x3x3 supercell graph and keeps
    components without a periodic bond that have an atom in the origin cell. That
    heuristic misses molecules longer than about two cell lengths and can mistake a
    1D chain for a molecule; both quirks are reproduced on purpose. About 60x faster
    than the reference; float-sensitive inputs (~0.1% of QMOF) use the reference.

``periodic`` (``next``)
    A component is finite exactly when every bond agrees with one assignment of
    lattice-image offsets to its sites; any cycle with a net lattice translation
    makes it periodic. One breadth-first pass, no size limit.

Dimensionality is the rank of the lattice translations a component spans
(Larsen et al.), a port of pymatgen's ``get_dimensionality_larsen``.
"""

from __future__ import annotations

from collections import deque
from functools import cache

import numpy as np

Image = tuple[int, int, int]
ORIGIN: Image = (0, 0, 0)


def image_adjacency(structure_graph) -> list[list[tuple[int, Image]]]:
    """``adjacency[i]`` lists ``(j, image)``: site ``j`` in lattice image ``image`` bonds to ``i``."""
    adjacency: list[list[tuple[int, Image]]] = [[] for _ in range(len(structure_graph))]
    for start, end, image in _bonds(structure_graph):
        adjacency[start].append((end, image))
        adjacency[end].append((start, _negated(image)))
    return adjacency


def _bonds(structure_graph):
    for start, end, data in structure_graph.graph.edges(data=True):
        image = data.get("to_jimage", ORIGIN)
        yield int(start), int(end), (int(image[0]), int(image[1]), int(image[2]))


def _negated(image: Image) -> Image:
    return (-image[0], -image[1], -image[2])


def _shifted(image: Image, shift: Image) -> Image:
    return (image[0] + shift[0], image[1] + shift[1], image[2] + shift[2])


def finite_components(structure_graph, algorithm: str) -> list[list[int]]:
    """Sorted site-index lists of the finite components found by ``algorithm``."""
    if algorithm == "periodic":
        return periodic_finite_components(structure_graph)
    if algorithm == "supercell":
        return supercell_finite_components(structure_graph)
    raise ValueError(f"unknown component algorithm {algorithm!r}")


# -- exact periodic test (next) ------------------------------------------------


def periodic_finite_components(structure_graph) -> list[list[int]]:
    """Every finite component, ordered by its smallest site index."""
    adjacency = image_adjacency(structure_graph)
    offsets: list[Image | None] = [None] * len(adjacency)
    components = []
    for seed in range(len(adjacency)):
        if offsets[seed] is None:
            members, consistent = _assign_offsets(adjacency, offsets, seed)
            if consistent:
                components.append(sorted(members))
    return components


def _assign_offsets(adjacency, offsets, seed: int) -> tuple[list[int], bool]:
    offsets[seed] = ORIGIN
    members, queue, consistent = [seed], deque([seed]), True
    while queue:
        site = queue.popleft()
        for neighbor, image in adjacency[site]:
            expected = _shifted(offsets[site], image)
            if offsets[neighbor] is None:
                offsets[neighbor] = expected
                members.append(neighbor)
                queue.append(neighbor)
            elif offsets[neighbor] != expected:
                consistent = False
    return members, consistent


# -- MOFChecker's 3x3x3 supercell heuristic (0.9.6, 2.0) -------------------------
#
# ``get_subgraphs_as_molecules`` multiplies the graph into a 3x3x3 supercell with
# pymatgen's ``StructureGraph.__mul__``, flattens it with ``nx.Graph`` and keeps the
# components without a periodic bond that have an atom in the origin cell. The
# emulation below follows each step with integer cell arithmetic:
#
# * ``__mul__`` copies every bond into each of the 27 cells. A periodic bond whose
#   target cell lies inside the block becomes an internal bond (added only once per
#   site pair). Otherwise its target is wrapped into the block after rounding the
#   supercell fractional coordinate to 3 decimals; when that rounding pushes the
#   target out of the block, the bond is left unchanged in its own cell.
# * Every bond runs from the lower to the higher node index, and ``nx.Graph`` keeps
#   the attributes of the last parallel bond, so a site pair counts as periodic
#   exactly when its last bond (surviving copies first, then added bonds in
#   processing order) has a nonzero image.
# * A molecule is kept once per copy that has an atom with all original-lattice
#   fractional coordinates <= 1, grouped by its sorted site indices.
#
# Positions are matched by distance in the reference (0.05 A tolerance, then float
# rounding), so inputs where that could differ from the integer arithmetic fall back
# to the reference implementation: near-coincident sites, wrap coordinates on a
# rounding tie, and atoms on the in-cell threshold.

SUPERCELL = 3
COINCIDENT_SITE_DISTANCE = 0.1
FLOAT_MARGIN = 1e-9


class _NeedsReference(Exception):
    pass


@cache
def _supercell_cells() -> tuple[tuple[int, int, int], ...]:
    """The 27 cell offsets in pymatgen's ``lattice_points_in_supercell`` order."""
    from pymatgen.util.coord import lattice_points_in_supercell

    points = np.rint(lattice_points_in_supercell(SUPERCELL * np.eye(3, dtype=int)) * SUPERCELL).astype(int)
    return tuple(tuple(int(value) for value in point) for point in points)


def supercell_finite_components(structure_graph) -> list[list[int]]:
    """``get_subgraphs_as_molecules(structure_graph, return_unique=False)[2]``.

    Molecules come out in the reference's order; site indices within a molecule are
    ordered by supercell node rather than by the reference's set iteration order.
    """
    try:
        return _emulated_supercell_components(structure_graph)
    except _NeedsReference:
        return reference_supercell_components(structure_graph)


def reference_supercell_components(structure_graph) -> list[list[int]]:
    import networkx as nx
    from structuregraph_helpers.subgraph import get_subgraphs_as_molecules

    graph = structure_graph.__copy__()
    nx.set_node_attributes(graph.graph, dict(enumerate(range(len(graph)))), "idx")
    return [list(indices) for indices in get_subgraphs_as_molecules(graph, return_unique=False)[2]]


def _emulated_supercell_components(structure_graph) -> list[list[int]]:
    n = len(structure_graph)
    if list(structure_graph.graph.nodes) != list(range(n)):
        raise _NeedsReference
    bonds = [(int(i), int(j), _image(data)) for i, j, data in structure_graph.graph.edges(data=True)]
    if any(i > j for i, j, _ in bonds) or _has_coincident_sites(structure_graph.structure):
        raise _NeedsReference
    frac_coords = structure_graph.structure.frac_coords
    final_images = _flattened_bond_images(bonds, frac_coords, n)
    components = _components(final_images, n * len(_supercell_cells()))
    periodic_nodes = {node for pair, image in final_images.items() if image != ORIGIN for node in pair}

    molecules: dict[tuple[int, ...], list[list[int]]] = {}
    for component in components:
        if periodic_nodes.isdisjoint(component) and _has_atom_in_origin_cell(component, frac_coords, n):
            sites = [node % n for node in component]
            molecules.setdefault(tuple(sorted(sites)), []).append(sites)
    return [sites for group in molecules.values() for sites in group]


def _image(data) -> Image:
    image = data.get("to_jimage", ORIGIN)
    return (int(image[0]), int(image[1]), int(image[2]))


def _has_coincident_sites(structure) -> bool:
    centers, _, _, _ = structure.get_neighbor_list(COINCIDENT_SITE_DISTANCE, exclude_self=True)
    return len(centers) > 0


def _flattened_bond_images(bonds, frac_coords, n: int) -> dict[tuple[int, int], Image]:
    """Image of the bond ``nx.Graph`` keeps for each supercell node pair."""
    cells = _supercell_cells()
    cell_number = {cell: number for number, cell in enumerate(cells)}
    wrap_image = _WrapTable(bonds, frac_coords)
    surviving: dict[tuple[int, int], Image] = {}
    added: list[tuple[tuple[int, int], Image]] = []
    internal_pairs: set[tuple[int, int]] = set()
    periodic_bonds: set[tuple[int, int, Image]] = set()
    for number, cell in enumerate(cells):
        for start, end, image in bonds:
            source, copy_target = number * n + start, number * n + end
            if image == ORIGIN:
                surviving[(source, copy_target)] = ORIGIN
                internal_pairs.add((source, copy_target))
                continue
            target_cell = _shifted(cell, image)
            if target_cell in cell_number:
                pair = _ordered(source, cell_number[target_cell] * n + end)
                if pair not in internal_pairs:
                    internal_pairs.add(pair)
                    added.append((pair, ORIGIN))
                continue
            wrap = wrap_image(end, target_cell)
            wrapped_cell = (target_cell[0] - SUPERCELL * wrap[0], target_cell[1] - SUPERCELL * wrap[1],
                            target_cell[2] - SUPERCELL * wrap[2])
            if wrapped_cell not in cell_number:
                surviving[(source, copy_target)] = image
                continue
            target = cell_number[wrapped_cell] * n + end
            pair, kept_image = (source, target), wrap
            if target < source:
                pair, kept_image = (target, source), _negated(image)
            if (*pair, kept_image) not in periodic_bonds:
                periodic_bonds.add((*pair, kept_image))
                added.append((pair, kept_image))
    final = dict(surviving)
    for pair, image in added:
        final[pair] = image
    return final


def _ordered(first: int, second: int) -> tuple[int, int]:
    return (first, second) if first <= second else (second, first)


class _WrapTable:
    """pymatgen's ``v_expec_frac - (round(v_expec_frac, 3) % 1)`` for every site and
    reachable target cell, where ``v_expec_frac = (cell + frac) / 3`` per axis."""

    def __init__(self, bonds, frac_coords):
        steps = [value for *_, image in bonds for value in image] or [0]
        self._lowest = min(min(steps), 0)
        cells = np.arange(self._lowest, SUPERCELL + max(max(steps), 0))
        coordinates = (cells[None, None, :] + np.asarray(frac_coords, dtype=float)[:, :, None]) / SUPERCELL
        thousandths = coordinates * 1000
        self._ties = (np.abs(thousandths - np.floor(thousandths) - 0.5) < 1e-6).tolist()
        self._wraps = np.floor(np.round(coordinates, 3)).astype(int).tolist()

    def __call__(self, site: int, target_cell: Image) -> Image:
        wraps, ties, low = self._wraps[site], self._ties[site], self._lowest
        columns = (target_cell[0] - low, target_cell[1] - low, target_cell[2] - low)
        if ties[0][columns[0]] or ties[1][columns[1]] or ties[2][columns[2]]:
            raise _NeedsReference
        return (wraps[0][columns[0]], wraps[1][columns[1]], wraps[2][columns[2]])


def _components(final_images, n_nodes: int) -> list[list[int]]:
    """Connected components ordered by smallest node, each as an ascending node list."""
    import rustworkx as rx

    graph = rx.PyGraph(multigraph=False)
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from_no_data([pair for pair in final_images if pair[0] != pair[1]])
    return sorted((sorted(component) for component in rx.connected_components(graph)), key=lambda nodes: nodes[0])


def _has_atom_in_origin_cell(component, frac_coords, n: int) -> bool:
    """Any atom with all fractional coordinates <= 1; undecidable only if every
    candidate atom lies within float noise of the threshold."""
    cells = _supercell_cells()
    on_threshold = False
    for node in component:
        cell, frac = cells[node // n], frac_coords[node % n]
        coordinates = [cell[axis] + float(frac[axis]) for axis in range(3)]
        if all(value <= 1.0 - FLOAT_MARGIN for value in coordinates):
            return True
        if all(value <= 1.0 + FLOAT_MARGIN for value in coordinates):
            on_threshold = True
    if on_threshold:
        raise _NeedsReference
    return False


# -- dimensionality -----------------------------------------------------------


def dimensionality(structure_graph) -> int:
    """Largest Larsen dimensionality over all components (0-3), as pymatgen's
    ``get_dimensionality_larsen``.

    A component's dimensionality is the rank of the lattice translations its bond
    cycles span. One breadth-first pass assigns every site an image offset; each
    bond that disagrees with the offsets closes a cycle with translation
    ``offset[i] + image - offset[j]``, and the rank of those integer vectors is
    exact via cross products.
    """
    adjacency = image_adjacency(structure_graph)
    offsets: list[Image | None] = [None] * len(adjacency)
    best = 0
    for seed in range(len(adjacency)):
        if offsets[seed] is None:
            best = max(best, _translation_rank(adjacency, offsets, seed))
            if best == 3:
                break
    return best


def is_3d_connected(structure_graph) -> bool:
    return dimensionality(structure_graph) == 3


def _translation_rank(adjacency, offsets, seed: int) -> int:
    offsets[seed] = ORIGIN
    queue, basis = deque([seed]), _LatticeBasis()
    while queue:
        site = queue.popleft()
        for neighbor, image in adjacency[site]:
            expected = _shifted(offsets[site], image)
            if offsets[neighbor] is None:
                offsets[neighbor] = expected
                queue.append(neighbor)
            elif offsets[neighbor] != expected and basis.add(_difference(expected, offsets[neighbor])) == 3:
                return 3
    return basis.rank


def _difference(first: Image, second: Image) -> Image:
    return (first[0] - second[0], first[1] - second[1], first[2] - second[2])


def _cross(a: Image, b: Image) -> Image:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class _LatticeBasis:
    """Rank of a set of integer 3-vectors, kept as at most three independent vectors."""

    def __init__(self):
        self._vectors: list[Image] = []
        self._normal: Image = ORIGIN

    @property
    def rank(self) -> int:
        return len(self._vectors)

    def add(self, vector: Image) -> int:
        if vector == ORIGIN or self.rank == 3:
            return self.rank
        if self.rank == 0:
            self._vectors.append(vector)
        elif self.rank == 1:
            normal = _cross(self._vectors[0], vector)
            if normal != ORIGIN:
                self._vectors.append(vector)
                self._normal = normal
        elif sum(n * v for n, v in zip(self._normal, vector)) != 0:
            self._vectors.append(vector)
        return self.rank
