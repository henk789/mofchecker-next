"""MOFChecker 2.0 linker-charge and fused-ring heuristics.

Each function returns one site index per formal charge it assigns, so callers
count list lengths. "Ligand CN" below is the number of bonded non-metal sites.
"""

from __future__ import annotations

import numpy as np
from pymatgen.util.coord import get_angle

from mofchecker_next.chemistry import COVALENT_RADII, HALOGENS

MAX_CYCLE_LENGTH = 16
MAX_NONMETAL_CYCLES = 50_000
MAX_NONMETAL_CIRCUIT_RANK = 128
PORPHYRIN_RING_SIZE = 16
FUSED_PARTNER_RING_SIZES = range(6, 10)

HALOGEN_COMPLEX_CHARGES = {("B", 4): 1, ("Si", 5): 1, ("Si", 6): 2, ("P", 6): 1}
OXOANION_CENTRES = {"N": 1, "S": 2, "P": 3, "Cl": 1, "Br": 1, "I": 1}
CARBOXYLATE_SINGLE_BOND = 1.315
THIOLATE_SINGLE_BOND = 1.66
LINEAR_TOLERANCE = 25.0
NITROGEN_CN2_TOLERANCE = 30.0


def nonmetal_cycles(context) -> list[list[int]]:
    """Simple cycles of length <= 16 among non-metal atoms.

    Raises for graphs whose cycle space is too large to enumerate, which only
    happens for pathological inputs such as collapsed, overlapping atoms.
    """
    from mofchecker_next._rust import bounded_simple_cycles_undirected

    edges = sorted({
        (min(start, end), max(start, end))
        for start, end in context.graph.graph.edges()
        if start != end and not context.is_metal[start] and not context.is_metal[end]
    })
    rank = _circuit_rank(edges)
    if rank > MAX_NONMETAL_CIRCUIT_RANK:
        raise ValueError(f"nonmetal circuit rank {rank} exceeds max={MAX_NONMETAL_CIRCUIT_RANK}")
    return bounded_simple_cycles_undirected(len(context.structure), edges, MAX_CYCLE_LENGTH, MAX_NONMETAL_CYCLES)


def _circuit_rank(edges) -> int:
    """Edges minus vertices plus connected components, via union-find."""
    parent: dict[int, int] = {}

    def root(node: int) -> int:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for start, end in edges:
        parent[root(start)] = root(end)
    components = len({root(node) for node in list(parent)})
    return len(edges) - len(parent) + components


class _Bonds:
    """Neighbor queries used by the charge rules."""

    def __init__(self, context):
        self.context = context

    def species(self, index: int) -> str:
        return self.context.species[index]

    def neighbors(self, index: int) -> list:
        return self.context.connected_sites(index)

    def nonmetal_neighbors(self, index: int) -> list:
        return [site for site in self.neighbors(index) if not self.context.is_metal[site.index]]

    def ligand_cn(self, index: int) -> int:
        return len(self.nonmetal_neighbors(index))

    def indices_of(self, *elements: str) -> list[int]:
        return [index for index, species in enumerate(self.context.species) if species in elements]

    def distance(self, first: int, second: int) -> float:
        return self.context.structure.get_distance(first, second)


def fused_ring_indices(context, cycles) -> list[int]:
    """Two-coordinate N in a 5-ring that also shares a 6-9 ring with both its neighbors."""
    bonds = _Bonds(context)
    flagged = []
    for nitrogen in bonds.indices_of("N"):
        if bonds.ligand_cn(nitrogen) != 2:
            continue
        if not any(len(cycle) == 5 and nitrogen in cycle for cycle in cycles):
            continue
        members = [nitrogen] + [site.index for site in bonds.nonmetal_neighbors(nitrogen)]
        flagged.extend(
            nitrogen for cycle in cycles
            if len(cycle) in FUSED_PARTNER_RING_SIZES and all(member in cycle for member in members)
        )
    return flagged


def positive_charge_indices(context, cycles) -> list[int]:
    bonds = _Bonds(context)
    return (
        _quaternary_and_porphyrin_nitrogen(bonds, cycles)
        + [oxygen for oxygen in bonds.indices_of("O") if bonds.ligand_cn(oxygen) == 3]
        + [index for index in bonds.indices_of("Sb") for _ in range(3)]
        + [index for index in bonds.indices_of("Ge") for _ in range(4)]
    )


def _quaternary_and_porphyrin_nitrogen(bonds, cycles) -> list[int]:
    flagged, skipped = [], set()
    porphyrins = [cycle for cycle in cycles if len(cycle) == PORPHYRIN_RING_SIZE]
    for nitrogen in bonds.indices_of("N"):
        if nitrogen in skipped:
            continue
        if bonds.ligand_cn(nitrogen) == 4:
            flagged.append(nitrogen)
            continue
        ring = _porphyrin_containing(bonds, porphyrins, nitrogen)
        if ring is not None:
            charge = {4: 2, 3: 1}.get(ring.three_coordinate_nitrogens, 0)
            flagged.extend([nitrogen] * charge)
            skipped.update(ring.nitrogens)
    return flagged


class _PorphyrinRing:
    def __init__(self, bonds, cycle):
        self.nitrogens = [atom for atom in cycle if bonds.species(atom) == "N"]
        self.carbon_count = sum(bonds.species(atom) == "C" for atom in cycle)
        self.three_coordinate_nitrogens = sum(bonds.ligand_cn(atom) == 3 for atom in self.nitrogens)

    @property
    def is_porphyrin_core(self) -> bool:
        return len(self.nitrogens) == 4 and self.carbon_count == 12


def _porphyrin_containing(bonds, porphyrins, nitrogen) -> _PorphyrinRing | None:
    """First 16-ring through ``nitrogen`` with the porphyrin core composition (4 N, 12 C)."""
    for cycle in porphyrins:
        if nitrogen not in cycle:
            continue
        ring = _PorphyrinRing(bonds, cycle)
        if ring.is_porphyrin_core:
            return ring
    return None


def negative_charge_indices(context, cycles) -> list[int]:
    bonds = _Bonds(context)
    return _halides(bonds) + _anionic_oxygen(bonds) + _anionic_sulfur(bonds) + _anionic_nitrogen(bonds, cycles)


def _halides(bonds) -> list[int]:
    flagged, skipped = [], set()
    for halogen in bonds.indices_of(*sorted(HALOGENS)):
        if halogen in skipped:
            continue
        if bonds.ligand_cn(halogen) == 0:
            flagged.append(halogen)
            continue
        centre = bonds.nonmetal_neighbors(halogen)[0].index
        halogen_count = sum(bonds.species(site.index) in HALOGENS for site in bonds.neighbors(centre))
        charge = HALOGEN_COMPLEX_CHARGES.get((bonds.species(centre), halogen_count), 0)
        if charge:
            flagged.extend([halogen] * charge)
            skipped.update(site.index for site in bonds.neighbors(centre))
    return flagged


def _anionic_oxygen(bonds) -> list[int]:
    flagged, skipped = [], set()
    for oxygen in bonds.indices_of("O"):
        if oxygen in skipped:
            continue
        ligand_cn = bonds.ligand_cn(oxygen)
        if ligand_cn == 0:
            flagged.extend([oxygen, oxygen])
        elif ligand_cn == 1:
            flagged.extend([oxygen] * _terminal_oxygen_charge(bonds, oxygen, skipped))
    return flagged


def _terminal_oxygen_charge(bonds, oxygen: int, skipped: set) -> int:
    partner = bonds.nonmetal_neighbors(oxygen)[0]
    species = bonds.species(partner.index)
    if species == "H":
        return 1
    if species == "C":
        return _carboxylate_like_charge(bonds, oxygen, partner.index, skipped)
    if species in OXOANION_CENTRES:
        return _oxoanion_charge(bonds, oxygen, partner.index, skipped)
    return 1


def _carboxylate_like_charge(bonds, oxygen: int, carbon: int, skipped: set) -> int:
    neighbors = bonds.neighbors(carbon)
    oxygen_neighbors = [site.index for site in neighbors if bonds.species(site.index) == "O"]
    terminal_oxygens = [index for index in oxygen_neighbors if bonds.ligand_cn(index) == 1]
    nitrogen_count = sum(bonds.species(site.index) == "N" for site in neighbors)
    if len(terminal_oxygens) == 2:
        partners = [index for index in terminal_oxygens if index != oxygen]
        skipped.update(partners[-1:])
        return 1
    if len(oxygen_neighbors) == 1:
        single_bond = bonds.distance(carbon, oxygen) > CARBOXYLATE_SINGLE_BOND
        return int(single_bond or nitrogen_count == 1)
    return 0


def _oxoanion_charge(bonds, oxygen: int, centre: int, skipped: set) -> int:
    attached = [site.index for site in bonds.neighbors(centre) if bonds.species(site.index) == "O"]
    valence = OXOANION_CENTRES[bonds.species(centre)]
    unsaturated = valence - (bonds.ligand_cn(centre) - len(attached))
    if unsaturated <= 0:
        return 0
    skipped.update(index for index in attached if index != oxygen)
    charge = unsaturated - sum(bonds.ligand_cn(index) != 1 for index in attached)
    return charge if 1 <= charge <= valence else 0


def _anionic_sulfur(bonds) -> list[int]:
    flagged, skipped = [], set()
    for sulfur in bonds.indices_of("S"):
        if sulfur in skipped:
            continue
        ligand_cn = bonds.ligand_cn(sulfur)
        if ligand_cn == 0:
            flagged.extend([sulfur, sulfur])
        elif ligand_cn == 1:
            flagged.extend([sulfur] * _terminal_sulfur_charge(bonds, sulfur, skipped))
    return flagged


def _terminal_sulfur_charge(bonds, sulfur: int, skipped: set) -> int:
    partner = bonds.nonmetal_neighbors(sulfur)[0].index
    species = bonds.species(partner)
    if species == "H":
        return 1
    if species != "C":
        return 1
    neighbors = bonds.neighbors(partner)
    other_sulfurs = [site.index for site in neighbors if bonds.species(site.index) == "S" and site.index != sulfur]
    terminal_neighbors = sum(bonds.ligand_cn(site.index) == 1 for site in neighbors)
    nitrogen_count = sum(bonds.species(site.index) == "N" for site in neighbors)
    if not other_sulfurs:
        return int(bonds.distance(partner, sulfur) > THIOLATE_SINGLE_BOND or nitrogen_count == 1)
    if len(other_sulfurs) == 1 and terminal_neighbors >= 1:
        skipped.add(other_sulfurs[-1])
        return 1
    return 0


def _anionic_nitrogen(bonds, cycles) -> list[int]:
    flagged, skipped = [], set()
    porphyrins = [cycle for cycle in cycles if len(cycle) == PORPHYRIN_RING_SIZE]
    five_rings = [cycle for cycle in cycles if len(cycle) == 5]
    for nitrogen in bonds.indices_of("N"):
        if nitrogen in skipped:
            continue
        ligand_cn = bonds.ligand_cn(nitrogen)
        if ligand_cn == 1:
            flagged.extend([nitrogen] * _terminal_nitrogen_charge(bonds, nitrogen, skipped))
        elif ligand_cn == 2:
            flagged.extend(_two_coordinate_nitrogen(bonds, nitrogen, porphyrins, five_rings, skipped))
    return flagged


def _terminal_nitrogen_charge(bonds, nitrogen: int, skipped: set) -> int:
    partner = bonds.nonmetal_neighbors(nitrogen)[0]
    species = bonds.species(partner.index)
    if species == "C":
        return int(bonds.ligand_cn(partner.index) == 1)
    if species == "N":
        return _azide_charge(bonds, partner, skipped)
    return 0


def _azide_charge(bonds, middle, skipped: set) -> int:
    outer = bonds.neighbors(middle.index)
    if len(outer) != 2 or any(bonds.species(site.index) != "N" for site in outer):
        return 0
    angle = _angle_at(middle.site, outer)
    if abs(180 - angle) < LINEAR_TOLERANCE or abs(angle) < LINEAR_TOLERANCE:
        skipped.update(site.index for site in outer)
        return 1
    return 0


def _two_coordinate_nitrogen(bonds, nitrogen: int, porphyrins, five_rings, skipped: set) -> list[int]:
    partners = bonds.nonmetal_neighbors(nitrogen)
    if is_underbound_nitrogen_cn2(
        bonds.context.structure, nitrogen, partners,
        bonds.neighbors(partners[0].index), bonds.neighbors(partners[1].index), NITROGEN_CN2_TOLERANCE,
    ):
        return [nitrogen]
    ring = _porphyrin_containing(bonds, porphyrins, nitrogen)
    if ring is not None:
        skipped.update(ring.nitrogens)
        return [nitrogen] * {0: 2, 1: 1}.get(ring.three_coordinate_nitrogens, 0)
    flagged = []
    for cycle in five_rings:
        if nitrogen in cycle:
            flagged.extend([nitrogen] * _azolate_charge(bonds, cycle, skipped))
    return flagged


def _azolate_charge(bonds, cycle, skipped: set) -> int:
    saturated = 0
    for atom in cycle:
        species = bonds.species(atom)
        if species == "N":
            skipped.add(atom)
            saturated += bonds.ligand_cn(atom) == 3
        elif species in ("O", "S"):
            saturated += 1
    return int(saturated in (0, 2, 4))


def _angle_at(site, neighbors) -> float:
    return get_angle(site.coords - neighbors[1].site.coords, site.coords - neighbors[0].site.coords)


def is_underbound_nitrogen_cn2(structure, index, neighbors, first_neighbor_sites, second_neighbor_sites, tolerance):
    """MOFChecker 2.0's two-coordinate nitrogen test.

    Reproduced exactly, including the reference's use of the first neighbor's
    image shift for both dihedral scans and its up-front radius lookup (an unknown
    neighbor species raises even for a linear nitrogen).
    """
    expected = [1.36 + COVALENT_RADII[str(site.site.specie)] - 0.76 for site in neighbors]
    angle = _angle_at(structure[index], neighbors)
    if abs(180 - angle) < tolerance or abs(angle) < tolerance:
        return False
    centre = structure[index].coords
    image_shift = _image_shift(first_neighbor_sites, index, centre)
    first_dihedral = _largest_plane_angle(
        neighbors[1].site.coords, centre, neighbors[0].site.coords, first_neighbor_sites, index, image_shift,
    )
    second_dihedral = _largest_plane_angle(
        neighbors[0].site.coords, centre, neighbors[1].site.coords, second_neighbor_sites, index, image_shift,
    )
    smallest = np.min(np.abs([first_dihedral, second_dihedral]))
    if not (abs(smallest - 180) < tolerance or abs(smallest) < tolerance):
        return True
    return not _bond_lengths_are_aromatic(structure, index, neighbors, expected)


def _image_shift(neighbor_sites, index: int, centre):
    shift = np.zeros(3)
    for site in neighbor_sites:
        if site.index == index:
            shift = centre - site.site.coords
    return shift


def _largest_plane_angle(first, centre, second, neighbor_sites, index: int, image_shift) -> float:
    largest = 0
    for site in neighbor_sites:
        if site.index != index:
            largest = max(largest, _angle_to_plane(first, centre, second, image_shift + site.site.coords))
    return largest


def _angle_to_plane(a, b, c, d) -> float:
    normal = np.cross(b - a, c - a)
    offset = c - d
    return abs(np.degrees(np.arcsin(np.dot(offset, normal) / (np.linalg.norm(offset) * np.linalg.norm(normal)))))


def _bond_lengths_are_aromatic(structure, index: int, neighbors, expected) -> bool:
    lengths = [structure.get_distance(index, site.index) for site in neighbors]
    hydrogen_count = sum(str(site.site.specie) == "H" for site in neighbors)
    if hydrogen_count == 1:
        return all(length < limit for length, limit in zip(lengths, expected))
    if hydrogen_count == 0:
        any_short = any(length < limit for length, limit in zip(lengths, expected))
        all_near = all(length < limit + 0.1 for length, limit in zip(lengths, expected))
        return any_short or all_near
    return False
