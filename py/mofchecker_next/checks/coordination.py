"""Over- and undercoordination rules on the structure graph."""

from __future__ import annotations

import math

import numpy as np
from pymatgen.util.coord import get_angle

from mofchecker_next.checks import hydrogen_positions as positions
from mofchecker_next.chemistry import HYDROGEN_VDW_RADIUS

MAX_ORGANIC_COORDINATION = 4
LINEAR_CARBON_TOLERANCE_V096 = 10.0
NITROGEN_ANGLE_TOLERANCE_V096 = 25.0
CARBON_ANGLE_TOLERANCE_V2 = 165.0
METAL_BONDED_CARBON_ANGLE_SLACK = 15.0
LOW_COORDINATION = 4


def overcoordinated(context, element: str, excluded_neighbors=frozenset()) -> list[int]:
    """Atoms of ``element`` with CN > 4, unless bonded to a metal or an excluded species."""
    flagged = []
    for index in context.indices_of(element):
        if context.coordination_numbers[index] <= MAX_ORGANIC_COORDINATION:
            continue
        neighbors = context.connected_sites(index)
        if any(_is_exempting_neighbor(context, site.index, excluded_neighbors) for site in neighbors):
            continue
        flagged.append(index)
    return flagged


def _is_exempting_neighbor(context, index: int, excluded_neighbors) -> bool:
    return context.is_metal[index] or context.species[index] in excluded_neighbors


def overcoordinated_hydrogen(context) -> list[int]:
    """Hydrogens with more than one neighbor within the H van-der-Waals radius."""
    hydrogens = context.indices_of("H")
    if context.has_coincident_sites:
        structure = context.structure
        return [index for index in hydrogens if len(structure.get_neighbors(structure[index], HYDROGEN_VDW_RADIUS)) > 1]
    return [index for index in hydrogens if len(context.neighbor_search.around(index, HYDROGEN_VDW_RADIUS)) > 1]


def undercoordinated_carbon_v096(context) -> tuple[list[int], list]:
    """All CN1 carbons and non-linear CN2 carbons, with candidate H positions."""
    flagged, candidates = [], []
    for index in context.indices_of("C"):
        site = context.structure[index]
        neighbors = context.connected_sites(index)
        if len(neighbors) == 1:
            flagged.append(index)
            candidates.append(positions.sp3_hydrogens_on_terminal_atom(site, neighbors))
        elif len(neighbors) == 2 and not _is_linear_v096(context.structure, index, neighbors):
            flagged.append(index)
            candidates.append(positions.sp2_hydrogen(site, neighbors))
    return flagged, candidates


def _is_linear_v096(structure, index: int, neighbors) -> bool:
    angle = structure.get_angle(index, neighbors[0].index, neighbors[1].index)
    angle = max(angle, abs(180.0 - angle))
    return abs(180.0 - angle) <= LINEAR_CARBON_TOLERANCE_V096


def undercoordinated_nitrogen_v096(context) -> tuple[list[int], list]:
    """0.9.6 CN1/CN2/CN3 nitrogen heuristics, with candidate H positions."""
    rules = {
        1: (_nitrogen_cn1_misses_bond, positions.sp_hydrogen),
        2: (_nitrogen_cn2_misses_bond, positions.sp2_hydrogen),
        3: (_nitrogen_cn3_misses_bond, positions.sp3_hydrogen),
    }
    flagged, candidates = [], []
    for index in context.indices_of("N"):
        neighbors = context.connected_sites(index)
        rule = rules.get(len(neighbors))
        if rule and rule[0](context, index, neighbors):
            flagged.append(index)
            candidates.append(rule[1](context.structure[index], neighbors))
    return flagged, candidates


def _nitrogen_cn1_misses_bond(context, index: int, neighbors) -> bool:
    neighbor = neighbors[0]
    return context.coordination_numbers[neighbor.index] > 2 and not neighbor.site.specie.is_metal


def _nitrogen_cn2_misses_bond(context, index: int, neighbors) -> bool:
    structure = context.structure
    angle = _angle_at_site(structure[index], neighbors)
    tolerance = NITROGEN_ANGLE_TOLERANCE_V096
    if abs(180.0 - angle) < tolerance or abs(angle) < tolerance:
        return False
    first_outer = context.connected_sites(neighbors[0].index)[0].index
    second_outer = context.connected_sites(neighbors[1].index)[0].index
    first, second = neighbors[0].index, neighbors[1].index
    dihedrals = [
        structure.get_dihedral(first, index, second, first_outer),
        structure.get_dihedral(first, index, second, second_outer),
        structure.get_dihedral(second_outer, first, index, second),
        structure.get_dihedral(first_outer, first, index, second),
    ]
    smallest_dihedral = np.min(np.abs(dihedrals))
    if abs(smallest_dihedral - 180.0) < tolerance or abs(smallest_dihedral) < tolerance:
        bond_lengths = np.array([structure.get_distance(index, first), structure.get_distance(index, second)])
        return not np.all(bond_lengths < 1.4)
    return False


def _nitrogen_cn3_misses_bond(context, index: int, neighbors) -> bool:
    angle = _angle_at_site(context.structure[index], neighbors)
    bonded_to_metal = any(context.is_metal[site.index] for site in neighbors)
    hydrogen_count = sum(context.species[site.index] == "H" for site in neighbors)
    return angle < 110.0 + NITROGEN_ANGLE_TOLERANCE_V096 and bonded_to_metal and hydrogen_count == 2


def _angle_at_site(site, neighbors) -> float:
    return get_angle(site.coords - neighbors[1].site.coords, site.coords - neighbors[0].site.coords)


def undercoordinated_carbon_v2(context, *, use_connected_site_vectors: bool) -> list[int]:
    """MOFChecker 2.0 carbon rule: CN1 carbons not in short nitriles, bent CN2 carbons."""
    nitrogen = set(context.indices_of("N"))
    carbons = context.indices_of("C")
    terminal = [index for index in carbons if _is_unsaturated_terminal_carbon(context, index, nitrogen)]
    bent = [
        index for index in carbons
        if len(context.connected_sites(index)) == 2
        and _is_bent_carbon_v2(context, index, use_connected_site_vectors)
    ]
    return terminal + bent


def _is_unsaturated_terminal_carbon(context, index: int, nitrogen: set[int]) -> bool:
    neighbors = context.connected_sites(index)
    if len(neighbors) != 1:
        return False
    neighbor = neighbors[0].index
    return neighbor not in nitrogen or context.structure.get_distance(neighbor, index) > 1.2


def _is_bent_carbon_v2(context, index: int, use_connected_site_vectors: bool) -> bool:
    neighbors = context.connected_sites(index)
    if use_connected_site_vectors:
        center = context.structure[index].coords
        angle = get_angle(neighbors[0].site.coords - center, neighbors[1].site.coords - center)
    else:
        angle = _angle_from_minimum_image_distances(context.structure, index, neighbors)
    threshold = CARBON_ANGLE_TOLERANCE_V2
    if any(context.is_metal[site.index] for site in neighbors):
        threshold -= METAL_BONDED_CARBON_ANGLE_SLACK
    return angle < threshold


def _angle_from_minimum_image_distances(structure, index: int, neighbors) -> float:
    """MOFChecker 2.0 rebuilds the angle from three independently minimum-imaged distances."""
    first = structure.get_distance(neighbors[0].index, index)
    second = structure.get_distance(neighbors[1].index, index)
    opposite = structure.get_distance(neighbors[0].index, neighbors[1].index)
    cosine = (first * first + second * second - opposite * opposite) / (2 * first * second)
    return math.degrees(math.acos(round(cosine, 6)))


def undercoordinated_nitrogen_v2(context) -> list[int]:
    """MOFChecker 2.0 nitrogen rule: one non-metal neighbor at an implausible bond length."""
    flagged = []
    for index in context.indices_of("N"):
        non_metal = [site for site in context.connected_sites(index) if not context.is_metal[site.index]]
        if len(non_metal) == 1 and _single_bond_is_unsaturated(context, index, non_metal[0]):
            flagged.append(index)
    return flagged


def _single_bond_is_unsaturated(context, index: int, neighbor) -> bool:
    if context.species[neighbor.index] not in {"C", "N"}:
        return True
    return context.structure.get_distance(neighbor.index, index) >= 1.25


def undercoordinated_rare_earth(context, *, include_sc_y: bool) -> list[int]:
    def is_rare_earth(specie) -> bool:
        return bool(specie.is_rare_earth if include_sc_y else specie.is_lanthanoid or specie.is_actinoid)

    return _low_coordination(context, is_rare_earth)


def undercoordinated_alkali_alkaline(context) -> list[int]:
    return _low_coordination(context, lambda specie: specie.is_alkali or specie.is_alkaline)


def _low_coordination(context, predicate) -> list[int]:
    return [
        index for index, site in enumerate(context.structure)
        if predicate(site.specie) and context.coordination_numbers[index] < LOW_COORDINATION
    ]
