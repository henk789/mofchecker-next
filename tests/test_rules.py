import numpy as np
import pytest

pytest.importorskip("pymatgen")
from pymatgen.analysis.graphs import StructureGraph  # noqa: E402
from pymatgen.core import Lattice, Species, Structure  # noqa: E402

from mofchecker_next.checks import coordination, hydrogen_positions, metal_sites  # noqa: E402
from mofchecker_next.checks.context import StructureContext  # noqa: E402
from mofchecker_next.chemistry import METALS  # noqa: E402


def _context(species, cart_coords, bonds, *, keying="label", box=20.0):
    structure = Structure(Lattice.cubic(box), species, cart_coords, coords_are_cartesian=True)

    def build_graph(structure):
        graph = StructureGraph.from_empty_graph(structure, name="bonds")
        for start, end in bonds:
            graph.add_edge(start, end, from_jimage=(0, 0, 0), to_jimage=(0, 0, 0))
        return graph

    return StructureContext(structure, metals=METALS, species_keying=keying, build_graph=build_graph)


def _star(center, ligand, count, metal_ligand=None):
    directions = [[1.1, 0, 0], [-1.1, 0, 0], [0, 1.1, 0], [0, -1.1, 0], [0, 0, 1.1], [0, 0, -1.1]][:count]
    species = [center] + [ligand] * count
    coords = [[10, 10, 10]] + [[10 + x, 10 + y, 10 + z] for x, y, z in directions]
    if metal_ligand:
        species[-1] = metal_ligand
    return species, coords, [(0, index) for index in range(1, count + 1)]


def test_overcoordinated_carbon_and_metal_exemption():
    assert coordination.overcoordinated(_context(*_star("C", "H", 5)), "C") == [0]
    assert coordination.overcoordinated(_context(*_star("C", "H", 5, metal_ligand="Zn")), "C") == []


def test_overcoordinated_carbon_boron_exemption_is_configurable():
    context = _context(*_star("C", "H", 5, metal_ligand="B"))
    assert coordination.overcoordinated(context, "C") == [0]
    assert coordination.overcoordinated(context, "C", frozenset({"B"})) == []


def test_label_keying_ignores_oxidation_decorated_species():
    species, coords, bonds = _star("C", "H", 5)
    species[0] = Species("C", -4)
    assert coordination.overcoordinated(_context(species, coords, bonds), "C") == []
    assert coordination.overcoordinated(_context(species, coords, bonds, keying="element"), "C") == [0]


def test_overcoordinated_hydrogen_counts_neighbors_within_vdw_radius():
    context = _context(["H", "O", "O"], [[10, 10, 10], [11, 10, 10], [9, 10, 10]], [])
    assert coordination.overcoordinated_hydrogen(context) == [0]


def test_v096_carbon_flags_terminal_and_bent_with_candidates():
    species = ["C", "N", "C", "O", "O"]
    coords = [[5, 5, 5], [6.15, 5, 5], [12, 12, 12], [13.2, 12, 12], [11.4, 13.0, 12]]
    context = _context(species, coords, [(0, 1), (2, 3), (2, 4)])
    flagged, candidates = coordination.undercoordinated_carbon_v096(context)
    assert flagged == [0, 2]
    assert len(candidates[0]) == 3 and np.shape(candidates[1]) == (3,)


def test_v096_linear_carbon_is_not_flagged():
    context = _context(["C", "O", "O"], [[10, 10, 10], [11.2, 10, 10], [8.8, 10, 10]], [(0, 1), (0, 2)])
    assert coordination.undercoordinated_carbon_v096(context)[0] == []


def test_v096_nitrogen_cn3_uses_mofchecker_metal_list():
    species = ["N", "H", "H", "Sb"]
    coords = [[10, 10, 10], [11, 10, 10], [9.5, 10.866, 10], [10, 10, 12]]
    context = _context(species, coords, [(0, 1), (0, 2), (0, 3)])
    assert coordination.undercoordinated_nitrogen_v096(context)[0] == [0]


def test_v2_carbon_exempts_short_nitrile():
    context = _context(["C", "N"], [[10, 10, 10], [11.1, 10, 10]], [(0, 1)])
    assert coordination.undercoordinated_carbon_v2(context, use_connected_site_vectors=False) == []
    assert coordination.undercoordinated_carbon_v096(context)[0] == [0]


def test_rare_earth_set_depends_on_profile_choice():
    context = _context(["Y", "La"], [[2, 2, 2], [12, 12, 12]], [])
    assert coordination.undercoordinated_rare_earth(context, include_sc_y=True) == [0, 1]
    assert coordination.undercoordinated_rare_earth(context, include_sc_y=False) == [1]


def test_terminal_oxo_reports_one_entry_per_terminal_oxygen_bond():
    species = ["Zn", "O", "O"]
    coords = [[10, 10, 10], [11.6, 10, 10], [8.4, 10, 10]]
    assert metal_sites.suspicious_terminal_oxo(_context(species, coords, [(0, 1), (0, 2)])) == [0, 0]
    assert metal_sites.suspicious_terminal_oxo(_context(["V", "O"], coords[:2], [(0, 1)])) == []


def test_open_angle_coplanar_fallback():
    context = _context(["Zn", "O"], [[10, 10, 10], [12, 10, 10]], [(0, 1)])
    assert metal_sites.open_angle(context, 0) > 150
    assert metal_sites.geometrically_exposed_metals(context) == [0]


def test_open_metal_sites_without_metal():
    context = _context(["O", "O"], [[2, 2, 2], [12, 12, 12]], [])
    with pytest.raises(metal_sites.NoMetalError):
        metal_sites.open_metal_sites(context, requires_metal=True)
    assert metal_sites.open_metal_sites(context, requires_metal=False) == []


def test_terminal_sp3_hydrogens_form_a_deterministic_tetrahedral_cap():
    context = _context(["C", "C"], [[10, 10, 10], [11.5, 10, 10]], [(1, 0)])
    site, neighbors = context.structure[1], context.connected_sites(1)
    positions = hydrogen_positions.sp3_hydrogens_on_terminal_atom(site, neighbors)
    assert np.allclose(positions, hydrogen_positions.sp3_hydrogens_on_terminal_atom(site, neighbors))
    bond = neighbors[0].site.coords - site.coords
    for position in positions:
        offset = position - site.coords
        assert np.isclose(np.linalg.norm(offset), 1.0)
        cosine = offset @ bond / np.linalg.norm(bond)
        assert np.isclose(np.degrees(np.arccos(cosine)), 109.0)


def test_coordination_numbers_count_each_periodic_image_bond():
    structure = Structure(Lattice.cubic(3.0), ["Cu"], [[0, 0, 0]])

    def build_graph(structure):
        graph = StructureGraph.from_empty_graph(structure, name="bonds")
        graph.add_edge(0, 0, from_jimage=(0, 0, 0), to_jimage=(1, 0, 0))
        return graph

    context = StructureContext(structure, metals=METALS, species_keying="label", build_graph=build_graph)
    assert context.coordination_numbers == (2,)
    assert len(context.connected_sites(0)) == 2


def _periodic_graph(n_sites, bonds, a=4.0):
    """Sites spaced along x in a small cubic cell; ``bonds`` are (start, end, to_jimage)."""
    structure = Structure(Lattice.cubic(a), ["C"] * n_sites, [[(i + 0.5) / n_sites, 0.5, 0.5] for i in range(n_sites)])
    graph = StructureGraph.from_empty_graph(structure, name="bonds")
    for start, end, image in bonds:
        graph.add_edge(start, end, from_jimage=(0, 0, 0), to_jimage=image)
    return graph


def test_component_algorithms_agree_on_small_molecule_and_chain():
    from mofchecker_next.checks.periodic_components import finite_components

    molecule = _periodic_graph(2, [(0, 1, (0, 0, 0))])
    chain = _periodic_graph(2, [(0, 1, (0, 0, 0)), (1, 0, (1, 0, 0))])
    for algorithm in ("supercell", "periodic"):
        assert finite_components(molecule, algorithm) == [[0, 1]]
        assert finite_components(chain, algorithm) == []


def test_supercell_misses_molecule_longer_than_two_cells():
    # A 4-atom molecule whose bonds step +1 cell each: it spans four cells, so the
    # 3x3x3 supercell copy crosses the block boundary and 0.9.6 calls it periodic.
    from mofchecker_next.checks.periodic_components import finite_components

    long_molecule = _periodic_graph(4, [(0, 1, (1, 0, 0)), (1, 2, (1, 0, 0)), (2, 3, (1, 0, 0))])
    assert finite_components(long_molecule, "periodic") == [[0, 1, 2, 3]]
    assert finite_components(long_molecule, "supercell") == []


def test_component_algorithm_is_a_profile_choice():
    from mofchecker_next.profiles import resolve_profile

    assert resolve_profile("0.9.6").component_algorithm == "supercell"
    assert resolve_profile("2.0").component_algorithm == "supercell"
    assert resolve_profile("next").component_algorithm == "periodic"


@pytest.mark.parametrize("bonds", [
    [(0, 1, (0, 0, 0))],
    [(0, 1, (0, 0, 0)), (1, 0, (1, 0, 0))],
    [(0, 1, (0, 0, 0)), (0, 1, (1, 0, 0))],
    [(0, 1, (1, 0, 0)), (0, 1, (0, 0, 0))],
    [(0, 1, (1, 0, 0)), (1, 2, (1, 0, 0)), (2, 3, (1, 0, 0))],
    [(0, 0, (0, 1, 0)), (1, 2, (0, 0, 0))],
    [],
])
def test_supercell_emulation_matches_structuregraph_helpers(bonds):
    pytest.importorskip("structuregraph_helpers")
    from mofchecker_next.checks import periodic_components as pc

    graph = _periodic_graph(4, bonds)
    emulated = pc._emulated_supercell_components(graph)
    assert emulated == [sorted(sites) for sites in pc.reference_supercell_components(graph)]


def test_graph_hashes_match_structuregraph_helpers():
    pytest.importorskip("structuregraph_helpers")
    from structuregraph_helpers import hash as reference

    from mofchecker_next.checks.graph_hashes import GraphHashes

    # A ring with a pendant group, a self-image bond and a detached pair.
    bonds = [(0, 1, (0, 0, 0)), (1, 2, (0, 0, 0)), (2, 0, (1, 0, 0)), (2, 3, (0, 0, 0)),
             (3, 3, (0, 1, 0)), (4, 5, (0, 0, 0))]
    graph = _periodic_graph(6, bonds)
    for site, element in zip(graph.structure, ["Zn", "O", "C", "N", "C", "H"]):
        site.species = element
    hashes = GraphHashes(graph)
    assert hashes.graph_hash(decorated=True) == reference.decorated_graph_hash(graph, lqg=False)
    assert hashes.graph_hash(decorated=False) == reference.undecorated_graph_hash(graph, lqg=False)
    assert hashes.scaffold_hash(decorated=True) == reference.decorated_scaffold_hash(graph, lqg=False)
    assert hashes.scaffold_hash(decorated=False) == reference.undecorated_scaffold_hash(graph, lqg=False)


@pytest.mark.parametrize("bonds", [
    [],
    [(0, 1, (0, 0, 0))],
    [(0, 1, (0, 0, 0)), (1, 0, (1, 0, 0))],
    [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0))],
    [(0, 1, (0, 0, 0)), (1, 2, (0, 1, 0)), (2, 0, (0, 0, 1)), (2, 3, (1, 0, 0))],
    [(0, 1, (1, 1, 0)), (1, 0, (1, -1, 0)), (2, 3, (0, 0, 2))],
    [(0, 1, (2, 0, 0)), (0, 1, (0, 0, 0)), (2, 3, (1, 1, 0)), (3, 2, (0, 0, 1)), (2, 2, (1, 1, 1))],
])
def test_dimensionality_matches_pymatgen_larsen(bonds):
    from pymatgen.analysis.dimensionality import get_dimensionality_larsen

    from mofchecker_next.checks.periodic_components import dimensionality

    graph = _periodic_graph(4, bonds)
    assert dimensionality(graph) == get_dimensionality_larsen(graph)
