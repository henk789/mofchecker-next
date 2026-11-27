import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from mofchecker_next._rust import find_short_contacts
from mofchecker_next.checks.geometry import (
    build_overlap_cutoff_matrix,
    check_atomic_overlaps,
    overcoordinated_hydrogen_indices,
    structure_to_arrays,
)


def all_pair_distances(structure):
    """Kernel distances for every pair i < j, via an unreachable cutoff."""
    lll_frac_coords, _, lll_matrix = structure_to_arrays(structure)
    contacts = find_short_contacts(lll_frac_coords, [0] * len(structure), lll_matrix, [[1e30]], 1.0)
    return {(c["i"], c["j"]): c["distance"] for c in contacts}


def assert_distances_match_pymatgen(structure):
    reference = structure.distance_matrix
    distances = all_pair_distances(structure)
    n = len(structure)
    assert len(distances) == n * (n - 1) // 2
    for (i, j), distance in distances.items():
        assert abs(distance - reference[i, j]) <= 1e-9


def overlap_indices(structure, radius=0.76):
    type_ids = [0] * len(structure)
    diagnostics = check_atomic_overlaps(structure, type_ids, [[radius]])
    return sorted({atom.index for diagnostic in diagnostics for atom in diagnostic.atoms})


def test_overlap_cutoff_matrix_uses_minimum_radii():
    matrix = build_overlap_cutoff_matrix([1, 6, 8], {1: 0.31, 6: 0.76, 8: 0.66})
    assert matrix[6][6] == 0.76
    assert matrix[6][8] == 0.66
    assert matrix[8][6] == 0.66
    assert matrix[1][8] == 0.31


def test_overlap_cutoff_matrix_default_radius():
    matrix = build_overlap_cutoff_matrix([1, 118], {1: 0.31}, default_radius=0.75)
    assert matrix[118][118] == 0.75
    assert matrix[1][118] == 0.31


def test_overlap_cutoff_matrix_missing_radius_errors():
    with pytest.raises(KeyError, match="118"):
        build_overlap_cutoff_matrix([1, 118], {1: 0.31})


def test_short_contacts_expected_values():
    frac_coords = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.5, 0.5, 0.5]]
    lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    cutoff_matrix = [[0.76, 0.66], [0.66, 0.66]]
    contacts = find_short_contacts(frac_coords, [0, 0, 1], lattice, cutoff_matrix, 1.0)
    assert contacts == [{"i": 0, "j": 1, "image_j": [0.0, 0.0, 0.0], "distance": 0.5, "cutoff": 0.76}]


def test_distances_match_pymatgen_distance_matrix_in_skewed_cells():
    rng = np.random.default_rng(1729)
    for _ in range(100):
        lengths = rng.uniform(3.0, 12.0, 3)
        angles = rng.uniform(3.0, 177.0, 3)
        try:
            lattice = Lattice.from_parameters(*lengths, *angles)
        except ValueError:
            continue
        if not np.isfinite(lattice.volume) or lattice.volume < 1.0:
            continue
        structure = Structure(lattice, ["C"] * 6, rng.uniform(-1.5, 2.5, (6, 3)))
        assert_distances_match_pymatgen(structure)


def test_skewed_cell_overlap_missed_by_unreduced_image_search():
    # 0.9.6 flags the 0.655 A contact between sites 0 and 2 (gamma ~ 3 deg).
    lattice = Lattice(
        [
            [4.421005818743957, 0.0, 0.0],
            [38.338155683771745, 2.226803855575615, 0.0],
            [7.8486398668062165, -8.291170039500514, 1.0044702505265084],
        ]
    )
    structure = Structure(
        lattice,
        ["C", "C", "O"],
        [
            [0.9734602747664127, 0.29840122301687566, 0.3139860020343368],
            [0.8917110704451572, 0.5851629398909081, 0.47130966518183137],
            [0.7732770096488164, 0.030346007662471197, 0.7069650956556235],
        ],
    )
    assert_distances_match_pymatgen(structure)
    radii = {6: 0.76, 8: 0.66}
    type_ids = [site.specie.Z for site in structure]
    diagnostics = check_atomic_overlaps(structure, type_ids, build_overlap_cutoff_matrix(type_ids, radii))
    pairs = {(d.atoms[0].index, d.atoms[1].index) for d in diagnostics}
    assert (0, 2) in pairs


def test_near_duplicate_atoms_overlap():
    structure = Structure(Lattice.cubic(10.0), ["C", "C", "C"], [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3 + 1e-9], [0.6, 0.6, 0.6]])
    assert overlap_indices(structure) == [0, 1]


def test_overcoordinated_hydrogen_indices_use_pymatgen_neighbors():
    structure = Structure(
        Lattice.cubic(10.0),
        ["H", "C", "C", "H"],
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.5, 0.5, 0.5]],
    )
    assert overcoordinated_hydrogen_indices(structure, 1.1) == [0]


def test_atomic_overlap_periodic_boundary_diagnostic_image():
    structure = Structure(Lattice.cubic(10.0), ["C", "C"], [[0.99, 0.0, 0.0], [0.01, 0.0, 0.0]])
    diagnostics = check_atomic_overlaps(structure, [0, 0], [[0.76]])
    assert len(diagnostics) == 1
    assert diagnostics[0].atoms[1].image == (1, 0, 0)
    assert diagnostics[0].values["distance_angstrom"] == pytest.approx(0.2)


def test_atomic_overlap_skew_cell_diagnostic_image_is_in_structure_basis():
    structure = Structure(
        Lattice([[1.0, 0.0, 0.0], [0.99, 0.1, 0.0], [0.0, 0.0, 10.0]]),
        ["C", "C"],
        [[0.0, 0.0, 0.0], [0.49, 0.49, 0.0]],
    )
    diagnostics = check_atomic_overlaps(structure, [0, 0], [[0.76]])
    assert len(diagnostics) == 1
    image = diagnostics[0].atoms[1].image
    shifted = structure.lattice.get_cartesian_coords(structure[1].frac_coords + np.array(image))
    distance = np.linalg.norm(shifted - structure[0].coords)
    assert distance == pytest.approx(diagnostics[0].values["distance_angstrom"])


def test_atomic_overlap_type_ids_select_cutoffs():
    h_structure = Structure(Lattice.cubic(10.0), ["H", "H"], [[0, 0, 0], [0.01, 0, 0]])
    assert len(check_atomic_overlaps(h_structure, [1, 1], build_overlap_cutoff_matrix([1, 1], {1: 0.31}))) == 1

    metal_structure = Structure(Lattice.cubic(10.0), ["Na", "C"], [[0, 0, 0], [0.01, 0, 0]])
    cutoffs = [[1.66, 0.76], [0.76, 0.76]]
    assert len(check_atomic_overlaps(metal_structure, [0, 1], cutoffs)) == 1


def test_atomic_overlap_no_overlap_negative_case():
    structure = Structure(Lattice.cubic(10.0), ["C", "C"], [[0, 0, 0], [0.5, 0, 0]])
    assert check_atomic_overlaps(structure, [0, 0], [[0.76]]) == []
