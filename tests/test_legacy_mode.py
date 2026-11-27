import os

import pytest

pytest.importorskip("pymatgen")
from pymatgen.core import Lattice, PeriodicSite, Species, Structure  # noqa: E402

import mofchecker_next  # noqa: E402
from mofchecker_next import DESCRIPTORS, MOFChecker  # noqa: E402
from mofchecker_next.checks.metal_sites import NoMetalError  # noqa: E402
from mofchecker_next.eqeq.parameters import parameters_for  # noqa: E402
from mofchecker_next.loading import ReferenceUndefinedError  # noqa: E402

AS_GIVEN = {"symprec": None, "angle_tolerance": None, "primitive": False}


def _mof_like():
    species = ["Zn", "O", "O", "C", "C", "H"]
    coords = [[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1],
              [0.25, 0.18, 0.1], [0.35, 0.25, 0.1], [0.4, 0.3, 0.1]]
    return Structure(Lattice.cubic(14.0), species, coords)


def test_public_api_matches_reference_package():
    assert DESCRIPTORS[0] == "name" and len(DESCRIPTORS) == 26
    assert isinstance(mofchecker_next.__version__, str)
    checker = MOFChecker(_mof_like(), None, None, False)
    assert checker.structure.num_sites == 6
    for name in ("checks", "nx_graph", "metal_indices", "c_indices", "h_indices", "n_indices",
                 "has_overvalent_c", "has_overvalent_h", "has_overvalent_n",
                 "suspicicious_terminal_oxo_indices", "undercoordinated_c_candidate_positions",
                 "undercoordinated_n_candidate_positions", "charges", "metal_features"):
        getattr(checker, name)
    assert checker.get_cn(0) == len(checker.get_connected_sites(0))
    assert checker.checks["no_atomic_overlaps"].is_ok is (not checker.has_atomic_overlaps)
    assert list(checker.get_mof_descriptors()) == DESCRIPTORS


def test_stray_atoms_count_as_lone_molecules():
    checker = MOFChecker(_mof_like(), **AS_GIVEN)
    checker.__dict__["floating_solvent_indices"] = [[1], [2, 3]]
    assert checker.stray_atom_indices == []
    assert checker.lone_molecule_indices == [[1], [2, 3]]


def test_high_charges_use_threshold_three_and_reference_labels(monkeypatch):
    seen = []

    def fake_charges(structure, *, total_charge, reference_cif_labels):
        seen.append(reference_cif_labels)
        return [3.5] + [0.0] * (len(structure) - 1)

    monkeypatch.setattr("mofchecker_next.eqeq.compute_charges", fake_charges)
    assert MOFChecker(_mof_like(), **AS_GIVEN).has_high_charges is True
    assert MOFChecker(_mof_like(), mode="2.0").has_high_charges is False
    assert seen == [True, False]


def test_reference_cif_labels_reproduce_eqeq_label_parsing():
    assert parameters_for("Ag", reference_cif_labels=True) == parameters_for("Ag")
    fallback = parameters_for("C", reference_cif_labels=True)
    assert fallback == parameters_for("U", reference_cif_labels=True)
    assert fallback not in (parameters_for("C"), parameters_for("H"))


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        MOFChecker(_mof_like(), mode="legacy")


def test_partial_occupancy_is_rejected_like_reference():
    structure = Structure(Lattice.cubic(10), [{"Zn": 0.5, "Cu": 0.5}, "O"], [[0, 0, 0], [0.2, 0, 0]])
    with pytest.raises(NotImplementedError):
        MOFChecker(structure)


def test_cif_without_symmetry_is_reported_not_misparsed(tmp_path):
    text = (
        "data_nosym\n_cell_length_a 10\n_cell_length_b 10\n_cell_length_c 10\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
        "_atom_site_fract_y\n_atom_site_fract_z\nZn1 Zn 0.1 0.2 0.3\nO1 O 0.3 0.2 0.1\n"
    )
    path = tmp_path / "nosym.cif"
    path.write_text(text)
    with pytest.raises(ReferenceUndefinedError):
        MOFChecker.from_cif(path)
    assert MOFChecker.from_cif(path, mode="2.0").structure.num_sites == 2


def test_oxidation_labels_fall_back_to_median_radius():
    structure = Structure(Lattice.cubic(10), [Species("Zn", 2), Species("O", -2)], [[0, 0, 0], [0.13, 0, 0]])
    assert MOFChecker(structure, **AS_GIVEN).has_atomic_overlaps is True
    assert MOFChecker(Structure(Lattice.cubic(10), ["Zn", "O"], [[0, 0, 0], [0.13, 0, 0]]), **AS_GIVEN).has_atomic_overlaps is False


def test_oms_without_metal_raises_like_reference():
    structure = Structure(Lattice.cubic(10), ["C", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    with pytest.raises(NoMetalError):
        _ = MOFChecker(structure, **AS_GIVEN).has_oms
    assert MOFChecker(structure, mode="next").has_oms is False


def test_from_cif_path_does_not_resolve_symlinks(tmp_path):
    target = tmp_path / "real.cif"
    _mof_like().to(filename=str(target), fmt="cif")
    link = tmp_path / "link.cif"
    link.symlink_to(target)
    checker = MOFChecker.from_cif(link)
    assert checker.path == os.path.abspath(link)
    assert checker.name == "link"


def test_constructor_defaults_follow_reference():
    supercell = _mof_like() * (2, 1, 1)
    assert len(MOFChecker(supercell).structure) == 6
    assert len(MOFChecker(supercell, primitive=False).structure) == 12


def test_periodic_site_label_does_not_change_species_lookup():
    structure = _mof_like()
    structure.replace(5, "H", properties=None, label="H_extra")
    assert isinstance(structure[5], PeriodicSite)
    assert MOFChecker(structure, **AS_GIVEN).h_indices == [5]
