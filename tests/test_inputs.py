"""Input resolution: files of every supported format, folders, lists, globs, objects."""

import json

import pytest

pytest.importorskip("pymatgen")
pytest.importorskip("ase")
from ase.io import write as ase_write  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.io.ase import AseAtomsAdaptor  # noqa: E402

from mofchecker_next import MOFChecker  # noqa: E402
from mofchecker_next.batch import check_structures  # noqa: E402
from mofchecker_next.inputs import InputFormatError, XyzFrame, expand_inputs  # noqa: E402

DESCRIPTORS = ["has_atomic_overlaps", "has_overcoordinated_c", "has_lone_molecule", "has_metal", "graph_hash"]


def _structure(shift=0.0):
    return Structure(
        Lattice.cubic(14), ["Zn", "O", "C", "H"],
        [[0.10 + shift, 0.10, 0.10], [0.18 + shift, 0.10, 0.10], [0.25 + shift, 0.10, 0.10], [0.31 + shift, 0.10, 0.10]],
    )


def _write_extxyz(path, structures):
    ase_write(path, [AseAtomsAdaptor.get_atoms(structure) for structure in structures], format="extxyz")
    return path


@pytest.fixture
def tree(tmp_path):
    """A folder of mixed formats, as a generative-model run directory might look."""
    (tmp_path / "run" / "nested").mkdir(parents=True)
    (tmp_path / "run" / ".cache").mkdir()
    _structure().to(filename=str(tmp_path / "run" / "a.cif"))
    _write_extxyz(tmp_path / "run" / "nested" / "samples.extxyz", [_structure(), _structure(0.2), _structure(0.4)])
    _structure().to(filename=str(tmp_path / "run" / "nested" / "POSCAR"), fmt="poscar")
    _structure().to(filename=str(tmp_path / "run" / ".cache" / "hidden.cif"))
    (tmp_path / "run" / "notes.md").write_text("not a structure")
    return tmp_path


def test_folder_expands_recursively_with_every_xyz_frame(tree):
    inputs = expand_inputs(tree / "run")
    names = [item.name for item in inputs]
    assert names == ["a.cif", "POSCAR", "samples@0", "samples@1", "samples@2"]
    assert all(isinstance(item, XyzFrame) for item in inputs[2:])


def test_check_structures_scores_a_folder(tree):
    results = check_structures(tree / "run", n_workers=1, descriptors=DESCRIPTORS)
    assert [result["id"] for result in results] == [
        "a.cif", "POSCAR", "samples.extxyz@0", "samples.extxyz@1", "samples.extxyz@2",
    ]
    assert not any(result.get("error") or result.get("errors") for result in results)
    assert results[2]["source"].endswith("samples.extxyz@0")


def test_xyz_frame_scores_like_the_same_atoms(tree):
    frame_result = check_structures(tree / "run" / "nested" / "samples.extxyz", n_workers=1, descriptors=DESCRIPTORS)[1]
    direct = MOFChecker.from_ase(AseAtomsAdaptor.get_atoms(_structure(0.2)))
    for name in DESCRIPTORS:
        assert frame_result[name] == getattr(direct, name), name


def test_single_structure_object_is_one_input():
    assert len(expand_inputs(_structure())) == 1
    assert len(check_structures(_structure(), n_workers=1, descriptors=["has_metal"])) == 1


def test_list_files_and_globs(tree, monkeypatch):
    monkeypatch.chdir(tree)
    listing = tree / "inputs.txt"
    listing.write_text("# generated\nrun/a.cif\n\nrun/nested/*.extxyz\nrun/missing.cif\n")
    inputs = expand_inputs(listing)
    assert [getattr(item, "name", None) for item in inputs] == ["a.cif", "samples@0", "samples@1", "samples@2", "missing.cif"]
    assert len(expand_inputs("run/**/*.cif")) == 1


def test_missing_list_entry_is_one_error_record(tree, monkeypatch):
    monkeypatch.chdir(tree)
    listing = tree / "inputs.txt"
    listing.write_text("run/a.cif\nrun/missing.cif\n")
    results = check_structures(listing, n_workers=1, descriptors=DESCRIPTORS)
    assert "error" not in results[0]
    assert "FileNotFoundError" in results[1]["error"]


def test_explicit_missing_path_raises():
    with pytest.raises(FileNotFoundError):
        expand_inputs("/no/such/structure.cif")
    with pytest.raises(FileNotFoundError):
        expand_inputs("/no/such/*.cif")


def test_xyz_without_cell_and_broken_files_fail_alone(tmp_path):
    (tmp_path / "molecule.xyz").write_text("2\nwater fragment\nO 0 0 0\nH 0 0 0.96\n")
    (tmp_path / "broken.xyz").write_text("not a count\n")
    _structure().to(filename=str(tmp_path / "good.cif"))
    results = {result["id"]: result for result in check_structures(tmp_path, n_workers=1, descriptors=DESCRIPTORS)}
    assert "no periodic cell" in results["molecule.xyz"]["error"]
    assert "expected an atom count" in results["broken.xyz"]["error"]
    assert "error" not in results["good.cif"]


def test_from_file_dispatches_on_format(tree):
    nested = tree / "run" / "nested"
    assert MOFChecker.from_file(tree / "run" / "a.cif").name == "a"
    assert MOFChecker.from_file(nested / "POSCAR").has_metal
    assert MOFChecker.from_file(nested / "samples.extxyz", frame=2).name == "samples@2"
    with pytest.raises(InputFormatError, match="holds 3 structures"):
        MOFChecker.from_file(nested / "samples.extxyz")


def test_batch_cli_scores_mixed_folder_and_resumes(tree, capsys):
    from mofchecker_next.cli import main

    results_path = tree / "results.jsonl"
    main([str(tree / "run"), "-d", "has_metal", "--n_workers", "1", "--timeout_s", "0", "--memory_limit_gb", "0",
          "--output_results_jsonl", str(results_path), "--no_progress"])
    first = [json.loads(line) for line in results_path.read_text().splitlines()]
    assert len(first) == 5 and all(record["has_metal"] for record in first)
    capsys.readouterr()
    main([str(tree / "run"), "-d", "has_metal", "--n_workers", "1", "--timeout_s", "0", "--memory_limit_gb", "0",
          "--output_results_jsonl", str(results_path), "--resume", "--no_progress"])
    assert [json.loads(line)["source"] for line in results_path.read_text().splitlines()] == [r["source"] for r in first]


def test_compat_cli_accepts_xyz(tree, capsys):
    from mofchecker_next.compat_cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["-d", "has_metal", "-j", "1", str(tree / "run" / "nested" / "samples.extxyz")])
    assert exit_info.value.code == 0
    assert json.loads(capsys.readouterr().out) == [{"has_metal": True}] * 3
