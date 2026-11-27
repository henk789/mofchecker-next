import json
import subprocess
import sys

import pytest

pytest.importorskip("pymatgen")
from pymatgen.core import Lattice, Structure  # noqa: E402

from mofchecker_next import cli  # noqa: E402


def _write_cifs(directory, count):
    paths = []
    for index in range(count):
        structure = Structure(Lattice.cubic(10 + index), ["Zn", "O", "C", "H"],
                              [[0.1, 0.1, 0.1], [0.28, 0.1, 0.1], [0.4, 0.1, 0.1], [0.5, 0.1, 0.1]])
        path = directory / f"s{index}.cif"
        structure.to(filename=str(path), fmt="cif")
        paths.append(path)
    return paths


def test_resume_reuses_finished_results(tmp_path, capsys):
    _write_cifs(tmp_path, 3)
    results_path = tmp_path / "out" / "results.jsonl"
    base = [str(tmp_path), "--n_workers", "1", "--timeout_s", "0", "--memory_limit_gb", "0",
            "--no_progress", "--output_results_jsonl", str(results_path), "-d", "has_metal"]
    cli.main(base)
    first = [json.loads(line) for line in results_path.read_text().splitlines()]
    results_path.write_text(json.dumps(first[0] | {"has_metal": "sentinel"}) + "\n")
    cli.main(base + ["--resume"])
    resumed = [json.loads(line) for line in results_path.read_text().splitlines()]
    assert [r["index"] for r in resumed] == [0, 1, 2]
    assert resumed[0]["has_metal"] == "sentinel"
    assert resumed[1]["has_metal"] is True
    assert '"n_structures": 3' in capsys.readouterr().out


def test_descriptor_and_primitive_flags(tmp_path):
    (path,) = _write_cifs(tmp_path, 1)
    results_path = tmp_path / "r.jsonl"
    cli.main([str(path), "-d", "formula", "-d", "has_carbon", "--primitive", "--n_workers", "1",
              "--no_progress", "--output_results_jsonl", str(results_path)])
    result = json.loads(results_path.read_text())
    assert result["formula"] == "Zn1 H1 C1 O1" and result["has_carbon"] is True
    assert result["evaluation_settings"]["requested_descriptors"] == ["formula", "has_carbon"]


def test_compat_cli_prints_reference_json_list(tmp_path):
    good, other = _write_cifs(tmp_path, 2)
    broken = tmp_path / "broken.cif"
    broken.write_text("data_broken\n")
    completed = subprocess.run(
        [sys.executable, "-m", "mofchecker_next.compat_cli", "-d", "name", "-d", "has_metal",
         "-j", "2", str(good), str(broken), str(other)],
        capture_output=True, text=True,
    )
    records = json.loads(completed.stdout)
    assert completed.returncode == 1
    assert records[0] == {"name": "s0", "has_metal": True}
    assert records[1]["name"] == "broken" and "error" in records[1]
    assert records[2] == {"name": "s1", "has_metal": True}
