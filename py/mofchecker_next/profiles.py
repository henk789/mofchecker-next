"""Immutable evaluation profiles.

Every behavioural difference between modes is a field here; checks read the
profile instead of comparing mode names. Compatibility profiles are frozen;
``next`` is a rolling alias for the provisional corrected profile.
"""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
from dataclasses import asdict, dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType

from mofchecker_next import descriptors

ADIT_PROBLEM_FLAGS = (
    "has_atomic_overlaps", "has_overcoordinated_c", "has_overcoordinated_n",
    "has_overcoordinated_h", "has_undercoordinated_c", "has_undercoordinated_n",
    "has_undercoordinated_rare_earth", "has_undercoordinated_alkali_alkaline",
    "has_stray_atom", "has_lone_molecule", "has_suspicious_terminal_oxo",
    "has_high_charges", "has_geometrically_exposed_metal",
)
ADIT_PRESENCE_FLAGS = ("has_carbon", "has_hydrogen", "has_metal")
LEGACY_PROBLEM_FLAGS = tuple(flag for flag in ADIT_PROBLEM_FLAGS if flag != "has_stray_atom")
NEXT_COMPOSITE_NAME = "generated_desolvated_organic_mof_v1"
NEXT_PROBLEM_FLAGS = (
    "has_atomic_overlaps", "has_overcoordinated_c", "has_overcoordinated_n",
    "has_overcoordinated_h", "has_stray_atom", "has_lone_molecule",
    "has_high_charges",
)
NEXT_PRESENCE_FLAGS = ("input_sanity", "has_carbon", "has_metal")
NEXT_REPORT_ONLY_FIELDS = (
    "has_hydrogen", "has_undercoordinated_c", "has_undercoordinated_n",
    "has_undercoordinated_rare_earth", "has_undercoordinated_alkali_alkaline",
    "has_3d_connected_graph", "has_suspicious_terminal_oxo",
    "has_geometrically_exposed_metal", "has_oms", "possible_charged_fused_ring",
    "positive_charge_from_linkers", "negative_charge_from_linkers",
)
NEXT_STATUS_GROUPS = (
    ("structure_status", "problem", ("has_atomic_overlaps", "has_overcoordinated_h")),
    ("local_chemistry_status", "problem", ("has_overcoordinated_c", "has_overcoordinated_n")),
    ("charge_status", "problem", ("has_high_charges",)),
    ("component_status", "problem", ("has_stray_atom", "has_lone_molecule")),
    ("scope_status", "presence", ("has_carbon", "has_metal")),
)

V096_DEVIATIONS = (
    "symmetry_hash hashes sorted Wyckoff letters, so it is reproducible across runs",
    "inputs the reference crashes on or mis-parses (CIFs without symmetry "
    "operations, non-finite EQeq charges) are reported as errors",
    "is_porous is always None because Zeo++ is not bundled",
)


@dataclass(frozen=True)
class ModeProfile:
    id: str
    full_descriptors: tuple[str, ...]
    batch_descriptors: tuple[str, ...]
    composite_name: str = "adit_mofasa_all_passed"
    problem_flags: tuple[str, ...] = ADIT_PROBLEM_FLAGS
    presence_flags: tuple[str, ...] = ADIT_PRESENCE_FLAGS
    status_groups: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    report_only_fields: tuple[str, ...] = ()
    reference_loading: bool = False
    corrected_input: bool = False
    reject_unordered: bool = True
    species_keying: str = "label"
    undercoordination_rules: str = "2.0"
    corrected_carbon_images: bool = False
    overcoordinated_carbon_excludes_boron: bool = True
    rare_earth_includes_sc_y: bool = True
    stray_atoms_are_lone_molecules: bool = False
    component_algorithm: str = "supercell"
    oms_requires_metal: bool = True
    eqeq_reference_labels: bool = False
    total_charge: float | None = None
    eqeq_threshold: float = 4.0
    eqeq_charge_sum_tolerance: float = 1e-9
    provisional: bool = False
    deviations: tuple[str, ...] = ()


_PROFILES = {
    "0.9.6": ModeProfile(
        "0.9.6",
        full_descriptors=descriptors.REFERENCE_096,
        batch_descriptors=descriptors.LEGACY_BATCH,
        problem_flags=LEGACY_PROBLEM_FLAGS,
        reference_loading=True,
        undercoordination_rules="0.9.6",
        overcoordinated_carbon_excludes_boron=False,
        rare_earth_includes_sc_y=False,
        stray_atoms_are_lone_molecules=True,
        eqeq_reference_labels=True,
        eqeq_threshold=3.0,
        deviations=V096_DEVIATIONS,
    ),
    "2.0": ModeProfile(
        "2.0",
        full_descriptors=descriptors.MODERN_FULL,
        batch_descriptors=descriptors.MODERN_BATCH,
    ),
    "next": ModeProfile(
        "next-dev-2",
        full_descriptors=descriptors.NEXT_FULL,
        batch_descriptors=descriptors.NEXT_BATCH,
        composite_name=NEXT_COMPOSITE_NAME,
        problem_flags=NEXT_PROBLEM_FLAGS,
        presence_flags=NEXT_PRESENCE_FLAGS,
        status_groups=NEXT_STATUS_GROUPS,
        report_only_fields=NEXT_REPORT_ONLY_FIELDS,
        corrected_input=True,
        reject_unordered=False,
        species_keying="element",
        corrected_carbon_images=True,
        oms_requires_metal=False,
        component_algorithm="periodic",
        total_charge=0.0,
        provisional=True,
    ),
}
PROFILES = MappingProxyType(_PROFILES)
MODES = tuple(PROFILES)
DEFAULT_MODE = "0.9.6"


def resolve_profile(mode: str) -> ModeProfile:
    try:
        return PROFILES[mode]
    except KeyError:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}") from None


def _source_root(package_dir: Path) -> Path:
    return package_dir.parents[1] if package_dir.parent.name == "py" else package_dir.parent


def _source_files(package_dir: Path, root: Path) -> list[Path]:
    files = sorted(package_dir.rglob("*.py"))
    files += sorted(path for path in package_dir.glob("_rust*") if path.is_file())
    files += sorted((root / "rust").rglob("*.rs"))
    files += [path for path in (root / "pyproject.toml", root / "rust" / "Cargo.toml") if path.exists()]
    return files


def _tree_digest(files: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in files:
        try:
            identity_path = path.relative_to(root).as_posix()
        except ValueError:
            identity_path = path.name
        digest.update(identity_path.encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _rust_extension_sha256() -> str | None:
    spec = importlib.util.find_spec("mofchecker_next._rust")
    path = Path(spec.origin) if spec and spec.origin else None
    return hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None


def _installed_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _git_state(root: Path, package_dir: Path) -> tuple[str | None, bool | None]:
    if package_dir.parent.name != "py" or not (root / ".git").exists():
        return None, None
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return sha, bool(status.strip())


@cache
def source_identity() -> dict:
    """Version and content identity; the tree digest also identifies dirty builds."""
    package_dir = Path(__file__).resolve().parent
    root = _source_root(package_dir)
    source_sha, source_dirty = _git_state(root, package_dir)
    return {
        "package_version": _installed_version("mofchecker-next") or "unknown",
        "source_sha": source_sha,
        "source_dirty": source_dirty,
        "source_tree_sha256": _tree_digest(_source_files(package_dir, root), root),
        "rust_extension_sha256": _rust_extension_sha256(),
        "pymatgen_version": _installed_version("pymatgen"),
    }


def profile_manifest(mode: str) -> dict:
    profile = resolve_profile(mode)
    return {
        **source_identity(),
        "requested_mode": mode,
        "resolved_profile": profile.id,
        "profile": asdict(profile),
    }
