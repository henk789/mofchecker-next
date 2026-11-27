"""Per-structure result records and composite validity."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mofchecker_next.chemistry import METALS
from mofchecker_next.inputs import XyzFrame, is_cif
from mofchecker_next.loading import is_ase_atoms
from mofchecker_next.profiles import DEFAULT_MODE, profile_manifest, resolve_profile

IMPLEMENTATION_KEYS = (
    "package_version", "source_sha", "source_dirty", "source_tree_sha256", "rust_extension_sha256",
)

CORRECTED_RULES = {
    "input_sanity": "finite non-singular ordered structure with real elements",
    "has_carbon": "application scope contains carbon",
    "has_metal": "application scope contains a configured metal",
    "has_atomic_overlaps": "pair distance is below scaled covalent-radius cutoff",
    "has_overcoordinated_c": "carbon graph coordination exceeds four after exclusions",
    "has_overcoordinated_n": "nitrogen graph coordination exceeds four after exclusions",
    "has_overcoordinated_h": "hydrogen has more than one neighbor within 1.1 angstrom",
    "has_stray_atom": "finite detached component contains one atom",
    "has_lone_molecule": "finite detached component contains multiple atoms",
    "has_high_charges": "true-element EQeq max absolute partial charge exceeds threshold",
}


def input_id(obj, index: int) -> str:
    if isinstance(obj, XyzFrame):
        return obj.path.name if obj.n_frames == 1 else f"{obj.path.name}@{obj.frame}"
    return Path(obj).name if isinstance(obj, (str, Path)) else str(index)


def input_source(obj) -> str | None:
    if isinstance(obj, XyzFrame):
        return obj.source
    return str(Path(obj).absolute()) if isinstance(obj, (str, Path)) else None


def _input_protocol(obj, corrected: bool) -> dict:
    if isinstance(obj, XyzFrame):
        input_type, normalization = "extxyz", "AseAtomsAdaptor"
    elif isinstance(obj, (str, Path)) and not is_cif(Path(obj)):
        input_type, normalization = "structure-file", "Structure.from_file"
    elif isinstance(obj, (str, Path)):
        input_type = "cif"
        normalization = (
            "CifParser(frac_tolerance=0,site_tolerance=0,primitive=False)" if corrected else "compatibility-parser"
        )
    elif is_ase_atoms(obj):
        input_type, normalization = "ase.Atoms", "AseAtomsAdaptor"
    else:
        input_type, normalization = "pymatgen.Structure", "preserve-cell-and-sites"
    corrected_flag = False if corrected else None
    return {
        "input_type": input_type,
        "normalization": normalization,
        "primitive": corrected_flag,
        "symmetrized": corrected_flag,
        "coordinate_snapping": corrected_flag,
    }


def result_metadata(profile, mode: str, obj, names, settings: dict) -> dict:
    identity = profile_manifest(mode)
    metals = settings.get("metals")
    return {
        "mode": mode,
        "resolved_profile": profile.id,
        "profile_provisional": profile.provisional,
        "implementation": {key: identity[key] for key in IMPLEMENTATION_KEYS},
        "composite_name": profile.composite_name,
        "composite_problem_flags": list(profile.problem_flags),
        "composite_presence_flags": list(profile.presence_flags),
        "report_only_fields": list(profile.report_only_fields),
        "input_protocol": _input_protocol(obj, profile.corrected_input),
        "evaluation_settings": {
            "method": settings.get("method", "vesta"),
            "metals": sorted(str(metal) for metal in (METALS if metals is None else metals)),
            "distance_scale": float(settings.get("distance_scale", 1.0)),
            "clash_scale": float(settings.get("clash_scale", 1.0)),
            "requested_descriptors": list(names),
            "total_charge": profile.total_charge,
            "eqeq_threshold": profile.eqeq_threshold,
            "eqeq_charge_sum_tolerance": profile.eqeq_charge_sum_tolerance,
        },
    }


def descriptor_names(profile, requested: Sequence[str] | None) -> list[str]:
    return list(profile.batch_descriptors if requested is None else requested)


def failed_result(obj, *, mode: str, message: str, kind: str = "exception",
                  descriptors: Sequence[str] | None = None, settings: dict | None = None) -> dict:
    profile = resolve_profile(mode)
    result = result_metadata(profile, mode, obj, descriptor_names(profile, descriptors), settings or {})
    result.update({"error": message, "error_kind": kind, "composite_status": "indeterminate", "valid": None})
    if profile.corrected_input:
        result["input_sanity"] = None
        result["errors"] = {"input_sanity": message}
        result["check_results"] = {field: _unevaluated_check(field, message) for field in _composite_fields_of(profile)}
    result.update(profile_statuses(result, profile))
    result["composites"] = _composite_record(profile, None)
    return result


def _unevaluated_check(field: str, message: str) -> dict:
    return {
        "status": "indeterminate", "severity": "error",
        "error": message if field == "input_sanity" else "not evaluated after structure failure",
        "rule": "required corrected-profile check", "atoms": [], "values": {},
    }


def _composite_fields_of(profile) -> tuple[str, ...]:
    return (*profile.presence_flags, *profile.problem_flags)


def finalize_result(result: dict, profile) -> dict:
    result.update(profile_statuses(result, profile))
    validity = is_valid(result)
    result["composite_status"] = {True: "valid", False: "invalid"}.get(validity, "indeterminate")
    result["valid"] = validity
    result["composites"] = _composite_record(profile, validity)
    return result


def _composite_record(profile, validity: bool | None) -> dict:
    status = {True: "pass", False: "fail"}.get(validity, "indeterminate")
    return {
        profile.composite_name: {
            "status": status,
            "value": validity,
            "problem_flags": list(profile.problem_flags),
            "presence_flags": list(profile.presence_flags),
        }
    }


def profile_statuses(result: dict, profile) -> dict[str, str]:
    return {name: _group_status(result, kind, fields) for name, kind, fields in profile.status_groups}


def _group_status(result: dict, kind: str, fields: Sequence[str]) -> str:
    errors = result.get("errors", {})
    if result.get("error") or any(field in errors or not isinstance(result.get(field), bool) for field in fields):
        return "indeterminate"
    if kind == "problem":
        return "fail" if any(result[field] for field in fields) else "pass"
    return "pass" if all(result[field] for field in fields) else "fail"


def corrected_check_results(result: dict, checker, profile) -> dict:
    return {field: _corrected_check(result, checker, profile, field) for field in _composite_fields_of(profile)}


def _corrected_check(result: dict, checker, profile, field: str) -> dict:
    rule = CORRECTED_RULES[field]
    error = result.get("errors", {}).get(field)
    if error is not None:
        status = "unsupported" if "outside EQeq's parameter table" in error else "indeterminate"
        return {"status": status, "severity": "error", "error": error, "rule": rule, "atoms": [], "values": {}}
    value = result.get(field)
    if not isinstance(value, bool):
        return {
            "status": "indeterminate", "severity": "error", "error": "required check missing or non-Boolean",
            "rule": rule, "atoms": [], "values": {},
        }
    failed = value if field in profile.problem_flags else not value
    atoms, values = atom_evidence(checker, field)
    return {
        "status": "fail" if failed else "pass",
        "severity": "error" if failed else "info",
        "rule": rule,
        "atoms": atoms,
        "values": values,
    }


def atom_evidence(checker, field: str) -> tuple[list[dict], dict]:
    evidence = _EVIDENCE.get(field)
    if evidence is None:
        return [], {}
    indices_of, values_of = evidence
    indices = sorted({int(index) for index in indices_of(checker)})
    return [{"index": index, "image": [0, 0, 0]} for index in indices], values_of(checker, indices)


def _flatten(components) -> list[int]:
    return [index for component in components for index in component]


def _overlap_values(checker, _indices) -> dict:
    return {"contacts": [
        {
            "atoms": [{"index": atom.index, "image": list(atom.image)} for atom in diagnostic.atoms],
            **diagnostic.values,
        }
        for diagnostic in checker.overlap_diagnostics
    ]}


def _neighbor_values(checker, indices) -> dict:
    return {"neighbors": {
        str(index): [
            {
                "index": int(site.index),
                "image": list(getattr(site, "jimage", (0, 0, 0))),
                "distance_angstrom": float(getattr(site, "dist", 0.0)),
            }
            for site in checker.get_connected_sites(index)
        ]
        for index in indices
    }}


def _component_values(components_of):
    return lambda checker, _indices: {"components": [list(map(int, c)) for c in components_of(checker)]}


def _charge_values(checker, _indices) -> dict:
    return {
        "threshold": checker.eqeq_charge_threshold,
        "max_abs_charge": checker.max_abs_eqeq_charge,
        "charges": list(checker.eqeq_charges),
    }


def _no_values(_checker, _indices) -> dict:
    return {}


_EVIDENCE = {
    "has_atomic_overlaps": (lambda c: c.get_overlapping_indices(), _overlap_values),
    "has_overcoordinated_c": (lambda c: c.overvalent_c_indices, _neighbor_values),
    "has_overcoordinated_n": (lambda c: c.overcoordinated_n_indices, _neighbor_values),
    "has_overcoordinated_h": (lambda c: c.overvalent_h_indices, _no_values),
    "has_stray_atom": (
        lambda c: _flatten(c.stray_atom_indices), _component_values(lambda c: c.stray_atom_indices),
    ),
    "has_lone_molecule": (
        lambda c: _flatten(c.lone_molecule_indices), _component_values(lambda c: c.lone_molecule_indices),
    ),
    "has_high_charges": (lambda c: c.high_charge_indices, _charge_values),
}


def profile_for_result(result: dict):
    return resolve_profile(result.get("mode", DEFAULT_MODE))


def composite_fields(result: dict) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """The result's composite flags, or ``None`` if they disagree with its profile."""
    profile = profile_for_result(result)
    embedded = (
        tuple(result.get("composite_problem_flags", profile.problem_flags)),
        tuple(result.get("composite_presence_flags", profile.presence_flags)),
    )
    if result.get("resolved_profile", profile.id) != profile.id:
        return None
    return embedded if embedded == (profile.problem_flags, profile.presence_flags) else None


def composite_error_fields(result: dict) -> set[str]:
    fields = composite_fields(result)
    if fields is None:
        return set()
    return (set(fields[0]) | set(fields[1])).intersection(result.get("errors", {}))


def has_composite_schema_error(result: dict) -> bool:
    return composite_fields(result) is None


def is_valid(result: dict) -> bool | None:
    """Named-profile composite validity; any missing, errored or non-Boolean field is indeterminate."""
    fields = composite_fields(result)
    if fields is None or result.get("error") or composite_error_fields(result):
        return None
    problem_flags, presence_flags = fields
    required = (*problem_flags, *presence_flags)
    if any(not isinstance(result.get(field), bool) for field in required):
        return None
    if any(result[flag] for flag in problem_flags):
        return False
    return all(result[flag] for flag in presence_flags)
