"""Turning user input into the structure a profile evaluates."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

PYMATGEN_P1_FALLBACK_WARNING = "Defaulting to P1"
_BENIGN_CIF_WARNINGS = r".*(fractional coordinates rounded to ideal values|Issues encountered while parsing CIF).*"


class InputValidationError(ValueError):
    """The input violates the corrected profile's trust-boundary contract."""


class ReferenceUndefinedError(ValueError):
    """MOFChecker has no meaningful result for this input (it crashes or mis-parses)."""


def is_ase_atoms(obj) -> bool:
    return hasattr(obj, "get_chemical_symbols") and hasattr(obj, "get_positions")


def read_structure(obj, profile):
    """Coerce a pymatgen Structure, ASE Atoms, XYZ frame or structure file into a Structure."""
    from pymatgen.core import IStructure

    from mofchecker_next.inputs import XyzFrame, is_cif, is_xyz, single_xyz_frame

    if isinstance(obj, IStructure):
        return obj
    if isinstance(obj, XyzFrame):
        return atoms_to_structure(obj.read_atoms(), obj.source)
    if isinstance(obj, (str, Path)):
        path = Path(obj)
        if is_cif(path):
            return read_cif(path, profile)
        if is_xyz(path):
            frame = single_xyz_frame(path)
            return atoms_to_structure(frame.read_atoms(), frame.source)
        return read_structure_file(path)
    if is_ase_atoms(obj):
        return atoms_to_structure(obj, "ASE Atoms")
    raise TypeError(
        f"Unsupported structure input {type(obj)!r}; expected a pymatgen Structure, ASE Atoms, "
        "or a CIF, extended XYZ, POSCAR or other pymatgen-readable file."
    )


def atoms_to_structure(atoms, label: str):
    from pymatgen.io.ase import AseAtomsAdaptor

    from mofchecker_next.inputs import require_periodic_cell

    require_periodic_cell(atoms, label)
    return AseAtomsAdaptor.get_structure(atoms)


def read_structure_file(path: Path):
    """Any periodic format ``Structure.from_file`` reads (POSCAR, CSSR, JSON, ...)."""
    from pymatgen.core import Structure

    from mofchecker_next.inputs import InputFormatError

    if not path.is_file():
        raise FileNotFoundError(f"no such file: {str(path)!r}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Structure.from_file(str(path))
    except Exception as exc:  # noqa: BLE001 - pymatgen raises many types for unknown formats
        raise InputFormatError(f"{path}: not a periodic structure pymatgen can read ({type(exc).__name__}: {exc})") from exc


def read_cif(path, profile):
    if profile.corrected_input:
        return _read_cif_strict(path)
    if profile.reference_loading:
        return _read_cif_like_reference(path)
    from pymatgen.core import Structure

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_BENIGN_CIF_WARNINGS)
        return Structure.from_file(str(path))


def _read_cif_like_reference(path):
    """``CifParser(path).get_structures()[0]``, as MOFChecker.from_cif does.

    CIFs without any symmetry information are rejected: the pymatgen release the
    reference was validated with expands them with a malformed fallback operator
    set that collapses all atoms onto the a axis.
    """
    from pymatgen.io.cif import CifParser

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parser = CifParser(str(path))
        structure = parser.get_structures()[0]
    if any(PYMATGEN_P1_FALLBACK_WARNING in message for message in parser.warnings):
        raise ReferenceUndefinedError("CIF declares no symmetry operations, space group or IT number")
    return structure


def _read_cif_strict(path):
    from pymatgen.io.cif import CifParser

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*Issues encountered while parsing CIF.*")
        structures = CifParser(
            str(path), site_tolerance=0.0, frac_tolerance=0.0, check_cif=True,
        ).parse_structures(primitive=False, check_occu=True, on_error="raise")
    if len(structures) != 1:
        raise InputValidationError(f"expected one CIF structure, parsed {len(structures)}")
    return structures[0]


def prepare_structure(structure, profile, *, symprec, angle_tolerance, primitive):
    """Apply MOFChecker's constructor steps in its order: validate, symmetrize, reduce."""
    from pymatgen.core import IStructure, Structure

    if profile.reject_unordered:
        reject_unordered(structure)
    if symprec is not None or angle_tolerance is not None:
        structure = _symmetrized_or_unchanged(structure, symprec, angle_tolerance)
    if primitive:
        structure = structure.get_primitive_structure()
    if isinstance(structure, Structure):
        structure = IStructure.from_sites(structure)
    if profile.corrected_input:
        validate_corrected_structure(structure)
    return structure


def _symmetrized_or_unchanged(structure, symprec, angle_tolerance):
    """MOFChecker swallows only ``TypeError`` from a failed symmetry search."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        return SpacegroupAnalyzer(
            structure, symprec=symprec, angle_tolerance=angle_tolerance
        ).get_symmetrized_structure()
    except TypeError:
        return structure


def reject_unordered(structure) -> None:
    if not structure.is_ordered:
        raise NotImplementedError("Support of unordered structures with partial occupancies is not implemented.")
    for site in structure:
        if site.specie.atomic_radius is None:
            raise NotImplementedError(f"Pymatgen currently does not support this {site.specie} element")


def validate_corrected_structure(structure) -> None:
    """Reject inputs for which corrected diagnostics would fabricate certainty."""
    if len(structure) == 0:
        raise InputValidationError("structure contains no sites")
    _validate_lattice(np.asarray(structure.lattice.matrix, dtype=float))
    coordinates = (np.asarray(structure.frac_coords, dtype=float), np.asarray(structure.cart_coords, dtype=float))
    if not all(np.isfinite(values).all() for values in coordinates):
        raise InputValidationError("site coordinates contain NaN or infinity")
    for index, site in enumerate(structure):
        _validate_site(index, site)


def _validate_lattice(lattice) -> None:
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise InputValidationError("lattice contains non-finite values")
    determinant = float(np.linalg.det(lattice))
    if not np.isfinite(determinant) or abs(determinant) <= 1e-8:
        raise InputValidationError("lattice is singular or has negligible volume")


def _validate_site(index: int, site) -> None:
    if not site.is_ordered or len(site.species) != 1 or abs(float(site.species.num_atoms) - 1.0) > 1e-8:
        raise InputValidationError(f"site {index} has disorder or partial occupancy")
    try:
        atomic_number = int(site.specie.Z)
    except Exception as exc:
        raise InputValidationError(f"site {index} is not a supported chemical element") from exc
    if not 1 <= atomic_number <= 118:
        raise InputValidationError(f"site {index} has invalid atomic number {atomic_number}")
