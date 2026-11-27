from __future__ import annotations

from dataclasses import asdict
from typing import Mapping, Sequence

import numpy as np

from mofchecker_next.diagnostics import AtomRef, Diagnostic


def build_overlap_cutoff_matrix(
    atomic_numbers: Sequence[int],
    radii_by_atomic_number: Mapping[int, float],
    default_radius: float | None = None,
) -> list[list[float]]:
    """Build an overlap cutoff matrix from caller-supplied covalent radii.

    MOFChecker 2.0 uses ``min(covalent_radius_i, covalent_radius_j)`` for its
    atomic-overlap criterion. This helper implements only that matrix operation;
    it does not infer radii and keeps chemistry data on the Python side.
    """
    atomic_numbers = [int(number) for number in atomic_numbers]
    if not atomic_numbers:
        return []

    size = max(atomic_numbers) + 1
    matrix = [[0.0 for _ in range(size)] for _ in range(size)]
    radii = {}
    for atomic_number in set(atomic_numbers):
        if atomic_number in radii_by_atomic_number:
            radii[atomic_number] = float(radii_by_atomic_number[atomic_number])
        elif default_radius is not None:
            radii[atomic_number] = float(default_radius)
        else:
            raise KeyError(f"Missing covalent radius for atomic number {atomic_number}")

    for zi, ri in radii.items():
        for zj, rj in radii.items():
            matrix[zi][zj] = min(ri, rj)
    return matrix


def structure_to_arrays(structure):
    """Overlap-kernel inputs: LLL-basis fractional coordinates, atomic numbers,
    and the LLL lattice matrix.

    pymatgen's ``Structure.distance_matrix`` (which MOFChecker 0.9.6 uses)
    searches the 27 images around coordinates wrapped in the LLL-reduced basis;
    in a skewed cell the unreduced basis can hide the shortest image.
    """
    lattice = structure.lattice
    lll_frac_coords = np.asarray(lattice.get_lll_frac_coords(structure.frac_coords), dtype=float).tolist()
    atomic_numbers = [int(site.specie.Z) for site in structure]
    lll_matrix = np.asarray(lattice.lll_matrix, dtype=float).tolist()
    return lll_frac_coords, atomic_numbers, lll_matrix


def check_atomic_overlaps(structure, type_ids, cutoff_matrix, scale: float = 1.0) -> list[Diagnostic]:
    """Diagnostics for pairs closer than ``cutoff_matrix[type_i][type_j] * scale``.

    ``type_ids`` assigns each site a row of ``cutoff_matrix``; distances are
    pymatgen's minimum-image distances.
    """
    from mofchecker_next._rust import find_short_contacts

    lll_frac_coords, _, lll_matrix = structure_to_arrays(structure)
    type_ids = [int(type_id) for type_id in type_ids]
    contacts = find_short_contacts(lll_frac_coords, type_ids, lll_matrix, cutoff_matrix, scale)
    lll_mapping = np.asarray(structure.lattice.lll_mapping, dtype=float)
    diagnostics = []
    for contact in contacts:
        image = tuple(int(round(v)) for v in np.asarray(contact["image_j"]) @ lll_mapping)
        diagnostics.append(
            Diagnostic(
                check="atomic_overlap",
                severity="error",
                message="Unphysically short interatomic distance",
                atoms=[
                    AtomRef(index=int(contact["i"]), image=(0, 0, 0)),
                    AtomRef(index=int(contact["j"]), image=image),
                ],
                values={
                    "distance_angstrom": float(contact["distance"]),
                    "cutoff_angstrom": float(contact["cutoff"]),
                },
            )
        )
    return diagnostics


def diagnostics_to_dicts(diagnostics: Sequence[Diagnostic]) -> list[dict]:
    return [asdict(diagnostic) for diagnostic in diagnostics]


def overcoordinated_hydrogen_indices(structure, vdw_h_radius: float) -> list[int]:
    """Match MOFChecker 2.0's H overcoordination neighbor-count rule.

    MOFChecker 2.0 flags hydrogen atoms with more than one pymatgen neighbor
    within the van-der-Waals radius of H. The radius is supplied by the caller.
    """
    flagged = []
    for index, site in enumerate(structure):
        if int(site.specie.Z) != 1:
            continue
        if len(structure.get_neighbors(site, float(vdw_h_radius))) > 1:
            flagged.append(index)
    return flagged


def check_overcoordinated_hydrogen(structure, vdw_h_radius: float) -> list[Diagnostic]:
    diagnostics = []
    for index in overcoordinated_hydrogen_indices(structure, vdw_h_radius):
        diagnostics.append(
            Diagnostic(
                check="overcoordinated_hydrogen",
                severity="error",
                message="Hydrogen has more than one neighbor within the H van-der-Waals radius",
                atoms=[AtomRef(index=index)],
                values={"neighbor_cutoff_angstrom": float(vdw_h_radius)},
            )
        )
    return diagnostics
