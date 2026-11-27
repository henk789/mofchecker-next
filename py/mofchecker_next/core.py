"""Drop-in replacement for MOFChecker's ``MOFChecker`` class.

The default ``mode="0.9.6"`` reproduces mofchecker 0.9.6 (see
``profiles.V096_DEVIATIONS`` for the documented differences); ``"2.0"`` and the
provisional corrected ``"next"`` profile are selected explicitly.
"""

from __future__ import annotations

import base64
import hashlib
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Sequence

from mofchecker_next import descriptors
from mofchecker_next.checks import coordination, linker_charges, metal_sites, periodic_components
from mofchecker_next.checks.context import StructureContext
from mofchecker_next.checks.graph import build_structure_graph
from mofchecker_next.chemistry import METALS, covalent_radius
from mofchecker_next.loading import (
    InputValidationError,
    prepare_structure,
    read_cif,
    read_structure,
    validate_corrected_structure,
)
from mofchecker_next.profiles import DEFAULT_MODE, MODES, resolve_profile

__all__ = [
    "DEFAULT_DESCRIPTORS", "DEFAULT_MODE", "DESCRIPTORS", "InputValidationError",
    "LEGACY_DEFAULT_DESCRIPTORS", "MODES", "MOFChecker", "NEXT_DEFAULT_DESCRIPTORS",
    "normalize_structure", "validate_corrected_structure",
]

DESCRIPTORS = list(descriptors.REFERENCE_096)
LEGACY_DEFAULT_DESCRIPTORS = descriptors.REFERENCE_096
DEFAULT_DESCRIPTORS = descriptors.MODERN_FULL
NEXT_DEFAULT_DESCRIPTORS = descriptors.NEXT_FULL

_UNSET = object()


def normalize_structure(obj, *, corrected: bool = False):
    """Coerce a pymatgen Structure, ASE Atoms, or CIF path into a Structure."""
    return read_structure(obj, resolve_profile("next" if corrected else "2.0"))


@dataclass(frozen=True)
class CheckView:
    """Read-only stand-in for a MOFChecker 0.9.6 check object."""

    _is_ok: Callable[[], object]
    _flagged: Callable[[], list] | None = None
    _candidates: Callable[[], list] | None = None

    @property
    def is_ok(self):
        return self._is_ok()

    @property
    def flagged_indices(self) -> list:
        if self._flagged is None:
            raise AttributeError("this check does not report indices")
        return self._flagged()

    @property
    def candidate_positions(self) -> list:
        if self._candidates is None:
            raise AttributeError("this check does not report candidate positions")
        return self._candidates()


class MOFChecker:
    """MOFChecker-compatible diagnostics for one structure."""

    def __init__(
        self,
        structure,
        symprec=_UNSET,
        angle_tolerance=_UNSET,
        primitive=_UNSET,
        *,
        mode: str = DEFAULT_MODE,
        metals=None,
        method: str = "vesta",
        distance_scale: float = 1.0,
        clash_scale: float = 1.0,
        name: str | None = None,
        path: str | None = None,
    ):
        """``distance_scale`` scales the bond-graph cutoffs and ``clash_scale`` the
        atomic-overlap cutoffs; both default to ``1.0``, MOFChecker's values."""
        _validate_settings(method, distance_scale, clash_scale)
        self.mode = mode
        self.profile = resolve_profile(mode)
        settings = _construction_settings(self.profile, symprec, angle_tolerance, primitive, primitive_default=True)
        self.structure = prepare_structure(read_structure(structure, self.profile), self.profile, **settings)
        self.metals = METALS if metals is None else frozenset(str(metal) for metal in metals)
        self._method = method
        self._distance_scale = distance_scale
        self._clash_scale = clash_scale
        self._name = name
        self._path = path
        self.charges = None
        self.metal_features = None
        self._context = StructureContext(
            self.structure,
            metals=self.metals,
            species_keying=self.profile.species_keying,
            build_graph=self._build_graph,
        )

    @classmethod
    def from_cif(cls, path, symprec=_UNSET, angle_tolerance=_UNSET, primitive=_UNSET, **kwargs):
        profile = resolve_profile(kwargs.get("mode", DEFAULT_MODE))
        settings = _construction_settings(profile, symprec, angle_tolerance, primitive, primitive_default=False)
        return cls(
            read_cif(path, profile),
            name=Path(path).stem,
            path=os.path.abspath(path),
            **settings,
            **kwargs,
        )

    @classmethod
    def from_file(cls, path, frame: int | None = None, **kwargs):
        """Any supported structure file: CIF (as ``from_cif``), extended XYZ (as
        ``from_ase``; ``frame`` selects one structure of a multi-frame file), or any
        other format pymatgen reads (as MOFChecker 0.9.6's ``_from_file``)."""
        from mofchecker_next.inputs import XyzFrame, is_cif, is_xyz, single_xyz_frame

        if isinstance(path, XyzFrame):
            return cls.from_ase(path.read_atoms(), name=path.name, path=path.source, **kwargs)
        path = Path(path)
        if is_cif(path):
            return cls.from_cif(path, **kwargs)
        if is_xyz(path):
            return cls.from_file(single_xyz_frame(path, frame), **kwargs)
        from mofchecker_next.loading import read_structure_file

        return cls(read_structure_file(path), name=path.stem, path=os.path.abspath(path), **kwargs)

    @classmethod
    def from_ase(cls, atoms, symprec=_UNSET, angle_tolerance=_UNSET, primitive=_UNSET, **kwargs):
        profile = resolve_profile(kwargs.get("mode", DEFAULT_MODE))
        settings = _construction_settings(profile, symprec, angle_tolerance, primitive, primitive_default=False)
        return cls(atoms, **settings, **kwargs)

    @classmethod
    def from_structure(cls, structure, **kwargs):
        return cls(structure, **kwargs)

    def _build_graph(self, structure):
        if self.profile.corrected_input:
            from pymatgen.core import Structure

            structure = Structure.from_sites(structure, to_unit_cell=True)
        return build_structure_graph(structure, self._method, distance_scale=self._distance_scale)

    # -- graph access ------------------------------------------------------
    @property
    def graph(self):
        """The pymatgen ``StructureGraph`` shared by every graph check."""
        return self._context.graph

    @cached_property
    def nx_graph(self):
        from structuregraph_helpers.create import construct_clean_graph

        return construct_clean_graph(self.graph)

    def get_connected_sites(self, site_index: int) -> list:
        return self._context.connected_sites(site_index)

    def get_cn(self, site_index: int) -> int:
        return self._context.coordination_numbers[site_index]

    # -- metadata ----------------------------------------------------------
    @property
    def name(self) -> str | None:
        return self._name

    @property
    def path(self) -> str | None:
        return self._path

    @property
    def formula(self) -> str:
        return self.structure.formula

    @property
    def density(self) -> float:
        return float(self.structure.density)

    @property
    def volume(self) -> float:
        return float(self.structure.volume)

    # -- symmetry ----------------------------------------------------------
    @cached_property
    def _symmetrized(self):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        return SpacegroupAnalyzer(self.structure).get_symmetrized_structure()

    @property
    def spacegroup_symbol(self) -> str:
        return self._symmetrized.spacegroup.int_symbol

    @property
    def spacegroup_number(self) -> int:
        return int(self._symmetrized.spacegroup.int_number)

    @cached_property
    def symmetry_hash(self) -> str:
        """SHA-256 of the sorted Wyckoff-letter set plus the space-group number."""
        letters = tuple(sorted(set(self._symmetrized.wyckoff_letters)))
        digest = hashlib.sha256(repr(letters).encode()).digest()
        return base64.b64encode(digest).decode() + str(self._symmetrized.spacegroup.int_number)

    # -- graph hashes ------------------------------------------------------
    @cached_property
    def _graph_hashes(self):
        from mofchecker_next.checks.graph_hashes import GraphHashes

        return GraphHashes(self.graph)

    @cached_property
    def graph_hash(self) -> str:
        return self._graph_hashes.graph_hash(decorated=True)

    @cached_property
    def undecorated_graph_hash(self) -> str:
        return self._graph_hashes.graph_hash(decorated=False)

    @cached_property
    def scaffold_hash(self) -> str:
        return self._graph_hashes.scaffold_hash(decorated=True)

    @property
    def decorated_scaffold_hash(self) -> str:
        return self.scaffold_hash

    @cached_property
    def undecorated_scaffold_hash(self) -> str:
        return self._graph_hashes.scaffold_hash(decorated=False)

    # -- composition -------------------------------------------------------
    @property
    def c_indices(self) -> list[int]:
        return self._context.indices_of("C")

    @property
    def h_indices(self) -> list[int]:
        return self._context.indices_of("H")

    @property
    def n_indices(self) -> list[int]:
        return self._context.indices_of("N")

    @property
    def metal_indices(self) -> list[int]:
        return self._context.metal_indices

    @property
    def has_carbon(self) -> bool:
        return bool(self.c_indices)

    @property
    def has_hydrogen(self) -> bool:
        return bool(self.h_indices)

    @property
    def has_nitrogen(self) -> bool:
        return bool(self.n_indices)

    @property
    def has_metal(self) -> bool:
        return bool(self.metal_indices)

    @property
    def metal_number(self) -> int:
        """MOFChecker 2.0 convention: metal sites excluding antimony."""
        return len(self.metal_indices) - len(self._context.indices_of("Sb"))

    # -- atomic overlaps ---------------------------------------------------
    @cached_property
    def overlap_diagnostics(self):
        from mofchecker_next.checks.geometry import check_atomic_overlaps

        keys = sorted(set(self._context.species))
        type_of = {key: number for number, key in enumerate(keys)}
        radii = [covalent_radius(key) for key in keys]
        cutoffs = [[min(first, second) for second in radii] for first in radii]
        type_ids = [type_of[key] for key in self._context.species]
        return check_atomic_overlaps(self.structure, type_ids, cutoffs, scale=self._clash_scale)

    def get_overlapping_indices(self) -> list[int]:
        return sorted({atom.index for diagnostic in self.overlap_diagnostics for atom in diagnostic.atoms})

    @property
    def has_atomic_overlaps(self) -> bool:
        return bool(self.get_overlapping_indices())

    # -- coordination ------------------------------------------------------
    @cached_property
    def overvalent_c_indices(self) -> list[int]:
        excluded = frozenset() if not self.profile.overcoordinated_carbon_excludes_boron else frozenset({"B"})
        return coordination.overcoordinated(self._context, "C", excluded)

    @cached_property
    def overcoordinated_n_indices(self) -> list[int]:
        return coordination.overcoordinated(self._context, "N")

    @cached_property
    def overvalent_h_indices(self) -> list[int]:
        return coordination.overcoordinated_hydrogen(self._context)

    @cached_property
    def _undercoordinated_carbon(self) -> tuple[list[int], list | None]:
        if self.profile.undercoordination_rules == "0.9.6":
            return coordination.undercoordinated_carbon_v096(self._context)
        indices = coordination.undercoordinated_carbon_v2(
            self._context, use_connected_site_vectors=self.profile.corrected_carbon_images,
        )
        return indices, None

    @cached_property
    def _undercoordinated_nitrogen(self) -> tuple[list[int], list | None]:
        if self.profile.undercoordination_rules == "0.9.6":
            return coordination.undercoordinated_nitrogen_v096(self._context)
        return coordination.undercoordinated_nitrogen_v2(self._context), None

    @property
    def undercoordinated_c_indices(self) -> list[int]:
        return self._undercoordinated_carbon[0]

    @property
    def undercoordinated_n_indices(self) -> list[int]:
        return self._undercoordinated_nitrogen[0]

    @property
    def undercoordinated_c_candidate_positions(self) -> list:
        return _candidates_or_raise(self._undercoordinated_carbon[1], self.mode)

    @property
    def undercoordinated_n_candidate_positions(self) -> list:
        return _candidates_or_raise(self._undercoordinated_nitrogen[1], self.mode)

    @cached_property
    def undercoordinated_rare_earth_indices(self) -> list[int]:
        return coordination.undercoordinated_rare_earth(
            self._context, include_sc_y=self.profile.rare_earth_includes_sc_y,
        )

    @cached_property
    def undercoordinated_alkali_alkaline_indices(self) -> list[int]:
        return coordination.undercoordinated_alkali_alkaline(self._context)

    @property
    def has_overcoordinated_c(self) -> bool:
        return bool(self.overvalent_c_indices)

    @property
    def has_overcoordinated_n(self) -> bool:
        return bool(self.overcoordinated_n_indices)

    @property
    def has_overcoordinated_h(self) -> bool:
        return bool(self.overvalent_h_indices)

    has_overvalent_c = has_overcoordinated_c
    has_overvalent_n = has_overcoordinated_n
    has_overvalent_h = has_overcoordinated_h

    @property
    def has_undercoordinated_c(self) -> bool:
        return bool(self.undercoordinated_c_indices)

    @property
    def has_undercoordinated_n(self) -> bool:
        return bool(self.undercoordinated_n_indices)

    @property
    def has_undercoordinated_rare_earth(self) -> bool:
        return bool(self.undercoordinated_rare_earth_indices)

    @property
    def has_undercoordinated_alkali_alkaline(self) -> bool:
        return bool(self.undercoordinated_alkali_alkaline_indices)

    # -- components and dimensionality ------------------------------------
    @cached_property
    def floating_solvent_indices(self) -> list[list[int]]:
        """Every finite (non-periodic) connected component, as site-index lists."""
        return periodic_components.finite_components(self.graph, self.profile.component_algorithm)

    @property
    def stray_atom_indices(self) -> list[list[int]]:
        if self.profile.stray_atoms_are_lone_molecules:
            return []
        return [component for component in self.floating_solvent_indices if len(component) == 1]

    @property
    def lone_molecule_indices(self) -> list[list[int]]:
        minimum_size = 1 if self.profile.stray_atoms_are_lone_molecules else 2
        return [component for component in self.floating_solvent_indices if len(component) >= minimum_size]

    @property
    def has_stray_atom(self) -> bool:
        return bool(self.stray_atom_indices)

    @property
    def has_lone_molecule(self) -> bool:
        return bool(self.lone_molecule_indices)

    @cached_property
    def has_3d_connected_graph(self) -> bool:
        return periodic_components.is_3d_connected(self.graph)

    # -- metal sites -------------------------------------------------------
    @cached_property
    def suspicious_terminal_oxo_indices(self) -> list[int]:
        return metal_sites.suspicious_terminal_oxo(self._context)

    @property
    def suspicicious_terminal_oxo_indices(self) -> list[int]:
        return self.suspicious_terminal_oxo_indices

    @property
    def has_suspicious_terminal_oxo(self) -> bool:
        return bool(self.suspicious_terminal_oxo_indices)

    has_suspicicious_terminal_oxo = has_suspicious_terminal_oxo

    @cached_property
    def geometrically_exposed_metal_indices(self) -> list[int]:
        return metal_sites.geometrically_exposed_metals(self._context)

    @property
    def has_geometrically_exposed_metal(self) -> bool:
        return bool(self.geometrically_exposed_metal_indices)

    @cached_property
    def oms_indices(self) -> list[int]:
        return metal_sites.open_metal_sites(self._context, requires_metal=self.profile.oms_requires_metal)

    @property
    def has_oms(self) -> bool:
        return bool(self.oms_indices)

    # -- linker charges (MOFChecker 2.0 heuristics) -----------------------
    @cached_property
    def _nonmetal_cycles(self) -> list[list[int]]:
        return linker_charges.nonmetal_cycles(self._context)

    @property
    def possible_charged_fused_ring(self) -> bool:
        return bool(linker_charges.fused_ring_indices(self._context, self._nonmetal_cycles))

    @property
    def positive_charge_from_linkers(self) -> int:
        return len(linker_charges.positive_charge_indices(self._context, self._nonmetal_cycles))

    @property
    def negative_charge_from_linkers(self) -> int:
        return len(linker_charges.negative_charge_indices(self._context, self._nonmetal_cycles))

    # -- EQeq charges ------------------------------------------------------
    @cached_property
    def eqeq_charges(self) -> tuple[float, ...]:
        from mofchecker_next.eqeq import compute_charges

        charges = tuple(float(charge) for charge in compute_charges(
            self.structure,
            total_charge=self.eqeq_expected_total_charge,
            reference_cif_labels=self.profile.eqeq_reference_labels,
        ))
        if self.profile.total_charge is not None:
            _require_charge_sum(charges, self.profile.total_charge, self.profile.eqeq_charge_sum_tolerance)
        return charges

    @property
    def eqeq_expected_total_charge(self) -> float:
        return 0.0 if self.profile.total_charge is None else self.profile.total_charge

    @property
    def eqeq_charge_threshold(self) -> float:
        return self.profile.eqeq_threshold

    @property
    def max_abs_eqeq_charge(self) -> float:
        return max((abs(charge) for charge in self.eqeq_charges), default=0.0)

    @property
    def eqeq_charge_sum(self) -> float:
        return sum(self.eqeq_charges)

    @property
    def eqeq_charge_residual(self) -> float:
        return abs(self.eqeq_charge_sum - self.eqeq_expected_total_charge)

    @property
    def high_charge_indices(self) -> list[int]:
        return [index for index, charge in enumerate(self.eqeq_charges) if abs(charge) > self.eqeq_charge_threshold]

    @property
    def has_high_charges(self) -> bool:
        return self.max_abs_eqeq_charge > self.eqeq_charge_threshold

    # -- not implemented ---------------------------------------------------
    @property
    def is_porous(self):
        """``None``, as MOFChecker reports when Zeo++ is unavailable."""
        return None

    @property
    def adding_hydrogen(self):
        raise NotImplementedError("Hydrogen addition (healing) is not implemented; use MOFChecker.")

    @property
    def adding_linker(self):
        raise NotImplementedError("Linker addition (healing) is not implemented; use MOFChecker.")

    # -- 0.9.6 check registry ---------------------------------------------
    @cached_property
    def checks(self) -> dict[str, CheckView]:
        def no_problem(flagged):
            return lambda: not flagged()

        def presence(indices):
            return lambda: bool(indices())

        return {
            "has_c": CheckView(presence(lambda: self.c_indices)),
            "has_h": CheckView(presence(lambda: self.h_indices)),
            "has_metal": CheckView(presence(lambda: self.metal_indices)),
            "has_nitrogen": CheckView(presence(lambda: self.n_indices)),
            "no_atomic_overlaps": _problem_view(self.get_overlapping_indices),
            "no_undercoordinated_carbon": _problem_view(
                lambda: self.undercoordinated_c_indices, lambda: self.undercoordinated_c_candidate_positions,
            ),
            "no_overcoordinated_carbon": _problem_view(lambda: self.overvalent_c_indices),
            "no_overcoordinated_hydrogen": _problem_view(lambda: self.overvalent_h_indices),
            "no_overcoordinated_nitrogen": _problem_view(lambda: self.overcoordinated_n_indices),
            "no_undercoordinated_nitrogen": _problem_view(
                lambda: self.undercoordinated_n_indices, lambda: self.undercoordinated_n_candidate_positions,
            ),
            "no_undercoordinated_rare_earth": _problem_view(lambda: self.undercoordinated_rare_earth_indices),
            "no_undercoordinated_alkali_alkaline": _problem_view(
                lambda: self.undercoordinated_alkali_alkaline_indices,
            ),
            "no_geometrically_exposed_metal": _problem_view(lambda: self.geometrically_exposed_metal_indices),
            "no_floating_molecule": _problem_view(lambda: self.lone_molecule_indices),
            "no_high_charges": CheckView(no_problem(lambda: self.has_high_charges)),
            "is_porous": CheckView(lambda: self.is_porous),
            "no_oms": _problem_view(lambda: self.oms_indices),
            "no_false_terminal_oxo": _problem_view(lambda: self.suspicious_terminal_oxo_indices),
            "has_3d_connected_graph": CheckView(lambda: self.has_3d_connected_graph),
        }

    def get_mof_descriptors(self, descriptors: Sequence[str] | None = None) -> OrderedDict:
        """Descriptor name -> value, defaulting to the profile's full descriptor set."""
        names = self.profile.full_descriptors if descriptors is None else descriptors
        return OrderedDict((name, getattr(self, name)) for name in names)


def _problem_view(flagged, candidates=None) -> CheckView:
    return CheckView(lambda: not flagged(), flagged, candidates)


def _candidates_or_raise(candidates, mode: str) -> list:
    if candidates is None:
        raise AttributeError(f"candidate positions are only reported by mode='0.9.6', not {mode!r}")
    return candidates


def _require_charge_sum(charges, expected: float, tolerance: float) -> None:
    residual = abs(sum(charges) - expected)
    if not residual <= tolerance:
        raise ValueError(
            f"EQeq charge sum {sum(charges):.12g} differs from requested {expected:.12g} by more than {tolerance:g}"
        )


def _construction_settings(profile, symprec, angle_tolerance, primitive, *, primitive_default: bool) -> dict:
    """MOFChecker's constructor defaults for reference profiles; no preprocessing otherwise."""
    if profile.reference_loading:
        defaults = {"symprec": 0.5, "angle_tolerance": 5, "primitive": primitive_default}
    else:
        defaults = {"symprec": None, "angle_tolerance": None, "primitive": False}
    given = {"symprec": symprec, "angle_tolerance": angle_tolerance, "primitive": primitive}
    return {key: defaults[key] if value is _UNSET else value for key, value in given.items()}


def _validate_settings(method, distance_scale, clash_scale) -> None:
    if not isinstance(method, str) or not method:
        raise ValueError("method must be a non-empty string")
    for label, value in (("distance_scale", distance_scale), ("clash_scale", clash_scale)):
        if not isinstance(value, (int, float)) or not 0 < float(value) < float("inf"):
            raise ValueError(f"{label} must be finite and positive")
