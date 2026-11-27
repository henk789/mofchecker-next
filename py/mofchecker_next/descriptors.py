"""Descriptor name sets.

``*_FULL`` sets are what ``MOFChecker.get_mof_descriptors()`` returns by default;
``*_BATCH`` sets are the cheaper validation-only defaults of the batch API.
"""

from __future__ import annotations

REFERENCE_096 = (
    "name", "graph_hash", "undecorated_graph_hash", "decorated_scaffold_hash",
    "undecorated_scaffold_hash", "symmetry_hash", "formula", "path", "density",
    "has_carbon", "has_hydrogen", "has_atomic_overlaps", "has_overcoordinated_c",
    "has_overcoordinated_n", "has_overcoordinated_h", "has_undercoordinated_c",
    "has_undercoordinated_n", "has_undercoordinated_rare_earth", "has_metal",
    "has_lone_molecule", "has_high_charges", "is_porous",
    "has_suspicicious_terminal_oxo", "has_undercoordinated_alkali_alkaline",
    "has_geometrically_exposed_metal", "has_3d_connected_graph",
)

LEGACY_BATCH = (
    "has_carbon", "has_hydrogen", "has_metal", "has_atomic_overlaps",
    "has_overcoordinated_c", "has_overcoordinated_n", "has_overcoordinated_h",
    "has_undercoordinated_c", "has_undercoordinated_n",
    "has_undercoordinated_rare_earth", "has_undercoordinated_alkali_alkaline",
    "has_lone_molecule", "has_3d_connected_graph", "has_suspicious_terminal_oxo",
    "has_geometrically_exposed_metal", "has_high_charges",
)

MODERN_BATCH = (
    "has_carbon", "has_hydrogen", "has_nitrogen", "has_metal", "metal_number",
    "has_atomic_overlaps", "has_overcoordinated_c", "has_overcoordinated_n",
    "has_overcoordinated_h", "has_undercoordinated_c", "has_undercoordinated_n",
    "has_undercoordinated_rare_earth", "has_undercoordinated_alkali_alkaline",
    "has_stray_atom", "has_lone_molecule", "has_3d_connected_graph",
    "has_suspicious_terminal_oxo", "has_geometrically_exposed_metal",
    "possible_charged_fused_ring", "positive_charge_from_linkers",
    "negative_charge_from_linkers", "has_oms", "has_high_charges",
)

MODERN_FULL = (
    "name", "formula", "density", "spacegroup_symbol", "spacegroup_number",
    "graph_hash", "undecorated_graph_hash", "scaffold_hash",
    "undecorated_scaffold_hash", "symmetry_hash",
    "has_carbon", "has_hydrogen", "has_nitrogen", "has_metal", "metal_number",
    "has_atomic_overlaps", "has_overcoordinated_c", "has_overcoordinated_n",
    "has_overcoordinated_h", "has_undercoordinated_c", "has_undercoordinated_n",
    "has_undercoordinated_rare_earth", "has_undercoordinated_alkali_alkaline",
    "has_stray_atom", "has_lone_molecule", "has_3d_connected_graph",
    "has_suspicious_terminal_oxo", "has_geometrically_exposed_metal",
    "possible_charged_fused_ring", "positive_charge_from_linkers",
    "negative_charge_from_linkers", "has_high_charges", "has_oms", "is_porous",
)

EQEQ_METRICS = (
    "max_abs_eqeq_charge", "eqeq_charge_sum", "eqeq_expected_total_charge",
    "eqeq_charge_residual", "eqeq_charge_threshold",
)

NEXT_BATCH = MODERN_BATCH + EQEQ_METRICS
NEXT_FULL = MODERN_FULL + EQEQ_METRICS
