"""Malformed inputs to the Rust kernels raise ValueError, never PanicException."""

import math

import pytest

from mofchecker_next import _rust

CUBE = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
NAN = math.nan


def eqeq_args(**overrides):
    args = {
        "frac_coords": [[0.1, 0.1, 0.1], [0.2, 0.1, 0.1]],
        "cell_lengths": [10.0, 10.0, 10.0],
        "cell_angles": [90.0, 90.0, 90.0],
        "electronegativity": [5.0, 6.0],
        "hardness": [10.0, 11.0],
        "total_charge": 0.0,
        "lambda": 1.2,
        "eta": 50.0,
        "real_cells": 2,
        "recip_cells": 2,
        "charge_precision": 3,
    }
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "overrides",
    [
        {"hardness": [10.0]},
        {"electronegativity": [5.0, 6.0, 7.0]},
        {"frac_coords": [[0.1, 0.1, NAN], [0.2, 0.1, 0.1]]},
        {"frac_coords": [[0.1, 0.1], [0.2, 0.1]]},
        {"cell_lengths": [10.0, 0.0, 10.0]},
        {"cell_angles": [90.0, 90.0, 200.0]},
        {"eta": math.inf},
        {"real_cells": -1},
        {"recip_cells": 1000},
        {"charge_precision": 400},
        {"frac_coords": [[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]},
    ],
)
def test_eqeq_rejects_malformed_input(overrides):
    with pytest.raises(ValueError):
        _rust.eqeq_charges(**eqeq_args(**overrides))


@pytest.mark.parametrize(
    "args",
    [
        ([[0.0, 0.0, 0.0]], [0, 0], CUBE, [[1.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, 1], CUBE, [[1.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, -1], CUBE, [[1.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, 0], CUBE, [[1.0, 2.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, 0], CUBE, [[NAN]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, NAN, 0.5]], [0, 0], CUBE, [[1.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, 0], [[NAN, 0, 0], [0, 1, 0], [0, 0, 1]], [[1.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, 0], CUBE, [[1.0]], NAN),
        ([[0.0, 0.0, 0.0], [0.5, 0.5]], [0, 0], CUBE, [[1.0]], 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [0, 0], CUBE[:2], [[1.0]], 1.0),
    ],
)
def test_short_contacts_reject_malformed_input(args):
    with pytest.raises(ValueError):
        _rust.find_short_contacts(*args)


@pytest.mark.parametrize("edges", [[(0, 3)], [(-1, 0)], [(0, 1), (1, 7)]])
def test_cycles_reject_out_of_range_edges(edges):
    with pytest.raises(ValueError):
        _rust.bounded_simple_cycles_undirected(3, edges, 8)


def test_cycles_accept_huge_length_bound():
    triangle = [(0, 1), (1, 2), (2, 0)]
    assert _rust.bounded_simple_cycles_undirected(3, triangle, 2**63) == [[0, 1, 2]]


@pytest.mark.parametrize(
    "center, neighbors",
    [([0.0, 0.0, NAN], [[1.0, 0.0, 0.0]] * 4), ([0.0, 0.0, 0.0], [[1.0, math.inf, 0.0]] * 4)],
)
def test_oms_rejects_non_finite_coordinates(center, neighbors):
    with pytest.raises(ValueError):
        _rust.oms_is_open(4, center, neighbors)


@pytest.mark.parametrize("points", [[], [[0.0, 0.0, 0.0], [NAN, 0.0, 0.0]], [[0.0, 0.0]]])
def test_voronoi_rejects_malformed_points(points):
    with pytest.raises(ValueError):
        _rust.voronoi_center_neighbors(points)


def test_voronoi_reports_qhull_failure_as_runtime_error():
    with pytest.raises(RuntimeError):
        _rust.voronoi_center_neighbors([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

