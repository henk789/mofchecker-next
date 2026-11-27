#!/usr/bin/env python3
"""Check the fast rewrites against the pymatgen / structuregraph_helpers code they replace.

    python scripts/validate_ports.py --cif_dir QMOF --check graph components neighbors \
        --sample 3000 --workers 56

Structures are loaded as ``MOFChecker.from_cif`` does (0.9.6 defaults). Each check
compares exact outputs, including order and float bits:

* ``graph``: ``checks.graph.build_structure_graph`` vs ``get_structure_graph``
  (node and edge order, keys, edge data), also on ``Structure.from_file`` input;
* ``components``: the supercell emulation vs ``get_subgraphs_as_molecules``;
* ``neighbors``: ``checks.context.connected_sites`` vs ``get_connected_sites`` for
  every site.

Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import random
import sys
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path


def _graph_signature(graph):
    edges = [(u, v, k, tuple(sorted(d.items()))) for u, v, k, d in graph.graph.edges(keys=True, data=True)]
    return list(graph.graph.nodes(data=True)), edges, dict(graph.graph.graph)


def check_graph(path: Path, checker) -> str:
    from pymatgen.core import Structure
    from structuregraph_helpers.create import get_structure_graph

    from mofchecker_next.checks.graph import build_structure_graph

    for structure in (checker.structure, Structure.from_file(str(path))):
        if _graph_signature(build_structure_graph(structure)) != _graph_signature(get_structure_graph(structure, "vesta")):
            return "mismatch"
    return "match"


def check_components(path: Path, checker) -> str:
    from mofchecker_next.checks import periodic_components as components

    try:
        ours = components._emulated_supercell_components(checker.graph)
    except components._NeedsReference:
        return "reference_fallback"
    reference = components.reference_supercell_components(checker.graph)
    return "match" if [sorted(m) for m in ours] == [sorted(m) for m in reference] else "mismatch"


def _neighbor_key(sites):
    return [
        (site.index, site.jimage, float(site.dist).hex(), site.weight, str(site.site.specie),
         tuple(float(value).hex() for value in site.site.coords))
        for site in sites
    ]


def check_neighbors(path: Path, checker) -> str:
    from mofchecker_next.checks.context import connected_sites

    graph = checker.graph
    for index in range(len(graph)):
        if _neighbor_key(connected_sites(graph, index)) != _neighbor_key(graph.get_connected_sites(index)):
            return "mismatch"
    return "match"


CHECKS = {"graph": check_graph, "components": check_components, "neighbors": check_neighbors}


def run(task):
    path, checks = task
    warnings.simplefilter("ignore")
    from mofchecker_next import MOFChecker

    try:
        checker = MOFChecker.from_cif(str(path))
    except Exception as exc:  # noqa: BLE001 - inputs the reference also rejects
        return path.stem, {"load": f"error: {type(exc).__name__}"}
    return path.stem, {name: CHECKS[name](path, checker) for name in checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cif_dir", type=Path, required=True)
    parser.add_argument("--check", nargs="+", choices=tuple(CHECKS), default=list(CHECKS))
    parser.add_argument("--sample", type=int, help="random subset size (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    paths = sorted(args.cif_dir.glob("*.cif"))
    if args.sample:
        paths = sorted(random.Random(args.seed).sample(paths, min(args.sample, len(paths))))
    with Pool(args.workers) as pool:
        rows = pool.map(run, [(path, args.check) for path in paths], chunksize=2)
    mismatches = []
    for name in args.check:
        counts = Counter(outcome.get(name, "not run") for _, outcome in rows)
        print(f"{name}: {dict(counts)}")
        mismatches += [structure_id for structure_id, outcome in rows if outcome.get(name) == "mismatch"]
    if mismatches:
        print("mismatches:", sorted(set(mismatches))[:50])
        sys.exit(1)


if __name__ == "__main__":
    main()
