"""MOFChecker's Weisfeiler-Lehman graph and scaffold hashes, computed once per structure.

Equivalent to ``structuregraph_helpers.hash.{decorated,undecorated}_{graph,scaffold}_hash``
with ``lqg=False``. The reference hashes ``construct_clean_graph``: the simple
undirected bond graph over the sites that have a bond, labelled by ``str(specie)``
(or by degree when undecorated, a self-loop counting twice). The scaffold keeps the
largest component left after deleting every bridge (the first one on ties), then
hashes the bonds among its sites. The reference rebuilds and deep-copies the
pymatgen graph for every hash; here the simple graph is built once.
"""

from __future__ import annotations

from collections import Counter
from hashlib import blake2b

WL_ITERATIONS = 6
DIGEST_SIZE = 16


class GraphHashes:
    def __init__(self, structure_graph):
        self._bonds = list(dict.fromkeys((int(u), int(v)) for u, v in structure_graph.graph.edges()))
        self._n_sites = len(structure_graph)
        self._species = [str(site.specie) for site in structure_graph.structure]
        self._scaffold_bonds: list[tuple[int, int]] | None = None

    def graph_hash(self, decorated: bool) -> str:
        return _wl_hash(self._bonds, self._species if decorated else None)

    def scaffold_hash(self, decorated: bool) -> str:
        if self._scaffold_bonds is None:
            self._scaffold_bonds = _scaffold_bonds(self._bonds, self._n_sites)
        return _wl_hash(self._scaffold_bonds, self._species if decorated else None)


def _scaffold_bonds(bonds, n_sites: int) -> list[tuple[int, int]]:
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(n_sites))
    graph.add_edges_from(bonds)
    graph.remove_edges_from(list(nx.bridges(graph)))
    components = list(nx.connected_components(graph))
    sizes = [len(component) for component in components]
    kept = components[sizes.index(max(sizes))]
    return [(u, v) for u, v in bonds if u in kept and v in kept]


def _wl_hash(bonds, species: list[str] | None) -> str:
    neighbors: dict[int, list[int]] = {}
    for u, v in bonds:
        neighbors.setdefault(u, [])
        neighbors.setdefault(v, [])
        if v not in neighbors[u]:
            neighbors[u].append(v)
            if u != v:
                neighbors[v].append(u)
    if species is None:
        labels = {node: str(len(adjacent) + adjacent.count(node)) for node, adjacent in neighbors.items()}
    else:
        labels = {node: species[node] for node in neighbors}
    histogram: list[tuple[str, int]] = []
    for _ in range(WL_ITERATIONS):
        labels = {
            node: _hash_label(labels[node] + "".join(sorted(labels[other] for other in adjacent)))
            for node, adjacent in neighbors.items()
        }
        histogram.extend(sorted(Counter(labels.values()).items(), key=lambda item: item[0]))
    return _hash_label(str(tuple(histogram)))


def _hash_label(label: str) -> str:
    return blake2b(label.encode("ascii"), digest_size=DIGEST_SIZE).hexdigest()
