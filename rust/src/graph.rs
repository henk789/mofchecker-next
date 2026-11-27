//! Bounded simple-cycle enumeration on undirected graphs.

/// Upper bound on returned cycles, also applied when the caller asks for no
/// limit: dense degenerate graphs (e.g. overlapping atoms) have exponentially
/// many short cycles and would otherwise exhaust memory.
pub const HARD_MAX_CYCLES: usize = 1_000_000;

#[derive(Debug, PartialEq)]
pub enum CycleError {
    EdgeOutOfBounds { a: usize, b: usize, n_atoms: usize },
    TooManyCycles { max_cycles: usize },
}

impl std::fmt::Display for CycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EdgeOutOfBounds { a, b, n_atoms } => {
                write!(f, "edge ({a}, {b}) out of bounds for {n_atoms} atoms")
            }
            Self::TooManyCycles { max_cycles } => write!(f, "cycle count exceeded max_cycles={max_cycles}"),
        }
    }
}

/// Sorted, deduplicated neighbour lists without self-loops. Only nodes that
/// occur in an edge get storage, so `n_atoms` bounds validation, not memory.
fn adjacency(n_atoms: usize, edges: &[(usize, usize)]) -> Result<Vec<Vec<usize>>, CycleError> {
    if let Some(&(a, b)) = edges.iter().find(|&&(a, b)| a >= n_atoms || b >= n_atoms) {
        return Err(CycleError::EdgeOutOfBounds { a, b, n_atoms });
    }
    let node_count = edges.iter().map(|&(a, b)| a.max(b) + 1).max().unwrap_or(0);
    let mut adjacency = vec![Vec::new(); node_count];
    for &(a, b) in edges.iter().filter(|&&(a, b)| a != b) {
        adjacency[a].push(b);
        adjacency[b].push(a);
    }
    for neighbors in &mut adjacency {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    Ok(adjacency)
}

/// Enumerate all simple cycles with at most `length_bound` nodes. Each cycle
/// starts at its smallest node and is reported in one orientation. Fails once
/// more than `max_cycles` cycles exist (0 means [`HARD_MAX_CYCLES`]).
pub fn bounded_simple_cycles_undirected(
    n_atoms: usize,
    edges: &[(usize, usize)],
    length_bound: usize,
    max_cycles: usize,
) -> Result<Vec<Vec<usize>>, CycleError> {
    let adjacency = adjacency(n_atoms, edges)?;
    let limit = if max_cycles == 0 { HARD_MAX_CYCLES } else { max_cycles.min(HARD_MAX_CYCLES) };
    let mut search = CycleSearch {
        adjacency: &adjacency,
        length_bound: length_bound.min(adjacency.len()),
        limit,
        on_path: vec![false; adjacency.len()],
        cycles: Vec::new(),
    };
    if search.length_bound >= 3 {
        for start in (0..adjacency.len()).filter(|&start| adjacency[start].len() >= 2) {
            search.search_from(start)?;
        }
    }
    Ok(search.cycles)
}

struct CycleSearch<'a> {
    adjacency: &'a [Vec<usize>],
    length_bound: usize,
    limit: usize,
    on_path: Vec<bool>,
    cycles: Vec<Vec<usize>>,
}

impl CycleSearch<'_> {
    /// Depth-first search over paths that start at `start` and only visit
    /// larger nodes. `frames[d]` is the next neighbour index to try for
    /// `path[d]`.
    fn search_from(&mut self, start: usize) -> Result<(), CycleError> {
        let mut path = vec![start];
        let mut frames = vec![0usize];
        self.on_path[start] = true;
        while let Some(&current) = path.last() {
            let depth = path.len() - 1;
            let Some(&next) = self.adjacency[current].get(frames[depth]) else {
                self.on_path[current] = false;
                path.pop();
                frames.pop();
                continue;
            };
            frames[depth] += 1;
            if next == start {
                self.record_cycle(&path)?;
            } else if self.can_extend(start, next, path.len()) {
                self.on_path[next] = true;
                path.push(next);
                frames.push(0);
            }
        }
        Ok(())
    }

    fn can_extend(&self, start: usize, next: usize, path_len: usize) -> bool {
        next > start && !self.on_path[next] && path_len < self.length_bound
    }

    /// Closing edge back to `start`; the orientation filter keeps one of the
    /// two traversal directions of each cycle.
    fn record_cycle(&mut self, path: &[usize]) -> Result<(), CycleError> {
        if path.len() >= 3 && path[1] < path[path.len() - 1] {
            self.cycles.push(path.to_vec());
            if self.cycles.len() > self.limit {
                return Err(CycleError::TooManyCycles { max_cycles: self.limit });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{bounded_simple_cycles_undirected, CycleError};

    #[test]
    fn bounded_cycles_are_unique() {
        let cycles =
            bounded_simple_cycles_undirected(4, &[(0, 1), (1, 2), (2, 0), (0, 3), (3, 2)], 4, 0).unwrap();
        assert_eq!(cycles, vec![vec![0, 1, 2], vec![0, 1, 2, 3], vec![0, 2, 3]]);
    }

    #[test]
    fn length_bound_limits_cycle_size() {
        let cycles =
            bounded_simple_cycles_undirected(4, &[(0, 1), (1, 2), (2, 0), (0, 3), (3, 2)], 3, 0).unwrap();
        assert_eq!(cycles, vec![vec![0, 1, 2], vec![0, 2, 3]]);
    }

    #[test]
    fn cycle_cap_truncates() {
        let k4 = &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        assert_eq!(
            bounded_simple_cycles_undirected(4, k4, 4, 3),
            Err(CycleError::TooManyCycles { max_cycles: 3 })
        );
        assert_eq!(bounded_simple_cycles_undirected(4, k4, 4, 0).unwrap().len(), 7);
    }

    #[test]
    fn out_of_bounds_edge_is_an_error() {
        assert!(matches!(
            bounded_simple_cycles_undirected(2, &[(0, 2)], 4, 0),
            Err(CycleError::EdgeOutOfBounds { .. })
        ));
    }

    #[test]
    fn long_ring_is_reported_once() {
        let n = 2_000;
        let mut edges: Vec<(usize, usize)> = (0..n - 1).map(|i| (i, i + 1)).collect();
        edges.push((n - 1, 0));
        let cycles = bounded_simple_cycles_undirected(n, &edges, usize::MAX, 0).unwrap();
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].len(), n);
    }
}
