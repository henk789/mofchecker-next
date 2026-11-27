//! Open-metal-site verdict from pymatgen's local structure order parameters.
//!
//! Ports the parts of `LocalStructOrderParams.get_order_parameters` that
//! MOFChecker's `MOFOMS` uses, with the per-coordination-number weights of its
//! `OP_DEF` table. Values match the previous implementation bit for bit.

use std::f64::consts::PI;

use crate::vec3::{add, dot, norm, scale, sub, Vec3};

const EPS: f64 = 1e-12;
const INV_PI: f64 = 1.0 / PI;

#[derive(Clone, Copy)]
struct Params {
    ta: f64,
    igw_ta: f64,
    min_spp: f64,
    igw_spp: f64,
    igw_ep: f64,
    w_spp: f64,
    fac_aa: f64,
    exp_cos_aa: f64,
}

const DEFAULT_PARAMS: Params = Params {
    ta: 0.0,
    igw_ta: 0.0,
    min_spp: 0.0,
    igw_spp: 0.0,
    igw_ep: 0.0,
    w_spp: 1.0,
    fac_aa: 1.0,
    exp_cos_aa: 2.0,
};

/// Angle-based order parameters, named after pymatgen's OP types.
#[derive(Clone, Copy)]
enum Geometry {
    SquarePlanar,
    SeeSawRect,
    Tetrahedral,
    TrigonalPyramidal,
    PentagonalPlanar,
    SquarePyramidal,
    TrigonalBipyramidal,
    PentagonalPyramidal,
    Octahedral,
    HexagonalPyramidal,
    PentagonalBipyramidal,
    HexagonalBipyramidal,
}

impl Geometry {
    fn params(self) -> Params {
        let defaults = DEFAULT_PARAMS;
        match self {
            Self::SquarePlanar => Params { min_spp: 2.792526803190927, igw_spp: 15.0, igw_ep: 18.0, ..defaults },
            Self::SeeSawRect => {
                Params { min_spp: 2.356194490192345, igw_spp: 11.5, igw_ep: 27.0, fac_aa: 2.0, ..defaults }
            }
            Self::Tetrahedral => Params { ta: 0.6081734479693927, igw_ta: 15.0, fac_aa: 1.5, ..defaults },
            Self::TrigonalPyramidal => Params { igw_ep: 15.5, fac_aa: 1.5, ..defaults },
            Self::PentagonalPlanar => Params { ta: 0.6, igw_ta: 18.0, ..defaults },
            Self::SquarePyramidal => Params { igw_ep: 14.9, fac_aa: 2.0, ..defaults },
            Self::TrigonalBipyramidal => {
                Params { min_spp: 2.356194490192345, igw_spp: 12.0, igw_ep: 16.6, fac_aa: 1.5, ..defaults }
            }
            Self::PentagonalPyramidal => Params { igw_ep: 13.8, fac_aa: 2.5, ..defaults },
            Self::Octahedral => {
                Params { min_spp: 2.792526803190927, igw_spp: 15.0, igw_ep: 18.0, w_spp: 3.0, fac_aa: 2.0, ..defaults }
            }
            Self::HexagonalPyramidal => Params { igw_ep: 12.5, fac_aa: 3.0, ..defaults },
            Self::PentagonalBipyramidal => {
                Params { min_spp: 2.356194490192345, igw_spp: 12.5, igw_ep: 14.75, fac_aa: 2.5, ..defaults }
            }
            Self::HexagonalBipyramidal => {
                Params { min_spp: 2.356194490192345, igw_spp: 14.1, igw_ep: 13.6, fac_aa: 3.0, ..defaults }
            }
        }
    }

    /// pymatgen averages these over all neighbour pairs; the others take the
    /// best single pair.
    fn averages_over_pairs(self) -> bool {
        matches!(self, Self::Tetrahedral | Self::SquarePlanar | Self::Octahedral | Self::PentagonalPlanar)
    }
}

/// Angle between unit vectors; the dot product is clamped against rounding.
fn angle_between_units(a: Vec3, b: Vec3) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos()
}

fn gaussian(x: f64) -> f64 {
    (-0.5 * x * x).exp()
}

fn equatorial(p: &Params, theta: f64) -> f64 {
    gaussian(p.igw_ep * (theta * INV_PI - 0.5))
}

fn polar(p: &Params, theta: f64) -> f64 {
    gaussian(p.igw_spp * (theta * INV_PI - 1.0))
}

fn azimuthal(p: &Params, phi: f64) -> f64 {
    (p.fac_aa * phi).cos().powf(p.exp_cos_aa)
}

fn pentagonal_ring(p: &Params, theta: f64) -> f64 {
    let target = if theta <= p.ta * PI { 0.4 } else { 0.8 };
    gaussian(p.igw_ta * (theta * INV_PI - target))
}

/// Contribution of neighbour k seen from neighbour j, as (value, weight).
fn pair_term(geometry: Geometry, p: &Params, theta_k: f64) -> Option<(f64, f64)> {
    match geometry {
        Geometry::TrigonalPyramidal
        | Geometry::SquarePyramidal
        | Geometry::PentagonalPyramidal
        | Geometry::HexagonalPyramidal => Some((equatorial(p, theta_k), 1.0)),
        Geometry::SquarePlanar | Geometry::Octahedral => {
            (theta_k >= p.min_spp).then(|| (p.w_spp * polar(p, theta_k), p.w_spp))
        }
        Geometry::SeeSawRect
        | Geometry::TrigonalBipyramidal
        | Geometry::PentagonalBipyramidal
        | Geometry::HexagonalBipyramidal => (theta_k < p.min_spp).then(|| (equatorial(p, theta_k), 1.0)),
        Geometry::Tetrahedral | Geometry::PentagonalPlanar => None,
    }
}

/// Factor of the (j, k) pair shared by all its third neighbours m.
fn pair_factor(geometry: Geometry, p: &Params, theta_k: f64) -> f64 {
    match geometry {
        Geometry::Tetrahedral => gaussian(p.igw_ta * (theta_k * INV_PI - p.ta)),
        Geometry::PentagonalPlanar => pentagonal_ring(p, theta_k),
        _ => 0.0,
    }
}

/// Angles of a third neighbour m in the frame of the (j, k) pair.
struct Triplet {
    theta_k: f64,
    pair_factor: f64,
    theta_m: f64,
    phi: f64,
}

/// Contribution of a third neighbour m (always with weight 1).
fn triplet_term(geometry: Geometry, p: &Params, t: &Triplet) -> Option<f64> {
    match geometry {
        Geometry::Tetrahedral => {
            Some(t.pair_factor * gaussian(p.igw_ta * (t.theta_m * INV_PI - p.ta)) * azimuthal(p, t.phi))
        }
        Geometry::PentagonalPlanar => {
            let c = t.phi.cos();
            Some(t.pair_factor * pentagonal_ring(p, t.theta_m) * c * c)
        }
        Geometry::TrigonalPyramidal
        | Geometry::SquarePyramidal
        | Geometry::PentagonalPyramidal
        | Geometry::HexagonalPyramidal => Some(azimuthal(p, t.phi) * equatorial(p, t.theta_m)),
        Geometry::SquarePlanar | Geometry::Octahedral => in_plane_term(p, t),
        Geometry::TrigonalBipyramidal | Geometry::PentagonalBipyramidal | Geometry::HexagonalBipyramidal => {
            if t.theta_m >= p.min_spp {
                Some(polar(p, t.theta_m))
            } else {
                in_plane_term(p, t)
            }
        }
        Geometry::SeeSawRect => in_plane_term(p, t).filter(|_| t.phi < 0.75 * PI),
    }
}

fn in_plane_term(p: &Params, t: &Triplet) -> Option<f64> {
    (t.theta_k < p.min_spp && t.theta_m < p.min_spp).then(|| azimuthal(p, t.phi) * equatorial(p, t.theta_m))
}

/// Each neighbour j defines a local frame with z along r_j. For every other
/// neighbour k this stores the polar angle and the unit azimuthal direction
/// (absent when r_k is parallel to r_j).
struct NeighborFrames {
    n: usize,
    theta: Vec<f64>,
    azimuth: Vec<Option<Vec3>>,
}

impl NeighborFrames {
    fn new(directions: &[Vec3]) -> Self {
        let n = directions.len();
        let mut theta = Vec::with_capacity(n * n);
        let mut azimuth = Vec::with_capacity(n * n);
        for &z_axis in directions {
            for &direction in directions {
                theta.push(angle_between_units(z_axis, direction));
                let perpendicular = sub(direction, scale(z_axis, dot(direction, z_axis)));
                let length = norm(perpendicular);
                azimuth.push((length >= EPS).then(|| scale(perpendicular, 1.0 / length)));
            }
        }
        Self { n, theta, azimuth }
    }

    fn theta(&self, j: usize, k: usize) -> f64 {
        self.theta[j * self.n + k]
    }

    fn azimuth(&self, j: usize, k: usize) -> Option<Vec3> {
        self.azimuth[j * self.n + k]
    }
}

/// Accumulated value and normalisation of one (j, k) neighbour pair.
#[derive(Clone, Copy, Default)]
struct PairSum {
    value: f64,
    weight: f64,
}

impl PairSum {
    fn add(&mut self, value: f64, weight: f64) {
        self.value += value;
        self.weight += weight;
    }
}

fn pair_sum(geometry: Geometry, p: &Params, frames: &NeighborFrames, j: usize, k: usize) -> PairSum {
    let mut sum = PairSum::default();
    let theta_k = frames.theta(j, k);
    if let Some((value, weight)) = pair_term(geometry, p, theta_k) {
        sum.add(value, weight);
    }
    let Some(x_axis) = frames.azimuth(j, k) else {
        return sum;
    };
    let pair_factor = pair_factor(geometry, p, theta_k);
    for m in (0..frames.n).filter(|&m| m != j && m != k) {
        let Some(x_two) = frames.azimuth(j, m) else {
            continue;
        };
        let phi = angle_between_units(x_two, x_axis);
        let triplet = Triplet { theta_k, pair_factor, theta_m: frames.theta(j, m), phi };
        if let Some(value) = triplet_term(geometry, p, &triplet) {
            sum.add(value, 1.0);
        }
    }
    sum
}

fn geometry_order_parameter(geometry: Geometry, frames: &NeighborFrames) -> Option<f64> {
    if frames.n <= 1 {
        return None;
    }
    let p = geometry.params();
    let pairs: Vec<PairSum> = (0..frames.n)
        .flat_map(|j| (0..frames.n).filter(move |&k| k != j).map(move |k| (j, k)))
        .map(|(j, k)| pair_sum(geometry, &p, frames, j, k))
        .collect();
    if geometry.averages_over_pairs() {
        mean_over_pairs(&pairs)
    } else {
        best_pair(&pairs)
    }
}

fn mean_over_pairs(pairs: &[PairSum]) -> Option<f64> {
    let mut value = 0.0;
    let mut weight = 0.0;
    for pair in pairs {
        value += pair.value;
        weight += pair.weight;
    }
    (weight > EPS).then_some(value / weight)
}

fn best_pair(pairs: &[PairSum]) -> Option<f64> {
    pairs
        .iter()
        .map(|pair| if pair.weight > EPS { pair.value / pair.weight } else { 0.0 })
        .reduce(f64::max)
}

/// pymatgen's "sq" order parameter (square coplanarity of the first four angles).
fn square_order_parameter(center: Vec3, neighbors: &[Vec3], directions: &[Vec3]) -> Option<f64> {
    let n = neighbors.len();
    if n < 3 {
        return None;
    }
    let mut angles = Vec::new();
    for (i, &first) in directions.iter().enumerate() {
        for &second in &directions[i + 1..] {
            angles.push(angle_between_units(first, second));
        }
    }
    angles.sort_by(f64::total_cmp);
    let centroid = scale(neighbors.iter().fold([0.0; 3], |acc, &v| add(acc, v)), 1.0 / n as f64);
    let height = norm(sub(centroid, center));
    let mut distances = Vec::new();
    for (i, &first) in neighbors.iter().enumerate() {
        for &second in &neighbors[i + 1..] {
            distances.push(norm(sub(second, first)));
        }
    }
    let shortest = distances.iter().copied().fold(f64::INFINITY, f64::min);
    let half_longest = distances.iter().copied().fold(0.0, f64::max) / 2.0;
    let target = 2.0 * (shortest / (2.0 * (height * height + half_longest * half_longest).sqrt())).asin();
    Some(angles.iter().take(n.min(4)).map(|angle| gaussian((angle - target) * 30.0)).product())
}

#[derive(Clone, Copy)]
enum OrderParameter {
    Angular(Geometry),
    SquareCoplanar,
}

/// One row of MOFChecker's `OP_DEF`: parameter, weight, counts as open.
type WeightedParameter = (OrderParameter, f64, bool);

fn weighted_parameters(cn: usize) -> &'static [WeightedParameter] {
    use Geometry::*;
    use OrderParameter::{Angular, SquareCoplanar};
    match cn {
        4 => &[
            (Angular(SquarePlanar), 0.2, true),
            (SquareCoplanar, 0.1, true),
            (Angular(SeeSawRect), 0.1, true),
            (Angular(Tetrahedral), 0.5, false),
            (Angular(TrigonalPyramidal), 0.5, true),
        ],
        5 => &[
            (Angular(PentagonalPlanar), 1.0, true),
            (Angular(SquarePyramidal), 0.5, true),
            (Angular(TrigonalBipyramidal), 0.5, false),
        ],
        6 => &[(Angular(PentagonalPyramidal), 0.3, true), (Angular(Octahedral), 0.7, false)],
        7 => &[(Angular(HexagonalPyramidal), 0.7, true), (Angular(PentagonalBipyramidal), 0.3, false)],
        8 => &[(Angular(HexagonalBipyramidal), 1.0, false)],
        _ => &[],
    }
}

/// MOFChecker's `MOFOMS._check_if_open` for a metal with coordination number
/// `cn` and Voronoi neighbours at `neighbor_coords`.
pub fn oms_is_open(cn: usize, center: Vec3, neighbor_coords: &[Vec3]) -> bool {
    if cn <= 3 {
        return true;
    }
    let directions: Vec<Vec3> = neighbor_coords
        .iter()
        .map(|&v| sub(v, center))
        .filter_map(|v| {
            let length = norm(v);
            (length > EPS).then(|| scale(v, 1.0 / length))
        })
        .collect();
    let frames = NeighborFrames::new(&directions);
    let mut open = 0.0;
    let mut total = 0.0;
    for &(parameter, weight, is_open) in weighted_parameters(cn) {
        let value = match parameter {
            OrderParameter::Angular(geometry) => geometry_order_parameter(geometry, &frames),
            OrderParameter::SquareCoplanar => square_order_parameter(center, neighbor_coords, &directions),
        };
        if let Some(value) = value {
            let contribution = value * weight;
            total += contribution;
            if is_open {
                open += contribution;
            }
        }
    }
    total > EPS && open / total > 0.5
}

#[cfg(test)]
mod tests {
    use super::oms_is_open;

    #[test]
    fn low_cn_is_open_high_cn_is_closed() {
        assert!(oms_is_open(3, [0.0; 3], &[]));
        assert!(!oms_is_open(9, [0.0; 3], &[]));
    }

    #[test]
    fn octahedron_is_closed_and_square_pyramid_is_open() {
        let octahedron = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        assert!(!oms_is_open(6, [0.0; 3], &octahedron));
        assert!(oms_is_open(5, [0.0; 3], &octahedron[..5]));
    }
}
