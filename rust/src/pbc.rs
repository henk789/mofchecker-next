//! Minimum-image displacements as pymatgen's `pbc_shortest_vectors` computes
//! them for a fully periodic lattice.
//!
//! The caller passes the LLL-reduced lattice matrix and fractional coordinates
//! expressed in that basis. Coordinates are wrapped into [0, 1) with Python's
//! float `%`, converted to Cartesian, and the shortest of the 27 neighbouring
//! images is kept (first image wins ties). The arithmetic order follows the
//! Cython reference so distances agree bit for bit.

use crate::vec3::{add, dot, sub, Vec3};

pub type Matrix3 = [Vec3; 3];

pub const IMAGE_COUNT: usize = 27;

/// Python's `x % 1.0` (result takes the sign of the divisor).
fn wrap_unit(value: f64) -> f64 {
    let remainder = value % 1.0;
    if remainder < 0.0 {
        remainder + 1.0
    } else {
        remainder
    }
}

/// `frac @ matrix` with pymatgen's `dot_2d` accumulation order.
fn frac_to_cartesian(frac: Vec3, matrix: &Matrix3) -> Vec3 {
    let column = |c: usize| 0.0 + frac[0] * matrix[0][c] + frac[1] * matrix[1][c] + frac[2] * matrix[2][c];
    [column(0), column(1), column(2)]
}

/// Image offsets in pymatgen's order: a varies slowest, c fastest.
fn image_offsets() -> [Vec3; IMAGE_COUNT] {
    let mut offsets = [[0.0; 3]; IMAGE_COUNT];
    for (index, offset) in offsets.iter_mut().enumerate() {
        *offset = [
            (index / 9) as f64 - 1.0,
            (index / 3 % 3) as f64 - 1.0,
            (index % 3) as f64 - 1.0,
        ];
    }
    offsets
}

/// A site wrapped into the home cell of the lattice basis.
#[derive(Clone, Copy)]
pub struct WrappedSite {
    pub cartesian: Vec3,
    /// Lattice translation removed by wrapping (`frac - wrapped`).
    pub shift: Vec3,
}

pub struct MinimumImage {
    pub distance: f64,
    /// Translation (in lattice-basis units) applied to site j's actual position.
    pub image_j: Vec3,
}

pub struct PeriodicCell {
    matrix: Matrix3,
    image_offsets: [Vec3; IMAGE_COUNT],
    image_cartesian: [Vec3; IMAGE_COUNT],
}

impl PeriodicCell {
    pub fn new(matrix: &Matrix3) -> Self {
        let image_offsets = image_offsets();
        let image_cartesian = image_offsets.map(|offset| frac_to_cartesian(offset, matrix));
        Self { matrix: *matrix, image_offsets, image_cartesian }
    }

    pub fn wrap(&self, frac: Vec3) -> WrappedSite {
        let wrapped = frac.map(wrap_unit);
        WrappedSite {
            cartesian: frac_to_cartesian(wrapped, &self.matrix),
            shift: sub(frac, wrapped).map(f64::round),
        }
    }

    pub fn minimum_image(&self, site_i: &WrappedSite, site_j: &WrappedSite) -> MinimumImage {
        let direct = sub(site_j.cartesian, site_i.cartesian);
        let mut best_distance_sq = f64::INFINITY;
        let mut best_image = 0;
        for (index, image) in self.image_cartesian.iter().enumerate() {
            let delta = add(direct, *image);
            let distance_sq = dot(delta, delta);
            if distance_sq < best_distance_sq {
                best_distance_sq = distance_sq;
                best_image = index;
            }
        }
        let offset = self.image_offsets[best_image];
        MinimumImage {
            distance: best_distance_sq.sqrt(),
            image_j: add(offset, sub(site_i.shift, site_j.shift)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{wrap_unit, PeriodicCell};

    const CUBE: [[f64; 3]; 3] = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];

    fn distance(frac_i: [f64; 3], frac_j: [f64; 3], matrix: &[[f64; 3]; 3]) -> (f64, [f64; 3]) {
        let cell = PeriodicCell::new(matrix);
        let result = cell.minimum_image(&cell.wrap(frac_i), &cell.wrap(frac_j));
        (result.distance, result.image_j)
    }

    #[test]
    fn wrap_matches_python_modulo() {
        assert_eq!(wrap_unit(1.25), 0.25);
        assert_eq!(wrap_unit(-0.25), 0.75);
        assert_eq!(wrap_unit(-1e-20), 1.0);
        assert_eq!(wrap_unit(0.0), 0.0);
    }

    #[test]
    fn boundary_wrapping_uses_neighbor_image() {
        let (d, image) = distance([0.95, 0.0, 0.0], [0.05, 0.0, 0.0], &CUBE);
        assert!((d - 1.0).abs() < 1e-12);
        assert_eq!(image, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn image_accounts_for_wrapped_coordinates() {
        let (d, image) = distance([1.1, 0.0, 0.0], [1.9, 0.0, 0.0], &CUBE);
        assert!((d - 2.0).abs() < 1e-12);
        assert_eq!(image, [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn identical_positions_have_zero_distance() {
        let (d, image) = distance([0.1, 0.2, 0.3], [0.1, 0.2, 0.3], &CUBE);
        assert_eq!(d, 0.0);
        assert_eq!(image, [0.0, 0.0, 0.0]);
    }
}
