//! Pairwise short-contact detection (MOFChecker's atomic-overlap criterion).

use crate::pbc::{Matrix3, PeriodicCell};
use crate::vec3::Vec3;

#[derive(Debug, Clone, PartialEq)]
pub struct ShortContact {
    pub i: usize,
    pub j: usize,
    /// Lattice translation of site j, in units of the supplied lattice basis.
    pub image_j: Vec3,
    pub distance: f64,
    pub cutoff: f64,
}

/// All pairs i < j whose minimum-image distance is below
/// `cutoff_matrix[type_i][type_j] * scale`, ordered by (i, j).
///
/// Self-images are not considered, matching MOFChecker's use of the
/// off-diagonal entries of pymatgen's `distance_matrix`.
pub fn find_short_contacts(
    frac_coords: &[Vec3],
    type_ids: &[usize],
    lattice: &Matrix3,
    cutoff_matrix: &[Vec<f64>],
    scale: f64,
) -> Vec<ShortContact> {
    let cell = PeriodicCell::new(lattice);
    let sites: Vec<_> = frac_coords.iter().map(|&frac| cell.wrap(frac)).collect();
    let mut contacts = Vec::new();
    for (i, site_i) in sites.iter().enumerate() {
        for (j, site_j) in sites.iter().enumerate().skip(i + 1) {
            let cutoff = cutoff_matrix[type_ids[i]][type_ids[j]] * scale;
            let image = cell.minimum_image(site_i, site_j);
            if image.distance < cutoff {
                contacts.push(ShortContact { i, j, image_j: image.image_j, distance: image.distance, cutoff });
            }
        }
    }
    contacts
}

#[cfg(test)]
mod tests {
    use super::find_short_contacts;

    const CUBE: [[f64; 3]; 3] = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];

    #[test]
    fn finds_single_contact() {
        let coords = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.5, 0.5, 0.5]];
        let cutoffs = vec![vec![0.76, 0.66], vec![0.66, 0.66]];
        let contacts = find_short_contacts(&coords, &[0, 0, 1], &CUBE, &cutoffs, 1.0);
        assert_eq!(contacts.len(), 1);
        assert_eq!((contacts[0].i, contacts[0].j), (0, 1));
        assert_eq!(contacts[0].image_j, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn includes_periodic_image() {
        let coords = [[0.98, 0.0, 0.0], [1.02, 0.0, 0.0]];
        let contacts = find_short_contacts(&coords, &[0, 0], &CUBE, &[vec![0.5]], 1.0);
        assert_eq!(contacts.len(), 1);
        assert_eq!(contacts[0].image_j, [0.0, 0.0, 0.0]);
        assert!((contacts[0].distance - 0.4).abs() < 1e-12);
    }

    #[test]
    fn skewed_cell_uses_cartesian_shortest_image() {
        let lattice = [[1.0, 0.0, 0.0], [0.99, 0.1, 0.0], [0.0, 0.0, 10.0]];
        let coords = [[0.0, 0.0, 0.0], [0.49, 0.49, 0.0]];
        let contacts = find_short_contacts(&coords, &[0, 0], &lattice, &[vec![0.06]], 1.0);
        assert_eq!(contacts.len(), 1);
        assert!(contacts[0].distance < 0.06);
    }
}
