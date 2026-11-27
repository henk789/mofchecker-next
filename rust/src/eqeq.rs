//! EQeq charge-equilibration kernel.
//!
//! This is a faithful translation of the EQeq C++ implementation
//! (github.com/lsmo-epfl/EQeq, `src/main.cpp`: `GetJ`, `Qeq`, `RoundCharges`,
//! `DetermineReciprocalLatticeVectors`) into Rust, so that the equilibrated
//! charges reproduce the reference bit-for-bit at its 3-decimal output
//! precision. The upstream EQeq is GPLv2; this module and the `eqeq`
//! subpackage that calls it are therefore GPL-licensed (see
//! `py/mofchecker_next/eqeq/LICENSE`), unlike the MIT core of the project.
//!
//! The kernel is purely numeric: the Python caller supplies fractional
//! coordinates, the six cell parameters, and the per-atom electronegativity
//! `X` and hardness `J` (computed from the vendored ionization/charge-center
//! tables). The kernel builds the cell vectors with EQeq's convention,
//! assembles the equilibration matrix, solves it, and rounds the charges with
//! EQeq's residual-charge adjustment.
//!
//! Everything that does not depend on the atom pair (lattice images,
//! reciprocal damping factors, the self-interaction sums) is computed once,
//! and each unordered atom pair is evaluated once for both matrix entries.
//! Every entry is still accumulated in EQeq's image order, so the hoisting,
//! the pair symmetry and the parallel evaluation leave every bit unchanged.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::vec3::{cross, dot, norm, scale, Vec3};

// glibc's erfc, identical to the one the EQeq shared library was built against.
extern "C" {
    fn erfc(x: f64) -> f64;
}

const K: f64 = 14.4; // 1/(4 pi eps0) in Angstrom * eV

/// `exp(-x)` is exactly zero beyond x ~ 745.13, so orbital-overlap terms past
/// this exponent add nothing and are skipped. The margin keeps the skip clear
/// of any libm rounding near the underflow boundary.
const OVERLAP_UNDERFLOW_EXPONENT: f64 = 750.0;

/// Inputs for one charge-equilibration solve.
pub struct EqeqInput<'a> {
    /// Fractional coordinates, one [a, b, c] per atom.
    pub frac_coords: &'a [Vec3],
    /// Cell lengths a, b, c (Angstrom).
    pub cell_lengths: Vec3,
    /// Cell angles alpha, beta, gamma (degrees).
    pub cell_angles: Vec3,
    /// Per-atom electronegativity X (eV), already charge-center shifted.
    pub electronegativity: &'a [f64],
    /// Per-atom hardness/idempotential J (eV).
    pub hardness: &'a [f64],
    /// Net total charge of the cell (EQeq uses 0).
    pub total_charge: f64,
    /// Coulomb scaling parameter lambda (dielectric screening).
    pub lambda: f64,
    /// Ewald splitting parameter eta.
    pub eta: f64,
    /// Real-space expansion cell count (mR; +/- per axis).
    pub real_cells: i32,
    /// Reciprocal-space expansion cell count (mK; +/- per axis).
    pub recip_cells: i32,
    /// Number of digits for the final charge rounding.
    pub charge_precision: i32,
}

struct Cell {
    av: Vec3,
    bv: Vec3,
    cv: Vec3,
    hv: Vec3,
    jv: Vec3,
    kv: Vec3,
    volume: f64,
}

/// Build the real- and reciprocal-space cell vectors using EQeq's convention
/// (a along x, b in the xy plane).
fn build_cell(lengths: Vec3, angles_deg: Vec3) -> Cell {
    let [a_len, b_len, c_len] = lengths;
    let alpha = angles_deg[0] * PI / 180.0;
    let beta = angles_deg[1] * PI / 180.0;
    let gamma = angles_deg[2] * PI / 180.0;

    let av = [a_len, 0.0, 0.0];
    let bv = [b_len * gamma.cos(), b_len * gamma.sin(), 0.0];
    let cv0 = c_len * beta.cos();
    let cv1 = (c_len * b_len * alpha.cos() - bv[0] * cv0) / bv[1];
    let cv2 = (c_len * c_len - cv0 * cv0 - cv1 * cv1).sqrt();
    let cv = [cv0, cv1, cv2];

    Cell {
        av,
        bv,
        cv,
        hv: reciprocal_vector(av, bv, cv),
        jv: reciprocal_vector(bv, cv, av),
        kv: reciprocal_vector(cv, av, bv),
        volume: dot(av, cross(bv, cv)).abs(),
    }
}

/// Reciprocal vector dual to `own` (2*pi convention), as in EQeq.
fn reciprocal_vector(own: Vec3, next: Vec3, after_next: Vec3) -> Vec3 {
    let normal = cross(next, after_next);
    scale(normal, 2.0 * PI / dot(own, normal))
}

fn to_cartesian(frac: &[Vec3], cell: &Cell) -> Vec<Vec3> {
    frac.iter()
        .map(|f| {
            [
                f[0] * cell.av[0] + f[1] * cell.bv[0] + f[2] * cell.cv[0],
                f[0] * cell.av[1] + f[1] * cell.bv[1] + f[2] * cell.cv[1],
                f[0] * cell.av[2] + f[1] * cell.bv[2] + f[2] * cell.cv[2],
            ]
        })
        .collect()
}

fn combine(u: i32, v: i32, w: i32, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (u, v, w) = (u as f64, v as f64, w as f64);
    [
        u * a[0] + v * b[0] + w * c[0],
        u * a[1] + v * b[1] + w * c[1],
        u * a[2] + v * b[2] + w * c[2],
    ]
}

/// Image offsets -m..=m per axis in EQeq's (u, v, w) loop order.
fn image_offsets(m: i32) -> impl Iterator<Item = (i32, i32, i32)> {
    (-m..=m).flat_map(move |u| (-m..=m).flat_map(move |v| (-m..=m).map(move |w| (u, v, w))))
}

struct RecipTerm {
    vector: Vec3,
    h_sq: f64,
    damping: f64,
}

/// Lattice images shared by every matrix entry.
struct EwaldImages {
    /// Real-space shifts in loop order, origin included.
    real_shifts: Vec<Vec3>,
    origin: usize,
    /// Reciprocal-space terms in loop order, origin excluded.
    recip: Vec<RecipTerm>,
}

impl EwaldImages {
    fn new(cell: &Cell, real_cells: i32, recip_cells: i32, eta: f64) -> Self {
        let real_shifts = image_offsets(real_cells)
            .map(|(u, v, w)| combine(u, v, w, cell.av, cell.bv, cell.cv))
            .collect();
        let side = 2 * real_cells as usize + 1;
        let origin = (side * side * side) / 2;
        let recip = image_offsets(recip_cells)
            .filter(|&offset| offset != (0, 0, 0))
            .map(|(u, v, w)| {
                let vector = combine(u, v, w, cell.hv, cell.jv, cell.kv);
                let h = norm(vector);
                let b = 0.5 * h * eta;
                RecipTerm { vector, h_sq: h * h, damping: (-b * b).exp() }
            })
            .collect();
        Self { real_shifts, origin, recip }
    }

    fn real_shifts_without_origin(&self) -> impl Iterator<Item = &Vec3> {
        let origin = self.origin;
        self.real_shifts
            .iter()
            .enumerate()
            .filter(move |&(index, _)| index != origin)
            .map(|(_, shift)| shift)
    }
}

/// EQeq's orbital-overlap term at separation `rab` for exponent `a = sqrt(Ji Jj)/K`.
fn orbital_overlap(a: f64, rab: f64, rab_sq: f64) -> f64 {
    let exponent = a * a * rab_sq;
    if exponent > OVERLAP_UNDERFLOW_EXPONENT {
        return 0.0;
    }
    (-exponent).exp() * (2.0 * a - a * a * rab - 1.0 / rab)
}

fn overlap_exponent(hardness_i: f64, hardness_j: f64) -> f64 {
    (hardness_i * hardness_j).sqrt() / K
}

fn real_space_coulomb(rab: f64, eta: f64) -> f64 {
    unsafe { erfc(rab / eta) / rab }
}

/// Translation of EQeq's `GetJ(i, j)` for the periodic Ewald method.
struct InteractionKernel<'a> {
    input: &'a EqeqInput<'a>,
    volume: f64,
    positions: Vec<Vec3>,
    images: EwaldImages,
    /// Real- plus reciprocal-space self-interaction, identical for every atom.
    self_coulomb: f64,
}

impl<'a> InteractionKernel<'a> {
    fn new(input: &'a EqeqInput<'a>, cell: &Cell) -> Self {
        let images = EwaldImages::new(cell, input.real_cells, input.recip_cells, input.eta);
        let mut kernel = Self {
            input,
            volume: cell.volume,
            positions: to_cartesian(input.frac_coords, cell),
            images,
            self_coulomb: 0.0,
        };
        kernel.self_coulomb = kernel.self_real_space() + kernel.self_reciprocal();
        kernel
    }

    fn self_real_space(&self) -> f64 {
        let mut alpha_star = 0.0;
        for &shift in self.images.real_shifts_without_origin() {
            alpha_star += real_space_coulomb(norm(shift), self.input.eta);
        }
        alpha_star
    }

    fn self_reciprocal(&self) -> f64 {
        let mut beta_star = 0.0;
        for term in &self.images.recip {
            beta_star += 1.0 / term.h_sq * term.damping;
        }
        beta_star * (4.0 * PI / self.volume)
    }

    fn prefactor(&self) -> f64 {
        self.input.lambda * (K / 2.0)
    }

    fn diagonal(&self, i: usize) -> f64 {
        let hardness = self.input.hardness[i];
        let a = overlap_exponent(hardness, hardness);
        let mut orbital = 0.0;
        for &shift in self.images.real_shifts_without_origin() {
            let rab_sq = dot(shift, shift);
            orbital += orbital_overlap(a, rab_sq.sqrt(), rab_sq);
        }
        let eta = self.input.eta;
        hardness + self.prefactor() * (self.self_coulomb + orbital - 2.0 / (eta * PI.sqrt()))
    }

    /// EQeq's per-entry `GetJ`, kept as the reference `pair_entries` is tested against.
    #[cfg(test)]
    fn off_diagonal(&self, i: usize, j: usize) -> f64 {
        let (pi, pj) = (self.positions[i], self.positions[j]);
        let dij = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
        let a = overlap_exponent(self.input.hardness[i], self.input.hardness[j]);
        let mut orbital = 0.0;
        let mut alpha = 0.0;
        for shift in &self.images.real_shifts {
            let d = [dij[0] + shift[0], dij[1] + shift[1], dij[2] + shift[2]];
            let rab_sq = dot(d, d);
            let rab = rab_sq.sqrt();
            orbital += orbital_overlap(a, rab, rab_sq);
            alpha += real_space_coulomb(rab, self.input.eta);
        }
        let mut beta = 0.0;
        for term in &self.images.recip {
            beta += dot(term.vector, dij).cos() / term.h_sq * term.damping;
        }
        beta *= 4.0 * PI / self.volume;
        self.prefactor() * (alpha + beta + orbital)
    }

    #[cfg(test)]
    fn entry(&self, i: usize, j: usize) -> f64 {
        if i == j {
            self.diagonal(i)
        } else {
            self.off_diagonal(i, j)
        }
    }

    /// `(entry(i, j), entry(j, i))` from one evaluation of the per-image terms.
    ///
    /// The image list is symmetric (`shift[k] == -shift[K-1-k]`, exact in IEEE
    /// arithmetic), so `|d_ji + shift[k]| == |d_ij + shift[K-1-k]|` bit for bit:
    /// entry `(j, i)` sums the same real-space terms in reverse order. The
    /// reciprocal terms are equal in the same order because `cos` is even.
    fn pair_entries(&self, i: usize, j: usize, scratch: &mut Vec<(f64, f64)>) -> (f64, f64) {
        let (pi, pj) = (self.positions[i], self.positions[j]);
        let dij = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
        let a = overlap_exponent(self.input.hardness[i], self.input.hardness[j]);
        scratch.clear();
        for shift in &self.images.real_shifts {
            let d = [dij[0] + shift[0], dij[1] + shift[1], dij[2] + shift[2]];
            let rab_sq = dot(d, d);
            let rab = rab_sq.sqrt();
            scratch.push((orbital_overlap(a, rab, rab_sq), real_space_coulomb(rab, self.input.eta)));
        }
        let (mut orbital_ij, mut alpha_ij) = (0.0, 0.0);
        for &(orbital, alpha) in scratch.iter() {
            orbital_ij += orbital;
            alpha_ij += alpha;
        }
        let (mut orbital_ji, mut alpha_ji) = (0.0, 0.0);
        for &(orbital, alpha) in scratch.iter().rev() {
            orbital_ji += orbital;
            alpha_ji += alpha;
        }
        let mut beta = 0.0;
        for term in &self.images.recip {
            beta += dot(term.vector, dij).cos() / term.h_sq * term.damping;
        }
        beta *= 4.0 * PI / self.volume;
        let prefactor = self.prefactor();
        (prefactor * (alpha_ij + beta + orbital_ij), prefactor * (alpha_ji + beta + orbital_ji))
    }

    /// The full matrix, evaluating each unordered pair once (rows of the upper
    /// triangle in parallel). Bit-identical to calling `entry` for every cell.
    fn matrix(&self) -> Vec<f64> {
        let n = self.positions.len();
        let upper: Vec<Vec<(f64, f64)>> = (0..n)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(self.images.real_shifts.len()),
                |scratch, i| ((i + 1)..n).map(|j| self.pair_entries(i, j, scratch)).collect(),
            )
            .collect();
        let mut jmat = vec![0.0f64; n * n];
        for (i, row) in upper.into_iter().enumerate() {
            jmat[i * n + i] = self.diagonal(i);
            for (offset, (ij, ji)) in row.into_iter().enumerate() {
                let j = i + 1 + offset;
                jmat[i * n + j] = ij;
                jmat[j * n + i] = ji;
            }
        }
        jmat
    }
}

/// EQeq's round-half-away-from-zero (differs from `f64::round` just below 0.5).
fn round_half_away(num: f64) -> f64 {
    if num > 0.0 {
        (num + 0.5).floor()
    } else {
        (num - 0.5).ceil()
    }
}

/// Translation of EQeq's `RoundCharges`.
fn round_charges(q: &mut [f64], digits: i32) {
    let factor = 10f64.powi(digits);
    let mut qsum = 0.0;
    for value in q.iter_mut() {
        *value = round_half_away(*value * factor) / factor;
        qsum += *value;
    }
    if qsum == 0.0 {
        return;
    }
    let num_to_adjust = ((qsum * factor).abs() + 0.5) as usize;
    let sign = if qsum > 0.0 { -1.0 } else { 1.0 };
    for value in q.iter_mut().take(num_to_adjust) {
        *value += sign * (1.0 / factor);
    }
}

fn validate(input: &EqeqInput) -> Result<(), String> {
    let n = input.frac_coords.len();
    if input.electronegativity.len() != n || input.hardness.len() != n {
        return Err("electronegativity and hardness must have one entry per atom".to_string());
    }
    let finite_atoms = input.frac_coords.iter().flatten().all(|v| v.is_finite())
        && input.electronegativity.iter().all(|v| v.is_finite())
        && input.hardness.iter().all(|v| v.is_finite());
    let finite_scalars = [input.total_charge, input.lambda, input.eta]
        .iter()
        .chain(&input.cell_lengths)
        .chain(&input.cell_angles)
        .all(|v| v.is_finite());
    if !finite_atoms || !finite_scalars {
        return Err("EQeq inputs must be finite".to_string());
    }
    let valid_lengths = input.cell_lengths.iter().all(|&length| length > 0.0);
    let valid_angles = input.cell_angles.iter().all(|&angle| angle > 0.0 && angle < 180.0);
    if !valid_lengths || !valid_angles {
        return Err("cell lengths must be positive and angles within (0, 180) degrees".to_string());
    }
    if !(0..=10).contains(&input.real_cells) || !(0..=10).contains(&input.recip_cells) {
        return Err("real_cells and recip_cells must lie in 0..=10".to_string());
    }
    if !(0..=15).contains(&input.charge_precision) {
        return Err("charge_precision must lie in 0..=15".to_string());
    }
    Ok(())
}

/// Equilibrate charges. Returns one charge per atom.
pub fn equilibrate(input: &EqeqInput) -> Result<Vec<f64>, String> {
    validate(input)?;
    let n = input.frac_coords.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let cell = build_cell(input.cell_lengths, input.cell_angles);
    if !cell.volume.is_finite() || cell.volume <= 0.0 {
        return Err("cell has non-positive volume".to_string());
    }

    let jmat = InteractionKernel::new(input, &cell).matrix();
    if jmat.iter().any(|value| !value.is_finite()) {
        return Err("non-finite EQeq interaction (overlapping atoms?)".to_string());
    }
    let (a, b) = assemble_qeq_system(input, &jmat);
    let mut q = solve_linear(a, b, n)?;
    if q.iter().any(|value| !value.is_finite()) {
        return Err("non-finite equilibrated charge".to_string());
    }
    round_charges(&mut q, input.charge_precision);
    Ok(q)
}

/// Assemble `A x = b` exactly as EQeq's `Qeq()`: charge neutrality in the
/// first row, electronegativity equalisation between neighbours below it.
fn assemble_qeq_system(input: &EqeqInput, jmat: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = input.frac_coords.len();
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n];
    a[..n].fill(1.0);
    b[0] = input.total_charge;
    for i in 1..n {
        b[i] = input.electronegativity[i] - input.electronegativity[i - 1];
        for j in 0..n {
            a[i * n + j] = jmat[(i - 1) * n + j] - jmat[i * n + j];
        }
    }
    (a, b)
}

/// Pivots at or below this are numerically zero relative to the matrix scale.
fn singular_pivot_tolerance(a: &[f64], dim: usize) -> f64 {
    let max_abs = a.iter().fold(0.0f64, |acc, value| acc.max(value.abs()));
    max_abs * dim as f64 * f64::EPSILON
}

/// First row at or below `col` holding the largest magnitude in column `col`.
fn pivot_row(a: &[f64], dim: usize, col: usize) -> usize {
    let mut pivot = col;
    let mut best = a[col * dim + col].abs();
    for row in (col + 1)..dim {
        let value = a[row * dim + col].abs();
        if value > best {
            best = value;
            pivot = row;
        }
    }
    pivot
}

fn eliminate_below(a: &mut [f64], b: &mut [f64], dim: usize, col: usize) {
    let diag = a[col * dim + col];
    for row in (col + 1)..dim {
        let factor = a[row * dim + col] / diag;
        if factor != 0.0 {
            for k in col..dim {
                a[row * dim + k] -= factor * a[col * dim + k];
            }
            b[row] -= factor * b[col];
        }
    }
}

fn back_substitute(a: &[f64], b: &[f64], dim: usize) -> Vec<f64> {
    let mut x = vec![0.0f64; dim];
    for col in (0..dim).rev() {
        let mut acc = b[col];
        for k in (col + 1)..dim {
            acc -= a[col * dim + k] * x[k];
        }
        x[col] = acc / a[col * dim + col];
    }
    x
}

/// Solve a dense linear system by Gaussian elimination with partial pivoting.
/// The Qeq system is square with a unique solution, so this reproduces EQeq's
/// Householder solve to full precision.
fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>, dim: usize) -> Result<Vec<f64>, String> {
    let tolerance = singular_pivot_tolerance(&a, dim);
    for col in 0..dim {
        let pivot = pivot_row(&a, dim, col);
        if a[pivot * dim + col].abs() <= tolerance {
            return Err("singular charge-equilibration matrix".to_string());
        }
        if pivot != col {
            for k in 0..dim {
                a.swap(col * dim + k, pivot * dim + k);
            }
            b.swap(col, pivot);
        }
        eliminate_below(&mut a, &mut b, dim, col);
    }
    Ok(back_substitute(&a, &b, dim))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic_input<'a>(frac: &'a [Vec3], x: &'a [f64], j: &'a [f64]) -> EqeqInput<'a> {
        EqeqInput {
            frac_coords: frac,
            cell_lengths: [15.0, 15.0, 15.0],
            cell_angles: [90.0, 90.0, 90.0],
            electronegativity: x,
            hardness: j,
            total_charge: 0.0,
            lambda: 1.2,
            eta: 50.0,
            real_cells: 2,
            recip_cells: 2,
            charge_precision: 3,
        }
    }

    #[test]
    fn single_atom_zero_charge() {
        let frac = [[0.5, 0.5, 0.5]];
        let q = equilibrate(&cubic_input(&frac, &[5.0], &[10.0])).unwrap();
        assert_eq!(q, vec![0.0]);
    }

    #[test]
    fn charges_sum_to_zero_after_rounding() {
        let frac = [[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.1, 0.2, 0.1]];
        let q = equilibrate(&cubic_input(&frac, &[13.6, 7.5, 7.5], &[10.0, 12.0, 12.0])).unwrap();
        let total: f64 = q.iter().sum();
        assert!(total.abs() < 1e-9, "rounded charges must sum to zero: {total}");
    }

    #[test]
    fn duplicate_atoms_are_rejected() {
        let frac = [[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.5, 0.5, 0.5]];
        let result = equilibrate(&cubic_input(&frac, &[5.0, 6.0, 7.0], &[10.0, 11.0, 12.0]));
        assert!(result.is_err());
    }

    #[test]
    fn mismatched_parameter_lengths_are_rejected() {
        let frac = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]];
        assert!(equilibrate(&cubic_input(&frac, &[5.0], &[10.0, 11.0])).is_err());
    }

    #[test]
    fn pairwise_matrix_matches_eqeq_entries_bit_for_bit_in_skewed_cells() {
        // Pseudo-random positions in a triclinic cell; every entry must equal
        // EQeq's own per-entry accumulation exactly.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let frac: Vec<Vec3> = (0..23).map(|_| [next(), next(), next()]).collect();
        let x: Vec<f64> = (0..23).map(|_| 4.0 + 6.0 * next()).collect();
        let j: Vec<f64> = (0..23).map(|_| 8.0 + 6.0 * next()).collect();
        let mut input = cubic_input(&frac, &x, &j);
        input.cell_lengths = [9.7, 11.3, 14.1];
        input.cell_angles = [71.0, 98.5, 113.25];
        let cell = build_cell(input.cell_lengths, input.cell_angles);
        let kernel = InteractionKernel::new(&input, &cell);
        let matrix = kernel.matrix();
        for i in 0..frac.len() {
            for jj in 0..frac.len() {
                assert_eq!(matrix[i * frac.len() + jj].to_bits(), kernel.entry(i, jj).to_bits(), "entry ({i}, {jj})");
            }
        }
    }

    #[test]
    fn row_parallel_matrix_matches_serial_entries() {
        let frac = [[0.1, 0.2, 0.3], [0.4, 0.1, 0.7], [0.9, 0.6, 0.2], [0.3, 0.8, 0.5]];
        let x = [5.0, 6.0, 7.0, 8.0];
        let j = [10.0, 11.0, 12.0, 9.0];
        let input = cubic_input(&frac, &x, &j);
        let cell = build_cell(input.cell_lengths, input.cell_angles);
        let kernel = InteractionKernel::new(&input, &cell);
        let parallel = kernel.matrix();
        for i in 0..frac.len() {
            for jj in 0..frac.len() {
                assert_eq!(parallel[i * frac.len() + jj].to_bits(), kernel.entry(i, jj).to_bits());
            }
        }
    }

    #[test]
    fn round_half_away_matches_eqeq() {
        assert_eq!(round_half_away(0.5), 1.0);
        assert_eq!(round_half_away(-0.5), -1.0);
        assert_eq!(round_half_away(2.4), 2.0);
        assert_eq!(round_half_away(-2.6), -3.0);
    }
}
