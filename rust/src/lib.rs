// pyo3 0.22's #[pyfunction] expansion converts PyErr into itself; fixed in pyo3 0.23.
#![allow(clippy::useless_conversion)]

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub mod contacts;
pub mod eqeq;
pub mod graph;
pub mod oms;
pub mod pbc;
pub mod vec3;
pub mod voronoi;

use vec3::Vec3;

fn require(condition: bool, message: &str) -> PyResult<()> {
    if condition {
        Ok(())
    } else {
        Err(PyValueError::new_err(message.to_string()))
    }
}

fn all_finite(points: &[Vec3]) -> bool {
    points.iter().all(|&point| vec3::is_finite(point))
}

fn to_index(value: i64, bound: usize, what: &str) -> PyResult<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&index| index < bound)
        .ok_or_else(|| PyValueError::new_err(format!("{what} {value} out of range 0..{bound}")))
}

/// Run `job` on rayon's global pool (`threads == 0`) or on a dedicated pool.
fn in_thread_pool<T: Send>(threads: usize, job: impl FnOnce() -> T + Send) -> PyResult<T> {
    if threads == 0 {
        return Ok(job());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| PyRuntimeError::new_err(format!("cannot start thread pool: {error}")))?;
    Ok(pool.install(job))
}

fn short_contact_to_object(py: Python<'_>, contact: &contacts::ShortContact) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);
    dict.set_item("i", contact.i)?;
    dict.set_item("j", contact.j)?;
    dict.set_item("image_j", contact.image_j.to_vec())?;
    dict.set_item("distance", contact.distance)?;
    dict.set_item("cutoff", contact.cutoff)?;
    Ok(dict.into_py(py))
}

fn validate_cutoff_matrix(cutoff_matrix: &[Vec<f64>]) -> PyResult<()> {
    let size = cutoff_matrix.len();
    require(
        cutoff_matrix.iter().all(|row| row.len() == size),
        "cutoff_matrix must be square",
    )?;
    require(
        cutoff_matrix.iter().flatten().all(|value| value.is_finite()),
        "cutoff_matrix must be finite",
    )
}

/// Pairs i < j closer than `cutoff_matrix[type_i][type_j] * scale`.
///
/// `frac_coords` and `lattice` must be the LLL-reduced basis
/// (`lattice.get_lll_frac_coords`, `lattice.lll_matrix`), which is what
/// pymatgen's `distance_matrix` searches. `image_j` is in that basis.
#[pyfunction]
fn find_short_contacts(
    py: Python<'_>,
    frac_coords: Vec<Vec3>,
    type_ids: Vec<i64>,
    lattice: [Vec3; 3],
    cutoff_matrix: Vec<Vec<f64>>,
    scale: f64,
) -> PyResult<PyObject> {
    require(frac_coords.len() == type_ids.len(), "frac_coords and type_ids must have equal length")?;
    require(all_finite(&frac_coords) && all_finite(&lattice), "coordinates and lattice must be finite")?;
    require(scale.is_finite(), "scale must be finite")?;
    validate_cutoff_matrix(&cutoff_matrix)?;
    let type_ids = type_ids
        .into_iter()
        .map(|id| to_index(id, cutoff_matrix.len(), "type id"))
        .collect::<PyResult<Vec<_>>>()?;
    let contacts = py.allow_threads(|| {
        contacts::find_short_contacts(&frac_coords, &type_ids, &lattice, &cutoff_matrix, scale)
    });
    let items = contacts
        .iter()
        .map(|contact| short_contact_to_object(py, contact))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new_bound(py, items).into_py(py))
}

#[pyfunction]
#[pyo3(signature = (n_atoms, edges, length_bound, max_cycles=0))]
fn bounded_simple_cycles_undirected(
    py: Python<'_>,
    n_atoms: usize,
    edges: Vec<(i64, i64)>,
    length_bound: usize,
    max_cycles: usize,
) -> PyResult<Vec<Vec<usize>>> {
    let edges = edges
        .into_iter()
        .map(|(a, b)| Ok((to_index(a, n_atoms, "edge endpoint")?, to_index(b, n_atoms, "edge endpoint")?)))
        .collect::<PyResult<Vec<_>>>()?;
    py.allow_threads(|| graph::bounded_simple_cycles_undirected(n_atoms, &edges, length_bound, max_cycles))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
fn oms_is_open(cn: usize, center: Vec3, neighbor_coords: Vec<Vec3>) -> PyResult<bool> {
    require(
        vec3::is_finite(center) && all_finite(&neighbor_coords),
        "center and neighbor_coords must be finite",
    )?;
    Ok(oms::oms_is_open(cn, center, &neighbor_coords))
}

/// Indices of `points` sharing a Voronoi ridge with `points[0]`.
///
/// Raises RuntimeError where SciPy raises `QhullError` or pymatgen reports an
/// unbounded cell (both make pymatgen retry with a larger shell), and
/// ValueError for unusable input or a center without Voronoi ridges.
#[pyfunction]
fn voronoi_center_neighbors(py: Python<'_>, points: Vec<Vec3>) -> PyResult<Vec<usize>> {
    py.allow_threads(|| voronoi::center_neighbors(&points)).map_err(|error| match error {
        voronoi::VoronoiError::InvalidInput(message) => PyValueError::new_err(message),
        voronoi::VoronoiError::Qhull(message) => PyRuntimeError::new_err(message),
        voronoi::VoronoiError::UnboundedCell => {
            PyRuntimeError::new_err("Voronoi cell of the center has an infinite vertex")
        }
        voronoi::VoronoiError::NoRidges => PyValueError::new_err("No Voronoi neighbors found for site"),
    })
}

/// EQeq charges; `threads == 0` uses all available cores.
#[pyfunction]
#[pyo3(signature = (
    frac_coords, cell_lengths, cell_angles, electronegativity, hardness,
    total_charge, lambda, eta, real_cells, recip_cells, charge_precision, threads=0
))]
#[allow(clippy::too_many_arguments)]
fn eqeq_charges(
    py: Python<'_>,
    frac_coords: Vec<Vec3>,
    cell_lengths: Vec3,
    cell_angles: Vec3,
    electronegativity: Vec<f64>,
    hardness: Vec<f64>,
    total_charge: f64,
    lambda: f64,
    eta: f64,
    real_cells: i32,
    recip_cells: i32,
    charge_precision: i32,
    threads: usize,
) -> PyResult<Vec<f64>> {
    let input = eqeq::EqeqInput {
        frac_coords: &frac_coords,
        cell_lengths,
        cell_angles,
        electronegativity: &electronegativity,
        hardness: &hardness,
        total_charge,
        lambda,
        eta,
        real_cells,
        recip_cells,
        charge_precision,
    };
    py.allow_threads(|| in_thread_pool(threads, || eqeq::equilibrate(&input)))?
        .map_err(PyValueError::new_err)
}

#[pymodule]
fn _rust(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(find_short_contacts, m)?)?;
    m.add_function(wrap_pyfunction!(bounded_simple_cycles_undirected, m)?)?;
    m.add_function(wrap_pyfunction!(oms_is_open, m)?)?;
    m.add_function(wrap_pyfunction!(voronoi_center_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(eqeq_charges, m)?)?;
    Ok(())
}
