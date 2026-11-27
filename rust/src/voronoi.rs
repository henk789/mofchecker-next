//! Voronoi neighbours of one site, reproducing pymatgen's `VoronoiNN(tol=0)`.
//!
//! pymatgen tessellates with `scipy.spatial.Voronoi` (`qhull v Qbb Qc Qz`) and
//! reads `ridge_dict`, which SciPy fills from qhull's `qh_eachvoronoi_all`.
//! This module runs the same qhull command and the same ridge enumeration, so
//! degenerate inputs (cospherical shells, ridges that collapse to a point)
//! resolve exactly as they do in pymatgen.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint, c_void};

use qhull_sys as q;

use crate::vec3::{cross, dot, norm, sub, Vec3};

extern "C" {
    // Declared in qhull's geom_r.h, which qhull-sys does not bind.
    fn qh_facetcenter(qh: *mut q::qhT, vertices: *mut q::setT) -> *mut f64;
    fn fopen(path: *const c_char, mode: *const c_char) -> *mut q::FILE;
    fn fclose(file: *mut q::FILE) -> c_int;
}

const QHULL_VORONOI_COMMAND: &CStr = c"qhull v Qbb Qc Qz";
const QHULL_ALL_MEMORY: c_uint = 1;

#[derive(Debug, PartialEq)]
pub enum VoronoiError {
    /// The points cannot be tessellated at all (empty, non-finite, too many).
    InvalidInput(String),
    /// qhull rejected the point set; pymatgen retries with a larger shell.
    Qhull(String),
    /// A ridge of the centre cell has a vertex at infinity; pymatgen retries
    /// with a larger shell.
    UnboundedCell,
    /// Point 0 shares no ridge with any point (e.g. it duplicates another).
    NoRidges,
}

/// Indices of the points whose Voronoi cell shares a ridge with point 0.
///
/// pymatgen keeps a ridge when its solid angle is positive. Its solid-angle
/// formula maps a degenerate triangle to 2*pi instead of 0, so every ridge with
/// at least three finite vertices counts, including ridges of zero area.
pub fn center_neighbors(points: &[Vec3]) -> Result<Vec<usize>, VoronoiError> {
    validate(points)?;
    let mut session = QhullSession::new(points)?;
    session.tessellate()?;
    let ridges = session.center_ridges()?;
    if ridges.is_empty() {
        return Err(VoronoiError::NoRidges);
    }
    if ridges.iter().any(|ridge| ridge.unbounded) {
        return Err(VoronoiError::UnboundedCell);
    }
    let mut neighbors: Vec<usize> = ridges
        .iter()
        .filter(|ridge| solid_angle(points[0], &ridge.vertices) > 0.0)
        .map(|ridge| ridge.other)
        .collect();
    neighbors.sort_unstable();
    neighbors.dedup();
    Ok(neighbors)
}

fn validate(points: &[Vec3]) -> Result<(), VoronoiError> {
    if points.is_empty() {
        return Err(VoronoiError::InvalidInput("no points given".to_string()));
    }
    if c_int::try_from(points.len()).is_err() {
        return Err(VoronoiError::InvalidInput("too many points for qhull".to_string()));
    }
    if !points.iter().all(|&point| crate::vec3::is_finite(point)) {
        return Err(VoronoiError::InvalidInput("points must be finite".to_string()));
    }
    Ok(())
}

/// pymatgen's `solid_angle`, including its arctan branch for `tp == 0`.
fn solid_angle(center: Vec3, vertices: &[Vec3]) -> f64 {
    let disp: Vec<Vec3> = vertices.iter().map(|&vertex| sub(vertex, center)).collect();
    let r_norm: Vec<f64> = disp.iter().map(|&d| norm(d)).collect();
    let mut angle = 0.0;
    for ii in 1..disp.len().saturating_sub(1) {
        let jj = ii + 1;
        let tp = dot(disp[0], cross(disp[ii], disp[jj])).abs();
        let de = r_norm[0] * r_norm[ii] * r_norm[jj]
            + r_norm[jj] * dot(disp[0], disp[ii])
            + r_norm[ii] * dot(disp[0], disp[jj])
            + r_norm[0] * dot(disp[ii], disp[jj]);
        let partial = if de == 0.0 {
            if tp > 0.0 {
                0.5 * std::f64::consts::PI
            } else {
                -0.5 * std::f64::consts::PI
            }
        } else {
            (tp / de).atan()
        };
        angle += (if partial > 0.0 { partial } else { partial + std::f64::consts::PI }) * 2.0;
    }
    angle
}

/// A Voronoi ridge between point 0 and `other`.
struct CenterRidge {
    other: usize,
    facets: Vec<*mut q::facetT>,
    unbounded: bool,
    vertices: Vec<Vec3>,
}

/// Owns one qhull run; dropping it always releases all qhull memory.
struct QhullSession {
    qh: Box<q::qhT>,
    coords: Vec<f64>,
    n_points: usize,
    error_sink: NullSink,
}

impl QhullSession {
    fn new(points: &[Vec3]) -> Result<Self, VoronoiError> {
        let error_sink = NullSink::open()?;
        // SAFETY: qhT is plain data; qh_zero initialises it before any use.
        let mut qh: Box<q::qhT> = Box::new(unsafe { std::mem::zeroed() });
        unsafe { q::qh_zero(&mut *qh, error_sink.file) };
        Ok(Self {
            qh,
            coords: points.iter().flatten().copied().collect(),
            n_points: points.len(),
            error_sink,
        })
    }

    fn tessellate(&mut self) -> Result<(), VoronoiError> {
        let mut job = TessellateJob {
            qh: &mut *self.qh,
            coords: self.coords.as_mut_ptr(),
            n_points: self.n_points as c_int,
            error_file: self.error_sink.file,
            exitcode: 0,
        };
        let status = unsafe { run_guarded(job.qh, run_tessellation, &mut job) };
        match (status, job.exitcode) {
            (0, 0) => Ok(()),
            (status, exitcode) => Err(VoronoiError::Qhull(format!(
                "qhull failed (status {status}, exit code {exitcode})"
            ))),
        }
    }

    fn center_ridges(&mut self) -> Result<Vec<CenterRidge>, VoronoiError> {
        let mut job = RidgeJob {
            qh: &mut *self.qh,
            n_points: self.n_points,
            ridges: Vec::new(),
        };
        let status = unsafe { run_guarded(job.qh, collect_center_ridges, &mut job) };
        if status != 0 {
            return Err(VoronoiError::Qhull(format!("qhull ridge enumeration failed (status {status})")));
        }
        Ok(job.ridges)
    }
}

impl Drop for QhullSession {
    fn drop(&mut self) {
        let (mut current_long, mut total_long) = (0, 0);
        unsafe {
            q::qh_freeqhull(&mut *self.qh, QHULL_ALL_MEMORY);
            q::qh_memfreeshort(&mut *self.qh, &mut current_long, &mut total_long);
        }
    }
}

/// qhull writes diagnostics to a `FILE*`; this one discards them.
struct NullSink {
    file: *mut q::FILE,
}

impl NullSink {
    fn open() -> Result<Self, VoronoiError> {
        let file = unsafe { fopen(c"/dev/null".as_ptr(), c"w".as_ptr()) };
        if file.is_null() {
            return Err(VoronoiError::Qhull("cannot open /dev/null for qhull messages".to_string()));
        }
        Ok(Self { file })
    }
}

impl Drop for NullSink {
    fn drop(&mut self) {
        unsafe { fclose(self.file) };
    }
}

/// Run `body(job)` under qhull's setjmp guard so qhull errors return a status
/// instead of exiting the process. `body` must not hold values with
/// destructors across qhull calls, because a qhull error longjmps over it.
unsafe fn run_guarded<T>(qh: *mut q::qhT, body: unsafe extern "C" fn(*mut c_void), job: &mut T) -> c_int {
    q::qhull_sys__try_on_qh(qh, Some(body), job as *mut T as *mut c_void)
}

struct TessellateJob {
    qh: *mut q::qhT,
    coords: *mut f64,
    n_points: c_int,
    error_file: *mut q::FILE,
    exitcode: c_int,
}

unsafe extern "C" fn run_tessellation(data: *mut c_void) {
    let job = &mut *(data as *mut TessellateJob);
    job.exitcode = q::qh_new_qhull(
        job.qh,
        3,
        job.n_points,
        job.coords,
        0,
        QHULL_VORONOI_COMMAND.as_ptr() as *mut c_char,
        std::ptr::null_mut(),
        job.error_file,
    );
}

struct RidgeJob {
    qh: *mut q::qhT,
    n_points: usize,
    ridges: Vec<CenterRidge>,
}

/// SciPy's `Voronoi` ridge pass: all ridges, lower Delaunay facets numbered
/// as finite Voronoi vertices (`visitid > 0`), centres in ridge order.
unsafe extern "C" fn collect_center_ridges(data: *mut c_void) {
    let job = &mut *(data as *mut RidgeJob);
    q::qh_eachvoronoi_all(
        job.qh,
        data as *mut q::FILE,
        Some(record_center_ridge),
        (*job.qh).UPPERdelaunay,
        q::qh_RIDGE_qh_RIDGEall,
        1,
    );
    for ridge in job.ridges.iter_mut().filter(|ridge| !ridge.unbounded) {
        for &facet in &ridge.facets {
            let vertex = voronoi_vertex(job.qh, facet);
            ridge.vertices.push(vertex);
        }
    }
}

unsafe fn voronoi_vertex(qh: *mut q::qhT, facet: *mut q::facetT) -> Vec3 {
    let center = qh_facetcenter(qh, (*facet).vertices);
    let vertex = [*center, *center.add(1), *center.add(2)];
    q::qh_memfree(qh, center as *mut c_void, (*qh).center_size);
    vertex
}

unsafe extern "C" fn record_center_ridge(
    qh: *mut q::qhT,
    context: *mut q::FILE,
    vertex: *mut q::vertexT,
    vertex_a: *mut q::vertexT,
    centers: *mut q::setT,
    _unbounded: c_uint,
) {
    let job = &mut *(context as *mut RidgeJob);
    let first = q::qh_pointid(qh, (*vertex).point) as usize;
    let second = q::qh_pointid(qh, (*vertex_a).point) as usize;
    let other = match (first, second) {
        (0, other) | (other, 0) => other,
        _ => return,
    };
    // The point at infinity added by `Qz` is never part of a reported ridge.
    if other >= job.n_points {
        return;
    }
    let facets = set_elements(qh, centers);
    // SciPy marks facets without a Voronoi vertex number as vertex -1.
    let unbounded = facets.iter().any(|&facet| (*facet).visitid == 0);
    job.ridges.push(CenterRidge { other, facets, unbounded, vertices: Vec::new() });
}

unsafe fn set_elements(qh: *mut q::qhT, set: *mut q::setT) -> Vec<*mut q::facetT> {
    if set.is_null() {
        return Vec::new();
    }
    let size = q::qh_setsize(qh, set).max(0) as usize;
    let elements = (*set).e.as_ptr();
    (0..size).map(|index| (*elements.add(index)).p as *mut q::facetT).collect()
}

#[cfg(test)]
mod tests {
    use super::{center_neighbors, solid_angle, VoronoiError};

    #[test]
    fn tetrahedron_center_neighbors() {
        let points = vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        assert_eq!(center_neighbors(&points).unwrap(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn hull_point_has_unbounded_cell() {
        let points = vec![
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        assert_eq!(center_neighbors(&points), Err(VoronoiError::UnboundedCell));
    }

    #[test]
    fn octahedron_inside_cube_shell() {
        let mut points = vec![[0.0, 0.0, 0.0]];
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let mut point = [0.0; 3];
                point[axis] = sign;
                points.push(point);
            }
        }
        for corner in 0..8 {
            let pick = |bit: usize| if corner & bit == 0 { -3.0 } else { 3.0 };
            points.push([pick(1), pick(2), pick(4)]);
        }
        assert_eq!(center_neighbors(&points).unwrap(), vec![1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn too_few_points_is_a_qhull_error() {
        let points = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!(matches!(center_neighbors(&points), Err(VoronoiError::Qhull(_))));
    }

    #[test]
    fn non_finite_points_are_invalid() {
        let points = vec![[0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0]];
        assert!(matches!(center_neighbors(&points), Err(VoronoiError::InvalidInput(_))));
    }

    #[test]
    fn degenerate_triangle_counts_as_positive_solid_angle() {
        let collapsed = [[1.0, 0.0, 0.0]; 3];
        assert!(solid_angle([0.0; 3], &collapsed) > 0.0);
        assert_eq!(solid_angle([0.0; 3], &collapsed[..2]), 0.0);
    }
}
