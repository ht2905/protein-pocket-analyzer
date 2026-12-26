//! Uniform grid (cell list) in a compact CSR layout.
//!
//! Space is cut into cubes of edge `cell_size`. Atom ids are stored grouped by
//! cell: `atom_ids[cell_start[c]..cell_start[c + 1]]` are the atoms of cell `c`.
//! No hashing and no per-cell allocation: two flat `u32` arrays.

use crate::index::{QueryStats, SpatialIndex, assert_valid_points, is_invalid_radius_query};
use crate::point::Point3;
use crate::trace::{Aabb, NoTrace, SearchTrace, TracedQuery, Tracer};

/// Cell edge used by `SpatialIndex::build`, which takes no parameters. Chosen
/// near typical query radii (4-10 A) so a query touches only a few cells.
pub const DEFAULT_CELL_SIZE: f32 = 4.0;
/// Upper bound on the number of cells; `cell_start` then costs at most 16 MiB.
const MAX_CELLS: usize = 4 * 1024 * 1024;

/// Complexity (n atoms, C cells, k hits, m = atoms in the scanned cells):
/// - build O(n + C): counting sort, no comparison sort.
/// - query O(cells in range + m + k log k). With cell edge ~ r and roughly
///   uniform density, m is O(1) expected, so the query is O(1 + k log k).
///   Worst case O(n): clustered data in one cell, or r large against the cell
///   size (the cell range covers the whole grid).
/// - space O(n + C) words.
pub struct UniformGrid {
    /// Atom positions permuted into cell order for sequential L1 cache scans.
    points: Vec<Point3>,
    /// Min corner of the bounding box = corner of cell (0, 0, 0).
    origin: [f32; 3],
    cell_size: f32,
    inv_cell_size: f32,
    /// Safety margin for float rounding, see `new_slack`.
    slack: f32,
    /// Cells per axis. Cell (ix, iy, iz) has flat id `(iz * ny + iy) * nx + ix`.
    dims: [usize; 3],
    /// Prefix sums of cell populations, length C + 1.
    cell_start: Vec<u32>,
    /// Atom indices grouped by cell, ascending inside each cell, length n.
    atom_ids: Vec<u32>,
}

impl UniformGrid {
    /// Builds the grid with the given cell edge. The edge is enlarged if the
    /// cell count would exceed `MAX_CELLS`. Panics unless `cell_size` is
    /// positive and finite, `points.len() <= u32::MAX`, and all points are finite.
    pub fn with_cell_size(points: &[Point3], cell_size: f32) -> Self {
        assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "cell_size must be positive and finite"
        );
        assert_valid_points(points);

        // Bounding box. Empty input gets a degenerate box at the origin.
        let (lo, hi) = match Aabb::try_of_points(points.iter().copied()) {
            Some(b) => (b.lo.to_array(), b.hi.to_array()),
            None => ([0.0; 3], [0.0; 3]),
        };
        // Compute extent and cell-edge scaling in f64 so extreme finite
        // coordinates (e.g. +/-1e38) cannot overflow f32 or usize.
        let extent = [0, 1, 2].map(|a| hi[a] as f64 - lo[a] as f64);

        let mut cs_f64 = cell_size as f64;
        let dims = loop {
            let inv = 1.0 / cs_f64;
            let dims_f = [0, 1, 2].map(|a| (extent[a] * inv).floor() + 1.0);
            let cells: f64 = dims_f.iter().product();
            if cells <= MAX_CELLS as f64 {
                break dims_f.map(|d| d as usize);
            }
            cs_f64 *= ((cells / MAX_CELLS as f64).cbrt() * 1.01).max(1.01);
            assert!(
                cs_f64.is_finite() && (cs_f64 as f32).is_finite(),
                "cell_size overflowed f32 for coordinate extent"
            );
        };
        let cs = cs_f64 as f32;
        let inv = (1.0 / cs_f64) as f32;

        let max_abs = lo
            .iter()
            .chain(hi.iter())
            .fold(0.0f32, |m, v| m.max(v.abs()));
        let mut grid = Self {
            points: Vec::new(),
            origin: lo,
            cell_size: cs,
            inv_cell_size: inv,
            slack: Self::new_slack(cs, max_abs),
            dims,
            cell_start: Vec::new(),
            atom_ids: Vec::new(),
        };

        // Counting sort without cloning `start`: allocate C + 2 slots, count
        // cell c into start[c + 2], prefix-sum, then use start[c + 1] as the
        // write cursor while scattering both atom ids and points into cell order.
        let num_cells = dims[0] * dims[1] * dims[2];
        let cell_of: Vec<u32> = points.iter().map(|&p| grid.cell_of(p) as u32).collect();
        let mut start = vec![0u32; num_cells + 2];
        for &c in &cell_of {
            start[c as usize + 2] += 1;
        }
        for c in 1..start.len() {
            start[c] += start[c - 1];
        }
        let mut ids = vec![0u32; points.len()];
        let mut sorted_points = vec![Point3::default(); points.len()];
        for (i, &c) in cell_of.iter().enumerate() {
            let dst = start[c as usize + 1] as usize;
            start[c as usize + 1] += 1;
            ids[dst] = i as u32;
            sorted_points[dst] = points[i];
        }
        start.pop();
        debug_assert_eq!(start[num_cells] as usize, points.len());

        grid.points = sorted_points;
        grid.cell_start = start;
        grid.atom_ids = ids;
        grid
    }

    /// Margin by which cell boxes and the query cell range are widened. A
    /// point's cell comes from `floor((v - origin) / cs)`, which can differ by
    /// an ulp-level rounding error from the exact box `[i*cs, (i+1)*cs]`. The
    /// margin (several f32 ulps of the largest coordinate or cell edge) makes
    /// the pruning conservative, so no atom is ever lost to rounding. It costs
    /// only a negligible number of extra cells.
    fn new_slack(cell_size: f32, max_abs: f32) -> f32 {
        1e-5 * (cell_size + max_abs)
    }

    /// Cell index along `axis` containing coordinate `v`, clamped to the grid.
    /// Monotone in `v`, so a query range built from it never misses a point.
    #[inline]
    fn axis_cell(&self, axis: usize, v: f32) -> usize {
        let t = ((v - self.origin[axis]) * self.inv_cell_size).floor();
        t.clamp(0.0, (self.dims[axis] - 1) as f32) as usize
    }

    #[inline]
    fn cell_of(&self, p: Point3) -> usize {
        let c = p.to_array();
        let [ix, iy, iz] = [0, 1, 2].map(|a| self.axis_cell(a, c[a]));
        (iz * self.dims[1] + iy) * self.dims[0] + ix
    }

    /// Squared distance along one axis from `v` to the slab of cell `i`
    /// (0 if `v` is inside it), widened by `slack`.
    #[inline]
    fn gap_sq(&self, axis: usize, i: usize, v: f32) -> f32 {
        let lo = self.origin[axis] + i as f32 * self.cell_size - self.slack;
        let hi = lo + self.cell_size + 2.0 * self.slack;
        let g = (lo - v).max(v - hi).max(0.0);
        g * g
    }

    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    pub fn num_cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Bytes of the index arrays `cell_start` and `atom_ids`. The copy of the
    /// points is not counted; every index needs it (BruteForce is only that).
    pub fn memory_bytes(&self) -> usize {
        (self.cell_start.len() + self.atom_ids.len()) * std::mem::size_of::<u32>()
    }

    /// Same as `radius_query` but without the cell-box test: every cell of the
    /// clamped range is scanned. Exists to measure what AABB pruning saves.
    pub fn radius_query_unpruned(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
    ) {
        self.query(q, r, out, stats, false, &mut NoTrace);
    }

    /// Exact box of cell (ix, iy, iz), for the search trace.
    fn cell_box(&self, ix: usize, iy: usize, iz: usize) -> Aabb {
        let lo = [ix, iy, iz].map(|i| i as f32 * self.cell_size);
        let lo = Point3::new(
            self.origin[0] + lo[0],
            self.origin[1] + lo[1],
            self.origin[2] + lo[2],
        );
        let cs = self.cell_size;
        Aabb::new(lo, Point3::new(lo.x + cs, lo.y + cs, lo.z + cs))
    }

    /// The query body. `T` records the scanned cells (`NoTrace` on the normal path).
    fn query<T: Tracer>(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        prune: bool,
        tracer: &mut T,
    ) {
        out.clear();
        if is_invalid_radius_query(q, r) || self.atom_ids.is_empty() {
            return;
        }
        let r_sq = r * r;
        let qc = q.to_array();
        // Cell range of the cube q +/- r, clamped to the grid. Outside the
        // bounding box the range collapses onto edge cells, and the box test
        // below then rejects them without touching an atom.
        let lo = [0, 1, 2].map(|a| self.axis_cell(a, qc[a] - r - self.slack));
        let hi = [0, 1, 2].map(|a| self.axis_cell(a, qc[a] + r + self.slack));
        let [nx, ny, _] = self.dims;

        // The squared box distance is a sum of per-axis gaps, so it is built
        // incrementally: once the z (or z+y) part exceeds r^2, the whole slab
        // (row) is skipped. Same criterion as testing each cell box alone.
        for iz in lo[2]..=hi[2] {
            let dz = if prune {
                self.gap_sq(2, iz, qc[2])
            } else {
                0.0
            };
            if dz > r_sq {
                continue;
            }
            for iy in lo[1]..=hi[1] {
                let dzy = dz
                    + if prune {
                        self.gap_sq(1, iy, qc[1])
                    } else {
                        0.0
                    };
                if dzy > r_sq {
                    continue;
                }
                for ix in lo[0]..=hi[0] {
                    let d = dzy
                        + if prune {
                            self.gap_sq(0, ix, qc[0])
                        } else {
                            0.0
                        };
                    if d > r_sq {
                        continue;
                    }
                    stats.visit();
                    let (calls_before, hits_before) = (stats.dist_sq_calls, out.len());
                    let c = (iz * ny + iy) * nx + ix;
                    let start = self.cell_start[c] as usize;
                    let end = self.cell_start[c + 1] as usize;
                    for (&p, &id) in self.points[start..end]
                        .iter()
                        .zip(&self.atom_ids[start..end])
                    {
                        if stats.within(p, q, r_sq) {
                            out.push(id);
                        }
                    }
                    tracer.scanned(
                        T::cell(|| self.cell_box(ix, iy, iz)),
                        0,
                        stats.dist_sq_calls - calls_before,
                        (out.len() - hits_before) as u64,
                    );
                }
            }
        }
        // Each cell is ascending but the cells are visited in cell order, so
        // the union is not: sort, O(k log k).
        out.sort_unstable();
    }
}

impl SpatialIndex for UniformGrid {
    fn build(points: &[Point3]) -> Self {
        Self::with_cell_size(points, DEFAULT_CELL_SIZE)
    }

    fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats) {
        self.query(q, r, out, stats, true, &mut NoTrace);
    }
}

impl TracedQuery for UniformGrid {
    fn radius_query_traced(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        trace: &mut SearchTrace,
    ) {
        trace.clear();
        self.query(q, r, out, stats, true, trace);
    }
}
