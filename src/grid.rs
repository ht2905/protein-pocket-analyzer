//! Uniform grid (cell list) in a compact CSR layout.
//!
//! Space is cut into cubes of edge `cell_size`. Atom ids are stored grouped by
//! cell: `atom_ids[cell_start[c]..cell_start[c + 1]]` are the atoms of cell `c`.
//! No hashing and no per-cell allocation: two flat `u32` arrays.

use crate::index::{QueryStats, SpatialIndex};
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

fn coords(p: Point3) -> [f32; 3] {
    [p.x, p.y, p.z]
}

impl UniformGrid {
    /// Builds the grid with the given cell edge. The edge is enlarged if the
    /// cell count would exceed `MAX_CELLS`. Panics unless `cell_size` is
    /// positive and finite. Points must be finite.
    pub fn with_cell_size(points: &[Point3], cell_size: f32) -> Self {
        assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "cell_size must be positive and finite"
        );
        assert!(
            u32::try_from(points.len()).is_ok(),
            "atom indices are u32: at most u32::MAX points"
        );

        // Bounding box. Empty input gets a degenerate box at the origin.
        let (mut lo, mut hi) = match points.first() {
            Some(&p) => (coords(p), coords(p)),
            None => ([0.0; 3], [0.0; 3]),
        };
        for &p in points {
            let c = coords(p);
            for a in 0..3 {
                lo[a] = lo[a].min(c[a]);
                hi[a] = hi[a].max(c[a]);
            }
        }
        let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];

        // Dimensions; enlarge the cell edge until C <= MAX_CELLS. Each round
        // scales the edge by the cube root of the overshoot, so it converges
        // in a few iterations. The count is checked in f64 to avoid overflow.
        let mut cs = cell_size;
        let (inv, dims) = loop {
            let inv = 1.0 / cs;
            let dims = [0, 1, 2].map(|a| (extent[a] * inv).floor() as usize + 1);
            let cells: f64 = dims.iter().map(|&d| d as f64).product();
            if cells <= MAX_CELLS as f64 {
                break (inv, dims);
            }
            cs *= ((cells / MAX_CELLS as f64).cbrt() as f32 * 1.01).max(1.01);
        };

        let max_abs = lo
            .iter()
            .chain(hi.iter())
            .fold(0.0f32, |m, v| m.max(v.abs()));
        let mut grid = Self {
            points: points.to_vec(),
            origin: lo,
            cell_size: cs,
            inv_cell_size: inv,
            slack: Self::new_slack(cs, max_abs),
            dims,
            cell_start: Vec::new(),
            atom_ids: Vec::new(),
        };

        // Counting sort. Pass 1: population of each cell (stored one slot
        // ahead so the prefix sum below turns it into start offsets).
        let num_cells = dims[0] * dims[1] * dims[2];
        let cell_of: Vec<usize> = points.iter().map(|&p| grid.cell_of(p)).collect();
        let mut start = vec![0u32; num_cells + 1];
        for &c in &cell_of {
            start[c + 1] += 1;
        }
        for c in 0..num_cells {
            start[c + 1] += start[c];
        }
        // Pass 2: scatter. Visiting atoms in ascending order keeps every cell's
        // list ascending. `next` is the write cursor of each cell.
        let mut next = start.clone();
        let mut ids = vec![0u32; points.len()];
        for (i, &c) in cell_of.iter().enumerate() {
            ids[next[c] as usize] = i as u32;
            next[c] += 1;
        }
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
    fn axis_cell(&self, axis: usize, v: f32) -> usize {
        let t = ((v - self.origin[axis]) * self.inv_cell_size).floor();
        t.clamp(0.0, (self.dims[axis] - 1) as f32) as usize
    }

    fn cell_of(&self, p: Point3) -> usize {
        let c = coords(p);
        let [ix, iy, iz] = [0, 1, 2].map(|a| self.axis_cell(a, c[a]));
        (iz * self.dims[1] + iy) * self.dims[0] + ix
    }

    /// Squared distance along one axis from `v` to the slab of cell `i`
    /// (0 if `v` is inside it), widened by `slack`.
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
        // Negative or NaN radius: nothing can match, so do no work.
        if r.is_nan() || r < 0.0 || self.atom_ids.is_empty() {
            return;
        }
        let r_sq = r * r;
        let qc = coords(q);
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
                    let ids = &self.atom_ids
                        [self.cell_start[c] as usize..self.cell_start[c + 1] as usize];
                    for &id in ids {
                        if stats.within(self.points[id as usize], q, r_sq) {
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
