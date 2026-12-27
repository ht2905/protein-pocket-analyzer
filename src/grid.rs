//! Uniform grid (cell list) in a compact CSR layout.
//!
//! Space is cut into cubes of edge `cell_size`. Atom ids are stored grouped by
//! cell: `atom_ids[cell_start[c]..cell_start[c + 1]]` are the atoms of cell `c`.
//! No hashing and no per-cell allocation: two flat `u32` arrays.

use crate::index::{KBest, QueryStats, SpatialIndex, assert_valid_points, is_invalid_radius_query};
use crate::point::Point3;
use crate::trace::{Aabb, NoTrace, SearchTrace, TracedQuery, Tracer};

/// Cell edge used by `SpatialIndex::build`, which takes no parameters. Chosen
/// near typical query radii (4-10 A) so a query touches only a few cells.
pub const DEFAULT_CELL_SIZE: f32 = 4.0;
/// Upper bound on the number of cells; `cell_start` then costs at most 16 MiB.
const MAX_CELLS: usize = 4 * 1024 * 1024;

/// Complexity (n atoms, C cells, k hits, m = atoms in the scanned cells):
/// - build O(n + C): counting sort, no comparison sort.
/// - query O(cells in range + m + k), expected O(1 + k) with cell edge ~ r and
///   roughly uniform density. Hits come out in cell order, not sorted by id.
///   Worst case O(n): clustered data in one cell, or r large against the cell
///   size (the cell range covers the whole grid).
/// - knn_query: see its own docs.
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

    /// Cell edge that puts `per_cell` points into a cell on average over the
    /// bounding box: `(per_cell * V / n)^(1/3)`. This is the usual tuning when
    /// no radius is known (k-NN). It only sees the mean density, so skewed data
    /// still gets overfull and empty cells. Flat axes (zero extent) are left out
    /// of the volume; without any extent the default edge is returned.
    pub fn cell_size_for_occupancy(points: &[Point3], per_cell: f32) -> f32 {
        assert!(
            per_cell > 0.0 && per_cell.is_finite(),
            "per_cell must be positive and finite"
        );
        let Some(b) = Aabb::try_of_points(points.iter().copied()) else {
            return DEFAULT_CELL_SIZE;
        };
        let (lo, hi) = (b.lo.to_array(), b.hi.to_array());
        let extents = [0, 1, 2].map(|a| hi[a] as f64 - lo[a] as f64);
        let (mut volume, mut axes) = (1.0f64, 0);
        for e in extents.into_iter().filter(|&e| e > 0.0) {
            volume *= e;
            axes += 1;
        }
        let edge = (per_cell as f64 * volume / points.len() as f64).powf(1.0 / axes as f64) as f32;
        if axes > 0 && edge > 0.0 && edge.is_finite() {
            edge
        } else {
            DEFAULT_CELL_SIZE
        }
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

    /// Exact k-NN by expanding rings of cells. Clears `out`, then fills it with
    /// the `k` nearest atom indices to `q` (all of them if `k >= n`), ordered by
    /// ascending `(dist_sq, atom_idx)`: the same list as `KdTree::knn_query` and
    /// `BruteForce::knn_query`. Returns empty with zero work if `k == 0`, the
    /// grid is empty, or `q` is non-finite.
    ///
    /// Ring m holds the cells at Chebyshev distance m from the cell of `q`
    /// (clamped to the grid if `q` is outside). The search scans ring 0, 1, 2, ...
    /// into a max-heap of the k best atoms and stops as soon as no later ring can
    /// improve it (`beyond_ring_sq`), or when the rings have left the grid. Inside
    /// a ring, cells farther than the current k-th distance are skipped.
    ///
    /// Complexity (m = atoms in the scanned cells, R = last ring):
    /// - O(R^3 + m log k). With ~c atoms in every cell, R = O((k / c)^(1/3)), so
    ///   expected O(k log k) for constant c, independent of n.
    /// - Worst case O(C + n log k): in empty space the rings walk many empty cells
    ///   (never more than all C), and a crowded cell is always scanned whole.
    ///   One global cell size cannot avoid both on strongly skewed data.
    ///
    /// `nodes_or_cells_visited` counts scanned cells, empty ones included.
    pub fn knn_query(&self, q: Point3, k: usize, out: &mut Vec<u32>, stats: &mut QueryStats) {
        out.clear();
        if k == 0 || self.atom_ids.is_empty() || !q.is_finite() {
            return;
        }
        let qc = q.to_array();
        let center = [0, 1, 2].map(|a| self.axis_cell(a, qc[a]));
        let mut best = KBest::new(k.min(self.atom_ids.len()));
        for ring in 0.. {
            self.scan_ring(q, center, ring, &mut best, stats);
            match self.beyond_ring_sq(qc, center, ring) {
                // Strict: at equality a tie with a smaller index may follow.
                Some(d) if d <= best.bound() => {}
                _ => break,
            }
        }
        best.write_sorted(out);
    }

    /// Lower bound of the squared distance from `q` to any cell in the rings
    /// after `ring`, or `None` if the grid has no such cell. O(1).
    ///
    /// Such a cell lies more than `ring` steps from `center` along some axis, on
    /// one of two sides. Per side, the nearest candidate is the slab `ring + 1`
    /// steps away. On the other two axes no cell is closer than the center cell,
    /// whose gap is 0 unless `q` is outside the grid. All gaps start at the real
    /// `q`, not at its clamped cell.
    fn beyond_ring_sq(&self, q: [f32; 3], center: [usize; 3], ring: usize) -> Option<f32> {
        let base = [0, 1, 2].map(|a| self.gap_sq(a, center[a], q[a]));
        let step = ring + 1;
        let mut nearest: Option<f32> = None;
        for a in 0..3 {
            let below = center[a].checked_sub(step);
            let above = Some(center[a] + step).filter(|&i| i < self.dims[a]);
            for i in [below, above].into_iter().flatten() {
                let mut g = base;
                g[a] = self.gap_sq(a, i, q[a]);
                let d = g[0] + g[1] + g[2];
                nearest = Some(nearest.map_or(d, |n| n.min(d)));
            }
        }
        nearest
    }

    /// Offers the atoms of all cells of one ring to `best`, skipping cells that
    /// are farther than the current k-th distance.
    ///
    /// The gaps are summed in the order x + y + z, like `dist_sq`. f32 rounding
    /// is monotone, so a cell's bound never exceeds the computed distance of an
    /// atom inside it, however far away `q` is.
    fn scan_ring(
        &self,
        q: Point3,
        center: [usize; 3],
        ring: usize,
        best: &mut KBest,
        stats: &mut QueryStats,
    ) {
        let qc = q.to_array();
        let [nx, ny, _] = self.dims;
        let lo = center.map(|c| c.saturating_sub(ring));
        let hi = [0, 1, 2].map(|a| (center[a] + ring).min(self.dims[a] - 1));
        for iz in lo[2]..=hi[2] {
            let gz = self.gap_sq(2, iz, qc[2]);
            if gz > best.bound() {
                continue;
            }
            for iy in lo[1]..=hi[1] {
                let gy = self.gap_sq(1, iy, qc[1]);
                if gy + gz > best.bound() {
                    continue;
                }
                // On a z or y face of the ring the whole x row belongs to it,
                // otherwise only its two end cells, so a ring costs O(ring^2).
                let on_face = iz.abs_diff(center[2]) == ring || iy.abs_diff(center[1]) == ring;
                let mut ix = lo[0];
                while ix <= hi[0] {
                    if !on_face && ix.abs_diff(center[0]) < ring {
                        ix = center[0] + ring; // jump over the inner rings
                        continue;
                    }
                    if self.gap_sq(0, ix, qc[0]) + gy + gz <= best.bound() {
                        stats.visit();
                        let c = (iz * ny + iy) * nx + ix;
                        let start = self.cell_start[c] as usize;
                        let end = self.cell_start[c + 1] as usize;
                        for (&p, &id) in self.points[start..end]
                            .iter()
                            .zip(&self.atom_ids[start..end])
                        {
                            best.offer(stats.dist_sq(p, q), id);
                        }
                    }
                    ix += 1;
                }
            }
        }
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
