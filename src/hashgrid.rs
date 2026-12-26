//! Dynamic, unbounded spatial hash grid.
//!
//! Space is cut into cubes of edge `cell_size`; only *occupied* cells exist, in
//! a `HashMap` from integer cell coordinates to the ids of the atoms inside.
//! Unlike `UniformGrid` (static CSR arrays over a bounding box) there is no
//! bounding box, so points can be inserted and removed anywhere at any time.
//!
//! Ids are slot indices into `points`. Removing an atom frees its slot (it goes
//! on a free list) and a later insert reuses the slot, so ids of surviving atoms
//! never change.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::grid::DEFAULT_CELL_SIZE;
use crate::index::{QueryStats, SpatialIndex, is_invalid_radius_query};
use crate::point::Point3;
use crate::trace::{Aabb, NoTrace, SearchTrace, TracedQuery, Tracer};

/// A spatial index that supports updates after construction.
pub trait DynamicIndex: SpatialIndex {
    /// Adds a point and returns its id (a freed id is reused if one exists).
    fn insert(&mut self, p: Point3) -> u32;
    /// Removes the atom `id`. Returns false if `id` is out of range or already free.
    fn remove(&mut self, id: u32) -> bool;
}

type Cell = (i32, i32, i32);

/// Lightweight non-cryptographic hasher for 3D integer cell keys `(i32, i32, i32)`.
/// Replaces SipHash-1-3 with integer mixing + Murmur3 finalizer (zero dependencies).
#[derive(Default)]
struct CellHasher(u64);

impl Hasher for CellHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0.rotate_left(5) ^ (i as u32 as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x
    }
}

type CellMap = HashMap<Cell, Vec<u32>, BuildHasherDefault<CellHasher>>;

/// Largest |cell coordinate| accepted. Far below `i32::MAX`, so the query
/// range `q +/- r` (clamped to this limit) and its arithmetic cannot overflow.
const MAX_CELL_COORD: f32 = (1u32 << 30) as f32;

/// Complexity (n live atoms, C occupied cells, k hits, m = atoms in scanned cells):
/// - insert O(1) expected (one hash lookup + `Vec::push`); remove O(1) expected
///   plus a linear scan of the atom's cell (O(cell population)).
/// - build via `from_points` O(n) expected.
/// - query: min(cells in range, C) cell probes, then O(m) distance tests and
///   O(k log k) for the sort. With cell edge ~ r and roughly uniform density
///   that is O(1 + k log k) expected. Worst case O(n): everything in one cell.
/// - space O(n + C), independent of the extent of the data (unlike a dense grid).
pub struct HashGrid {
    /// Slot `id` holds the point, or `None` if the slot is free.
    points: Vec<Option<Point3>>,
    /// Ids of free slots, reused LIFO.
    free: Vec<u32>,
    cells: CellMap,
    cell_size: f32,
    inv_cell_size: f32,
}

impl HashGrid {
    /// Empty grid. Panics unless `cell_size` is positive and finite.
    pub fn new(cell_size: f32) -> Self {
        assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "cell_size must be positive and finite"
        );
        Self {
            points: Vec::new(),
            free: Vec::new(),
            cells: CellMap::default(),
            cell_size,
            inv_cell_size: 1.0 / cell_size,
        }
    }

    /// Grid containing `points`; point `i` gets id `i`. Panics like `insert`.
    pub fn from_points(points: &[Point3], cell_size: f32) -> Self {
        assert!(
            u32::try_from(points.len()).is_ok(),
            "atom indices are u32: at most u32::MAX points"
        );
        let mut g = Self::new(cell_size);
        g.points.reserve(points.len());
        for (i, &p) in points.iter().enumerate() {
            let cell = g.cell_of(p).unwrap_or_else(|| {
                panic!(
                    "HashGrid::insert: point {p:?} is non-finite or its cell index \
                     exceeds +/-2^30 at cell_size {}",
                    g.cell_size
                )
            });
            g.points.push(Some(p));
            g.cells.entry(cell).or_default().push(i as u32);
        }
        g
    }

    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Number of live atoms.
    pub fn len(&self) -> usize {
        self.points.len() - self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of occupied cells (empty cells are dropped on removal).
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    /// The point stored under `id`, or `None` if the id is free or out of range.
    pub fn point(&self, id: u32) -> Option<Point3> {
        self.points.get(id as usize).copied().flatten()
    }

    /// Estimated heap bytes of the whole structure, including the point slots
    /// (HashGrid owns its points, there is no outside copy):
    /// - slots: `points.capacity() * size_of::<Option<Point3>>()`
    /// - free list: `free.capacity() * 4`
    /// - cell vectors: sum of `capacity * 4` over all cells
    /// - hash map: `capacity * (size_of key + size_of Vec header + 1 control
    ///   byte)`, the layout of the std SwissTable. An estimate, not exact.
    pub fn memory_bytes(&self) -> usize {
        use std::mem::size_of;
        let slots = self.points.capacity() * size_of::<Option<Point3>>();
        let free = self.free.capacity() * size_of::<u32>();
        let vecs: usize = self
            .cells
            .values()
            .map(|v| v.capacity() * size_of::<u32>())
            .sum();
        let map = self.cells.capacity() * (size_of::<Cell>() + size_of::<Vec<u32>>() + 1);
        slots + free + vecs + map
    }

    /// Cell index along one axis, or `None` if `v` is non-finite or the index
    /// would leave +/- `MAX_CELL_COORD` (i32 overflow guard).
    fn axis_cell(&self, v: f32) -> Option<i32> {
        let t = (v * self.inv_cell_size).floor();
        (t.abs() <= MAX_CELL_COORD).then_some(t as i32)
    }

    fn cell_of(&self, p: Point3) -> Option<Cell> {
        Some((
            self.axis_cell(p.x)?,
            self.axis_cell(p.y)?,
            self.axis_cell(p.z)?,
        ))
    }

    /// Like `axis_cell` but saturating, for query ranges: coordinates outside
    /// the representable cells clamp to the limit (monotone, so nothing in
    /// range is missed; NaN maps to 0 and only occurs with NaN queries).
    fn axis_cell_clamped(&self, v: f32) -> i32 {
        (v * self.inv_cell_size)
            .floor()
            .clamp(-MAX_CELL_COORD, MAX_CELL_COORD) as i32
    }

    /// Squared distance along one axis from `v` to the slab of cell `i` (0 if
    /// inside), widened by a slack that covers float rounding of the cell
    /// assignment `floor(v / cs)`, which scales with the coordinate magnitude.
    /// This keeps pruning conservative, as in `UniformGrid`.
    fn gap_sq(&self, i: i32, v: f32) -> f32 {
        let lo = i as f32 * self.cell_size;
        let slack = 1e-5 * (self.cell_size + lo.abs());
        let (lo, hi) = (lo - slack, lo + self.cell_size + slack);
        let g = (lo - v).max(v - hi).max(0.0);
        g * g
    }

    /// Exact box of cell `c`, for the search trace.
    fn cell_box(&self, c: Cell) -> Aabb {
        let cs = self.cell_size;
        let lo = Point3::new(c.0 as f32 * cs, c.1 as f32 * cs, c.2 as f32 * cs);
        Aabb::new(lo, Point3::new(lo.x + cs, lo.y + cs, lo.z + cs))
    }

    /// Scans the atoms of one cell and reports it to `tracer`.
    #[allow(clippy::too_many_arguments)]
    fn scan<T: Tracer>(
        &self,
        cell: Cell,
        ids: &[u32],
        q: Point3,
        r_sq: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
    ) {
        stats.visit();
        let (calls_before, hits_before) = (stats.dist_sq_calls, out.len());
        for &id in ids {
            let p = self.points[id as usize].expect("cell lists only live atoms");
            if stats.within(p, q, r_sq) {
                out.push(id);
            }
        }
        tracer.scanned(
            T::cell(|| self.cell_box(cell)),
            0,
            stats.dist_sq_calls - calls_before,
            (out.len() - hits_before) as u64,
        );
    }
}

impl DynamicIndex for HashGrid {
    /// O(1) expected. Panics with a clear message if a coordinate is NaN or
    /// infinite, or so large that its cell index exceeds +/- 2^30 (it would
    /// risk i32 overflow); the grid is left unchanged in that case.
    fn insert(&mut self, p: Point3) -> u32 {
        let cell = self.cell_of(p).unwrap_or_else(|| {
            panic!(
                "HashGrid::insert: point {p:?} is non-finite or its cell index \
                 exceeds +/-2^30 at cell_size {}",
                self.cell_size
            )
        });
        let id = match self.free.pop() {
            Some(id) => {
                self.points[id as usize] = Some(p);
                id
            }
            None => {
                let id = u32::try_from(self.points.len())
                    .expect("atom indices are u32: at most u32::MAX points");
                self.points.push(Some(p));
                id
            }
        };
        self.cells.entry(cell).or_default().push(id);
        id
    }

    /// Expected O(1) hashing + O(population of the cell) to find the id, then
    /// `swap_remove` (cell order is irrelevant: results are sorted at the end).
    fn remove(&mut self, id: u32) -> bool {
        let Some(p) = self.point(id) else {
            return false;
        };
        let cell = self.cell_of(p).expect("stored points have valid cells");
        let ids = self.cells.get_mut(&cell).expect("live atom has a cell");
        let pos = ids
            .iter()
            .position(|&x| x == id)
            .expect("live atom is in its cell");
        ids.swap_remove(pos);
        if ids.is_empty() {
            self.cells.remove(&cell);
        }
        self.points[id as usize] = None;
        self.free.push(id);
        true
    }
}

impl SpatialIndex for HashGrid {
    /// Uses `DEFAULT_CELL_SIZE`; use `from_points` to choose the cell edge.
    fn build(points: &[Point3]) -> Self {
        Self::from_points(points, DEFAULT_CELL_SIZE)
    }

    /// Two strategies, whichever probes fewer cells:
    /// - range: enumerate the cells of the cube q +/- r and look each up;
    /// - occupied: iterate all C occupied cells (when the range is larger, e.g.
    ///   large r or a sparse grid).
    ///
    /// Both apply the same squared cell-box test, so they visit the same cells.
    /// `nodes_or_cells_visited` counts occupied cells scanned after pruning.
    fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats) {
        self.query(q, r, out, stats, &mut NoTrace);
    }
}

impl TracedQuery for HashGrid {
    fn radius_query_traced(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        trace: &mut SearchTrace,
    ) {
        trace.clear();
        self.query(q, r, out, stats, trace);
    }
}

impl HashGrid {
    /// The query body behind `radius_query`; `T` records the scanned cells.
    fn query<T: Tracer>(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
    ) {
        out.clear();
        if is_invalid_radius_query(q, r) || self.cells.is_empty() {
            return;
        }
        let r_sq = r * r;
        let qc = q.to_array();
        // Widen the range by the rounding slack of the cell assignment.
        let slack = 1e-5 * (self.cell_size + r + qc.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        let lo = qc.map(|v| self.axis_cell_clamped(v - r - slack));
        let hi = qc.map(|v| self.axis_cell_clamped(v + r + slack));
        let range_cells: f64 = (0..3)
            .map(|a| (hi[a] as f64 - lo[a] as f64) + 1.0)
            .product();

        if range_cells <= self.cells.len() as f64 {
            // Incremental pruning as in UniformGrid: a slab / row whose partial
            // gap already exceeds r^2 is skipped whole.
            for iz in lo[2]..=hi[2] {
                let dz = self.gap_sq(iz, qc[2]);
                if dz > r_sq {
                    continue;
                }
                for iy in lo[1]..=hi[1] {
                    let dzy = dz + self.gap_sq(iy, qc[1]);
                    if dzy > r_sq {
                        continue;
                    }
                    for ix in lo[0]..=hi[0] {
                        if dzy + self.gap_sq(ix, qc[0]) > r_sq {
                            continue;
                        }
                        if let Some(ids) = self.cells.get(&(ix, iy, iz)) {
                            self.scan((ix, iy, iz), ids, q, r_sq, out, stats, tracer);
                        }
                    }
                }
            }
        } else {
            for (&(ix, iy, iz), ids) in &self.cells {
                let d = self.gap_sq(ix, qc[0]) + self.gap_sq(iy, qc[1]) + self.gap_sq(iz, qc[2]);
                if d <= r_sq {
                    self.scan((ix, iy, iz), ids, q, r_sq, out, stats, tracer);
                }
            }
        }
        // Cells come in arbitrary (hash) order: sort, O(k log k).
        out.sort_unstable();
    }
}
