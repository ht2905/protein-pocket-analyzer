//! Dynamic 3D KD-Tree using tombstones, a pending delta buffer, and periodic rebuilds.
//!
//! Wraps the static flat-arena [`KdTree`] without changing its layout:
//! - Deletions mark `tree_alive[local_i] = false` (tombstone) or `swap_remove`
//!   from `pending` in O(1) using the inverse map `slot_loc`.
//! - Insertions append to `pending` in O(1).
//! - Queries search the static tree (filtering tombstones) and linearly scan `pending`.
//! - When `pending` or tombstones cross a threshold, `rebuild()` compacts live
//!   atoms into a fresh balanced `KdTree`.
//!
//! External slot IDs stay stable across rebuilds and reuse freed IDs LIFO,
//! matching [`crate::HashGrid`]'s [`DynamicIndex`] contract.

use std::mem::size_of;

use crate::hashgrid::DynamicIndex;
use crate::index::{QueryStats, SpatialIndex, assert_valid_points, is_invalid_radius_query};
use crate::kdtree::{KdTree, KdTreeConfig};
use crate::point::Point3;
use crate::trace::{Aabb, NoTrace, SearchTrace, TracedQuery, Tracer};

/// Default fraction of tombstoned tree entries that triggers a rebuild.
pub const DEFAULT_REBUILD_RATIO: f32 = 0.25;

/// Floor on rebuild thresholds so tiny trees don't thrash.
const MIN_REBUILD_THRESHOLD: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotLoc {
    Free,
    InTree(usize),
    Pending(usize),
}

pub struct DynamicKdTree {
    points: Vec<Option<Point3>>,
    slot_loc: Vec<SlotLoc>,
    free: Vec<u32>,
    tree: KdTree,
    tree_ids: Vec<u32>,
    tree_alive: Vec<bool>,
    pending: Vec<u32>,
    deleted_in_tree: usize,
    config: KdTreeConfig,
    rebuild_ratio: f32,
    /// Instrumentation only: number of `rebuild()` calls (explicit or triggered).
    rebuilds: u64,
}

impl Default for DynamicKdTree {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicKdTree {
    /// Empty dynamic KD-Tree with default `KdTreeConfig` and `DEFAULT_REBUILD_RATIO`.
    pub fn new() -> Self {
        Self::with_config(KdTreeConfig::default(), DEFAULT_REBUILD_RATIO)
    }

    /// Empty dynamic KD-Tree with an explicit config and tombstone rebuild ratio in `(0, 1]`.
    pub fn with_config(config: KdTreeConfig, rebuild_ratio: f32) -> Self {
        assert!(config.leaf_capacity > 0, "leaf_capacity must be >= 1");
        assert!(
            rebuild_ratio.is_finite() && rebuild_ratio > 0.0 && rebuild_ratio <= 1.0,
            "rebuild_ratio must be finite and in (0, 1]"
        );
        Self {
            points: Vec::new(),
            slot_loc: Vec::new(),
            free: Vec::new(),
            tree: KdTree::with_config(&[], config),
            tree_ids: Vec::new(),
            tree_alive: Vec::new(),
            pending: Vec::new(),
            deleted_in_tree: 0,
            config,
            rebuild_ratio,
            rebuilds: 0,
        }
    }

    /// Builds directly from `points`; atom `i` receives permanent external id `i`.
    pub fn from_points(points: &[Point3]) -> Self {
        Self::from_points_with_config(points, KdTreeConfig::default(), DEFAULT_REBUILD_RATIO)
    }

    /// Builds directly from `points` with explicit `KdTreeConfig` and `rebuild_ratio`.
    pub fn from_points_with_config(
        points: &[Point3],
        config: KdTreeConfig,
        rebuild_ratio: f32,
    ) -> Self {
        assert!(config.leaf_capacity > 0, "leaf_capacity must be >= 1");
        assert!(
            rebuild_ratio.is_finite() && rebuild_ratio > 0.0 && rebuild_ratio <= 1.0,
            "rebuild_ratio must be finite and in (0, 1]"
        );
        assert_valid_points(points);

        let n = points.len();
        Self {
            points: points.iter().copied().map(Some).collect(),
            slot_loc: (0..n).map(SlotLoc::InTree).collect(),
            free: Vec::new(),
            tree: KdTree::with_config(points, config),
            tree_ids: (0..n as u32).collect(),
            tree_alive: vec![true; n],
            pending: Vec::new(),
            deleted_in_tree: 0,
            config,
            rebuild_ratio,
            rebuilds: 0,
        }
    }

    /// Number of live atoms.
    pub fn len(&self) -> usize {
        self.points.len() - self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The point stored under `id`, or `None` if the id is free or out of range.
    pub fn point(&self, id: u32) -> Option<Point3> {
        self.points.get(id as usize).copied().flatten()
    }

    /// Number of atoms inserted since the last rebuild.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Number of tombstoned entries remaining in the static tree.
    pub fn deleted_in_tree(&self) -> usize {
        self.deleted_in_tree
    }

    /// Number of full rebuilds so far (the O(n log n) steps that amortized
    /// insert/remove cost is paid with). Building via `from_points` is not counted.
    pub fn rebuild_count(&self) -> u64 {
        self.rebuilds
    }

    /// Estimated heap bytes of the wrapper arrays and static tree arena.
    pub fn memory_bytes(&self) -> usize {
        self.points.len() * size_of::<Option<Point3>>()
            + self.slot_loc.len() * size_of::<SlotLoc>()
            + self.free.len() * size_of::<u32>()
            + self.tree.memory_bytes()
            + self.tree_ids.len() * size_of::<u32>()
            + self.tree_alive.len() * size_of::<bool>()
            + self.pending.len() * size_of::<u32>()
    }

    /// Compacts all live atoms into a fresh balanced static `KdTree`.
    pub fn rebuild(&mut self) {
        self.rebuilds += 1;
        let live = self.len();
        let mut live_pts = Vec::with_capacity(live);
        let mut new_tree_ids = Vec::with_capacity(live);
        for (id, &opt) in self.points.iter().enumerate() {
            if let Some(p) = opt {
                let local_i = live_pts.len();
                live_pts.push(p);
                new_tree_ids.push(id as u32);
                self.slot_loc[id] = SlotLoc::InTree(local_i);
            }
        }
        self.tree = KdTree::with_config(&live_pts, self.config);
        self.tree_ids = new_tree_ids;
        self.tree_alive = vec![true; live_pts.len()];
        self.pending.clear();
        self.deleted_in_tree = 0;
        debug_assert_eq!(self.tree_ids.len(), live);
        debug_assert_eq!(self.tree_alive.len(), live);
    }

    fn pending_limit(&self) -> usize {
        ((self.len() as f32).sqrt() as usize).max(MIN_REBUILD_THRESHOLD)
    }

    fn delete_limit(&self) -> usize {
        ((self.rebuild_ratio * self.tree_ids.len() as f32) as usize).max(MIN_REBUILD_THRESHOLD)
    }

    fn clear_tree(&mut self) {
        self.tree = KdTree::with_config(&[], self.config);
        self.tree_ids.clear();
        self.tree_alive.clear();
        self.pending.clear();
        self.deleted_in_tree = 0;
    }
}

impl DynamicIndex for DynamicKdTree {
    fn insert(&mut self, p: Point3) -> u32 {
        p.assert_finite();
        let id = if let Some(id) = self.free.pop() {
            id
        } else {
            let id = u32::try_from(self.points.len())
                .expect("atom indices are u32: at most u32::MAX points");
            self.points.push(None);
            self.slot_loc.push(SlotLoc::Free);
            id
        };

        let pos = self.pending.len();
        self.points[id as usize] = Some(p);
        self.slot_loc[id as usize] = SlotLoc::Pending(pos);
        self.pending.push(id);

        if self.pending.len() >= self.pending_limit() {
            self.rebuild();
        }
        id
    }

    fn remove(&mut self, id: u32) -> bool {
        let Some(loc) = self.slot_loc.get(id as usize).copied() else {
            return false;
        };
        match loc {
            SlotLoc::Free => return false,
            SlotLoc::InTree(local_i) => {
                debug_assert!(self.tree_alive[local_i], "tombstone removed twice");
                self.tree_alive[local_i] = false;
                self.deleted_in_tree += 1;
                debug_assert!(self.deleted_in_tree <= self.tree_ids.len());
            }
            SlotLoc::Pending(pos) => {
                self.pending.swap_remove(pos);
                if pos < self.pending.len() {
                    let moved_id = self.pending[pos];
                    self.slot_loc[moved_id as usize] = SlotLoc::Pending(pos);
                }
            }
        }

        self.points[id as usize] = None;
        self.slot_loc[id as usize] = SlotLoc::Free;
        self.free.push(id);

        if self.is_empty() {
            self.clear_tree();
        } else if self.deleted_in_tree >= self.delete_limit() {
            self.rebuild();
        }
        true
    }
}

impl SpatialIndex for DynamicKdTree {
    fn build(points: &[Point3]) -> Self {
        Self::from_points(points)
    }

    fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats) {
        self.query(q, r, out, stats, &mut NoTrace);
    }
}

impl TracedQuery for DynamicKdTree {
    /// Regions of the static tree (see `KdTree`), plus one scanned region for
    /// the pending buffer: the bounding box of the pending atoms, at depth 0.
    /// A leaf's `hits` may include tombstoned atoms, which are dropped later.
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

impl DynamicKdTree {
    /// The query body behind `radius_query`; `T` records the trace.
    fn query<T: Tracer>(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
    ) {
        out.clear();
        if is_invalid_radius_query(q, r) || self.is_empty() {
            return;
        }

        if !self.tree_ids.is_empty() {
            self.tree.query_unsorted(q, r, out, stats, tracer);
            // Filter tombstones and map local tree ids -> external slot ids in place
            // (zero temporary allocation and avoids sorting twice).
            let mut write = 0;
            for read in 0..out.len() {
                let li = out[read] as usize;
                if self.tree_alive[li] {
                    out[write] = self.tree_ids[li];
                    write += 1;
                }
            }
            out.truncate(write);
        }

        if !self.pending.is_empty() {
            stats.visit();
            let (calls_before, hits_before) = (stats.dist_sq_calls, out.len());
            let r_sq = r * r;
            for &id in &self.pending {
                let p = self.points[id as usize].expect("pending holds only live atoms");
                if stats.within(p, q, r_sq) {
                    out.push(id);
                }
            }
            let pending_box =
                || Aabb::of_points(self.pending.iter().filter_map(|&id| self.point(id)));
            tracer.scanned(
                T::cell(pending_box),
                0,
                stats.dist_sq_calls - calls_before,
                (out.len() - hits_before) as u64,
            );
        }

        out.sort_unstable();
    }
}
