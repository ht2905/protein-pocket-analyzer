//! The common interface of all spatial indices, and the shared work counters.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::point::{Point3, dist_sq};

/// Algorithmic work done by queries. Counters accumulate; they are never reset
/// by an index, so a harness can sum work over many queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryStats {
    /// Main work metric: number of point-to-point distance computations.
    pub dist_sq_calls: u64,
    /// Secondary metric: tree nodes or grid cells touched.
    pub nodes_or_cells_visited: u64,
}

impl QueryStats {
    /// Computes squared Euclidean distance and increments `dist_sq_calls`.
    /// Every distance evaluation in an index should go through here or `within`.
    #[inline]
    pub fn dist_sq(&mut self, a: Point3, b: Point3) -> f32 {
        self.dist_sq_calls += 1;
        dist_sq(a, b)
    }

    /// The single shared counting helper: the only place `dist_sq_calls` is
    /// incremented. Returns `dist_sq(a, b) <= r_sq` (inclusive boundary), so
    /// every index uses the same arithmetic and the same boundary rule.
    ///
    /// Indices may prune cells/nodes with their own geometry, but pruning must
    /// be conservative (never discard a region that could hold a hit); the final
    /// accept/reject decision for a point always goes through here.
    #[inline]
    pub fn within(&mut self, a: Point3, b: Point3, r_sq: f32) -> bool {
        self.dist_sq(a, b) <= r_sq
    }

    /// Records one visited node or cell.
    #[inline]
    pub fn visit(&mut self) {
        self.nodes_or_cells_visited += 1;
    }
}

/// A k-NN candidate, ordered by `(dist_sq, idx)`.
#[derive(Clone, Copy, Debug)]
struct KnnEntry {
    dist_sq: f32,
    idx: u32,
}

impl PartialEq for KnnEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq.total_cmp(&other.dist_sq) == Ordering::Equal && self.idx == other.idx
    }
}

impl Eq for KnnEntry {}

impl PartialOrd for KnnEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KnnEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist_sq
            .total_cmp(&other.dist_sq)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// The k best candidates of a k-NN query: a max-heap bounded to `k` entries.
///
/// Shared by all pruning indices, so they break ties identically: the result
/// is the first `k` atoms in ascending `(dist_sq, idx)` order whatever order
/// the atoms are offered in. `offer` costs O(log k), or O(1) if rejected.
pub(crate) struct KBest {
    k: usize,
    heap: BinaryHeap<KnnEntry>,
}

impl KBest {
    /// `k` must be positive. Allocates `k` slots, so cap it at the atom count.
    pub(crate) fn new(k: usize) -> Self {
        debug_assert!(k > 0);
        Self {
            k,
            heap: BinaryHeap::with_capacity(k),
        }
    }

    #[inline]
    pub(crate) fn offer(&mut self, dist_sq: f32, idx: u32) {
        let entry = KnnEntry { dist_sq, idx };
        if self.heap.len() < self.k {
            self.heap.push(entry);
        } else if let Some(mut worst) = self.heap.peek_mut()
            && entry < *worst
        {
            *worst = entry;
        }
    }

    /// Current k-th squared distance, infinite while fewer than `k` atoms are
    /// known. A region may be skipped only if its lower bound is strictly
    /// greater: at equality it can still hold a tie with a smaller index.
    #[inline]
    pub(crate) fn bound(&self) -> f32 {
        if self.heap.len() < self.k {
            f32::INFINITY
        } else {
            self.heap.peek().map_or(f32::INFINITY, |e| e.dist_sq)
        }
    }

    /// Appends the kept indices to `out`, ascending by `(dist_sq, idx)`.
    pub(crate) fn write_sorted(self, out: &mut Vec<u32>) {
        out.extend(self.heap.into_sorted_vec().into_iter().map(|e| e.idx));
    }
}

/// Shared boundary check for radius queries across all indices: negative/NaN
/// radii and non-finite query coordinates always yield an empty result with
/// zero work.
#[inline]
pub(crate) fn is_invalid_radius_query(q: Point3, r: f32) -> bool {
    r.is_nan() || r < 0.0 || !q.is_finite()
}

/// Shared build-time boundary check: atom indices fit in `u32` and all
/// coordinates are finite.
pub(crate) fn assert_valid_points(points: &[Point3]) {
    assert!(
        u32::try_from(points.len()).is_ok(),
        "atom indices are u32: at most u32::MAX points"
    );
    for (i, &p) in points.iter().enumerate() {
        assert!(p.is_finite(), "point {i} has non-finite coordinate: {p:?}");
    }
}

pub trait SpatialIndex {
    /// Builds the index. Point `i` of `points` has atom index `i`.
    /// Panics if `points.len() > u32::MAX` or any coordinate is non-finite.
    fn build(points: &[Point3]) -> Self
    where
        Self: Sized;

    /// Clears `out`, then fills it with the indices of all points `p` with
    /// `dist(p, q) <= r`, in any order. Work is added to `stats`.
    /// A negative/NaN `r` or non-finite `q` yields an empty result with no work.
    fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats);
}

/// A spatial index that supports updates after construction.
pub trait DynamicIndex: SpatialIndex {
    /// Adds a point and returns its id (a freed id is reused if one exists).
    fn insert(&mut self, p: Point3) -> u32;
    /// Removes the atom `id`. Returns false if `id` is out of range or already free.
    fn remove(&mut self, id: u32) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_zero() {
        let s = QueryStats::default();
        assert_eq!((s.dist_sq_calls, s.nodes_or_cells_visited), (0, 0));
    }

    #[test]
    fn within_counts_each_call() {
        let mut s = QueryStats::default();
        let o = Point3::default();
        let p = Point3::new(1.0, 0.0, 0.0);
        s.within(o, p, 4.0);
        s.within(o, p, 0.5);
        assert_eq!(s.dist_sq_calls, 2);
        assert_eq!(s.nodes_or_cells_visited, 0);
    }

    #[test]
    fn within_boundary_is_inclusive() {
        let mut s = QueryStats::default();
        let o = Point3::default();
        let p = Point3::new(3.0, 4.0, 0.0);
        assert!(s.within(o, p, 25.0));
        assert!(!s.within(o, p, 24.99));
    }

    #[test]
    fn visit_counts_only_visits() {
        let mut s = QueryStats::default();
        s.visit();
        s.visit();
        assert_eq!((s.dist_sq_calls, s.nodes_or_cells_visited), (0, 2));
    }

    #[test]
    fn kbest_result_does_not_depend_on_offer_order() {
        let offers = [(4.0, 7), (1.0, 3), (4.0, 2), (4.0, 5), (9.0, 0)];
        for shift in 0..offers.len() {
            let mut best = KBest::new(3);
            for i in 0..offers.len() {
                assert_eq!(best.bound() == f32::INFINITY, i < 3);
                let (d, id) = offers[(i + shift) % offers.len()];
                best.offer(d, id);
            }
            assert_eq!(best.bound(), 4.0);
            let mut out = Vec::new();
            best.write_sorted(&mut out);
            assert_eq!(out, [3, 2, 5]);
        }
    }

    #[test]
    fn dist_sq_counts_and_matches_geometry() {
        let mut s = QueryStats::default();
        let a = Point3::default();
        let b = Point3::new(3.0, 4.0, 0.0);
        assert_eq!(s.dist_sq(a, b), 25.0);
        assert_eq!(s.dist_sq_calls, 1);
    }
}
