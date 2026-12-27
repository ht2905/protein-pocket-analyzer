//! The common interface of all spatial indices, and the shared work counters.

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
    fn dist_sq_counts_and_matches_geometry() {
        let mut s = QueryStats::default();
        let a = Point3::default();
        let b = Point3::new(3.0, 4.0, 0.0);
        assert_eq!(s.dist_sq(a, b), 25.0);
        assert_eq!(s.dist_sq_calls, 1);
    }
}
