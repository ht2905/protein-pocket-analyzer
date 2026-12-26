//! Baseline: linear scan over all points.

use crate::index::{QueryStats, SpatialIndex, assert_valid_points, is_invalid_radius_query};
use crate::point::Point3;
use crate::trace::{Aabb, Region, RegionKind, SearchTrace, TracedQuery};

/// Complexity: build O(N) (copies the points), query Theta(N) in best, average
/// and worst case (exactly N distance computations, independent of r and
/// distribution), space O(N). It also serves as the correctness oracle.
pub struct BruteForce {
    points: Vec<Point3>,
}

impl BruteForce {
    /// Exact k-NN oracle: clears `out`, then fills it with the `k` nearest atom
    /// indices to `q`, ordered by ascending `(dist_sq, atom_idx)` via `f32::total_cmp`.
    /// O(N + k log k) via partial selection.
    pub fn knn_query(&self, q: Point3, k: usize, out: &mut Vec<u32>, stats: &mut QueryStats) {
        out.clear();
        if k == 0 || self.points.is_empty() || !q.is_finite() {
            return;
        }
        let mut scored: Vec<(f32, u32)> = self
            .points
            .iter()
            .enumerate()
            .map(|(i, &p)| (stats.dist_sq(p, q), i as u32))
            .collect();
        let cmp = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
        let take = k.min(scored.len());
        if take < scored.len() {
            scored.select_nth_unstable_by(take - 1, cmp);
        }
        scored[..take].sort_unstable_by(cmp);
        out.extend(scored[..take].iter().map(|&(_, idx)| idx));
    }
}

impl SpatialIndex for BruteForce {
    fn build(points: &[Point3]) -> Self {
        assert_valid_points(points);
        Self {
            points: points.to_vec(),
        }
    }

    fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats) {
        out.clear();
        if is_invalid_radius_query(q, r) {
            return;
        }
        let r_sq = r * r;
        // Scanning in index order makes the output sorted without a sort.
        // No nodes or cells exist, so nodes_or_cells_visited stays untouched.
        for (i, &p) in self.points.iter().enumerate() {
            if stats.within(p, q, r_sq) {
                out.push(i as u32);
            }
        }
    }
}

impl TracedQuery for BruteForce {
    /// One scanned region, the bounding box of all points: nothing is pruned.
    /// Delegates to `radius_query`, so the work is identical by construction.
    fn radius_query_traced(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        trace: &mut SearchTrace,
    ) {
        trace.clear();
        let calls_before = stats.dist_sq_calls;
        self.radius_query(q, r, out, stats);
        let tested = stats.dist_sq_calls - calls_before;
        if tested > 0 {
            trace.regions.push(Region {
                aabb: Aabb::of_points(self.points.iter().copied()),
                kind: RegionKind::Scanned,
                depth: 0,
                tested,
                hits: out.len() as u64,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(idx: &BruteForce, q: Point3, r: f32) -> (Vec<u32>, QueryStats) {
        let mut out = Vec::new();
        let mut stats = QueryStats::default();
        idx.radius_query(q, r, &mut out, &mut stats);
        (out, stats)
    }

    fn line(n: usize) -> Vec<Point3> {
        (0..n).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect()
    }

    #[test]
    fn empty_set() {
        let idx = BruteForce::build(&[]);
        let (out, stats) = query(&idx, Point3::default(), 10.0);
        assert!(out.is_empty());
        assert_eq!(stats.dist_sq_calls, 0);
    }

    #[test]
    fn single_point_hit_and_miss() {
        let idx = BruteForce::build(&[Point3::new(1.0, 0.0, 0.0)]);
        assert_eq!(query(&idx, Point3::default(), 1.0).0, vec![0]);
        assert!(query(&idx, Point3::default(), 0.99).0.is_empty());
    }

    #[test]
    fn zero_radius_matches_exact_coordinates() {
        let idx = BruteForce::build(&line(3));
        assert_eq!(query(&idx, Point3::new(1.0, 0.0, 0.0), 0.0).0, vec![1]);
        assert!(query(&idx, Point3::new(1.5, 0.0, 0.0), 0.0).0.is_empty());
    }

    #[test]
    fn point_exactly_at_distance_r_is_included() {
        // 3-4-5 triangle: distance is exactly 5 in f32 arithmetic.
        let idx = BruteForce::build(&[Point3::new(3.0, 4.0, 0.0)]);
        assert_eq!(query(&idx, Point3::default(), 5.0).0, vec![0]);
    }

    #[test]
    fn negative_and_nan_radius_do_no_work() {
        let idx = BruteForce::build(&line(5));
        for r in [-1.0, f32::NAN] {
            let (out, stats) = query(&idx, Point3::default(), r);
            assert!(out.is_empty());
            assert_eq!(stats.dist_sq_calls, 0);
        }
    }

    #[test]
    fn duplicates_return_both_indices_ascending() {
        let p = Point3::new(2.0, 2.0, 2.0);
        let idx = BruteForce::build(&[p, Point3::new(50.0, 0.0, 0.0), p]);
        assert_eq!(query(&idx, p, 0.5).0, vec![0, 2]);
    }

    #[test]
    fn output_sorted_ascending() {
        let idx = BruteForce::build(&line(20));
        let (out, _) = query(&idx, Point3::new(10.0, 0.0, 0.0), 5.0);
        assert!(out.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(out, (5..=15).collect::<Vec<u32>>());
    }

    #[test]
    fn stale_output_is_cleared() {
        let idx = BruteForce::build(&line(3));
        let mut out = vec![99, 98];
        let mut stats = QueryStats::default();
        idx.radius_query(Point3::default(), 0.0, &mut out, &mut stats);
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn exactly_n_calls_and_stats_accumulate() {
        let idx = BruteForce::build(&line(7));
        let mut out = Vec::new();
        let mut stats = QueryStats::default();
        idx.radius_query(Point3::default(), 1.0, &mut out, &mut stats);
        assert_eq!(stats.dist_sq_calls, 7);
        idx.radius_query(Point3::default(), 100.0, &mut out, &mut stats);
        assert_eq!(stats.dist_sq_calls, 14);
        assert_eq!(stats.nodes_or_cells_visited, 0);
    }

    #[test]
    fn knn_query_handles_edges_and_tie_breaking() {
        let empty = BruteForce::build(&[]);
        let mut out = vec![42];
        let mut stats = QueryStats::default();
        empty.knn_query(Point3::default(), 3, &mut out, &mut stats);
        assert!(out.is_empty());
        assert_eq!(stats.dist_sq_calls, 0);

        // Two equidistant points at indices 0 and 2, plus closer index 1.
        let pts = [
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(-2.0, 0.0, 0.0),
        ];
        let idx = BruteForce::build(&pts);
        idx.knn_query(Point3::default(), 0, &mut out, &mut stats);
        assert!(out.is_empty());

        idx.knn_query(Point3::default(), 2, &mut out, &mut stats);
        assert_eq!(out, vec![1, 0]);
        assert_eq!(stats.dist_sq_calls, 3);

        idx.knn_query(Point3::default(), 10, &mut out, &mut stats);
        assert_eq!(out, vec![1, 0, 2]);

        idx.knn_query(Point3::new(f32::NAN, 0.0, 0.0), 2, &mut out, &mut stats);
        assert!(out.is_empty());
    }
}
