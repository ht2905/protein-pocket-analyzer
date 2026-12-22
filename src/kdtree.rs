//! Balanced 3D KD-Tree in a flat arena layout.
//!
//! Stores all nodes in a contiguous `Vec<KdNode>` and atom indices in a single
//! permutation array `indices: Vec<u32>`, avoiding per-node heap allocations.
//! Supports configurable axis-splitting policies (`Cyclic` vs. `LongestSpread`),
//! leaf bucket capacity `B`, exact fixed-radius queries (`SpatialIndex`), and
//! exact `k`-NN queries via a bounded Max-Heap.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::index::{QueryStats, SpatialIndex};
use crate::point::Point3;
use crate::trace::{Aabb, NoTrace, SearchTrace, TracedQuery, Tracer};

/// Default leaf bucket capacity `B` used by `SpatialIndex::build`.
pub const DEFAULT_LEAF_CAPACITY: usize = 16;

/// Strategy for choosing the splitting axis at each internal node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPolicy {
    /// Textbook cycling: `depth % 3` (`x -> y -> z -> x`).
    Cyclic,
    /// Split along whichever axis has the largest coordinate span (`max - min`)
    /// in the current subset. Improves pruning on elongated geometries (e.g. `1C1G`).
    LongestSpread,
}

/// Configuration for building a `KdTree`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KdTreeConfig {
    pub split_policy: SplitPolicy,
    pub leaf_capacity: usize,
}

impl Default for KdTreeConfig {
    fn default() -> Self {
        Self {
            split_policy: SplitPolicy::LongestSpread,
            leaf_capacity: DEFAULT_LEAF_CAPACITY,
        }
    }
}

/// A single node stored in the flat arena `KdTree::nodes`.
#[derive(Clone, Copy, Debug)]
enum KdNode {
    /// Leaf storing a slice range `indices[start..end]` of atom ids.
    Leaf { start: usize, end: usize },
    /// Internal node splitting along `axis` (`0 = x, 1 = y, 2 = z`) at `split_val`.
    Internal {
        axis: u8,
        split_val: f32,
        left: usize,
        right: usize,
    },
}

/// Flat-arena 3D KD-Tree.
///
/// Expected complexity (n atoms, k hits, leaf capacity B):
/// - build: O(n log n) expected via in-place Quickselect (`select_nth_unstable_by`)
/// - radius_query: O(log n + k) for small r; O(n^(2/3) + k) general 3D range; O(n) worst
/// - knn_query: O(log n + k log k) expected for small k via Max-Heap branch-and-bound
/// - space: O(n) (flat node arena + atom index permutation)
pub struct KdTree {
    points: Vec<Point3>,
    nodes: Vec<KdNode>,
    indices: Vec<u32>,
    config: KdTreeConfig,
}

#[inline]
fn coord(p: Point3, axis: u8) -> f32 {
    match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

#[inline]
fn has_nan(p: Point3) -> bool {
    p.x.is_nan() || p.y.is_nan() || p.z.is_nan()
}

fn choose_axis(points: &[Point3], slice: &[u32], depth: usize, policy: SplitPolicy) -> u8 {
    match policy {
        SplitPolicy::Cyclic => (depth % 3) as u8,
        SplitPolicy::LongestSpread => {
            let first = points[slice[0] as usize];
            let (mut min_x, mut max_x) = (first.x, first.x);
            let (mut min_y, mut max_y) = (first.y, first.y);
            let (mut min_z, mut max_z) = (first.z, first.z);
            for &id in &slice[1..] {
                let p = points[id as usize];
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
                min_y = min_y.min(p.y);
                max_y = max_y.max(p.y);
                min_z = min_z.min(p.z);
                max_z = max_z.max(p.z);
            }
            let sx = max_x - min_x;
            let sy = max_y - min_y;
            let sz = max_z - min_z;
            if sx >= sy && sx >= sz {
                0
            } else if sy >= sz {
                1
            } else {
                2
            }
        }
    }
}

fn build_node(
    points: &[Point3],
    indices: &mut [u32],
    nodes: &mut Vec<KdNode>,
    start: usize,
    end: usize,
    depth: usize,
    config: KdTreeConfig,
) -> usize {
    if end - start <= config.leaf_capacity {
        let idx = nodes.len();
        nodes.push(KdNode::Leaf { start, end });
        return idx;
    }

    let axis = choose_axis(points, &indices[start..end], depth, config.split_policy);
    let mid = start + (end - start) / 2;
    indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        coord(points[a as usize], axis).total_cmp(&coord(points[b as usize], axis))
    });
    let split_val = coord(points[indices[mid] as usize], axis);

    // Reserve pre-order slot so root is nodes[0] and left child is adjacent.
    let node_idx = nodes.len();
    nodes.push(KdNode::Leaf { start: 0, end: 0 });
    let left = build_node(points, indices, nodes, start, mid, depth + 1, config);
    let right = build_node(points, indices, nodes, mid, end, depth + 1, config);
    nodes[node_idx] = KdNode::Internal {
        axis,
        split_val,
        left,
        right,
    };
    node_idx
}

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

impl KdTree {
    /// Builds a KD-Tree with an explicit `KdTreeConfig`.
    /// Panics if `config.leaf_capacity == 0` or `points.len() > u32::MAX`.
    pub fn with_config(points: &[Point3], config: KdTreeConfig) -> Self {
        assert!(config.leaf_capacity > 0, "leaf_capacity must be >= 1");
        assert!(
            u32::try_from(points.len()).is_ok(),
            "atom indices are u32: at most u32::MAX points"
        );
        if points.is_empty() {
            return Self {
                points: Vec::new(),
                nodes: Vec::new(),
                indices: Vec::new(),
                config,
            };
        }

        let mut indices: Vec<u32> = (0..points.len() as u32).collect();
        let est_leaves = points.len().div_ceil(config.leaf_capacity);
        let mut nodes = Vec::with_capacity(2 * est_leaves);
        build_node(points, &mut indices, &mut nodes, 0, points.len(), 0, config);

        Self {
            points: points.to_vec(),
            nodes,
            indices,
            config,
        }
    }

    pub fn config(&self) -> KdTreeConfig {
        self.config
    }

    /// Number of nodes in the flat arena (0 for an empty tree).
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Bytes of the index arrays `nodes` and `indices` (excluding the point copy,
    /// matching `UniformGrid::memory_bytes`).
    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<KdNode>()
            + self.indices.len() * std::mem::size_of::<u32>()
    }

    /// Clears `out`, then fills it with the `k` nearest atom indices to `q`,
    /// ordered by ascending `(dist_sq, atom_idx)` using `f32::total_cmp`.
    /// Returns empty if `k == 0` or the tree is empty.
    pub fn knn_query(&self, q: Point3, k: usize, out: &mut Vec<u32>, stats: &mut QueryStats) {
        out.clear();
        if k == 0 || self.nodes.is_empty() || has_nan(q) {
            return;
        }
        let mut heap = BinaryHeap::with_capacity(k);
        self.knn_search(0, q, k, &mut heap, stats);
        out.extend(heap.into_sorted_vec().into_iter().map(|e| e.idx));
    }

    fn knn_search(
        &self,
        node_idx: usize,
        q: Point3,
        k: usize,
        heap: &mut BinaryHeap<KnnEntry>,
        stats: &mut QueryStats,
    ) {
        stats.visit();
        match self.nodes[node_idx] {
            KdNode::Leaf { start, end } => {
                for &id in &self.indices[start..end] {
                    let d_sq = stats.dist_sq(self.points[id as usize], q);
                    let entry = KnnEntry {
                        dist_sq: d_sq,
                        idx: id,
                    };
                    if heap.len() < k {
                        heap.push(entry);
                    } else if let Some(&worst) = heap.peek()
                        && entry < worst
                    {
                        heap.pop();
                        heap.push(entry);
                    }
                }
            }
            KdNode::Internal {
                axis,
                split_val,
                left,
                right,
            } => {
                let diff = coord(q, axis) - split_val;
                let (near, far) = if diff < 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.knn_search(near, q, k, heap, stats);
                // Inclusive <= preserves exact tie-breaking by atom index when diff^2 == worst.dist_sq.
                if heap.len() < k || diff * diff <= heap.peek().unwrap().dist_sq {
                    self.knn_search(far, q, k, heap, stats);
                }
            }
        }
    }

    /// Recursive radius search. `cell` is the node's region of space (the root
    /// bounding box cut by the splits on the path), carried only for the trace:
    /// with `NoTrace` it is `()` and costs nothing.
    #[allow(clippy::too_many_arguments)]
    fn radius_search<T: Tracer>(
        &self,
        node_idx: usize,
        q: Point3,
        r_sq: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
        cell: T::Cell,
        depth: u32,
    ) {
        stats.visit();
        match self.nodes[node_idx] {
            KdNode::Leaf { start, end } => {
                let (calls_before, hits_before) = (stats.dist_sq_calls, out.len());
                for &id in &self.indices[start..end] {
                    if stats.within(self.points[id as usize], q, r_sq) {
                        out.push(id);
                    }
                }
                tracer.scanned(
                    cell,
                    depth,
                    stats.dist_sq_calls - calls_before,
                    (out.len() - hits_before) as u64,
                );
            }
            KdNode::Internal {
                axis,
                split_val,
                left,
                right,
            } => {
                let diff = coord(q, axis) - split_val;
                // Left subtree holds coords <= split_val, right >= split_val.
                let (left_cell, right_cell) = T::split(cell, axis as usize, split_val);
                let ((near, near_cell), (far, far_cell)) = if diff < 0.0 {
                    ((left, left_cell), (right, right_cell))
                } else {
                    ((right, right_cell), (left, left_cell))
                };
                self.radius_search(near, q, r_sq, out, stats, tracer, near_cell, depth + 1);
                if diff * diff <= r_sq {
                    self.radius_search(far, q, r_sq, out, stats, tracer, far_cell, depth + 1);
                } else {
                    tracer.pruned(far_cell, depth + 1);
                }
            }
        }
    }

    /// The query body behind `radius_query` and its traced variant. Results
    /// are local atom indices of this tree, sorted.
    pub(crate) fn query<T: Tracer>(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
    ) {
        out.clear();
        if r.is_nan() || r < 0.0 || self.nodes.is_empty() || has_nan(q) {
            return;
        }
        let r_sq = r * r;
        let root = T::cell(|| Aabb::of_points(self.points.iter().copied()));
        self.radius_search(0, q, r_sq, out, stats, tracer, root, 0);
        out.sort_unstable();
    }
}

impl SpatialIndex for KdTree {
    fn build(points: &[Point3]) -> Self {
        Self::with_config(points, KdTreeConfig::default())
    }

    fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats) {
        self.query(q, r, out, stats, &mut NoTrace);
    }
}

impl TracedQuery for KdTree {
    /// Scanned regions are the visited leaves' cells; pruned regions are the
    /// skipped far subtrees' cells (stored down to `trace.prune_depth`).
    /// Computing the root box costs O(n) extra, on the traced path only.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kdtree_radius_smoke() {
        let pts = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(3.0, 4.0, 0.0),
            Point3::new(10.0, 0.0, 0.0),
        ];
        let tree = KdTree::build(&pts);
        let mut out = Vec::new();
        let mut stats = QueryStats::default();
        tree.radius_query(Point3::default(), 5.0, &mut out, &mut stats);
        assert_eq!(out, vec![0, 1]);
    }

    #[test]
    fn empty_and_single_point_trees() {
        let empty = KdTree::build(&[]);
        assert_eq!(empty.num_nodes(), 0);
        assert_eq!(empty.memory_bytes(), 0);
        let mut out = vec![99];
        let mut stats = QueryStats::default();
        empty.radius_query(Point3::default(), 10.0, &mut out, &mut stats);
        assert!(out.is_empty());
        assert_eq!(stats, QueryStats::default());
        empty.knn_query(Point3::default(), 5, &mut out, &mut stats);
        assert!(out.is_empty());

        let one = KdTree::build(&[Point3::new(1.0, 2.0, 3.0)]);
        assert_eq!(one.num_nodes(), 1);
        one.radius_query(Point3::new(1.0, 2.0, 3.0), 0.0, &mut out, &mut stats);
        assert_eq!(out, vec![0]);
        one.radius_query(Point3::default(), -1.0, &mut out, &mut stats);
        assert!(out.is_empty());
        one.knn_query(Point3::default(), 0, &mut out, &mut stats);
        assert!(out.is_empty());
        one.knn_query(Point3::default(), 4, &mut out, &mut stats);
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn identical_points_and_leaf_capacity_one() {
        let p = Point3::new(2.0, -3.0, 5.0);
        let pts = vec![p; 10];
        for policy in [SplitPolicy::Cyclic, SplitPolicy::LongestSpread] {
            let tree = KdTree::with_config(
                &pts,
                KdTreeConfig {
                    split_policy: policy,
                    leaf_capacity: 1,
                },
            );
            assert!(tree.num_nodes() > 1);
            let mut out = Vec::new();
            let mut stats = QueryStats::default();
            tree.radius_query(p, 0.0, &mut out, &mut stats);
            assert_eq!(out, (0..10).collect::<Vec<u32>>());
            tree.knn_query(p, 4, &mut out, &mut stats);
            assert_eq!(out, vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn knn_tie_breaking_across_split_boundary() {
        // Points on opposite sides of origin at exact same distance, forcing
        // traversal into the far branch when diff^2 == worst.dist_sq.
        let pts = [
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(-2.0, 0.0, 0.0),
            Point3::new(0.0, 2.0, 0.0),
            Point3::new(0.0, -2.0, 0.0),
        ];
        let tree = KdTree::with_config(
            &pts,
            KdTreeConfig {
                split_policy: SplitPolicy::Cyclic,
                leaf_capacity: 1,
            },
        );
        let mut out = Vec::new();
        let mut stats = QueryStats::default();
        tree.knn_query(Point3::default(), 2, &mut out, &mut stats);
        assert_eq!(out, vec![0, 1]);
    }
}
