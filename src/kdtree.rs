//! Balanced 3D KD-Tree in a flat arena layout.
//!
//! Stores all nodes in a contiguous `Vec<KdNode>` and atom indices in a single
//! permutation array `indices: Vec<u32>`, avoiding per-node heap allocations.
//! Supports configurable axis-splitting policies (`Cyclic` vs. `LongestSpread`),
//! leaf bucket capacity `B`, exact fixed-radius queries (`SpatialIndex`), and
//! exact `k`-NN queries via a bounded Max-Heap.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::index::{QueryStats, SpatialIndex, assert_valid_points, is_invalid_radius_query};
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

impl SplitPolicy {
    pub const fn name(self) -> &'static str {
        match self {
            SplitPolicy::Cyclic => "Cyclic",
            SplitPolicy::LongestSpread => "LongestSpread",
        }
    }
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

/// A compact 12-byte node stored in the pre-order flat arena `KdTree::nodes`.
/// For `Internal` nodes, the left child is always `node_idx + 1`.
#[derive(Clone, Copy, Debug)]
enum KdNode {
    /// Leaf storing a slice range `start..end` into `points` and `indices`.
    Leaf { start: u32, end: u32 },
    /// Internal node splitting along `axis` (`0 = x, 1 = y, 2 = z`) at `split_val`.
    /// Left child is implicitly `node_idx + 1`.
    Internal {
        axis: u8,
        split_val: f32,
        right: u32,
    },
}

const _: () = assert!(std::mem::size_of::<KdNode>() == 12);

/// Flat-arena 3D KD-Tree.
///
/// Expected complexity (n atoms, k hits, leaf capacity B):
/// - build: O(n log n) expected via in-place Quickselect (`select_nth_unstable_by`)
/// - radius_query: O(log n + k) for small r; O(n^(2/3) + k) general 3D range; O(n) worst
/// - knn_query: O(log n + k log k) expected for small k via Max-Heap branch-and-bound
/// - space: O(n) (compact 12-byte flat node arena + leaf-ordered points & atom ids)
pub struct KdTree {
    /// Atom positions permuted into leaf order for sequential L1 cache scans.
    points: Vec<Point3>,
    nodes: Vec<KdNode>,
    indices: Vec<u32>,
    config: KdTreeConfig,
}

fn choose_axis(slice: &[(Point3, u32)], depth: usize, policy: SplitPolicy) -> u8 {
    match policy {
        SplitPolicy::Cyclic => (depth % 3) as u8,
        SplitPolicy::LongestSpread => {
            let first = slice[0].0;
            let (mut min_x, mut max_x) = (first.x, first.x);
            let (mut min_y, mut max_y) = (first.y, first.y);
            let (mut min_z, mut max_z) = (first.z, first.z);
            for &(p, _) in &slice[1..] {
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
    items: &mut [(Point3, u32)],
    nodes: &mut Vec<KdNode>,
    start: usize,
    end: usize,
    depth: usize,
    config: KdTreeConfig,
) -> u32 {
    let node_idx = u32::try_from(nodes.len()).expect("KD-tree node count exceeds u32::MAX");
    if end - start <= config.leaf_capacity {
        nodes.push(KdNode::Leaf {
            start: start as u32,
            end: end as u32,
        });
        return node_idx;
    }

    let axis = choose_axis(&items[start..end], depth, config.split_policy);
    let mid = start + (end - start) / 2;
    items[start..end].select_nth_unstable_by(mid - start, |a, b| {
        a.0.coord(axis).total_cmp(&b.0.coord(axis))
    });
    let split_val = items[mid].0.coord(axis);

    // Reserve pre-order slot so root is nodes[0] and left child is always node_idx + 1.
    nodes.push(KdNode::Leaf { start: 0, end: 0 });
    let left = build_node(items, nodes, start, mid, depth + 1, config);
    debug_assert_eq!(left, node_idx + 1);
    let right = build_node(items, nodes, mid, end, depth + 1, config);
    nodes[node_idx as usize] = KdNode::Internal {
        axis,
        split_val,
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
    /// Panics if `config.leaf_capacity == 0`, `points.len() > u32::MAX`, or any point is non-finite.
    pub fn with_config(points: &[Point3], config: KdTreeConfig) -> Self {
        assert!(config.leaf_capacity > 0, "leaf_capacity must be >= 1");
        assert_valid_points(points);
        if points.is_empty() {
            return Self {
                points: Vec::new(),
                nodes: Vec::new(),
                indices: Vec::new(),
                config,
            };
        }

        // Partition contiguous (Point3, u32) items so choose_axis and Quickselect
        // avoid O(n log n) random pointer chasing, then split into leaf-ordered arrays.
        let mut items: Vec<(Point3, u32)> = points
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, i as u32))
            .collect();
        let est_leaves = points.len().div_ceil(config.leaf_capacity);
        let mut nodes = Vec::with_capacity(2 * est_leaves);
        build_node(&mut items, &mut nodes, 0, points.len(), 0, config);

        let mut sorted_points = Vec::with_capacity(items.len());
        let mut indices = Vec::with_capacity(items.len());
        for (p, id) in items {
            sorted_points.push(p);
            indices.push(id);
        }

        Self {
            points: sorted_points,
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
    /// Returns empty with zero work if `k == 0`, the tree is empty, or `q` is non-finite.
    pub fn knn_query(&self, q: Point3, k: usize, out: &mut Vec<u32>, stats: &mut QueryStats) {
        out.clear();
        if k == 0 || self.nodes.is_empty() || !q.is_finite() {
            return;
        }
        let mut heap = BinaryHeap::with_capacity(k);
        self.knn_search(0, q, k, &mut heap, stats);
        out.extend(heap.into_sorted_vec().into_iter().map(|e| e.idx));
    }

    fn knn_search(
        &self,
        node_idx: u32,
        q: Point3,
        k: usize,
        heap: &mut BinaryHeap<KnnEntry>,
        stats: &mut QueryStats,
    ) {
        stats.visit();
        match self.nodes[node_idx as usize] {
            KdNode::Leaf { start, end } => {
                let (s, e) = (start as usize, end as usize);
                for (&p, &id) in self.points[s..e].iter().zip(&self.indices[s..e]) {
                    let d_sq = stats.dist_sq(p, q);
                    let entry = KnnEntry {
                        dist_sq: d_sq,
                        idx: id,
                    };
                    if heap.len() < k {
                        heap.push(entry);
                    } else if let Some(mut worst) = heap.peek_mut()
                        && entry < *worst
                    {
                        *worst = entry;
                    }
                }
            }
            KdNode::Internal {
                axis,
                split_val,
                right,
            } => {
                let left = node_idx + 1;
                let diff = q.coord(axis) - split_val;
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
        node_idx: u32,
        q: Point3,
        r_sq: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
        cell: T::Cell,
        depth: u32,
    ) {
        stats.visit();
        match self.nodes[node_idx as usize] {
            KdNode::Leaf { start, end } => {
                let (calls_before, hits_before) = (stats.dist_sq_calls, out.len());
                let (s, e) = (start as usize, end as usize);
                for (&p, &id) in self.points[s..e].iter().zip(&self.indices[s..e]) {
                    if stats.within(p, q, r_sq) {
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
                right,
            } => {
                let left = node_idx + 1;
                let diff = q.coord(axis) - split_val;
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

    /// Unsorted radius search into `out` (used directly by `DynamicKdTree` to
    /// avoid a temporary allocation and double sort).
    pub(crate) fn query_unsorted<T: Tracer>(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        tracer: &mut T,
    ) {
        out.clear();
        if is_invalid_radius_query(q, r) || self.nodes.is_empty() {
            return;
        }
        let r_sq = r * r;
        let root = T::cell(|| Aabb::of_points(self.points.iter().copied()));
        self.radius_search(0, q, r_sq, out, stats, tracer, root, 0);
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
        self.query_unsorted(q, r, out, stats, tracer);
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
    /// skipped far subtrees' cells, at every depth.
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
