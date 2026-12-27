//! Pocket Contact Graph and Union-Find (Disjoint-Set Union) clustering.
//!
//! Connects any pair of atoms `(i, j)` (`i < j`) within `contact_radius` (typically
//! 4.0 A for non-covalent contacts) using any `&dyn SpatialIndex`, then partitions
//! atoms into connected components via path-compressed, union-by-rank DSU.

use crate::index::{QueryStats, SpatialIndex};
use crate::point::Point3;

/// Disjoint-Set Union (Union-Find) with path compression and union by rank.
/// Amortized O(alpha(N)) per `find` / `union`.
pub struct Dsu {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl Dsu {
    /// Creates `n` singleton sets `0..n`.
    pub fn new(n: usize) -> Self {
        assert!(
            u32::try_from(n).is_ok(),
            "atom indices are u32: at most u32::MAX points"
        );
        Self {
            parent: (0..n as u32).collect(),
            rank: vec![0u8; n],
        }
    }

    /// Finds the representative root of `x` with iterative path compression.
    /// Panics if `x >= n`.
    pub fn find(&mut self, x: u32) -> u32 {
        assert!(
            (x as usize) < self.parent.len(),
            "Dsu::find: index {x} out of bounds for len {}",
            self.parent.len()
        );
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        let mut curr = x;
        while curr != root {
            let next = self.parent[curr as usize];
            self.parent[curr as usize] = root;
            curr = next;
        }
        root
    }

    /// Unites the sets containing `a` and `b` using union by rank.
    /// Returns `true` if they were previously in different sets.
    pub fn union(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        match self.rank[ra as usize].cmp(&self.rank[rb as usize]) {
            std::cmp::Ordering::Less => self.parent[ra as usize] = rb,
            std::cmp::Ordering::Greater => self.parent[rb as usize] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb as usize] = ra;
                self.rank[ra as usize] += 1;
            }
        }
        true
    }
}

/// Summary statistics of a pocket contact graph.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactGraphSummary {
    pub num_atoms: usize,
    pub num_edges: usize,
    pub avg_degree: f64,
    pub max_degree: usize,
    pub num_components: usize,
    /// Sizes of connected components, sorted descending.
    pub component_sizes: Vec<usize>,
    pub query_stats: QueryStats,
}

/// Builds an undirected contact graph over `points` with cutoff `contact_radius`
/// using any `SpatialIndex`, returning edge list `(u, v)` with `u < v` and
/// connected-component summary statistics. Edges are grouped by ascending `u`;
/// the order of `v` within a group is the index's hit order.
pub fn build_contact_graph(
    points: &[Point3],
    index: &dyn SpatialIndex,
    contact_radius: f32,
) -> (Vec<(u32, u32)>, ContactGraphSummary) {
    let n = points.len();
    if n == 0 {
        return (
            Vec::new(),
            ContactGraphSummary {
                num_atoms: 0,
                num_edges: 0,
                avg_degree: 0.0,
                max_degree: 0,
                num_components: 0,
                component_sizes: Vec::new(),
                query_stats: QueryStats::default(),
            },
        );
    }
    if contact_radius.is_nan() || contact_radius < 0.0 {
        return (
            Vec::new(),
            ContactGraphSummary {
                num_atoms: n,
                num_edges: 0,
                avg_degree: 0.0,
                max_degree: 0,
                num_components: n,
                component_sizes: vec![1; n],
                query_stats: QueryStats::default(),
            },
        );
    }

    let mut dsu = Dsu::new(n);
    let mut edges = Vec::new();
    let mut degrees = vec![0usize; n];
    let mut buf = Vec::new();
    let mut query_stats = QueryStats::default();

    for (i, &p) in points.iter().enumerate() {
        let u = i as u32;
        index.radius_query(p, contact_radius, &mut buf, &mut query_stats);
        for &v in &buf {
            assert!(
                (v as usize) < n,
                "build_contact_graph: index returned atom id {v} >= points.len() ({n})"
            );
            if v > u {
                edges.push((u, v));
                degrees[i] += 1;
                degrees[v as usize] += 1;
                dsu.union(u, v);
            }
        }
    }

    let mut counts = vec![0usize; n];
    for i in 0..n {
        let root = dsu.find(i as u32) as usize;
        counts[root] += 1;
    }
    let mut component_sizes: Vec<usize> = counts.into_iter().filter(|&c| c > 0).collect();
    component_sizes.sort_unstable_by(|a, b| b.cmp(a));

    let num_edges = edges.len();
    let avg_degree = (2 * num_edges) as f64 / n as f64;
    let max_degree = degrees.into_iter().max().unwrap_or(0);
    let num_components = component_sizes.len();

    (
        edges,
        ContactGraphSummary {
            num_atoms: n,
            num_edges,
            avg_degree,
            max_degree,
            num_components,
            component_sizes,
            query_stats,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BruteForce;

    #[test]
    fn contact_graph_two_clusters_smoke() {
        let pts = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(20.0, 0.0, 0.0),
        ];
        let idx = BruteForce::build(&pts);
        let (edges, summary) = build_contact_graph(&pts, &idx, 4.0);
        assert_eq!(edges, vec![(0, 1)]);
        assert_eq!(summary.num_components, 2);
        assert_eq!(summary.component_sizes, vec![2, 1]);
    }

    #[test]
    fn contact_graph_empty_single_and_negative_radius() {
        let empty = BruteForce::build(&[]);
        let (edges, summary) = build_contact_graph(&[], &empty, 4.0);
        assert!(edges.is_empty());
        assert_eq!(summary.num_atoms, 0);
        assert_eq!(summary.num_components, 0);

        let pts = [Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let idx = BruteForce::build(&pts);
        let (edges, summary) = build_contact_graph(&pts, &idx, -1.0);
        assert!(edges.is_empty());
        assert_eq!(summary.num_components, 2);
        assert_eq!(summary.component_sizes, vec![1, 1]);
        assert_eq!(summary.avg_degree, 0.0);
        assert_eq!(summary.max_degree, 0);
    }

    #[test]
    fn dsu_chain_union_and_path_compression() {
        let mut dsu = Dsu::new(5);
        assert!(dsu.union(0, 1));
        assert!(dsu.union(2, 3));
        assert!(dsu.union(1, 2));
        assert!(!dsu.union(0, 3));
        assert_eq!(dsu.find(0), dsu.find(3));
        assert_ne!(dsu.find(0), dsu.find(4));
    }
}
