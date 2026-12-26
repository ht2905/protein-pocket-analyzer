//! The traced query must do exactly the same work as the normal one, and its
//! regions must explain the result:
//! - same hits and same `QueryStats` as `radius_query`;
//! - every hit lies in a scanned region, and in no pruned region;
//! - the distance tests per scanned region add up to `dist_sq_calls`.

use protein_pocket_analyzer::datagen::{Rng, clustered_points, uniform_points};
use protein_pocket_analyzer::hashgrid::DynamicIndex;
use protein_pocket_analyzer::{
    BruteForce, DynamicKdTree, HashGrid, KdTree, KdTreeConfig, Point3, QueryStats, SearchTrace,
    SpatialIndex, SplitPolicy, TracedQuery, UniformGrid,
};

const RADII: [f32; 6] = [-1.0, 0.0, 2.0, 6.0, 15.0, 200.0];

/// Per-query facts checked by the callers.
struct Checked {
    trace: SearchTrace,
    stats: QueryStats,
    hits: usize,
}

/// Runs the plain and the traced query and checks the shared invariants.
/// `point_of` maps an id in the result to its coordinates.
fn check<I: TracedQuery>(
    index: &I,
    q: Point3,
    r: f32,
    point_of: impl Fn(u32) -> Point3,
    name: &str,
) -> Checked {
    let (mut plain, mut traced) = (Vec::new(), Vec::new());
    let (mut s_plain, mut s_traced) = (QueryStats::default(), QueryStats::default());
    let mut trace = SearchTrace::default();
    index.radius_query(q, r, &mut plain, &mut s_plain);
    index.radius_query_traced(q, r, &mut traced, &mut s_traced, &mut trace);

    assert_eq!(plain, traced, "{name}: hits differ at q={q:?} r={r}");
    assert_eq!(s_plain, s_traced, "{name}: stats differ at q={q:?} r={r}");

    let tested: u64 = trace.scanned().map(|reg| reg.tested).sum();
    assert_eq!(tested, s_traced.dist_sq_calls, "{name}: tested sum, r={r}");

    let mut scanned: Vec<&protein_pocket_analyzer::Region> = trace.scanned().collect();
    scanned.sort_by(|a, b| a.aabb.lo.x.total_cmp(&b.aabb.lo.x));
    let mut prefix_max_hi_x = Vec::with_capacity(scanned.len());
    let mut run_max = f32::NEG_INFINITY;
    for reg in &scanned {
        run_max = run_max.max(reg.aabb.hi.x);
        prefix_max_hi_x.push(run_max);
    }
    let pruned: Vec<&protein_pocket_analyzer::Region> = trace.pruned().collect();

    for &id in &traced {
        let p = point_of(id);
        // Cell boxes are computed as origin + i * cs; allow for that rounding.
        let eps = 1e-4 * (1.0 + p.x.abs().max(p.y.abs()).max(p.z.abs()));
        let hi_idx = scanned.partition_point(|reg| reg.aabb.lo.x <= p.x + eps);
        let mut in_scanned = false;
        for i in (0..hi_idx).rev() {
            if prefix_max_hi_x[i] + eps < p.x {
                break;
            }
            if scanned[i].aabb.contains(p, eps) {
                in_scanned = true;
                break;
            }
        }
        assert!(
            in_scanned,
            "{name}: hit {id} at {p:?} is in no scanned region (r={r})"
        );
        assert!(
            !pruned.iter().any(|reg| reg.aabb.contains(p, 0.0)),
            "{name}: hit {id} lies in a pruned region (r={r})"
        );
    }
    Checked {
        trace,
        stats: s_traced,
        hits: traced.len(),
    }
}

fn clouds() -> Vec<(&'static str, Vec<Point3>)> {
    let mut rng = Rng::new(0x7ACE);
    vec![
        ("uniform", uniform_points(600, &mut rng)),
        ("clustered", clustered_points(600, 6, &mut rng)),
        ("tiny", vec![Point3::new(1.0, 2.0, 3.0)]),
    ]
}

/// Queries on atoms, between atoms and far outside the bounding box.
fn queries(points: &[Point3], rng: &mut Rng) -> Vec<Point3> {
    let mut qs: Vec<Point3> = (0..6)
        .map(|_| points[rng.next_u64() as usize % points.len()])
        .collect();
    qs.push(Point3::new(-500.0, 40.0, 1e3));
    qs.push(rng.point(-10.0, 70.0));
    qs
}

fn hits_sum(c: &Checked) -> u64 {
    c.trace.scanned().map(|reg| reg.hits).sum()
}

#[test]
fn brute_force_trace() {
    let mut rng = Rng::new(1);
    for (name, pts) in clouds() {
        let idx = BruteForce::build(&pts);
        for q in queries(&pts, &mut rng) {
            for r in RADII {
                let c = check(&idx, q, r, |i| pts[i as usize], name);
                assert!(c.trace.num_scanned() <= 1);
                assert_eq!(c.trace.num_pruned(), 0);
                assert_eq!(hits_sum(&c), c.hits as u64);
            }
        }
    }
}

#[test]
fn uniform_grid_trace() {
    let mut rng = Rng::new(2);
    for (name, pts) in clouds() {
        for cs in [1.0, 4.0, 9.5] {
            let idx = UniformGrid::with_cell_size(&pts, cs);
            for q in queries(&pts, &mut rng) {
                for r in RADII {
                    let c = check(&idx, q, r, |i| pts[i as usize], name);
                    assert_eq!(c.trace.num_scanned() as u64, c.stats.nodes_or_cells_visited);
                    assert_eq!(hits_sum(&c), c.hits as u64);
                }
            }
        }
    }
}

#[test]
fn hash_grid_trace_both_strategies() {
    // Small r probes the cell range; r = 200 exceeds the occupied-cell count
    // and switches to iterating the occupied cells.
    let mut rng = Rng::new(3);
    for (name, pts) in clouds() {
        for cs in [1.0, 4.0] {
            let idx = HashGrid::from_points(&pts, cs);
            for q in queries(&pts, &mut rng) {
                for r in RADII {
                    let c = check(&idx, q, r, |i| idx.point(i).unwrap(), name);
                    assert_eq!(c.trace.num_scanned() as u64, c.stats.nodes_or_cells_visited);
                    assert_eq!(hits_sum(&c), c.hits as u64);
                }
            }
        }
    }
}

#[test]
fn kdtree_trace_policies_and_leaf_sizes() {
    let mut rng = Rng::new(4);
    for (name, pts) in clouds() {
        for split_policy in [SplitPolicy::Cyclic, SplitPolicy::LongestSpread] {
            for leaf_capacity in [1, 16] {
                let cfg = KdTreeConfig {
                    split_policy,
                    leaf_capacity,
                };
                let idx = KdTree::with_config(&pts, cfg);
                for q in queries(&pts, &mut rng) {
                    for r in RADII {
                        let c = check(&idx, q, r, |i| pts[i as usize], name);
                        assert_eq!(hits_sum(&c), c.hits as u64);
                        // Each visited internal node either recurses into its far
                        // child or prunes it, and every leaf visited is scanned:
                        // visited = internal + scanned, internal >= pruned.
                        let (scanned, pruned) = (c.trace.num_scanned(), c.trace.num_pruned());
                        assert!(scanned + pruned <= c.stats.nodes_or_cells_visited as usize);
                        assert!(c.trace.pruned().all(|reg| reg.depth >= 1));
                    }
                }
            }
        }
    }
}

#[test]
fn kdtree_small_radius_prunes() {
    let mut rng = Rng::new(5);
    let pts = uniform_points(5000, &mut rng);
    let idx = KdTree::build(&pts);
    let c = check(&idx, pts[17], 3.0, |i| pts[i as usize], "uniform");
    assert!(c.trace.num_pruned() > 0);
    // Scanned and pruned cells partition the root box among the visited
    // branches, so their volumes add up to the root box volume.
    let vol = |b: &protein_pocket_analyzer::Aabb| {
        (b.hi.x - b.lo.x) as f64 * (b.hi.y - b.lo.y) as f64 * (b.hi.z - b.lo.z) as f64
    };
    let root = protein_pocket_analyzer::Aabb::of_points(pts.iter().copied());
    let total: f64 = c.trace.regions.iter().map(|r| vol(&r.aabb)).sum();
    assert!(
        (total - vol(&root)).abs() < 1e-3 * vol(&root),
        "{total} vs {}",
        vol(&root)
    );
}

#[test]
fn dynamic_kdtree_trace_with_pending_and_tombstones() {
    let mut rng = Rng::new(6);
    for (name, pts) in clouds() {
        let mut idx = DynamicKdTree::from_points(&pts);
        // Fewer than the rebuild thresholds (64), so both buffers stay non-empty.
        for _ in 0..30 {
            let q = pts[rng.next_u64() as usize % pts.len()];
            idx.insert(Point3::new(q.x + 0.5, q.y - 0.5, q.z + 0.25));
        }
        for id in (0..pts.len() as u32).step_by(97).take(30) {
            idx.remove(id);
        }
        assert!(idx.pending_len() > 0);
        for q in queries(&pts, &mut rng) {
            for r in RADII {
                check(&idx, q, r, |i| idx.point(i).unwrap(), name);
            }
        }
    }
}
