//! HashGrid: dynamic behaviour and equivalence with BruteForce / UniformGrid.

use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{
    BruteForce, DynamicIndex, HashGrid, Point3, QueryStats, SpatialIndex, UniformGrid,
};

fn query(g: &HashGrid, q: Point3, r: f32) -> Vec<u32> {
    let mut out = vec![999];
    g.radius_query(q, r, &mut out, &mut QueryStats::default());
    out
}

/// BruteForce over the live points of `slots`, mapped back to slot ids.
fn oracle(slots: &[Option<Point3>], q: Point3, r: f32) -> Vec<u32> {
    let (ids, pts): (Vec<u32>, Vec<Point3>) = slots
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.map(|p| (i as u32, p)))
        .unzip();
    let mut out = Vec::new();
    BruteForce::build(&pts).radius_query(q, r, &mut out, &mut QueryStats::default());
    out.iter().map(|&i| ids[i as usize]).collect()
}

/// Mixture of random and lattice (multiples of 0.5) coordinates, so cell
/// borders and exact distances occur often.
fn rand_point(rng: &mut Rng) -> Point3 {
    let mut c = || {
        if rng.next_u64().is_multiple_of(2) {
            rng.range(-20.0, 20.0)
        } else {
            (rng.range(-20.0, 20.0) * 2.0).round() / 2.0
        }
    };
    Point3::new(c(), c(), c())
}

fn check_consistent(g: &HashGrid, slots: &[Option<Point3>]) {
    let live = slots.iter().flatten().count();
    assert_eq!(g.len(), live);
    assert_eq!(g.is_empty(), live == 0);
    assert!(g.num_cells() <= live);
    assert_eq!(g.num_cells() == 0, live == 0);
}

#[test]
fn random_mixed_operations_match_bruteforce() {
    for cell_size in [1.5f32, 4.0, 9.0] {
        let mut rng = Rng::new(0xD1CE ^ cell_size.to_bits() as u64);
        let mut g = HashGrid::new(cell_size);
        let mut slots: Vec<Option<Point3>> = Vec::new();
        for step in 0..5000 {
            match rng.next_u64() % 10 {
                0..=3 => {
                    let p = rand_point(&mut rng);
                    let id = g.insert(p) as usize;
                    if id == slots.len() {
                        slots.push(Some(p));
                    } else {
                        assert!(slots[id].is_none(), "insert reused a live id");
                        slots[id] = Some(p);
                    }
                }
                4..=6 => {
                    let id = (rng.next_u64() % (slots.len() as u64 + 2)) as usize;
                    let live = slots.get(id).is_some_and(|s| s.is_some());
                    assert_eq!(g.remove(id as u32), live, "step {step}");
                    if live {
                        slots[id] = None;
                    }
                }
                _ => {
                    let q = rand_point(&mut rng);
                    let r = rng.range(0.0, 12.0);
                    assert_eq!(query(&g, q, r), oracle(&slots, q, r), "step {step}");
                }
            }
            if step % 50 == 0 {
                check_consistent(&g, &slots);
            }
        }
        check_consistent(&g, &slots);
    }
}

#[test]
fn from_points_matches_uniform_grid_and_bruteforce() {
    let mut rng = Rng::new(42);
    let pts: Vec<Point3> = (0..1500).map(|_| rng.point(-25.0, 25.0)).collect();
    let brute = BruteForce::build(&pts);
    for r in [1.0f32, 3.0, 5.0, 8.0] {
        for cs in [r / 2.0, r, 2.0 * r] {
            let hg = HashGrid::from_points(&pts, cs);
            let ug = UniformGrid::with_cell_size(&pts, cs);
            for _ in 0..40 {
                let q = rng.point(-30.0, 30.0);
                let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
                let mut s = QueryStats::default();
                hg.radius_query(q, r, &mut a, &mut s);
                ug.radius_query(q, r, &mut b, &mut s);
                brute.radius_query(q, r, &mut c, &mut s);
                assert_eq!(a, c, "HashGrid vs BruteForce r={r} cs={cs}");
                assert_eq!(b, c, "UniformGrid vs BruteForce r={r} cs={cs}");
            }
        }
    }
}

#[test]
fn remove_twice_and_out_of_range() {
    let mut g = HashGrid::new(2.0);
    let a = g.insert(Point3::new(1.0, 1.0, 1.0));
    assert!(g.remove(a));
    assert!(!g.remove(a));
    assert!(!g.remove(1));
    assert!(!g.remove(u32::MAX));
    assert_eq!(g.len(), 0);
}

#[test]
fn freed_ids_are_reused_and_others_stay_stable() {
    let mut g = HashGrid::new(2.0);
    let ids: Vec<u32> = (0..5)
        .map(|i| g.insert(Point3::new(i as f32 * 10.0, 0.0, 0.0)))
        .collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);
    assert!(g.remove(1) && g.remove(3));
    let a = g.insert(Point3::new(-5.0, 0.0, 0.0));
    let b = g.insert(Point3::new(-6.0, 0.0, 0.0));
    assert_eq!((a, b), (3, 1)); // LIFO free list
    let c = g.insert(Point3::new(-7.0, 0.0, 0.0));
    assert_eq!(c, 5);
    assert_eq!(g.point(2), Some(Point3::new(20.0, 0.0, 0.0)));
    assert_eq!(g.len(), 6);
    assert_eq!(query(&g, Point3::new(-5.0, 0.0, 0.0), 1.0), vec![1, 3]);
}

#[test]
fn empty_index_and_query_after_deleting_everything() {
    let mut g = HashGrid::new(3.0);
    assert!(query(&g, Point3::default(), 100.0).is_empty());
    let mut rng = Rng::new(5);
    let ids: Vec<u32> = (0..200).map(|_| g.insert(rng.point(-9.0, 9.0))).collect();
    assert!(g.num_cells() > 1);
    for id in ids {
        assert!(g.remove(id));
    }
    assert_eq!((g.len(), g.num_cells()), (0, 0));
    assert!(query(&g, Point3::default(), 100.0).is_empty());
    // Still usable afterwards.
    let id = g.insert(Point3::new(1.0, 2.0, 3.0));
    assert_eq!(query(&g, Point3::new(1.0, 2.0, 3.0), 0.0), vec![id]);
}

#[test]
fn duplicate_points() {
    let p = Point3::new(2.0, -3.0, 4.0);
    let mut g = HashGrid::new(2.0);
    let ids = [g.insert(p), g.insert(p), g.insert(p)];
    assert_eq!(g.num_cells(), 1);
    assert_eq!(query(&g, p, 0.0), ids.to_vec());
    assert!(g.remove(ids[1]));
    assert_eq!(query(&g, p, 0.0), vec![ids[0], ids[2]]);
    assert_eq!(g.num_cells(), 1);
}

#[test]
fn cell_boundaries_negative_coordinates_and_exact_radius() {
    // Points exactly on cell borders (multiples of the edge, both signs) and
    // exactly at distance r from the query (3-4-5 triangle, exact in f32).
    let mut g = HashGrid::new(1.0);
    let pts = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(-1.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(-3.0, -4.0, 0.0),
        Point3::new(3.0, 4.0, 0.0),
        Point3::new(-0.0, -2.0, -1.0),
        Point3::new(-1e-7, 0.0, 0.0),
    ];
    let slots: Vec<Option<Point3>> = pts.iter().map(|&p| Some(p)).collect();
    for &p in &pts {
        g.insert(p);
    }
    for q in [Point3::default(), Point3::new(-1.0, 0.0, 0.0)] {
        for r in [0.0f32, 1.0, 5.0, 5.0 - 1e-6, 5.000001] {
            assert_eq!(query(&g, q, r), oracle(&slots, q, r), "q={q:?} r={r}");
        }
    }
    assert!(query(&g, Point3::default(), 5.0).contains(&4));
    assert!(query(&g, Point3::default(), 5.0).contains(&3));
}

#[test]
fn nan_and_negative_radius_do_no_work() {
    let mut g = HashGrid::new(2.0);
    g.insert(Point3::default());
    for r in [-1.0, f32::NAN, f32::NEG_INFINITY] {
        let mut out = vec![7];
        let mut s = QueryStats::default();
        g.radius_query(Point3::default(), r, &mut out, &mut s);
        assert!(out.is_empty());
        assert_eq!(s, QueryStats::default());
    }
}

#[test]
fn huge_radius_uses_occupied_cell_strategy() {
    // Range of ~1e30 cells vs 2 occupied cells: must finish and be correct.
    let mut g = HashGrid::new(1.0);
    g.insert(Point3::new(-500.0, 0.0, 0.0));
    g.insert(Point3::new(500.0, 0.0, 0.0));
    let mut s = QueryStats::default();
    let mut out = Vec::new();
    g.radius_query(Point3::default(), 1e9, &mut out, &mut s);
    assert_eq!(out, vec![0, 1]);
    assert_eq!(s.nodes_or_cells_visited, 2);
    assert_eq!(query(&g, Point3::default(), f32::INFINITY), vec![0, 1]);
}

#[test]
fn far_points_use_few_cells() {
    // Unbounded grid: distant points cost two cells, not a dense grid.
    let mut g = HashGrid::new(4.0);
    g.insert(Point3::new(-1.0e6, 2.0e6, 3.0e5));
    g.insert(Point3::new(1.0e6, -2.0e6, 0.0));
    assert_eq!(g.num_cells(), 2);
    assert_eq!(query(&g, Point3::new(1.0e6, -2.0e6, 1.0), 2.0), vec![1]);
}

#[test]
fn counts_work_through_shared_helper() {
    let mut g = HashGrid::new(5.0);
    for i in 0..10 {
        g.insert(Point3::new(i as f32, 0.0, 0.0));
    }
    let mut s = QueryStats::default();
    let mut out = Vec::new();
    g.radius_query(Point3::default(), 2.0, &mut out, &mut s);
    assert_eq!(out, vec![0, 1, 2]);
    assert!(s.dist_sq_calls >= 3 && s.dist_sq_calls <= 10);
    assert!(s.nodes_or_cells_visited >= 1);
}

#[test]
fn memory_estimate_grows_with_content() {
    let mut g = HashGrid::new(2.0);
    let m0 = g.memory_bytes();
    let mut rng = Rng::new(9);
    for _ in 0..500 {
        g.insert(rng.point(-30.0, 30.0));
    }
    assert!(g.memory_bytes() > m0 + 500 * 12);
}

#[test]
#[should_panic(expected = "non-finite")]
fn insert_nan_panics() {
    HashGrid::new(1.0).insert(Point3::new(f32::NAN, 0.0, 0.0));
}

#[test]
#[should_panic(expected = "non-finite or its cell index")]
fn insert_huge_coordinate_panics() {
    HashGrid::new(1.0).insert(Point3::new(1e30, 0.0, 0.0));
}

#[test]
fn failed_insert_leaves_grid_unchanged() {
    let mut g = HashGrid::new(1.0);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        g.insert(Point3::new(0.0, f32::INFINITY, 0.0))
    }));
    assert!(r.is_err());
    assert_eq!((g.len(), g.num_cells()), (0, 0));
}

#[test]
fn dynamic_bench_rows_match_header() {
    use protein_pocket_analyzer::bench::{DYNAMIC_CSV_HEADER, bench_dynamic_vs_static};
    use protein_pocket_analyzer::datagen::{random_queries, uniform_points};
    let mut rng = Rng::new(3);
    let pts = uniform_points(300, &mut rng);
    let qs = random_queries(&pts, 20, &mut rng);
    let rows = bench_dynamic_vs_static("uniform", &pts, &qs, 4.0, 4.0);
    assert_eq!(rows.len(), 2);
    let cols = DYNAMIC_CSV_HEADER.split(',').count();
    for r in &rows {
        assert_eq!(r.split(',').count(), cols);
    }
}
