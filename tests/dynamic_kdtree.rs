//! DynamicKdTree: dynamic behaviour, ghost-ID safety, and equivalence with BruteForce.

use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{
    BruteForce, DynamicIndex, DynamicKdTree, Point3, QueryStats, SpatialIndex,
};

fn query(t: &DynamicKdTree, q: Point3, r: f32) -> Vec<u32> {
    let mut out = vec![999];
    t.radius_query(q, r, &mut out, &mut QueryStats::default());
    out
}

/// BruteForce over the live points of `slots`, mapped back to external slot ids.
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

fn check_consistent(t: &DynamicKdTree, slots: &[Option<Point3>]) {
    let live = slots.iter().flatten().count();
    assert_eq!(t.len(), live);
    assert_eq!(t.is_empty(), live == 0);
    if live == 0 {
        assert_eq!(t.pending_len(), 0);
        assert_eq!(t.deleted_in_tree(), 0);
    }
}

#[test]
fn random_mixed_operations_match_bruteforce() {
    let mut rng = Rng::new(0xD1CE_CAFE);
    let mut t = DynamicKdTree::new();
    let mut slots: Vec<Option<Point3>> = Vec::new();
    for step in 0..5000 {
        match rng.next_u64() % 10 {
            0..=3 => {
                let p = rand_point(&mut rng);
                let id = t.insert(p) as usize;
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
                assert_eq!(t.remove(id as u32), live, "step {step}");
                if live {
                    slots[id] = None;
                }
            }
            _ => {
                let q = rand_point(&mut rng);
                let r = rng.range(0.0, 12.0);
                assert_eq!(query(&t, q, r), oracle(&slots, q, r), "step {step}");
            }
        }
        if step % 50 == 0 {
            check_consistent(&t, &slots);
        }
    }
    check_consistent(&t, &slots);
}

#[test]
fn ghost_id_revival_is_prevented() {
    let a = Point3::new(0.0, 0.0, 0.0);
    let b = Point3::new(10.0, 0.0, 0.0);
    let c = Point3::new(20.0, 0.0, 0.0);
    let e = Point3::new(100.0, 0.0, 0.0);

    let mut t = DynamicKdTree::from_points(&[a, b, c]);
    assert!(t.remove(1));
    assert_eq!(t.deleted_in_tree(), 1);

    let reused = t.insert(e);
    assert_eq!(reused, 1);
    assert_eq!(t.pending_len(), 1);
    assert!(query(&t, b, 1.0).is_empty(), "old B must not revive");
    assert_eq!(query(&t, e, 1.0), vec![1]);

    // Remove the reused id while it lives in `pending`.
    assert!(t.remove(1));
    assert_eq!(t.pending_len(), 0);
    assert_eq!(t.deleted_in_tree(), 1);
    assert!(query(&t, e, 1.0).is_empty());

    t.rebuild();
    assert_eq!(t.deleted_in_tree(), 0);
    assert_eq!(t.len(), 2);
    assert_eq!(query(&t, a, 1.0), vec![0]);
    assert_eq!(query(&t, c, 1.0), vec![2]);
}

#[test]
fn from_points_matches_bruteforce() {
    let mut rng = Rng::new(42);
    let pts: Vec<Point3> = (0..1500).map(|_| rng.point(-25.0, 25.0)).collect();
    let brute = BruteForce::build(&pts);
    let tree = DynamicKdTree::from_points(&pts);
    for r in [1.0f32, 3.0, 5.0, 8.0] {
        for _ in 0..40 {
            let q = rng.point(-30.0, 30.0);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let mut s = QueryStats::default();
            tree.radius_query(q, r, &mut a, &mut s);
            brute.radius_query(q, r, &mut b, &mut s);
            assert_eq!(a, b, "DynamicKdTree vs BruteForce r={r}");
        }
    }
}

#[test]
fn remove_twice_and_out_of_range() {
    let mut t = DynamicKdTree::new();
    let a = t.insert(Point3::new(1.0, 1.0, 1.0));
    assert!(t.remove(a));
    assert!(!t.remove(a));
    assert!(!t.remove(1));
    assert!(!t.remove(u32::MAX));
    assert_eq!(t.len(), 0);
}

#[test]
fn freed_ids_are_reused_and_others_stay_stable() {
    let mut t = DynamicKdTree::new();
    let ids: Vec<u32> = (0..5)
        .map(|i| t.insert(Point3::new(i as f32 * 10.0, 0.0, 0.0)))
        .collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);
    assert!(t.remove(1) && t.remove(3));
    let a = t.insert(Point3::new(-5.0, 0.0, 0.0));
    let b = t.insert(Point3::new(-6.0, 0.0, 0.0));
    assert_eq!((a, b), (3, 1));
    let c = t.insert(Point3::new(-7.0, 0.0, 0.0));
    assert_eq!(c, 5);
    assert_eq!(t.point(2), Some(Point3::new(20.0, 0.0, 0.0)));
    assert_eq!(t.len(), 6);
    assert_eq!(query(&t, Point3::new(-5.0, 0.0, 0.0), 1.0), vec![1, 3]);
    t.rebuild();
    assert_eq!(t.point(2), Some(Point3::new(20.0, 0.0, 0.0)));
    assert_eq!(query(&t, Point3::new(-5.0, 0.0, 0.0), 1.0), vec![1, 3]);
}

#[test]
fn empty_index_and_delete_all_resets_state() {
    let mut t = DynamicKdTree::new();
    assert!(query(&t, Point3::default(), 100.0).is_empty());
    let mut rng = Rng::new(5);
    let ids: Vec<u32> = (0..200).map(|_| t.insert(rng.point(-9.0, 9.0))).collect();
    for id in ids {
        assert!(t.remove(id));
    }
    assert_eq!((t.len(), t.pending_len(), t.deleted_in_tree()), (0, 0, 0));
    assert!(query(&t, Point3::default(), 100.0).is_empty());
    let id = t.insert(Point3::new(1.0, 2.0, 3.0));
    assert_eq!(query(&t, Point3::new(1.0, 2.0, 3.0), 0.0), vec![id]);
}

#[test]
fn duplicate_points() {
    let p = Point3::new(2.0, -3.0, 4.0);
    let mut t = DynamicKdTree::new();
    let ids = [t.insert(p), t.insert(p), t.insert(p)];
    assert_eq!(query(&t, p, 0.0), ids.to_vec());
    assert!(t.remove(ids[1]));
    assert_eq!(query(&t, p, 0.0), vec![ids[0], ids[2]]);
}

#[test]
fn nan_and_negative_radius_do_no_work() {
    let mut t = DynamicKdTree::new();
    t.insert(Point3::default());
    for r in [-1.0, f32::NAN, f32::NEG_INFINITY] {
        let mut out = vec![7];
        let mut s = QueryStats::default();
        t.radius_query(Point3::default(), r, &mut out, &mut s);
        assert!(out.is_empty());
        assert_eq!(s, QueryStats::default());
    }
}

#[test]
fn counts_work_through_shared_helper() {
    let mut t = DynamicKdTree::new();
    for i in 0..10 {
        t.insert(Point3::new(i as f32, 0.0, 0.0));
    }
    let mut s = QueryStats::default();
    let mut out = Vec::new();
    t.radius_query(Point3::default(), 2.0, &mut out, &mut s);
    assert_eq!(out, vec![0, 1, 2]);
    assert!(s.dist_sq_calls >= 3 && s.dist_sq_calls <= 10);
    assert!(s.nodes_or_cells_visited >= 1);
}

#[test]
fn memory_estimate_grows_with_content() {
    let mut t = DynamicKdTree::new();
    let m0 = t.memory_bytes();
    let mut rng = Rng::new(9);
    for _ in 0..500 {
        t.insert(rng.point(-30.0, 30.0));
    }
    assert!(t.memory_bytes() > m0 + 500 * 12);
}

#[test]
#[should_panic(expected = "non-finite")]
fn insert_nan_panics() {
    DynamicKdTree::new().insert(Point3::new(f32::NAN, 0.0, 0.0));
}

#[test]
fn failed_insert_leaves_tree_unchanged() {
    let mut t = DynamicKdTree::new();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        t.insert(Point3::new(0.0, f32::INFINITY, 0.0))
    }));
    assert!(r.is_err());
    assert_eq!((t.len(), t.pending_len(), t.deleted_in_tree()), (0, 0, 0));
}

#[test]
fn rebuild_counter_counts_explicit_and_triggered_rebuilds() {
    let mut rng = Rng::new(9);
    let pts: Vec<Point3> = (0..200).map(|_| rng.point(0.0, 20.0)).collect();
    let mut t = DynamicKdTree::from_points(&pts);
    assert_eq!(t.rebuild_count(), 0, "from_points is not a rebuild");
    t.rebuild();
    assert_eq!(t.rebuild_count(), 1);
    // 64 pending inserts reach the pending threshold (max(sqrt(n), 64)).
    for _ in 0..64 {
        t.insert(rng.point(0.0, 20.0));
    }
    assert_eq!(t.rebuild_count(), 2);
    assert_eq!(t.pending_len(), 0);
}
