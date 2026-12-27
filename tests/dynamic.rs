//! Dynamic-index contract suite for `DynamicKdTree`, plus its regression tests
//! (ghost-ID safety, rebuilds).

use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{
    BruteForce, DynamicIndex, DynamicKdTree, Point3, QueryStats, SpatialIndex,
};

trait DynamicTestIndex: DynamicIndex {
    fn live_len(&self) -> usize;
    fn is_live_empty(&self) -> bool;
    fn point_at(&self, id: u32) -> Option<Point3>;
    fn mem_bytes(&self) -> usize;
    fn check_extra_invariants(&self, live: usize);
}

impl DynamicTestIndex for DynamicKdTree {
    fn live_len(&self) -> usize {
        self.len()
    }
    fn is_live_empty(&self) -> bool {
        self.is_empty()
    }
    fn point_at(&self, id: u32) -> Option<Point3> {
        self.point(id)
    }
    fn mem_bytes(&self) -> usize {
        self.memory_bytes()
    }
    fn check_extra_invariants(&self, live: usize) {
        if live == 0 {
            assert_eq!(self.pending_len(), 0);
            assert_eq!(self.deleted_in_tree(), 0);
        }
    }
}

/// Radius-query hits, sorted by id (indices return them in any order).
fn query<I: SpatialIndex>(idx: &I, q: Point3, r: f32) -> Vec<u32> {
    let mut out = vec![999];
    idx.radius_query(q, r, &mut out, &mut QueryStats::default());
    out.sort_unstable();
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

/// Mixture of random and lattice (multiples of 0.5) coordinates so cell borders
/// and exact distances occur often.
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

fn check_consistent<I: DynamicTestIndex>(idx: &I, slots: &[Option<Point3>]) {
    let live = slots.iter().flatten().count();
    assert_eq!(idx.live_len(), live);
    assert_eq!(idx.is_live_empty(), live == 0);
    idx.check_extra_invariants(live);
}

fn run_mixed_ops<I: DynamicTestIndex>(mut idx: I, seed: u64) {
    let mut rng = Rng::new(seed);
    let mut slots: Vec<Option<Point3>> = Vec::new();
    for step in 0..5000 {
        match rng.next_u64() % 10 {
            0..=3 => {
                let p = rand_point(&mut rng);
                let id = idx.insert(p) as usize;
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
                assert_eq!(idx.remove(id as u32), live, "step {step}");
                if live {
                    slots[id] = None;
                }
            }
            _ => {
                let q = rand_point(&mut rng);
                let r = rng.range(0.0, 12.0);
                assert_eq!(query(&idx, q, r), oracle(&slots, q, r), "step {step}");
            }
        }
        if step % 50 == 0 {
            check_consistent(&idx, &slots);
        }
    }
    check_consistent(&idx, &slots);
}

fn run_shared_contract<I: DynamicTestIndex>(make_empty: impl Fn() -> I) {
    // 1. Remove twice & out-of-range.
    {
        let mut idx = make_empty();
        let a = idx.insert(Point3::new(1.0, 1.0, 1.0));
        assert!(idx.remove(a));
        assert!(!idx.remove(a));
        assert!(!idx.remove(1));
        assert!(!idx.remove(u32::MAX));
        assert_eq!(idx.live_len(), 0);
    }

    // 2. LIFO freed-ID reuse and stability of surviving IDs.
    {
        let mut idx = make_empty();
        let ids: Vec<u32> = (0..5)
            .map(|i| idx.insert(Point3::new(i as f32 * 10.0, 0.0, 0.0)))
            .collect();
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);
        assert!(idx.remove(1) && idx.remove(3));
        let a = idx.insert(Point3::new(-5.0, 0.0, 0.0));
        let b = idx.insert(Point3::new(-6.0, 0.0, 0.0));
        assert_eq!((a, b), (3, 1));
        let c = idx.insert(Point3::new(-7.0, 0.0, 0.0));
        assert_eq!(c, 5);
        assert_eq!(idx.point_at(2), Some(Point3::new(20.0, 0.0, 0.0)));
        assert_eq!(idx.live_len(), 6);
        assert_eq!(query(&idx, Point3::new(-5.0, 0.0, 0.0), 1.0), vec![1, 3]);
    }

    // 3. Empty index & delete everything -> usable afterwards.
    {
        let mut idx = make_empty();
        assert!(query(&idx, Point3::default(), 100.0).is_empty());
        let mut rng = Rng::new(5);
        let ids: Vec<u32> = (0..200).map(|_| idx.insert(rng.point(-9.0, 9.0))).collect();
        for id in ids {
            assert!(idx.remove(id));
        }
        assert_eq!(idx.live_len(), 0);
        idx.check_extra_invariants(0);
        assert!(query(&idx, Point3::default(), 100.0).is_empty());
        let id = idx.insert(Point3::new(1.0, 2.0, 3.0));
        assert_eq!(query(&idx, Point3::new(1.0, 2.0, 3.0), 0.0), vec![id]);
    }

    // 4. Duplicate points.
    {
        let p = Point3::new(2.0, -3.0, 4.0);
        let mut idx = make_empty();
        let ids = [idx.insert(p), idx.insert(p), idx.insert(p)];
        assert_eq!(query(&idx, p, 0.0), ids.to_vec());
        assert!(idx.remove(ids[1]));
        assert_eq!(query(&idx, p, 0.0), vec![ids[0], ids[2]]);
    }

    // 5. Work accounting & memory estimate growth.
    {
        let mut idx = make_empty();
        let m0 = idx.mem_bytes();
        for i in 0..10 {
            idx.insert(Point3::new(i as f32, 0.0, 0.0));
        }
        let mut s = QueryStats::default();
        let mut out = Vec::new();
        idx.radius_query(Point3::default(), 2.0, &mut out, &mut s);
        out.sort_unstable();
        assert_eq!(out, vec![0, 1, 2]);
        assert!(s.dist_sq_calls >= 3 && s.dist_sq_calls <= 10);
        assert!(s.nodes_or_cells_visited >= 1);

        let mut rng = Rng::new(9);
        for _ in 0..500 {
            idx.insert(rng.point(-30.0, 30.0));
        }
        assert!(idx.mem_bytes() > m0 + 500 * 12);
    }

    // 6. Failed insert (non-finite) leaves index unchanged.
    {
        let mut idx = make_empty();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            idx.insert(Point3::new(0.0, f32::INFINITY, 0.0))
        }));
        assert!(r.is_err());
        assert_eq!(idx.live_len(), 0);
        idx.check_extra_invariants(0);
    }
}

#[test]
fn dynamic_kdtree_shared_contract_and_mixed_ops() {
    run_shared_contract(DynamicKdTree::new);
    run_mixed_ops(DynamicKdTree::new(), 0xD1CE_CAFE);
}

// ---------------------------------------------------------------------------
// DynamicKdTree-specific tests
// ---------------------------------------------------------------------------

#[test]
fn dynamic_kdtree_ghost_id_revival_is_prevented() {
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
fn dynamic_kdtree_rebuild_counter_and_tombstone_filtering() {
    let mut rng = Rng::new(9);
    let pts: Vec<Point3> = (0..200).map(|_| rng.point(0.0, 20.0)).collect();
    let mut t = DynamicKdTree::from_points(&pts);
    assert_eq!(t.rebuild_count(), 0, "from_points is not a rebuild");
    t.rebuild();
    assert_eq!(t.rebuild_count(), 1);
    // Delete some tree points and insert some pending points below rebuild threshold.
    for id in (0..40u32).step_by(2) {
        assert!(t.remove(id));
    }
    for _ in 0..20 {
        t.insert(rng.point(0.0, 20.0));
    }
    assert!(t.deleted_in_tree() > 0 && t.pending_len() > 0);
    // In-place compacted query must match brute force over the live atoms (the
    // 20 inserts reused the 20 freed ids, so there are still 200 slots).
    let slots: Vec<Option<Point3>> = (0..200).map(|id| t.point(id)).collect();
    let q = Point3::new(10.0, 10.0, 10.0);
    assert_eq!(query(&t, q, 12.0), oracle(&slots, q, 12.0));

    // Trigger pending-buffer rebuild (64 total pending inserts).
    for _ in 0..44 {
        t.insert(rng.point(0.0, 20.0));
    }
    assert_eq!(t.rebuild_count(), 2);
    assert_eq!(t.pending_len(), 0);
}

#[test]
#[should_panic(expected = "non-finite")]
fn dynamic_kdtree_insert_nan_panics() {
    DynamicKdTree::new().insert(Point3::new(f32::NAN, 0.0, 0.0));
}
