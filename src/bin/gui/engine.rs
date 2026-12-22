//! Query engine behind the GUI: runs the library indexes on the current atom set.
//!
//! Atom ids are slots of `slots`. Deleting an atom frees its slot and a later
//! insert reuses the most recently freed slot (LIFO), exactly the rule that
//! `HashGrid` and `DynamicKdTree` follow, so all three agree on every id.
//!
//! - Dynamic indexes (HashGrid, DynamicKdTree) are kept alive and updated in
//!   place by `insert`/`remove`, so their incremental state (tombstones,
//!   pending buffer) is what the queries measure.
//! - Static indexes (BruteForce, UniformGrid, KdTree) are rebuilt on every run
//!   from the live atoms in slot order. Their local result index `i` maps back to
//!   slot id `live_ids[i]`. `live_ids` is ascending, so the mapped result stays
//!   sorted. Every index therefore answers over the same atom set and ids.

use std::time::{Duration, Instant};

use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{
    BruteForce, DEFAULT_REBUILD_RATIO, DynamicIndex, DynamicKdTree, HashGrid, KdTree, KdTreeConfig,
    Point3, QueryStats, SpatialIndex, UniformGrid,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexKind {
    BruteForce,
    UniformGrid,
    HashGrid,
    KdTree,
    DynamicKdTree,
}

impl IndexKind {
    pub const ALL: [IndexKind; 5] = [
        IndexKind::BruteForce,
        IndexKind::UniformGrid,
        IndexKind::HashGrid,
        IndexKind::KdTree,
        IndexKind::DynamicKdTree,
    ];

    pub fn name(self) -> &'static str {
        match self {
            IndexKind::BruteForce => "BruteForce",
            IndexKind::UniformGrid => "UniformGrid",
            IndexKind::HashGrid => "HashGrid",
            IndexKind::KdTree => "KdTree",
            IndexKind::DynamicKdTree => "DynamicKdTree",
        }
    }

    pub fn is_dynamic(self) -> bool {
        matches!(self, IndexKind::HashGrid | IndexKind::DynamicKdTree)
    }

    pub fn uses_cell_size(self) -> bool {
        matches!(self, IndexKind::UniformGrid | IndexKind::HashGrid)
    }

    pub fn uses_kd_config(self) -> bool {
        matches!(self, IndexKind::KdTree | IndexKind::DynamicKdTree)
    }

    /// Whether `memory_bytes` of this index includes its own copy of the points.
    /// The static indexes report only their index arrays.
    pub fn memory_includes_points(self) -> bool {
        self.is_dynamic()
    }
}

/// Build parameters shared by the indexes that use them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub cell_size: f32,
    pub kd: KdTreeConfig,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            cell_size: protein_pocket_analyzer::grid::DEFAULT_CELL_SIZE,
            kd: KdTreeConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RunResult {
    pub kind: IndexKind,
    /// Slot ids of the hits, ascending.
    pub hits: Vec<u32>,
    pub stats: QueryStats,
    /// Static: this run's build. Dynamic: the last full (re)build by the engine.
    pub build_time: Duration,
    pub query_time: Duration,
    pub memory_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct CompareRow {
    pub result: RunResult,
    /// Same hit list as BruteForce.
    pub matches_brute: bool,
}

pub struct Engine {
    slots: Vec<Option<Point3>>,
    free: Vec<u32>,
    params: Params,
    hash: HashGrid,
    hash_build: Duration,
    dkd: DynamicKdTree,
    dkd_build: Duration,
}

impl Engine {
    /// Atom `i` of `points` gets id `i`. Panics on non-positive cell size or
    /// zero leaf capacity (the GUI clamps both).
    pub fn new(points: &[Point3], params: Params) -> Self {
        let mut e = Self {
            slots: points.iter().copied().map(Some).collect(),
            free: Vec::new(),
            params,
            hash: HashGrid::new(params.cell_size),
            hash_build: Duration::ZERO,
            dkd: DynamicKdTree::new(),
            dkd_build: Duration::ZERO,
        };
        e.rebuild_dynamic();
        e
    }

    /// Changes build parameters; rebuilds the dynamic indexes if they changed.
    pub fn set_params(&mut self, params: Params) {
        if params != self.params {
            self.params = params;
            self.rebuild_dynamic();
        }
    }

    /// Fresh dynamic indexes that keep every current id. Free slots are built
    /// with a placeholder point and then removed in the order of `free`, which
    /// recreates the same LIFO free stack inside each index.
    fn rebuild_dynamic(&mut self) {
        let all: Vec<Point3> = self.slots.iter().map(|s| s.unwrap_or_default()).collect();

        let t = Instant::now();
        let mut hash = HashGrid::from_points(&all, self.params.cell_size);
        for &id in &self.free {
            hash.remove(id);
        }
        self.hash_build = t.elapsed();
        self.hash = hash;

        let t = Instant::now();
        let mut dkd =
            DynamicKdTree::from_points_with_config(&all, self.params.kd, DEFAULT_REBUILD_RATIO);
        for &id in &self.free {
            dkd.remove(id);
        }
        self.dkd_build = t.elapsed();
        self.dkd = dkd;
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn live_count(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    pub fn point(&self, id: u32) -> Option<Point3> {
        self.slots.get(id as usize).copied().flatten()
    }

    /// Live atoms as `(id, position)`, ascending by id.
    pub fn live(&self) -> impl Iterator<Item = (u32, Point3)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|p| (i as u32, p)))
    }

    /// DynamicKdTree state for the dynamic demo: (pending inserts, tombstones).
    pub fn dkd_state(&self) -> (usize, usize) {
        (self.dkd.pending_len(), self.dkd.deleted_in_tree())
    }

    pub fn hash_cells(&self) -> usize {
        self.hash.num_cells()
    }

    /// Inserts into the model and both dynamic indexes; returns the shared id.
    /// Panics if `p` is not finite.
    pub fn insert(&mut self, p: Point3) -> u32 {
        let id = match self.free.pop() {
            Some(id) => {
                self.slots[id as usize] = Some(p);
                id
            }
            None => {
                self.slots.push(Some(p));
                (self.slots.len() - 1) as u32
            }
        };
        let h = self.hash.insert(p);
        let d = self.dkd.insert(p);
        assert_eq!((h, d), (id, id), "dynamic index ids out of sync");
        id
    }

    /// Removes atom `id` everywhere. Returns false if it is not live.
    pub fn remove(&mut self, id: u32) -> bool {
        if self.point(id).is_none() {
            return false;
        }
        self.slots[id as usize] = None;
        self.free.push(id);
        let h = self.hash.remove(id);
        let d = self.dkd.remove(id);
        assert!(h && d, "dynamic index ids out of sync");
        true
    }

    /// Runs one radius query on `kind`. Index work happens only here.
    pub fn run(&self, kind: IndexKind, q: Point3, r: f32) -> RunResult {
        let mut stats = QueryStats::default();
        let mut hits = Vec::new();
        let (build_time, query_time, memory_bytes) = match kind {
            IndexKind::HashGrid => {
                let t = Instant::now();
                self.hash.radius_query(q, r, &mut hits, &mut stats);
                (self.hash_build, t.elapsed(), self.hash.memory_bytes())
            }
            IndexKind::DynamicKdTree => {
                let t = Instant::now();
                self.dkd.radius_query(q, r, &mut hits, &mut stats);
                (self.dkd_build, t.elapsed(), self.dkd.memory_bytes())
            }
            IndexKind::BruteForce => self.run_static(&mut hits, &mut stats, q, r, |pts| {
                (BruteForce::build(pts), |_: &BruteForce| 0usize)
            }),
            IndexKind::UniformGrid => {
                let cs = self.params.cell_size;
                self.run_static(&mut hits, &mut stats, q, r, |pts| {
                    (
                        UniformGrid::with_cell_size(pts, cs),
                        UniformGrid::memory_bytes,
                    )
                })
            }
            IndexKind::KdTree => {
                let cfg = self.params.kd;
                self.run_static(&mut hits, &mut stats, q, r, |pts| {
                    (KdTree::with_config(pts, cfg), KdTree::memory_bytes)
                })
            }
        };
        RunResult {
            kind,
            hits,
            stats,
            build_time,
            query_time,
            memory_bytes,
        }
    }

    /// Builds a static index on the live atoms, queries it, maps local indices
    /// to slot ids. Returns (build time, query time, memory bytes).
    fn run_static<I: SpatialIndex, M: Fn(&I) -> usize>(
        &self,
        hits: &mut Vec<u32>,
        stats: &mut QueryStats,
        q: Point3,
        r: f32,
        build: impl FnOnce(&[Point3]) -> (I, M),
    ) -> (Duration, Duration, usize) {
        let (ids, pts): (Vec<u32>, Vec<Point3>) = self.live().unzip();
        let t = Instant::now();
        let (index, memory) = build(&pts);
        let build_time = t.elapsed();
        let t = Instant::now();
        index.radius_query(q, r, hits, stats);
        let query_time = t.elapsed();
        // Monotone map (ids ascending), so the result stays sorted.
        for h in hits.iter_mut() {
            *h = ids[*h as usize];
        }
        (build_time, query_time, memory(&index))
    }

    /// Same query on every index; each row is checked against BruteForce.
    pub fn compare_all(&self, q: Point3, r: f32) -> Vec<CompareRow> {
        let brute = self.run(IndexKind::BruteForce, q, r);
        IndexKind::ALL
            .iter()
            .map(|&k| {
                let result = if k == IndexKind::BruteForce {
                    brute.clone()
                } else {
                    self.run(k, q, r)
                };
                let matches_brute = result.hits == brute.hits;
                CompareRow {
                    result,
                    matches_brute,
                }
            })
            .collect()
    }
}

/// Uniform random point in the ball of radius `r` around `q` (rejection
/// sampling from the cube; expected 6/pi ~ 1.9 tries).
pub fn random_in_ball(rng: &mut Rng, q: Point3, r: f32) -> Point3 {
    let r = r.max(0.0);
    loop {
        let (x, y, z) = (
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        if x * x + y * y + z * z <= 1.0 {
            return Point3::new(q.x + x * r, q.y + y * r, q.z + z * r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protein_pocket_analyzer::SplitPolicy;
    use protein_pocket_analyzer::datagen::uniform_points;
    use protein_pocket_analyzer::point::dist_sq;

    fn engine(n: usize, seed: u64) -> (Engine, Rng) {
        let mut rng = Rng::new(seed);
        let pts = uniform_points(n, &mut rng);
        (Engine::new(&pts, Params::default()), rng)
    }

    fn assert_all_match(e: &Engine, q: Point3, r: f32) {
        let rows = e.compare_all(q, r);
        assert_eq!(rows.len(), IndexKind::ALL.len());
        for row in &rows {
            assert!(
                row.matches_brute,
                "{} differs from BruteForce at q={q:?} r={r}",
                row.result.kind.name()
            );
            assert!(row.result.hits.windows(2).all(|w| w[0] < w[1]));
        }
    }

    /// Hit list computed directly from the live slots, independent of any index.
    fn direct(e: &Engine, q: Point3, r: f32) -> Vec<u32> {
        e.live()
            .filter(|&(_, p)| dist_sq(p, q) <= r * r)
            .map(|(id, _)| id)
            .collect()
    }

    #[test]
    fn all_indexes_agree_on_static_cloud() {
        let (e, mut rng) = engine(1600, 7);
        for r in [0.0, 2.0, 6.0, 12.0] {
            for _ in 0..5 {
                let q = e.point(rng.next_u64() as u32 % 1600).unwrap();
                assert_all_match(&e, q, r);
                assert_eq!(e.run(IndexKind::KdTree, q, r).hits, direct(&e, q, r));
            }
        }
    }

    #[test]
    fn all_indexes_agree_after_inserts_and_deletes() {
        let (mut e, mut rng) = engine(1600, 11);
        let q = e.point(42).unwrap();
        for step in 0..300 {
            if step % 3 == 0 {
                e.remove(rng.next_u64() as u32 % e.num_slots() as u32);
            } else {
                let p = random_in_ball(&mut rng, q, 8.0);
                e.insert(p);
            }
            if step % 50 == 0 {
                assert_all_match(&e, q, 8.0);
            }
        }
        assert_all_match(&e, q, 8.0);
        assert_eq!(
            e.run(IndexKind::BruteForce, q, 8.0).hits,
            direct(&e, q, 8.0)
        );
    }

    #[test]
    fn ids_follow_lifo_reuse() {
        let (mut e, _) = engine(100, 3);
        assert!(e.remove(5));
        assert!(e.remove(9));
        assert!(!e.remove(9), "double delete is rejected");
        assert!(!e.remove(1000), "out of range is rejected");
        assert_eq!(e.live_count(), 98);
        let p = Point3::new(1.0, 2.0, 3.0);
        assert_eq!(e.insert(p), 9);
        assert_eq!(e.insert(p), 5);
        assert_eq!(e.insert(p), 100);
        assert_eq!(e.point(9), Some(p));
        assert_eq!(e.live_count(), 101);
    }

    #[test]
    fn param_change_keeps_ids_and_free_slots() {
        let (mut e, _) = engine(500, 5);
        e.remove(10);
        e.remove(20);
        e.set_params(Params {
            cell_size: 2.5,
            kd: KdTreeConfig {
                split_policy: SplitPolicy::Cyclic,
                leaf_capacity: 4,
            },
        });
        let q = e.point(0).unwrap();
        assert_all_match(&e, q, 10.0);
        // Free stack is preserved inside the rebuilt dynamic indexes.
        assert_eq!(e.insert(q), 20);
        assert_eq!(e.insert(q), 10);
    }

    #[test]
    fn deleted_atom_is_never_a_hit() {
        let (mut e, _) = engine(300, 9);
        let q = e.point(17).unwrap();
        assert!(e.run(IndexKind::HashGrid, q, 0.0).hits.contains(&17));
        e.remove(17);
        for k in IndexKind::ALL {
            assert!(!e.run(k, q, 5.0).hits.contains(&17), "{}", k.name());
        }
    }

    #[test]
    fn brute_force_does_n_distance_calls() {
        let (mut e, _) = engine(250, 13);
        e.remove(0);
        let r = e.run(IndexKind::BruteForce, Point3::default(), 3.0);
        assert_eq!(r.stats.dist_sq_calls, 249);
        assert_eq!(r.memory_bytes, 0);
    }

    #[test]
    fn empty_model_answers_empty() {
        let mut e = Engine::new(&[], Params::default());
        assert_all_match(&e, Point3::default(), 5.0);
        let id = e.insert(Point3::default());
        assert_eq!(id, 0);
        e.remove(0);
        assert_all_match(&e, Point3::default(), 5.0);
    }

    #[test]
    fn random_in_ball_stays_inside() {
        let mut rng = Rng::new(1);
        let q = Point3::new(10.0, -3.0, 2.0);
        for _ in 0..1000 {
            assert!(dist_sq(random_in_ball(&mut rng, q, 4.0), q) <= 16.0 + 1e-3);
        }
        assert_eq!(random_in_ball(&mut rng, q, 0.0), q);
    }
}
