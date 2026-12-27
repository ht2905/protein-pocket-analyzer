//! Query engine behind the GUI: runs the library indexes on the current atom set.
//!
//! Atom ids are slots of `slots`. Deleting an atom frees its slot and a later
//! insert reuses the most recently freed slot (LIFO), exactly the rule that
//! `DynamicKdTree` follows, so both agree on every id.
//!
//! - The dynamic index (DynamicKdTree) is kept alive and updated in place by
//!   `insert`/`remove`, so its incremental state (tombstones, pending buffer)
//!   is what the queries measure.
//! - Static indexes (BruteForce, UniformGrid, KdTree) are built lazily from
//!   the live atoms in slot order and cached until the model or build params
//!   change. Their local result index `i` maps back to slot id `live_ids[i]`.
//!   Every index therefore answers over the same atom set and ids.
//!
//! Indexes return hits in any order; the engine sorts them by slot id after the
//! timed queries, because comparing and diffing need ascending lists.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use protein_pocket_analyzer::datagen::{
    Rng, clustered_points, extreme_cluster_points, needle_points, uniform_points,
};
use protein_pocket_analyzer::pdb::Atom;
use protein_pocket_analyzer::point::dist_sq;
use protein_pocket_analyzer::{
    BruteForce, DEFAULT_REBUILD_RATIO, DynamicIndex, DynamicKdTree, KdTree, KdTreeConfig, Point3,
    QueryStats, SearchTrace, SpatialIndex, TracedQuery, UniformGrid,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryMode {
    Radius,
    Knn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyntheticKind {
    Uniform,
    Clustered,
    Needle,
    Extreme,
}

impl SyntheticKind {
    pub const ALL: [SyntheticKind; 4] = [
        SyntheticKind::Uniform,
        SyntheticKind::Clustered,
        SyntheticKind::Needle,
        SyntheticKind::Extreme,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SyntheticKind::Uniform => "uniform",
            SyntheticKind::Clustered => "clustered",
            SyntheticKind::Needle => "needle",
            SyntheticKind::Extreme => "extreme",
        }
    }
}

/// Generates a deterministic synthetic point cloud using `src/datagen.rs`.
pub fn synthetic_points(kind: SyntheticKind, n: usize) -> Vec<Point3> {
    let mut rng = Rng::new(0x5EED_C10D ^ n as u64);
    match kind {
        SyntheticKind::Uniform => uniform_points(n, &mut rng),
        SyntheticKind::Clustered => clustered_points(n, 8, &mut rng),
        SyntheticKind::Needle => needle_points(n, &mut rng),
        SyntheticKind::Extreme => extreme_cluster_points(n, &mut rng),
    }
}

/// Non-standard residue (ligand/cofactor) instance centroid computed from atoms.
#[derive(Clone, Debug, PartialEq)]
pub struct LigandPocket {
    pub res_name: String,
    pub chain: char,
    pub res_seq: i32,
    pub count: usize,
    pub centroid: Point3,
}

/// Collects per-instance ligand/cofactor centroids keyed by `(res_name, chain, res_seq)`,
/// excluding standard amino acids, standard nucleic acids, water, and tiny ions (`< 4` atoms),
/// sorted descending by atom count.
pub fn ligand_pockets(atoms: &[Atom]) -> Vec<LigandPocket> {
    use std::collections::BTreeMap;
    const STANDARD: &[&str] = &[
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
        "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "HOH", "WAT", "MSE", "A", "C", "G", "U",
        "I", "DA", "DC", "DG", "DT", "DI",
    ];
    const MIN_LIGAND_ATOMS: usize = 4;
    let mut acc: BTreeMap<(String, char, i32), ([f64; 3], usize)> = BTreeMap::new();
    for a in atoms {
        let name = a.res_name.trim().to_ascii_uppercase();
        if name.is_empty() || STANDARD.contains(&name.as_str()) {
            continue;
        }
        let e = acc
            .entry((name, a.chain, a.res_seq))
            .or_insert(([0.0; 3], 0));
        e.0[0] += a.pos.x as f64;
        e.0[1] += a.pos.y as f64;
        e.0[2] += a.pos.z as f64;
        e.1 += 1;
    }
    let mut pockets: Vec<LigandPocket> = acc
        .into_iter()
        .filter(|(_, (_, count))| *count >= MIN_LIGAND_ATOMS)
        .map(|((res_name, chain, res_seq), (sum, count))| LigandPocket {
            res_name,
            chain,
            res_seq,
            count,
            centroid: Point3::new(
                (sum[0] / count as f64) as f32,
                (sum[1] / count as f64) as f32,
                (sum[2] / count as f64) as f32,
            ),
        })
        .collect();
    pockets.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then(a.res_name.cmp(&b.res_name))
            .then(a.chain.cmp(&b.chain))
            .then(a.res_seq.cmp(&b.res_seq))
    });
    pockets
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexKind {
    BruteForce,
    UniformGrid,
    KdTree,
    DynamicKdTree,
}

impl IndexKind {
    pub const ALL: [IndexKind; 4] = [
        IndexKind::BruteForce,
        IndexKind::UniformGrid,
        IndexKind::KdTree,
        IndexKind::DynamicKdTree,
    ];
    /// The indexes with an exact k-NN query.
    pub const KNN_ALL: [IndexKind; 3] = [
        IndexKind::BruteForce,
        IndexKind::UniformGrid,
        IndexKind::KdTree,
    ];

    pub fn supports_knn(self) -> bool {
        Self::KNN_ALL.contains(&self)
    }

    pub fn name(self) -> &'static str {
        match self {
            IndexKind::BruteForce => "BruteForce",
            IndexKind::UniformGrid => "UniformGrid",
            IndexKind::KdTree => "KdTree",
            IndexKind::DynamicKdTree => "DynamicKdTree",
        }
    }

    pub fn is_dynamic(self) -> bool {
        matches!(self, IndexKind::DynamicKdTree)
    }

    pub fn uses_cell_size(self) -> bool {
        matches!(self, IndexKind::UniformGrid)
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

/// One traced query: what the index touched, for the search-trace overlay.
#[derive(Clone, Debug)]
pub struct TraceRun {
    pub kind: IndexKind,
    pub trace: SearchTrace,
    /// Slot ids of the hits, ascending (same as `RunResult::hits`).
    pub hits: Vec<u32>,
    pub stats: QueryStats,
    /// Live atoms the index was queried over.
    pub atoms: usize,
}

#[derive(Default)]
struct StaticCache {
    live_ids: Vec<u32>,
    live_pts: Vec<Point3>,
    live_ready: bool,
    brute: Option<(BruteForce, Duration)>,
    grid: Option<(UniformGrid, Duration)>,
    kdtree: Option<(KdTree, Duration)>,
}

impl StaticCache {
    fn clear(&mut self) {
        self.live_ready = false;
        self.brute = None;
        self.grid = None;
        self.kdtree = None;
    }

    fn ensure_live(&mut self, slots: &[Option<Point3>]) {
        if self.live_ready {
            return;
        }
        self.live_ids.clear();
        self.live_pts.clear();
        for (i, s) in slots.iter().enumerate() {
            if let Some(p) = s {
                self.live_ids.push(i as u32);
                self.live_pts.push(*p);
            }
        }
        self.live_ready = true;
    }

    fn brute(&mut self) -> &(BruteForce, Duration) {
        let pts = &self.live_pts;
        self.brute.get_or_insert_with(|| {
            let t = Instant::now();
            (BruteForce::build(pts), t.elapsed())
        })
    }

    fn grid(&mut self, cell_size: f32) -> &(UniformGrid, Duration) {
        let pts = &self.live_pts;
        self.grid.get_or_insert_with(|| {
            let t = Instant::now();
            (UniformGrid::with_cell_size(pts, cell_size), t.elapsed())
        })
    }

    fn kdtree(&mut self, cfg: KdTreeConfig) -> &(KdTree, Duration) {
        let pts = &self.live_pts;
        self.kdtree.get_or_insert_with(|| {
            let t = Instant::now();
            (KdTree::with_config(pts, cfg), t.elapsed())
        })
    }
}

pub struct Engine {
    slots: Vec<Option<Point3>>,
    free: Vec<u32>,
    params: Params,
    dkd: DynamicKdTree,
    dkd_build: Duration,
    static_cache: RefCell<StaticCache>,
}

impl Engine {
    /// Atom `i` of `points` gets id `i`. Panics on non-positive cell size,
    /// zero leaf capacity, or non-finite coordinates.
    pub fn new(points: &[Point3], params: Params) -> Self {
        let mut e = Self {
            slots: points.iter().copied().map(Some).collect(),
            free: Vec::new(),
            params,
            dkd: DynamicKdTree::new(),
            dkd_build: Duration::ZERO,
            static_cache: RefCell::new(StaticCache::default()),
        };
        e.rebuild_dynamic();
        e
    }

    /// Changes build parameters; rebuilds the dynamic index and invalidates
    /// cached static indexes if parameters changed.
    pub fn set_params(&mut self, params: Params) {
        if params != self.params {
            self.params = params;
            self.static_cache.borrow_mut().clear();
            self.rebuild_dynamic();
        }
    }

    /// Fresh dynamic index that keeps every current id. Free slots are built
    /// with a placeholder point and then removed in the order of `free`, which
    /// recreates the same LIFO free stack inside the index.
    fn rebuild_dynamic(&mut self) {
        let all: Vec<Point3> = self.slots.iter().map(|s| s.unwrap_or_default()).collect();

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

    pub fn dkd_rebuild_count(&self) -> u64 {
        self.dkd.rebuild_count()
    }

    /// Inserts into the model and the dynamic index; returns the shared id.
    /// Panics if `p` is not finite.
    pub fn insert(&mut self, p: Point3) -> u32 {
        p.assert_finite();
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
        let d = self.dkd.insert(p);
        assert_eq!(d, id, "dynamic index ids out of sync");
        self.static_cache.borrow_mut().clear();
        id
    }

    /// Removes atom `id` everywhere. Returns false if it is not live.
    pub fn remove(&mut self, id: u32) -> bool {
        if self.point(id).is_none() {
            return false;
        }
        self.slots[id as usize] = None;
        self.free.push(id);
        let d = self.dkd.remove(id);
        assert!(d, "dynamic index ids out of sync");
        self.static_cache.borrow_mut().clear();
        true
    }

    /// Runs one radius query on `kind`. Index work happens only here.
    /// Hits and counters come from the first query; `query_time` is the median
    /// of `QUERY_REPEATS` further timed queries (single timings of a few µs are
    /// mostly noise).
    pub fn run(&self, kind: IndexKind, q: Point3, r: f32) -> RunResult {
        let mut stats = QueryStats::default();
        let mut hits = Vec::new();
        let (build_time, query_time, memory_bytes) = match kind {
            IndexKind::DynamicKdTree => {
                let qt = timed_median(
                    |out, st| self.dkd.radius_query(q, r, out, st),
                    &mut hits,
                    &mut stats,
                );
                (self.dkd_build, qt, self.dkd.memory_bytes())
            }
            IndexKind::BruteForce | IndexKind::UniformGrid | IndexKind::KdTree => {
                let mut cache = self.static_cache.borrow_mut();
                cache.ensure_live(&self.slots);
                let (bt, qt, mem) = match kind {
                    IndexKind::BruteForce => {
                        let (idx, bt) = cache.brute();
                        let qt = timed_median(
                            |out, st| idx.radius_query(q, r, out, st),
                            &mut hits,
                            &mut stats,
                        );
                        (*bt, qt, 0)
                    }
                    IndexKind::UniformGrid => {
                        let (idx, bt) = cache.grid(self.params.cell_size);
                        let qt = timed_median(
                            |out, st| idx.radius_query(q, r, out, st),
                            &mut hits,
                            &mut stats,
                        );
                        (*bt, qt, idx.memory_bytes())
                    }
                    IndexKind::KdTree => {
                        let (idx, bt) = cache.kdtree(self.params.kd);
                        let qt = timed_median(
                            |out, st| idx.radius_query(q, r, out, st),
                            &mut hits,
                            &mut stats,
                        );
                        (*bt, qt, idx.memory_bytes())
                    }
                    _ => unreachable!(),
                };
                for h in hits.iter_mut() {
                    *h = cache.live_ids[*h as usize];
                }
                (bt, qt, mem)
            }
        };
        hits.sort_unstable();
        RunResult {
            kind,
            hits,
            stats,
            build_time,
            query_time,
            memory_bytes,
        }
    }

    /// One untimed traced query on `kind` (separate from `run`, so the timings
    /// never include recording). Region boxes are in world coordinates, so only
    /// the hit ids need mapping back to slots.
    pub fn trace(&self, kind: IndexKind, q: Point3, r: f32) -> TraceRun {
        let mut trace = SearchTrace::default();
        let mut stats = QueryStats::default();
        let mut hits = Vec::new();
        match kind {
            IndexKind::DynamicKdTree => {
                self.dkd
                    .radius_query_traced(q, r, &mut hits, &mut stats, &mut trace);
            }
            IndexKind::BruteForce | IndexKind::UniformGrid | IndexKind::KdTree => {
                let mut cache = self.static_cache.borrow_mut();
                cache.ensure_live(&self.slots);
                match kind {
                    IndexKind::BruteForce => {
                        let (idx, _) = cache.brute();
                        idx.radius_query_traced(q, r, &mut hits, &mut stats, &mut trace);
                    }
                    IndexKind::UniformGrid => {
                        let (idx, _) = cache.grid(self.params.cell_size);
                        idx.radius_query_traced(q, r, &mut hits, &mut stats, &mut trace);
                    }
                    IndexKind::KdTree => {
                        let (idx, _) = cache.kdtree(self.params.kd);
                        idx.radius_query_traced(q, r, &mut hits, &mut stats, &mut trace);
                    }
                    _ => unreachable!(),
                }
                for h in hits.iter_mut() {
                    *h = cache.live_ids[*h as usize];
                }
            }
        }
        hits.sort_unstable();
        TraceRun {
            kind,
            trace,
            hits,
            stats,
            atoms: self.live_count(),
        }
    }

    /// Runs an exact k-NN query on one of `IndexKind::KNN_ALL`.
    /// Returned `hits` are sorted ascending by slot id (for fast lookup/diff).
    pub fn run_knn(&self, kind: IndexKind, q: Point3, k: usize) -> RunResult {
        let mut cache = self.static_cache.borrow_mut();
        cache.ensure_live(&self.slots);
        let mut stats = QueryStats::default();
        let mut hits = Vec::new();
        let (build_time, query_time, memory_bytes) = match kind {
            IndexKind::BruteForce => {
                let (idx, bt) = cache.brute();
                let qt = timed_median(
                    |out, st| idx.knn_query(q, k, out, st),
                    &mut hits,
                    &mut stats,
                );
                (*bt, qt, 0)
            }
            IndexKind::UniformGrid => {
                let (idx, bt) = cache.grid(self.params.cell_size);
                let qt = timed_median(
                    |out, st| idx.knn_query(q, k, out, st),
                    &mut hits,
                    &mut stats,
                );
                (*bt, qt, idx.memory_bytes())
            }
            IndexKind::KdTree => {
                let (idx, bt) = cache.kdtree(self.params.kd);
                let qt = timed_median(
                    |out, st| idx.knn_query(q, k, out, st),
                    &mut hits,
                    &mut stats,
                );
                (*bt, qt, idx.memory_bytes())
            }
            IndexKind::DynamicKdTree => panic!("DynamicKdTree has no k-NN query"),
        };
        for h in hits.iter_mut() {
            *h = cache.live_ids[*h as usize];
        }
        hits.sort_unstable();
        RunResult {
            kind,
            hits,
            stats,
            build_time,
            query_time,
            memory_bytes,
        }
    }

    /// Same k-NN query on every index of `IndexKind::KNN_ALL`; each row is
    /// checked against BruteForce.
    pub fn compare_knn(&self, q: Point3, k: usize) -> Vec<CompareRow> {
        let brute = self.run_knn(IndexKind::BruteForce, q, k);
        IndexKind::KNN_ALL
            .iter()
            .map(|&kind| {
                let result = if kind == IndexKind::BruteForce {
                    brute.clone()
                } else {
                    self.run_knn(kind, q, k)
                };
                let matches_brute = result.hits == brute.hits;
                CompareRow {
                    result,
                    matches_brute,
                }
            })
            .collect()
    }

    /// Distance from `q` to the farthest atom in `ids` (display helper for the
    /// k-NN bounding sphere; not counted in `QueryStats`).
    pub fn max_distance(&self, q: Point3, ids: &[u32]) -> f32 {
        ids.iter()
            .filter_map(|&id| self.point(id))
            .map(|p| dist_sq(q, p))
            .fold(0.0f32, f32::max)
            .sqrt()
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

    /// Up to `count` live ids to delete: the `selected` atom first (if there is
    /// one and it is live), then the lowest other ids.
    pub fn delete_targets(&self, selected: Option<u32>, count: usize) -> Vec<u32> {
        let selected = selected.filter(|&id| self.point(id).is_some());
        let others = self
            .live()
            .map(|(id, _)| id)
            .filter(|&id| Some(id) != selected);
        selected.into_iter().chain(others).take(count).collect()
    }

    /// Live atom nearest to `p` (lowest id on ties), `None` if no atom is live.
    /// GUI setup only: a plain O(n) scan with the uncounted `dist_sq`, not a
    /// measured query.
    pub fn nearest_live_to(&self, p: Point3) -> Option<u32> {
        self.live()
            .map(|(id, a)| (dist_sq(a, p), id))
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_, id)| id)
    }
}

/// Timed repeats behind `RunResult::query_time`.
pub const QUERY_REPEATS: usize = 20;

/// One counted query into `hits`/`stats`, then `QUERY_REPEATS` timed runs
/// whose work goes to a scratch counter. Returns the median time.
fn timed_median(
    mut run: impl FnMut(&mut Vec<u32>, &mut QueryStats),
    hits: &mut Vec<u32>,
    stats: &mut QueryStats,
) -> Duration {
    run(hits, stats);
    let mut scratch_out = Vec::with_capacity(hits.len());
    let mut scratch = QueryStats::default();
    let mut times: Vec<Duration> = (0..QUERY_REPEATS)
        .map(|_| {
            let t = Instant::now();
            run(&mut scratch_out, &mut scratch);
            t.elapsed()
        })
        .collect();
    median(&mut times)
}

/// Median; for an even count the upper of the two middle values (as in
/// `bench.rs`). Zero for an empty slice.
pub fn median(v: &mut [Duration]) -> Duration {
    if v.is_empty() {
        return Duration::ZERO;
    }
    v.sort_unstable();
    v[v.len() / 2]
}

/// Outcome of "Compare all".
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every index returned BruteForce's hit set.
    AllAgree { indexes: usize, hits: usize },
    /// Names of the indexes whose hit set differs.
    Mismatch(Vec<&'static str>),
}

pub fn verdict(rows: &[CompareRow]) -> Verdict {
    let bad: Vec<&'static str> = rows
        .iter()
        .filter(|r| !r.matches_brute)
        .map(|r| r.result.kind.name())
        .collect();
    if bad.is_empty() {
        let hits = rows.first().map_or(0, |r| r.result.hits.len());
        Verdict::AllAgree {
            indexes: rows.len(),
            hits,
        }
    } else {
        Verdict::Mismatch(bad)
    }
}

/// How many times fewer distance computations than BruteForce:
/// `brute_calls / index_calls`. `None` if the index made no calls.
pub fn work_ratio(brute_calls: u64, index_calls: u64) -> Option<f64> {
    (index_calls > 0).then_some(brute_calls as f64 / index_calls as f64)
}

/// Symmetric difference of an index's hits against BruteForce's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HitDiff {
    /// In BruteForce's result but not in the index's (false negatives).
    pub missing: Vec<u32>,
    /// In the index's result but not in BruteForce's (false positives).
    pub extra: Vec<u32>,
}

impl HitDiff {
    pub fn is_empty(&self) -> bool {
        self.missing.is_empty() && self.extra.is_empty()
    }
}

/// Merge walk over two ascending lists: O(a + b) time, no hashing.
pub fn diff_sorted(index_hits: &[u32], brute_hits: &[u32]) -> HitDiff {
    let mut d = HitDiff::default();
    let (mut i, mut j) = (0, 0);
    while i < index_hits.len() && j < brute_hits.len() {
        match index_hits[i].cmp(&brute_hits[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                d.extra.push(index_hits[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                d.missing.push(brute_hits[j]);
                j += 1;
            }
        }
    }
    d.extra.extend_from_slice(&index_hits[i..]);
    d.missing.extend_from_slice(&brute_hits[j..]);
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use protein_pocket_analyzer::SplitPolicy;
    use protein_pocket_analyzer::datagen::random_in_ball;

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
        // Free stack is preserved inside the rebuilt dynamic index.
        assert_eq!(e.insert(q), 20);
        assert_eq!(e.insert(q), 10);
    }

    #[test]
    fn deleted_atom_is_never_a_hit() {
        let (mut e, _) = engine(300, 9);
        let q = e.point(17).unwrap();
        assert!(e.run(IndexKind::DynamicKdTree, q, 0.0).hits.contains(&17));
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

    #[test]
    fn diff_sorted_cases() {
        assert!(diff_sorted(&[1, 4, 9], &[1, 4, 9]).is_empty());
        assert!(diff_sorted(&[], &[]).is_empty());
        let d = diff_sorted(&[1, 9], &[1, 4, 9]);
        assert_eq!((d.missing, d.extra), (vec![4], vec![]));
        let d = diff_sorted(&[0, 1, 4, 9], &[1, 4]);
        assert_eq!((d.missing, d.extra), (vec![], vec![0, 9]));
        let d = diff_sorted(&[2, 3, 7], &[3, 5, 8]);
        assert_eq!((d.missing, d.extra), (vec![5, 8], vec![2, 7]));
        let d = diff_sorted(&[], &[6, 7]);
        assert_eq!((d.missing, d.extra), (vec![6, 7], vec![]));
    }

    #[test]
    fn verdict_agree_and_mismatch() {
        let (e, _) = engine(800, 21);
        let q = e.point(3).unwrap();
        let mut rows = e.compare_all(q, 6.0);
        let n = rows[0].result.hits.len();
        assert_eq!(
            verdict(&rows),
            Verdict::AllAgree {
                indexes: 4,
                hits: n
            }
        );
        rows[1].matches_brute = false;
        rows[2].matches_brute = false;
        assert_eq!(
            verdict(&rows),
            Verdict::Mismatch(vec!["UniformGrid", "KdTree"])
        );
    }

    #[test]
    fn verdict_still_agrees_after_edits() {
        let (mut e, mut rng) = engine(800, 23);
        let q = e.point(7).unwrap();
        for i in 0..40 {
            e.insert(random_in_ball(&mut rng, q, 6.0));
            e.remove(i * 5);
        }
        assert!(matches!(
            verdict(&e.compare_all(q, 6.0)),
            Verdict::AllAgree { .. }
        ));
    }

    #[test]
    fn work_ratio_values() {
        assert_eq!(work_ratio(1000, 100), Some(10.0));
        assert_eq!(work_ratio(1000, 1000), Some(1.0));
        assert_eq!(work_ratio(1000, 0), None);
    }

    #[test]
    fn median_odd_even_empty() {
        let ms = Duration::from_millis;
        assert_eq!(median(&mut [ms(5), ms(1), ms(3)]), ms(3));
        assert_eq!(median(&mut [ms(4), ms(1), ms(3), ms(2)]), ms(3));
        assert_eq!(median(&mut []), Duration::ZERO);
    }

    #[test]
    fn delete_targets_with_and_without_selection() {
        let (mut e, _) = engine(6, 2);
        e.remove(0);
        assert_eq!(e.delete_targets(Some(4), 3), [4, 1, 2]);
        assert_eq!(e.delete_targets(Some(0), 2), [1, 2], "deleted selection");
        assert_eq!(e.delete_targets(None, 2), [1, 2]);
        assert_eq!(e.delete_targets(Some(4), 99).len(), 5);
    }

    #[test]
    fn free_query_point_works_on_every_entry_point() {
        let pts = synthetic_points(SyntheticKind::Extreme, 2_000);
        let e = Engine::new(&pts, Params::default());
        // Not an atom; one inside the cloud and one outside its bounding box.
        for q in [Point3::new(11.3, 14.1, 13.7), Point3::new(-5.0, 40.0, 3.0)] {
            assert!(pts.iter().all(|&p| p != q));
            assert_all_match(&e, q, 6.0);
            assert!(e.compare_knn(q, 9).iter().all(|r| r.matches_brute));
            for k in IndexKind::ALL {
                assert_eq!(e.trace(k, q, 6.0).hits, direct(&e, q, 6.0));
            }
        }
    }

    #[test]
    fn nearest_live_skips_deleted() {
        let pts = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(5.0, 0.0, 0.0),
        ];
        let mut e = Engine::new(&pts, Params::default());
        let c = Point3::new(0.9, 0.0, 0.0);
        assert_eq!(e.nearest_live_to(c), Some(1));
        e.remove(1);
        assert_eq!(e.nearest_live_to(c), Some(0));
        e.remove(0);
        e.remove(2);
        assert_eq!(e.nearest_live_to(c), None);
    }

    #[test]
    fn trace_matches_run_on_every_index() {
        let (mut e, mut rng) = engine(1200, 31);
        let q = e.point(5).unwrap();
        for _ in 0..20 {
            e.insert(random_in_ball(&mut rng, q, 6.0));
        }
        e.remove(3);
        for k in IndexKind::ALL {
            for r in [0.0, 4.0, 9.0] {
                let run = e.run(k, q, r);
                let tr = e.trace(k, q, r);
                assert_eq!(tr.hits, run.hits, "{} r={r}", k.name());
                assert_eq!(tr.stats, run.stats, "{} r={r}", k.name());
                assert_eq!(tr.atoms, e.live_count());
                let tested: u64 = tr.trace.scanned().map(|g| g.tested).sum();
                assert_eq!(tested, tr.stats.dist_sq_calls, "{}", k.name());
            }
        }
    }

    #[test]
    fn counters_come_from_one_query() {
        let (e, _) = engine(400, 27);
        let r = e.run(IndexKind::BruteForce, Point3::default(), 4.0);
        assert_eq!(r.stats.dist_sq_calls, 400);
    }

    #[test]
    fn synthetic_clouds_have_requested_size_and_finite_coords() {
        for kind in SyntheticKind::ALL {
            let pts = synthetic_points(kind, 128);
            assert_eq!(pts.len(), 128);
            assert!(
                pts.iter()
                    .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite())
            );
        }
    }

    #[test]
    fn ligand_pockets_filters_standard_residues_and_splits_instances() {
        let atom = |res: &str, chain: char, res_seq: i32, x: f32, y: f32, z: f32| Atom {
            name: "C".into(),
            res_name: res.into(),
            chain,
            res_seq,
            element: "C".into(),
            pos: Point3::new(x, y, z),
        };
        let atoms = vec![
            atom("ALA", 'A', 1, 1.0, 2.0, 3.0),
            atom("HOH", 'A', 2, 4.0, 5.0, 6.0),
            atom("MG", 'A', 3, 9.0, 9.0, 9.0),
            atom("DA", 'A', 4, 7.0, 7.0, 7.0),
            atom("DA", 'A', 4, 7.1, 7.0, 7.0),
            atom("DA", 'A', 4, 7.2, 7.0, 7.0),
            atom("DA", 'A', 4, 7.3, 7.0, 7.0),
            atom("HEM", 'A', 142, 0.0, 0.0, 0.0),
            atom("HEM", 'A', 142, 2.0, 0.0, 0.0),
            atom("HEM", 'A', 142, 0.0, 2.0, 0.0),
            atom("HEM", 'A', 142, 2.0, 2.0, 0.0),
            atom("HEM", 'B', 147, 10.0, 0.0, 0.0),
            atom("HEM", 'B', 147, 12.0, 0.0, 0.0),
            atom("HEM", 'B', 147, 10.0, 2.0, 0.0),
            atom("HEM", 'B', 147, 12.0, 2.0, 0.0),
        ];
        let pockets = ligand_pockets(&atoms);
        assert_eq!(pockets.len(), 2);
        assert_eq!(
            (
                pockets[0].res_name.as_str(),
                pockets[0].chain,
                pockets[0].res_seq
            ),
            ("HEM", 'A', 142)
        );
        assert_eq!(pockets[0].centroid, Point3::new(1.0, 1.0, 0.0));
        assert_eq!(
            (
                pockets[1].res_name.as_str(),
                pockets[1].chain,
                pockets[1].res_seq
            ),
            ("HEM", 'B', 147)
        );
        assert_eq!(pockets[1].centroid, Point3::new(11.0, 1.0, 0.0));
    }

    #[test]
    fn knn_compare_agrees_on_all_knn_indexes() {
        let pts = synthetic_points(SyntheticKind::Clustered, 200);
        let e = Engine::new(&pts, Params::default());
        let rows = e.compare_knn(pts[0], 15);
        let kinds: Vec<IndexKind> = rows.iter().map(|r| r.result.kind).collect();
        assert_eq!(kinds, IndexKind::KNN_ALL);
        assert_eq!(rows[0].result.hits.len(), 15);
        assert!(rows.iter().all(|r| r.matches_brute));
        assert!(e.max_distance(pts[0], &rows[0].result.hits) > 0.0);
    }

    #[test]
    fn static_cache_invalidates_on_edit_and_param_change() {
        let (mut e, _) = engine(300, 99);
        let q = e.point(0).unwrap();
        // Warm cached static indices.
        assert_all_match(&e, q, 6.0);
        let grid_mem_before = e.run(IndexKind::UniformGrid, q, 6.0).memory_bytes;

        // Mutating atoms must invalidate cached BruteForce / UniformGrid / KdTree.
        let added = e.insert(q);
        assert!(e.run(IndexKind::KdTree, q, 0.0).hits.contains(&added));
        assert_all_match(&e, q, 6.0);
        assert!(e.remove(added));
        assert!(!e.run(IndexKind::UniformGrid, q, 0.0).hits.contains(&added));
        assert_all_match(&e, q, 6.0);

        // Changing params must invalidate cached UniformGrid / KdTree.
        e.set_params(Params {
            cell_size: 16.0,
            kd: KdTreeConfig {
                split_policy: SplitPolicy::Cyclic,
                leaf_capacity: 4,
            },
        });
        let grid_mem_after = e.run(IndexKind::UniformGrid, q, 6.0).memory_bytes;
        assert_ne!(grid_mem_after, grid_mem_before);
        assert_all_match(&e, q, 6.0);
    }
}
