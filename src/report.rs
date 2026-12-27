//! Report benchmark suites: one shared measurement harness, several sweeps,
//! each written as one CSV for the report's tables and charts.
//!
//! Fairness: every index is built from the same points, queried with the same
//! query points and radius, timed by the same code (`measure`), and verified
//! against the same BruteForce answers. All randomness comes from seeded
//! `datagen::Rng`s, so a rerun produces identical data and work counts (only
//! the timings vary).

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::brute::BruteForce;
use crate::contact_graph::build_contact_graph;
use crate::datagen::{
    EXTREME_BALL_RADIUS, Rng, atom_queries, background_queries, cluster_queries, clustered_points,
    extreme_center, extreme_cluster_points, multi_density_points, needle_points, random_queries,
    uniform_points,
};
use crate::dynamic_kdtree::{DEFAULT_REBUILD_RATIO, DynamicKdTree};
use crate::grid::UniformGrid;
use crate::index::{DynamicIndex, QueryStats, SpatialIndex};
use crate::kdtree::{KdTree, KdTreeConfig, SplitPolicy};
use crate::pdb::{load_structure, positions};
use crate::point::{Point3, dist_sq};

/// Base seed of every dataset, query set and operation sequence.
pub const SEED: u64 = 0x5EED_2026_BE7C_0001;

/// Timed repeats of every build and every query; the median is reported.
pub const REPEATS: usize = 5;

/// Target duration of one timed query sample, see `measure` step 3.
pub const TARGET_SAMPLE_US: f64 = 20.0;
/// Upper bound on back-to-back runs of one query per sample.
pub const MAX_INNER: f64 = 1000.0;

/// Header of scaling.csv, real.csv, grid_sweep.csv and kdtree_sweep.csv.
///
/// - `dist_sq_calls`, `nodes_visited`, `hits`: mean per query (work counts are
///   deterministic, so one pass suffices).
/// - `query_us_median`, `query_us_p95`: each query is timed on its own (warm
///   cache); its latency is the median over `REPEATS`; median and 95th
///   percentile are then taken over the query points.
/// - `memory_bytes`: see `measure`.
/// - `matches_brute`: always `true` in a written file, since a mismatch aborts
///   the run before the row is written.
/// - `note`: empty, or why a value is missing (e.g. BruteForce timing skipped).
pub const STATIC_HEADER: &str = "dataset,distribution,n,radius,index,params,build_ms,\
query_us_median,query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note";

/// Size knobs shared by all suites.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Small smoke run (seconds, even in a debug build).
    pub quick: bool,
    /// Overrides N of the radius suite; the other suites ignore it.
    pub n: Option<usize>,
}

impl Config {
    /// Query points per (dataset, radius). At least 20 as the report requires.
    pub fn num_queries(&self) -> usize {
        if self.quick { 20 } else { 200 }
    }
}

/// Points plus the query points every index is asked.
pub struct Dataset {
    /// `synthetic` or the PDB id.
    pub name: String,
    /// `uniform`, `clustered`, `needle`, `extreme`, `multi-density` or `protein`.
    pub distribution: String,
    pub points: Vec<Point3>,
    pub queries: Vec<Point3>,
}

/// Median of `v` (upper median for even length). Sorts `v`. Panics if empty.
pub fn median(v: &mut [f64]) -> f64 {
    assert!(!v.is_empty(), "median requires a non-empty slice");
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Nearest-rank percentile `p` in (0, 100] of an ascending slice:
/// the smallest value with at least p% of the samples at or below it.
/// Panics if `sorted` is empty or `p` is outside `(0, 100]`.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    assert!(
        !sorted.is_empty(),
        "percentile_sorted requires a non-empty slice"
    );
    assert!(
        p.is_finite() && p > 0.0 && p <= 100.0,
        "percentile p must be finite and in (0, 100], got {p}"
    );
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Calibrated per-query median and p95 latency in microseconds.
fn time_per_query<F>(queries: &[Point3], mut run_one: F) -> (String, String)
where
    F: FnMut(Point3),
{
    if queries.is_empty() {
        return (String::new(), String::new());
    }
    let t = Instant::now();
    for &q in queries {
        run_one(black_box(q));
    }
    let mean_us = t.elapsed().as_secs_f64() * 1e6 / queries.len() as f64;
    let inner = (TARGET_SAMPLE_US / mean_us.max(1e-3))
        .ceil()
        .clamp(1.0, MAX_INNER) as usize;

    let mut samples = vec![Vec::with_capacity(REPEATS); queries.len()];
    for _ in 0..REPEATS {
        for (s, &q) in samples.iter_mut().zip(queries) {
            let t = Instant::now();
            for _ in 0..inner {
                run_one(black_box(q));
            }
            s.push(t.elapsed().as_secs_f64() * 1e6 / inner as f64);
        }
    }
    let mut per_query: Vec<f64> = samples.iter_mut().map(|s| median(s)).collect();
    per_query.sort_by(|a, b| a.total_cmp(b));
    (
        format!("{:.4}", percentile_sorted(&per_query, 50.0)),
        format!("{:.4}", percentile_sorted(&per_query, 95.0)),
    )
}

/// FNV-1a, used to derive a distinct seed per dataset name.
pub fn name_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// BruteForce answers for every query at radius `r` (untimed oracle).
pub fn oracle_answers(ds: &Dataset, r: f32) -> Vec<Vec<u32>> {
    let brute = BruteForce::build(&ds.points);
    let mut scratch = QueryStats::default();
    ds.queries
        .iter()
        .map(|&q| {
            let mut out = Vec::new();
            brute.radius_query(q, r, &mut out, &mut scratch);
            out
        })
        .collect()
}

/// What to measure for one index configuration.
pub struct Run<'a> {
    pub index: &'a str,
    /// When false, only build time and work are recorded; the query time
    /// columns stay empty and `note` says why.
    pub time_queries: bool,
    pub note: &'a str,
}

/// Measures one index configuration on one (dataset, radius) and returns a
/// CSV row matching `STATIC_HEADER`.
///
/// 1. `REPEATS` timed builds (`timed_build`); `build_ms` is the median.
/// 2. Untimed pass: run every query, count work, and compare each result with
///    `oracle` (BruteForce). Panics loudly on any mismatch.
/// 3. `REPEATS` passes over the queries, each query timed on its own: one
///    sample = `inner` back-to-back runs of that query / `inner`, with `inner`
///    sized so a sample lasts ~`TARGET_SAMPLE_US` (timer resolution). Repeating
///    a query keeps its data in cache, so these are warm-cache latencies.
///    Per-query median over passes, then median and p95 over queries.
///
/// `info` returns `(memory_bytes, params)` of a built index. `memory_bytes` is
/// the index's own `memory_bytes()` estimate: heap structures only (vector
/// lengths times element size). The point copy that every index holds is
/// excluded, so BruteForce reports 0. DynamicKdTree has no outside copy and
/// counts its owned point slots. `params` must not contain commas.
pub fn measure<I, B, F>(
    ds: &Dataset,
    r: f32,
    oracle: &[Vec<u32>],
    run: Run,
    build: B,
    info: F,
) -> String
where
    I: SpatialIndex,
    B: Fn(&[Point3]) -> I,
    F: Fn(&I) -> (usize, String),
{
    let (idx, build_ms) = timed_build(&ds.points, build);
    let info = info(&idx);
    measure_built(ds, r, oracle, run, &idx, build_ms, info)
}

/// Builds `REPEATS` times; returns the last index and the median time in ms.
fn timed_build<I>(points: &[Point3], build: impl Fn(&[Point3]) -> I) -> (I, f64) {
    let mut builds = Vec::with_capacity(REPEATS);
    let mut idx = None;
    for _ in 0..REPEATS {
        drop(idx.take());
        let t = Instant::now();
        let built = black_box(build(black_box(points)));
        builds.push(t.elapsed().as_secs_f64() * 1e3);
        idx = Some(built);
    }
    (idx.expect("REPEATS > 0"), median(&mut builds))
}

/// Steps 2 and 3 of `measure` on an index that is already built, so one index
/// can be reused over several radii. `build_ms` and `(memory, params)` are
/// copied into the row.
fn measure_built<I: SpatialIndex>(
    ds: &Dataset,
    r: f32,
    oracle: &[Vec<u32>],
    run: Run,
    idx: &I,
    build_ms: f64,
    (memory, params): (usize, String),
) -> String {
    assert_eq!(
        oracle.len(),
        ds.queries.len(),
        "oracle length ({}) must match queries ({})",
        oracle.len(),
        ds.queries.len()
    );
    assert!(!run.note.contains(','), "note must not contain commas");
    let nq = ds.queries.len().max(1) as f64;

    // 2. Correctness and work (also warms caches and the output buffer).
    assert!(!params.contains(','), "params must not contain commas");
    let mut out = Vec::new();
    let mut stats = QueryStats::default();
    let mut hits = 0u64;
    for (i, &q) in ds.queries.iter().enumerate() {
        idx.radius_query(q, r, &mut out, &mut stats);
        hits += out.len() as u64;
        out.sort_unstable(); // untimed; the oracle is ascending
        if out != oracle[i] {
            panic!(
                "MISMATCH vs BruteForce: dataset={} dist={} n={} index={} params={params} \
                 query #{i} q={q:?} r={r}: got {} hits, want {}",
                ds.name,
                ds.distribution,
                ds.points.len(),
                run.index,
                out.len(),
                oracle[i].len()
            );
        }
    }

    // 3. Per-query latency.
    let (q_med, q_p95) = if run.time_queries {
        let mut scratch = QueryStats::default();
        time_per_query(&ds.queries, |q| {
            idx.radius_query(q, r, &mut out, &mut scratch);
            black_box(&out);
        })
    } else {
        (String::new(), String::new())
    };

    format!(
        "{},{},{},{},{},{},{:.4},{},{},{:.2},{:.2},{:.2},{},true,{}",
        ds.name,
        ds.distribution,
        ds.points.len(),
        r,
        run.index,
        params,
        build_ms,
        q_med,
        q_p95,
        stats.dist_sq_calls as f64 / nq,
        stats.nodes_or_cells_visited as f64 / nq,
        hits as f64 / nq,
        memory,
        run.note
    )
}

// ---------------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------------

/// Above this N, BruteForce query timing is skipped (its Theta(N) scan per
/// query x queries x repeats gets too slow); the oracle check still runs and
/// the row says so in `note`. At 1e6 one radius costs ~1e9 distance
/// evaluations, a few seconds, so with the current sizes nothing is skipped.
pub const BRUTE_TIMING_MAX_N: usize = 1_000_000;

/// Atoms per Gaussian blob in clustered data. The blob count grows with N
/// (`n / ATOMS_PER_CLUSTER`), so blob density stays fixed and a scaling curve
/// does not mix "more atoms" with "denser blobs".
pub const ATOMS_PER_CLUSTER: usize = 1_000;

/// Seeded synthetic dataset; `distribution` is `uniform`, `clustered`,
/// `needle`, `extreme` or `multi-density`.
pub fn synthetic(distribution: &str, n: usize, num_queries: usize) -> Dataset {
    let mut rng = Rng::new(SEED ^ name_hash(distribution) ^ (n as u64).rotate_left(32));
    let points = match distribution {
        "uniform" => uniform_points(n, &mut rng),
        "clustered" => clustered_points(n, (n / ATOMS_PER_CLUSTER).max(1), &mut rng),
        "needle" => needle_points(n, &mut rng),
        "extreme" => extreme_cluster_points(n, &mut rng),
        "multi-density" => multi_density_points(n, &mut rng),
        other => panic!("unknown distribution {other}"),
    };
    let queries = random_queries(&points, num_queries, &mut rng);
    Dataset {
        name: "synthetic".into(),
        distribution: distribution.into(),
        points,
        queries,
    }
}

/// Directory of the RCSB structures.
pub fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/raw")
}

/// Loads `data/raw/<file>` as a dataset, or `None` (with a warning) if missing.
pub fn protein(label: &str, file: &str, num_queries: usize) -> Option<Dataset> {
    let path = data_dir().join(file);
    if !path.exists() {
        eprintln!("warning: skipping {label}: {} not found", path.display());
        return None;
    }
    let atoms =
        load_structure(&path).unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    let points = positions(&atoms);
    let mut rng = Rng::new(SEED ^ name_hash(label));
    let queries = random_queries(&points, num_queries, &mut rng);
    Some(Dataset {
        name: label.into(),
        distribution: "protein".into(),
        points,
        queries,
    })
}

// ---------------------------------------------------------------------------
// Index configurations
// ---------------------------------------------------------------------------

/// `cell` is the actual edge (UniformGrid may enlarge it to cap the cell
/// count), `ratio` the requested edge / radius.
fn grid_params(cell: f32, ratio: f32) -> String {
    format!("cell={cell:.3};ratio={ratio:.2}")
}

fn kd_params(c: KdTreeConfig) -> String {
    format!("split={};leaf={}", c.split_policy.name(), c.leaf_capacity)
}

fn run(index: &str) -> Run<'_> {
    Run {
        index,
        time_queries: true,
        note: "",
    }
}

fn uniform_grid_row(ds: &Dataset, r: f32, oracle: &[Vec<u32>], ratio: f32) -> String {
    measure(
        ds,
        r,
        oracle,
        run("UniformGrid"),
        |p| UniformGrid::with_cell_size(p, ratio * r),
        |g| (g.memory_bytes(), grid_params(g.cell_size(), ratio)),
    )
}

fn kdtree_row(ds: &Dataset, r: f32, oracle: &[Vec<u32>], config: KdTreeConfig) -> String {
    measure(
        ds,
        r,
        oracle,
        run("KdTree"),
        |p| KdTree::with_config(p, config),
        |t| (t.memory_bytes(), kd_params(t.config())),
    )
}

/// The baseline comparison: BruteForce, UniformGrid with cell = r, and the
/// default KdTree, on one (dataset, radius).
fn standard_rows(ds: &Dataset, r: f32, rows: &mut Vec<String>) {
    let oracle = oracle_answers(ds, r);
    let timed = ds.points.len() <= BRUTE_TIMING_MAX_N;
    let note = format!("brute_timing_skipped_n>{BRUTE_TIMING_MAX_N}");
    rows.push(measure(
        ds,
        r,
        &oracle,
        Run {
            index: "BruteForce",
            time_queries: timed,
            note: if timed { "" } else { &note },
        },
        BruteForce::build,
        |_| (0, "-".into()),
    ));
    rows.push(uniform_grid_row(ds, r, &oracle, 1.0));
    rows.push(kdtree_row(ds, r, &oracle, KdTreeConfig::default()));
}

fn progress(suite: &str, ds: &Dataset, r: f32) {
    eprintln!(
        "[{suite}] {} {} n={} r={r}",
        ds.name,
        ds.distribution,
        ds.points.len()
    );
}

fn to_csv(header: &str, rows: Vec<String>) -> String {
    let mut s = String::with_capacity(64 * (rows.len() + 1));
    s.push_str(header);
    s.push('\n');
    for row in rows {
        s.push_str(&row);
        s.push('\n');
    }
    s
}

// ---------------------------------------------------------------------------
// Static suites
// ---------------------------------------------------------------------------

/// scaling.csv: how query work and time grow with N per distribution.
/// Constant density, so expected hits per query do not grow with N (except
/// inside blobs, whose size is also fixed).
pub fn suite_scaling(cfg: Config) -> String {
    let sizes: &[usize] = if cfg.quick {
        &[1_000, 2_000]
    } else {
        &[1_000, 10_000, 100_000, 1_000_000]
    };
    let mut rows = Vec::new();
    for dist in ["uniform", "clustered", "needle"] {
        for &n in sizes {
            let ds = synthetic(dist, n, cfg.num_queries());
            for r in [4.0, 8.0] {
                progress("scaling", &ds, r);
                standard_rows(&ds, r, &mut rows);
            }
        }
    }
    to_csv(STATIC_HEADER, rows)
}

/// Structures of increasing size; 4V5D is mmCIF (gzip).
pub const PROTEINS: [(&str, &str); 4] = [
    ("1HSG", "1HSG.pdb"),
    ("4HHB", "4HHB.pdb"),
    ("1AON", "1AON.pdb"),
    ("4V5D", "4V5D.cif.gz"),
];

/// real.csv: the baseline comparison on real proteins at contact (4 A) to
/// pocket (12 A) radii.
pub fn suite_real(cfg: Config) -> String {
    let (proteins, radii): (&[(&str, &str)], &[f32]) = if cfg.quick {
        (&PROTEINS[..1], &[4.0, 8.0])
    } else {
        (&PROTEINS, &[4.0, 6.0, 8.0, 10.0, 12.0])
    };
    let mut rows = Vec::new();
    for &(label, file) in proteins {
        let Some(ds) = protein(label, file, cfg.num_queries()) else {
            continue;
        };
        for &r in radii {
            progress("real", &ds, r);
            standard_rows(&ds, r, &mut rows);
        }
    }
    to_csv(STATIC_HEADER, rows)
}

/// Cell edge / radius ratios of the grid sweep.
pub const CELL_RATIOS: [f32; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

/// grid_sweep.csv: cell-size tuning. Small cells: many (mostly empty) cells
/// to probe, few wasted distance tests. Large cells: few probes but the scanned
/// volume (2r + 2s)^3 far exceeds the query sphere, so many wasted tests.
pub fn suite_grid(cfg: Config) -> String {
    let nq = cfg.num_queries();
    let (datasets, radii): (Vec<Dataset>, &[f32]) = if cfg.quick {
        (vec![synthetic("uniform", 2_000, nq)], &[4.0, 8.0])
    } else {
        let mut v = vec![
            synthetic("uniform", 100_000, nq),
            synthetic("clustered", 100_000, nq),
        ];
        v.extend(protein("1AON", "1AON.pdb", nq));
        (v, &[4.0, 8.0, 12.0])
    };
    let mut rows = Vec::new();
    for ds in &datasets {
        for &r in radii {
            progress("grid", ds, r);
            let oracle = oracle_answers(ds, r);
            for ratio in CELL_RATIOS {
                rows.push(uniform_grid_row(ds, r, &oracle, ratio));
            }
        }
    }
    to_csv(STATIC_HEADER, rows)
}

/// Leaf capacities of the KD-tree sweep.
pub const LEAF_SIZES: [usize; 3] = [4, 16, 64];

/// kdtree_sweep.csv: split policy x leaf capacity. Needle data separates the
/// policies (Cyclic wastes 2 of 3 levels splitting the thin axes); the leaf
/// size trades tree depth (nodes visited) against points scanned per leaf.
pub fn suite_kdtree(cfg: Config) -> String {
    let nq = cfg.num_queries();
    let (datasets, radii): (Vec<Dataset>, &[f32]) = if cfg.quick {
        (
            vec![
                synthetic("uniform", 2_000, nq),
                synthetic("needle", 2_000, nq),
            ],
            &[4.0, 8.0],
        )
    } else {
        let mut v = vec![
            synthetic("uniform", 100_000, nq),
            synthetic("clustered", 100_000, nq),
            synthetic("needle", 100_000, nq),
        ];
        v.extend(protein("1AON", "1AON.pdb", nq));
        (v, &[4.0, 8.0, 12.0])
    };
    let mut rows = Vec::new();
    for ds in &datasets {
        for &r in radii {
            progress("kdtree", ds, r);
            let oracle = oracle_answers(ds, r);
            for split_policy in [SplitPolicy::Cyclic, SplitPolicy::LongestSpread] {
                for leaf_capacity in LEAF_SIZES {
                    let config = KdTreeConfig {
                        split_policy,
                        leaf_capacity,
                    };
                    rows.push(kdtree_row(ds, r, &oracle, config));
                }
            }
        }
    }
    to_csv(STATIC_HEADER, rows)
}

/// Header of radius_sweep.csv: `STATIC_HEADER` plus the query set (`mixed`,
/// `cluster` or `background`).
pub const RADIUS_HEADER: &str = "dataset,distribution,n,radius,index,params,build_ms,\
query_us_median,query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note,query_set";

/// Radii of the radius sweep (A), from half to 7.5 times the fixed grid cell.
pub const SWEEP_RADII: [f32; 8] = [2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0];
/// Edge of the fixed grid in the radius sweep (A).
pub const FIXED_CELL: f32 = 4.0;
/// Default N of the radius sweep.
pub const SWEEP_N: usize = 100_000;

/// The query sets of one radius-sweep dataset. Extreme data gets one set per
/// region, since averaging over both would hide where the work goes.
fn sweep_query_sets(ds: &Dataset, nq: usize) -> Vec<(&'static str, Vec<Point3>)> {
    if ds.distribution != "extreme" {
        return vec![("mixed", ds.queries.clone())];
    }
    let n = ds.points.len();
    let rng = |set: &str| Rng::new(SEED ^ name_hash(set) ^ (n as u64).rotate_left(32));
    let cluster = cluster_queries(
        &ds.points,
        extreme_center(n),
        EXTREME_BALL_RADIUS,
        nq,
        &mut rng("extreme/cluster"),
    );
    let background = background_queries(&ds.points, nq, &mut rng("extreme/background"));
    vec![("cluster", cluster), ("background", background)]
}

/// radius_sweep.csv: how sensitive each index is to the radius and to skewed
/// density.
///
/// - Grid with a fixed cell s: a query touches O((r/s + 1)^3) cells, so large r
///   costs many cell visits and small r scans volume far beyond the sphere.
/// - Grid with cell = r: a constant number of cells per query, but it must be
///   rebuilt for every radius, and a dense spot still falls into few cells.
/// - KdTree: one build for all radii; median splits follow the density.
///
/// BruteForce, the fixed grid and KdTree are built once per dataset, so their
/// rows repeat the same `build_ms` at every radius.
pub fn suite_radius(cfg: Config) -> String {
    let (default_n, radii): (usize, &[f32]) = if cfg.quick {
        (2_000, &[2.0, 8.0])
    } else {
        (SWEEP_N, &SWEEP_RADII)
    };
    let n = cfg.n.unwrap_or(default_n);
    let mut rows = Vec::new();
    for dist in ["uniform", "clustered", "extreme"] {
        let mut ds = synthetic(dist, n, cfg.num_queries());
        let (brute, brute_ms) = timed_build(&ds.points, BruteForce::build);
        let (fixed, fixed_ms) =
            timed_build(&ds.points, |p| UniformGrid::with_cell_size(p, FIXED_CELL));
        let (tree, tree_ms) = timed_build(&ds.points, KdTree::build);
        for (set, queries) in sweep_query_sets(&ds, cfg.num_queries()) {
            ds.queries = queries;
            for &r in radii {
                progress(&format!("radius/{set}"), &ds, r);
                let oracle = oracle_answers(&ds, r);
                let (tuned, tuned_ms) =
                    timed_build(&ds.points, |p| UniformGrid::with_cell_size(p, r));
                let new_rows = [
                    measure_built(
                        &ds,
                        r,
                        &oracle,
                        run("BruteForce"),
                        &brute,
                        brute_ms,
                        (0, "-".into()),
                    ),
                    sweep_grid_row(
                        &ds,
                        r,
                        &oracle,
                        &fixed,
                        fixed_ms,
                        FIXED_CELL,
                        format!("cell={FIXED_CELL:.1} fixed"),
                    ),
                    sweep_grid_row(&ds, r, &oracle, &tuned, tuned_ms, r, "cell=r".into()),
                    measure_built(
                        &ds,
                        r,
                        &oracle,
                        run("KdTree"),
                        &tree,
                        tree_ms,
                        (tree.memory_bytes(), kd_params(tree.config())),
                    ),
                ];
                rows.extend(new_rows.map(|row| format!("{row},{set}")));
            }
        }
    }
    to_csv(RADIUS_HEADER, rows)
}

/// One grid row of the radius sweep. `note` tells if the grid enlarged the
/// requested `cell` to stay under its cell cap.
fn sweep_grid_row(
    ds: &Dataset,
    r: f32,
    oracle: &[Vec<u32>],
    grid: &UniformGrid,
    build_ms: f64,
    cell: f32,
    params: String,
) -> String {
    let note = if grid.cell_size() == cell {
        String::new()
    } else {
        format!("cell_enlarged_to={:.3}", grid.cell_size())
    };
    let run = Run {
        index: "UniformGrid",
        time_queries: true,
        note: &note,
    };
    let info = (grid.memory_bytes(), params);
    measure_built(ds, r, oracle, run, grid, build_ms, info)
}

// ---------------------------------------------------------------------------
// Dynamic workload suite
// ---------------------------------------------------------------------------

/// Header of dynamic.csv.
///
/// - `total_ms`: median over `REPEATS` of the whole op sequence (index built
///   beforehand, untimed); `amortized_us_per_op = total_ms * 1000 / ops`.
/// - `insert_us`, `delete_us`, `query_us`: mean per op kind from a separate
///   pass that times each op alone.
/// - `rebuilds`: full rebuilds during the sequence.
/// - `dist_sq_calls`: mean per query op. `final_n`, `memory_bytes`: after the
///   sequence.
pub const DYNAMIC_HEADER: &str = "dataset,distribution,n0,ops,mix,radius,index,params,total_ms,amortized_us_per_op,insert_us,delete_us,query_us,rebuilds,dist_sq_calls,final_n,memory_bytes,matches_brute";

/// One operation with every random choice already made, so every repeat sees
/// the identical sequence.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// Insert a point; the index must hand out `expected_id`.
    Insert {
        p: Point3,
        expected_id: u32,
    },
    Delete(u32),
    Query(Point3),
}

/// Mix of operation kinds in percent: (insert, delete, query).
pub type Mix = (u32, u32, u32);

/// Generates `ops` operations on an index that starts with ids `0..n0`.
///
/// Dynamic indices reuse freed ids LIFO (a stack), which is simulated
/// here to know the id of each insert. A delete picks a uniformly random live
/// id; with no live atoms it becomes an insert. Inserted and query points are
/// drawn by `random_queries` (half uniform in the box, half near atoms), so
/// clustered data stays clustered.
pub fn gen_ops(points: &[Point3], ops: usize, mix: Mix, rng: &mut Rng) -> Vec<Op> {
    assert_eq!(
        mix.0 + mix.1 + mix.2,
        100,
        "operation mix {mix:?} must sum to 100%"
    );
    let new_pts = random_queries(points, ops, rng);
    let queries = random_queries(points, ops, rng);
    let mut live: Vec<u32> = (0..points.len() as u32).collect();
    let mut free: Vec<u32> = Vec::new();
    let mut next_id = points.len() as u32;
    let mut seq = Vec::with_capacity(ops);
    for i in 0..ops {
        let roll = (rng.next_u64() % 100) as u32;
        if roll < mix.0 + mix.1 && (roll < mix.0 || live.is_empty()) {
            let expected_id = free.pop().unwrap_or_else(|| {
                next_id += 1;
                next_id - 1
            });
            live.push(expected_id);
            seq.push(Op::Insert {
                p: new_pts[i],
                expected_id,
            });
        } else if roll < mix.0 + mix.1 {
            let id = live.swap_remove(rng.next_u64() as usize % live.len());
            free.push(id);
            seq.push(Op::Delete(id));
        } else {
            seq.push(Op::Query(queries[i]));
        }
    }
    seq
}

/// What the dynamic suite needs beyond `DynamicIndex`.
pub trait DynamicWorkload: DynamicIndex {
    fn live_len(&self) -> usize;
    fn rebuilds(&self) -> u64;
    fn heap_bytes(&self) -> usize;
}

impl DynamicWorkload for DynamicKdTree {
    fn live_len(&self) -> usize {
        self.len()
    }
    fn rebuilds(&self) -> u64 {
        self.rebuild_count()
    }
    fn heap_bytes(&self) -> usize {
        self.memory_bytes()
    }
}

fn apply<I: DynamicIndex>(idx: &mut I, op: Op, r: f32, out: &mut Vec<u32>, s: &mut QueryStats) {
    match op {
        Op::Insert { p, .. } => {
            black_box(idx.insert(p));
        }
        Op::Delete(id) => {
            black_box(idx.remove(id));
        }
        Op::Query(q) => idx.radius_query(q, r, out, s),
    }
}

/// Runs `ops` on indices made by `make` and returns a `DYNAMIC_HEADER` row
/// (without the leading dataset/mix columns, which the caller adds).
///
/// 1. `REPEATS` timed runs of the whole sequence on a fresh index each.
/// 2. One verification pass timing each op alone: every insert must return
///    the expected id, every delete must succeed, and every query must equal
///    a brute-force scan over a shadow copy of the live points. Panics loudly
///    on any mismatch.
fn measure_dynamic<I, M>(
    points: &[Point3],
    ops: &[Op],
    r: f32,
    index: &str,
    params: &str,
    make: M,
) -> String
where
    I: DynamicWorkload,
    M: Fn(&[Point3]) -> I,
{
    let mut out = Vec::new();
    let mut totals = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let mut idx = make(points);
        let mut s = QueryStats::default();
        let t = Instant::now();
        for &op in ops {
            apply(&mut idx, op, r, &mut out, &mut s);
        }
        totals.push(t.elapsed().as_secs_f64() * 1e3);
        black_box(&out);
    }
    let total_ms = median(&mut totals);

    let mut idx = make(points);
    let rebuilds_before = idx.rebuilds();
    let mut shadow: Vec<Option<Point3>> = points.iter().copied().map(Some).collect();
    let mut time = [0f64; 3];
    let mut count = [0u64; 3];
    let mut stats = QueryStats::default();
    let mut want = Vec::new();
    let r_sq = r * r;
    for (i, &op) in ops.iter().enumerate() {
        let t = Instant::now();
        let kind =
            match op {
                Op::Insert { p, expected_id } => {
                    let id = idx.insert(p);
                    let e = t.elapsed();
                    assert_eq!(id, expected_id, "{index}: op #{i} insert returned wrong id");
                    if shadow.len() <= id as usize {
                        shadow.resize(id as usize + 1, None);
                    }
                    shadow[id as usize] = Some(p);
                    time[0] += e.as_secs_f64();
                    0
                }
                Op::Delete(id) => {
                    let ok = idx.remove(id);
                    let e = t.elapsed();
                    assert!(ok, "{index}: op #{i} delete of live id {id} failed");
                    shadow[id as usize] = None;
                    time[1] += e.as_secs_f64();
                    1
                }
                Op::Query(q) => {
                    idx.radius_query(q, r, &mut out, &mut stats);
                    time[2] += t.elapsed().as_secs_f64();
                    out.sort_unstable(); // untimed; `want` is ascending
                    want.clear();
                    want.extend(shadow.iter().enumerate().filter_map(|(id, p)| {
                        p.filter(|&p| dist_sq(p, q) <= r_sq).map(|_| id as u32)
                    }));
                    if out != want {
                        panic!(
                            "MISMATCH vs BruteForce: dynamic index={index} op #{i} q={q:?} r={r}: \
                         got {} hits, want {}",
                            out.len(),
                            want.len()
                        );
                    }
                    2
                }
            };
        count[kind] += 1;
    }
    let mean_us = |k: usize| {
        if count[k] == 0 {
            String::new()
        } else {
            format!("{:.4}", time[k] * 1e6 / count[k] as f64)
        }
    };
    format!(
        "{index},{params},{total_ms:.4},{:.4},{},{},{},{},{:.2},{},{},true",
        total_ms * 1e3 / ops.len().max(1) as f64,
        mean_us(0),
        mean_us(1),
        mean_us(2),
        idx.rebuilds() - rebuilds_before,
        stats.dist_sq_calls as f64 / count[2].max(1) as f64,
        idx.live_len(),
        idx.heap_bytes()
    )
}

/// Operation mixes (insert, delete, query) in percent: update-heavy and
/// query-heavy.
pub const MIXES: [Mix; 2] = [(50, 25, 25), (10, 10, 80)];

/// Query radius of the dynamic suite (A).
pub const DYNAMIC_RADIUS: f32 = 8.0;

/// dynamic.csv: DynamicKdTree (pending buffer + tombstones + periodic
/// O(n log n) rebuilds) on mixed insert/delete/query sequences.
pub fn suite_dynamic(cfg: Config) -> String {
    let (sizes, ops): (&[usize], usize) = if cfg.quick {
        (&[1_000], 1_000)
    } else {
        (&[10_000, 100_000], 10_000)
    };
    let r = DYNAMIC_RADIUS;
    let kd_params = format!(
        "{};rebuild_ratio={DEFAULT_REBUILD_RATIO}",
        kd_params(KdTreeConfig::default())
    );
    let mut rows = Vec::new();
    for dist in ["uniform", "clustered"] {
        for &n0 in sizes {
            let ds = synthetic(dist, n0, 0);
            for mix in MIXES {
                eprintln!("[dynamic] {dist} n0={n0} ops={ops} mix={mix:?}");
                let mut rng = Rng::new(SEED ^ name_hash(dist) ^ n0 as u64 ^ mix.0 as u64);
                let seq = gen_ops(&ds.points, ops, mix, &mut rng);
                let prefix = format!(
                    "{},{dist},{n0},{ops},{}/{}/{},{r}",
                    ds.name, mix.0, mix.1, mix.2
                );
                let dk = measure_dynamic(
                    &ds.points,
                    &seq,
                    r,
                    "DynamicKdTree",
                    &kd_params,
                    DynamicKdTree::from_points,
                );
                rows.push(format!("{prefix},{dk}"));
            }
        }
    }
    to_csv(DYNAMIC_HEADER, rows)
}

// ---------------------------------------------------------------------------
// Exact k-NN suite
// ---------------------------------------------------------------------------

/// Header of knn.csv.
pub const KNN_HEADER: &str = "dataset,distribution,n,k,index,params,build_ms,\
query_us_median,query_us_p95,dist_sq_calls,nodes_visited,memory_bytes,matches_brute";

/// BruteForce k-NN answers for every query (untimed oracle).
fn knn_oracle(brute: &BruteForce, queries: &[Point3], k: usize) -> Vec<Vec<u32>> {
    let mut scratch = QueryStats::default();
    queries
        .iter()
        .map(|&q| {
            let mut out = Vec::new();
            brute.knn_query(q, k, &mut out, &mut scratch);
            out
        })
        .collect()
}

/// Verifies, counts and times one k-NN configuration on a built index. Returns
/// the CSV fields `query_us_median,query_us_p95,dist_sq_calls,nodes_visited`.
///
/// Answers are compared as ordered id lists. Both sides are sorted by
/// `(dist_sq, id)` and an id fixes its distance, so equal lists mean equal
/// `(dist_sq, id)` sequences. Panics loudly on any mismatch.
fn knn_query_fields(
    ds: &Dataset,
    k: usize,
    oracle: &[Vec<u32>],
    index_name: &str,
    query: impl Fn(Point3, usize, &mut Vec<u32>, &mut QueryStats),
) -> String {
    assert_eq!(oracle.len(), ds.queries.len());
    let nq = ds.queries.len().max(1) as f64;
    let mut out = Vec::new();
    let mut stats = QueryStats::default();
    for (i, &q) in ds.queries.iter().enumerate() {
        query(q, k, &mut out, &mut stats);
        if out != oracle[i] {
            panic!(
                "k-NN MISMATCH vs BruteForce: dataset={} dist={} index={index_name} \
                 query #{i} q={q:?} k={k}",
                ds.name, ds.distribution
            );
        }
    }
    let mut scratch = QueryStats::default();
    let (q_med, q_p95) = time_per_query(&ds.queries, |q| {
        query(q, k, &mut out, &mut scratch);
        black_box(&out);
    });
    format!(
        "{q_med},{q_p95},{:.2},{:.2}",
        stats.dist_sq_calls as f64 / nq,
        stats.nodes_or_cells_visited as f64 / nq,
    )
}

fn measure_knn<I, B, Q, F>(
    ds: &Dataset,
    k: usize,
    oracle: &[Vec<u32>],
    index_name: &str,
    build: B,
    query: Q,
    info: F,
) -> String
where
    B: Fn(&[Point3]) -> I,
    Q: Fn(&I, Point3, usize, &mut Vec<u32>, &mut QueryStats),
    F: Fn(&I) -> (usize, String),
{
    let (idx, build_ms) = timed_build(&ds.points, build);
    let (memory, params) = info(&idx);
    assert!(!params.contains(','), "params must not contain commas");
    let fields = knn_query_fields(ds, k, oracle, index_name, |q, k, out, s| {
        query(&idx, q, k, out, s)
    });
    format!(
        "{},{},{},{k},{index_name},{params},{build_ms:.4},{fields},{memory},true",
        ds.name,
        ds.distribution,
        ds.points.len(),
    )
}

/// knn.csv: exact k-NN comparison (`BruteForce` vs `KdTree`) on synthetic and
/// real protein datasets.
pub fn suite_knn(cfg: Config) -> String {
    let nq = cfg.num_queries();
    let (datasets, ks): (Vec<Dataset>, &[usize]) = if cfg.quick {
        let mut v = vec![synthetic("uniform", 2_000, nq)];
        v.extend(protein("1HSG", "1HSG.pdb", nq));
        (v, &[1, 8])
    } else {
        let mut v = vec![
            synthetic("uniform", 100_000, nq),
            synthetic("clustered", 100_000, nq),
            synthetic("needle", 100_000, nq),
        ];
        for &(label, file) in &PROTEINS {
            v.extend(protein(label, file, nq));
        }
        (v, &[1, 8, 16, 32])
    };
    let mut rows = Vec::new();
    for ds in &datasets {
        let brute = BruteForce::build(&ds.points);
        for &k in ks {
            eprintln!(
                "[knn] {} {} n={} k={k}",
                ds.name,
                ds.distribution,
                ds.points.len()
            );
            let oracle = knn_oracle(&brute, &ds.queries, k);
            rows.push(measure_knn(
                ds,
                k,
                &oracle,
                "BruteForce",
                BruteForce::build,
                |idx, q, kk, out, s| idx.knn_query(q, kk, out, s),
                |_| (0, "-".into()),
            ));
            rows.push(measure_knn(
                ds,
                k,
                &oracle,
                "KdTree",
                KdTree::build,
                |idx, q, kk, out, s| idx.knn_query(q, kk, out, s),
                |t| (t.memory_bytes(), kd_params(t.config())),
            ));
        }
    }
    to_csv(KNN_HEADER, rows)
}

/// Header of knn_compare.csv. `query_set` is `dense` or `sparse`, `build_us` is
/// in microseconds; the other columns are those of knn.csv.
pub const KNN_COMPARE_HEADER: &str = "dataset,distribution,query_set,n,k,index,params,build_us,\
query_us_median,query_us_p95,dist_sq_calls,nodes_visited,memory_bytes,matches_brute";

/// Neighbor counts of the k-NN comparison.
pub const KNN_COMPARE_KS: [usize; 4] = [1, 8, 32, 128];
/// Default N of its synthetic datasets.
pub const KNN_COMPARE_N: usize = 100_000;
/// Mean points per cell of the tuned grid.
pub const TUNED_OCCUPANCY: f32 = 8.0;

/// knn_compare.csv: exact k-NN on `BruteForce`, `UniformGrid` and `KdTree`.
///
/// - Data: uniform (best case of a grid), multi-density and extreme (one cell
///   size cannot fit all regions), and a small and a large real protein.
/// - Query sets: `dense` = jittered random atoms, `sparse` = uniform in the
///   bounding box, which on skewed data is mostly near-empty space.
/// - The grid runs with a fixed `FIXED_CELL` edge and with an edge tuned to
///   `TUNED_OCCUPANCY` points per cell on average.
///
/// Every index is built once per dataset, so `build_us` repeats across rows.
pub fn suite_knn_compare(cfg: Config) -> String {
    let nq = cfg.num_queries();
    let (n, proteins, ks): (usize, &[(&str, &str)], &[usize]) = if cfg.quick {
        (2_000, &PROTEINS[..1], &KNN_COMPARE_KS[..2])
    } else {
        (KNN_COMPARE_N, &[PROTEINS[0], PROTEINS[3]], &KNN_COMPARE_KS)
    };
    let mut datasets: Vec<Dataset> = ["uniform", "multi-density", "extreme"]
        .iter()
        .map(|dist| synthetic(dist, n, 0))
        .collect();
    datasets.extend(
        proteins
            .iter()
            .filter_map(|&(label, file)| protein(label, file, 0)),
    );

    let mut rows = Vec::new();
    for ds in &mut datasets {
        let tuned_cell = UniformGrid::cell_size_for_occupancy(&ds.points, TUNED_OCCUPANCY);
        let (brute, brute_ms) = timed_build(&ds.points, BruteForce::build);
        let (fixed, fixed_ms) =
            timed_build(&ds.points, |p| UniformGrid::with_cell_size(p, FIXED_CELL));
        let (tuned, tuned_ms) =
            timed_build(&ds.points, |p| UniformGrid::with_cell_size(p, tuned_cell));
        let (tree, tree_ms) = timed_build(&ds.points, KdTree::build);
        // The actual edge is reported, in case the cell cap enlarged it.
        let grid_info = |g: &UniformGrid, kind: &str| format!("cell={:.3};{kind}", g.cell_size());
        let fixed_info = grid_info(&fixed, "fixed");
        let tuned_info = grid_info(&tuned, "tuned");
        let tree_info = kd_params(tree.config());

        for set in ["dense", "sparse"] {
            let seed_name = format!("knn_compare/{}/{}/{set}", ds.name, ds.distribution);
            let mut rng = Rng::new(SEED ^ name_hash(&seed_name));
            ds.queries = match set {
                "dense" => atom_queries(&ds.points, nq, &mut rng),
                _ => background_queries(&ds.points, nq, &mut rng),
            };
            for &k in ks {
                eprintln!(
                    "[knn_compare/{set}] {} {} n={} k={k}",
                    ds.name,
                    ds.distribution,
                    ds.points.len()
                );
                let oracle = knn_oracle(&brute, &ds.queries, k);
                let mut row = |index: &str, params: &str, build_ms: f64, memory, fields: String| {
                    rows.push(format!(
                        "{},{},{set},{},{k},{index},{params},{:.1},{fields},{memory},true",
                        ds.name,
                        ds.distribution,
                        ds.points.len(),
                        build_ms * 1e3,
                    ));
                };
                let fields = knn_query_fields(ds, k, &oracle, "BruteForce", |q, k, out, s| {
                    brute.knn_query(q, k, out, s)
                });
                row("BruteForce", "-", brute_ms, 0, fields);
                for (grid, info, ms) in [
                    (&fixed, &fixed_info, fixed_ms),
                    (&tuned, &tuned_info, tuned_ms),
                ] {
                    let fields = knn_query_fields(ds, k, &oracle, "UniformGrid", |q, k, out, s| {
                        grid.knn_query(q, k, out, s)
                    });
                    row("UniformGrid", info, ms, grid.memory_bytes(), fields);
                }
                let fields = knn_query_fields(ds, k, &oracle, "KdTree", |q, k, out, s| {
                    tree.knn_query(q, k, out, s)
                });
                row("KdTree", &tree_info, tree_ms, tree.memory_bytes(), fields);
            }
        }
    }
    to_csv(KNN_COMPARE_HEADER, rows)
}

// ---------------------------------------------------------------------------
// Protein contact graph & DSU suite
// ---------------------------------------------------------------------------

/// Header of contact_graph.csv.
pub const CONTACT_HEADER: &str = "dataset,n,contact_radius,index,params,build_ms,query_ms,\
num_edges,avg_degree,max_degree,num_components,largest_component,dist_sq_calls,nodes_visited,matches_brute";

/// Default non-covalent contact cutoff (Angstroms).
pub const CONTACT_RADIUS: f32 = 4.0;

/// Real protein ladder for contact-graph benchmarks (includes elongated `1C1G`).
pub const CONTACT_PROTEINS: [(&str, &str); 5] = [
    ("1HSG", "1HSG.pdb"),
    ("4HHB", "4HHB.pdb"),
    ("1C1G", "1C1G.pdb"),
    ("1AON", "1AON.pdb"),
    ("4V5D", "4V5D.cif.gz"),
];

/// contact_graph.csv: all-pairs contact graph construction + Union-Find
/// connected-component summary on real proteins at `CONTACT_RADIUS`.
pub fn suite_contact(cfg: Config) -> String {
    let proteins: &[(&str, &str)] = if cfg.quick {
        &CONTACT_PROTEINS[..1]
    } else {
        &CONTACT_PROTEINS
    };
    let r = CONTACT_RADIUS;
    let mut rows = Vec::new();
    for &(label, file) in proteins {
        let Some(ds) = protein(label, file, 0) else {
            continue;
        };
        eprintln!("[contact] {label} n={} r={r}", ds.points.len());

        let measure_cg = |name: &str, params: String, idx: &dyn SpatialIndex, build_ms: f64| {
            let t = Instant::now();
            let (mut edges, sum) = build_contact_graph(&ds.points, idx, r);
            let query_ms = t.elapsed().as_secs_f64() * 1e3;
            edges.sort_unstable(); // untimed; hit order is index-specific
            let row = format!(
                "{label},{},{r},{name},{params},{build_ms:.4},{query_ms:.4},{},{:.3},{},{},{},{},{},true",
                sum.num_atoms,
                sum.num_edges,
                sum.avg_degree,
                sum.max_degree,
                sum.num_components,
                sum.component_sizes.first().copied().unwrap_or(0),
                sum.query_stats.dist_sq_calls,
                sum.query_stats.nodes_or_cells_visited,
            );
            (edges, sum.component_sizes, row)
        };

        let t = Instant::now();
        let ug = UniformGrid::with_cell_size(&ds.points, r);
        let ug_build = t.elapsed().as_secs_f64() * 1e3;
        let (ug_edges, ug_comps, ug_row) = measure_cg(
            "UniformGrid",
            grid_params(ug.cell_size(), 1.0),
            &ug,
            ug_build,
        );

        let t = Instant::now();
        let kd = KdTree::build(&ds.points);
        let kd_build = t.elapsed().as_secs_f64() * 1e3;
        let (kd_edges, kd_comps, kd_row) =
            measure_cg("KdTree", kd_params(kd.config()), &kd, kd_build);

        assert_eq!(
            kd_edges, ug_edges,
            "KdTree contact edge mismatch on {label}"
        );
        assert_eq!(kd_comps, ug_comps, "KdTree component mismatch on {label}");

        if ds.points.len() <= 10_000 {
            let t = Instant::now();
            let bf = BruteForce::build(&ds.points);
            let bf_build = t.elapsed().as_secs_f64() * 1e3;
            let (bf_edges, bf_comps, bf_row) = measure_cg("BruteForce", "-".into(), &bf, bf_build);
            assert_eq!(
                bf_edges, ug_edges,
                "BruteForce contact edge mismatch on {label}"
            );
            assert_eq!(
                bf_comps, ug_comps,
                "BruteForce component mismatch on {label}"
            );
            rows.push(bf_row);
        }
        rows.push(ug_row);
        rows.push(kd_row);
    }
    to_csv(CONTACT_HEADER, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUICK: Config = Config {
        quick: true,
        n: None,
    };

    #[test]
    fn radius_suite_rows_match_header_and_brute() {
        assert_eq!(RADIUS_HEADER, format!("{STATIC_HEADER},query_set"));
        let csv = suite_radius(Config {
            n: Some(1_000),
            ..QUICK
        });
        let mut lines = csv.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        let col = |name: &str| header.iter().position(|&h| h == name).unwrap();
        let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
        // (uniform/mixed, clustered/mixed, extreme/cluster, extreme/background)
        // x 2 radii x 4 index configurations.
        assert_eq!(rows.len(), 4 * 2 * 4);
        for group in rows.chunks(4) {
            for row in group {
                assert_eq!(row.len(), header.len(), "{row:?}");
                assert_eq!(row[col("n")], "1000");
                assert_eq!(row[col("matches_brute")], "true", "{row:?}");
                assert_eq!(row[col("hits")], group[0][col("hits")], "{row:?}");
            }
            let params: Vec<&str> = group.iter().map(|r| r[col("params")]).collect();
            assert_eq!(
                params,
                [
                    "-",
                    "cell=4.0 fixed",
                    "cell=r",
                    "split=LongestSpread;leaf=16"
                ]
            );
        }
        for (dist, set) in [
            ("uniform", "mixed"),
            ("clustered", "mixed"),
            ("extreme", "cluster"),
            ("extreme", "background"),
        ] {
            let k = rows
                .iter()
                .filter(|r| r[col("distribution")] == dist && r[col("query_set")] == set)
                .count();
            assert_eq!(k, 8, "{dist}/{set}");
        }
    }

    #[test]
    fn median_and_percentile_on_known_arrays() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 3.0);
        let v: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_eq!(percentile_sorted(&v, 50.0), 10.0);
        assert_eq!(percentile_sorted(&v, 95.0), 19.0);
        assert_eq!(percentile_sorted(&v, 100.0), 20.0);
        assert_eq!(percentile_sorted(&[7.0], 95.0), 7.0);
    }

    #[test]
    #[should_panic(expected = "non-empty")]
    fn median_empty_panics() {
        median(&mut []);
    }

    #[test]
    #[should_panic(expected = "percentile p")]
    fn percentile_out_of_range_panics() {
        percentile_sorted(&[1.0, 2.0], 0.0);
    }

    #[test]
    #[should_panic(expected = "sum to 100")]
    fn gen_ops_invalid_mix_panics() {
        let ds = synthetic("uniform", 10, 0);
        gen_ops(&ds.points, 10, (50, 25, 30), &mut Rng::new(1));
    }

    #[test]
    #[should_panic(expected = "MISMATCH vs BruteForce")]
    fn measure_catches_wrong_index() {
        struct Broken(BruteForce);
        impl SpatialIndex for Broken {
            fn build(points: &[Point3]) -> Self {
                Broken(BruteForce::build(points))
            }
            fn radius_query(&self, q: Point3, r: f32, out: &mut Vec<u32>, stats: &mut QueryStats) {
                self.0.radius_query(q, r, out, stats);
                out.pop();
            }
        }
        let ds = synthetic("uniform", 300, 20);
        let oracle = oracle_answers(&ds, 8.0);
        measure(&ds, 8.0, &oracle, run("Broken"), Broken::build, |_| {
            (0, "-".into())
        });
    }

    #[test]
    fn params_have_no_commas() {
        assert!(!grid_params(4.0, 0.25).contains(','));
        assert!(!kd_params(KdTreeConfig::default()).contains(','));
    }

    #[test]
    fn synthetic_is_reproducible() {
        let a = synthetic("clustered", 3_000, 20);
        let b = synthetic("clustered", 3_000, 20);
        assert_eq!(a.points, b.points);
        assert_eq!(a.queries, b.queries);
        assert_ne!(a.points, synthetic("uniform", 3_000, 20).points);
    }

    #[test]
    fn standard_rows_match_header_and_brute_work() {
        let ds = synthetic("uniform", 500, 20);
        let mut rows = Vec::new();
        standard_rows(&ds, 4.0, &mut rows);
        let cols = STATIC_HEADER.split(',').count();
        assert_eq!(rows.len(), 3);
        for row in &rows {
            assert_eq!(row.split(',').count(), cols, "{row}");
        }
        // BruteForce does exactly N distance tests per query.
        assert!(rows[0].contains(",500.00,"), "{}", rows[0]);
        // All indices report the same mean hit count (column 12).
        let hits: Vec<&str> = rows.iter().map(|r| r.split(',').nth(11).unwrap()).collect();
        assert!(hits.windows(2).all(|w| w[0] == w[1]), "{hits:?}");
    }

    #[test]
    fn gen_ops_respects_mix_and_live_ids() {
        let ds = synthetic("uniform", 200, 0);
        let ops = gen_ops(&ds.points, 2_000, (50, 25, 25), &mut Rng::new(3));
        let ins = ops
            .iter()
            .filter(|o| matches!(o, Op::Insert { .. }))
            .count();
        let del = ops.iter().filter(|o| matches!(o, Op::Delete(_))).count();
        assert!((900..1100).contains(&ins), "{ins}");
        assert!((400..600).contains(&del), "{del}");
    }

    #[test]
    fn dynamic_suite_quick_rows_match_header() {
        let csv = suite_dynamic(QUICK);
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some(DYNAMIC_HEADER));
        let cols = DYNAMIC_HEADER.split(',').count();
        let rows: Vec<&str> = lines.collect();
        assert_eq!(rows.len(), 2 * MIXES.len());
        for row in rows {
            assert_eq!(row.split(',').count(), cols, "{row}");
        }
    }

    #[test]
    fn knn_and_contact_quick_suites_match_headers() {
        let knn_csv = suite_knn(QUICK);
        let mut knn_lines = knn_csv.lines();
        assert_eq!(knn_lines.next(), Some(KNN_HEADER));
        let knn_cols = KNN_HEADER.split(',').count();
        let knn_rows: Vec<&str> = knn_lines.collect();
        assert!(!knn_rows.is_empty());
        for row in knn_rows {
            assert_eq!(row.split(',').count(), knn_cols, "{row}");
        }

        let cg_csv = suite_contact(QUICK);
        let mut cg_lines = cg_csv.lines();
        assert_eq!(cg_lines.next(), Some(CONTACT_HEADER));
        let cg_cols = CONTACT_HEADER.split(',').count();
        for row in cg_lines {
            assert_eq!(row.split(',').count(), cg_cols, "{row}");
        }
    }

    #[test]
    fn knn_compare_quick_suite_covers_every_setting() {
        let csv = suite_knn_compare(QUICK);
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some(KNN_COMPARE_HEADER));
        let cols = KNN_COMPARE_HEADER.split(',').count();
        let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
        assert!(
            rows.iter()
                .all(|r| r.len() == cols && r[cols - 1] == "true")
        );
        for dist in ["uniform", "multi-density", "extreme"] {
            for set in ["dense", "sparse"] {
                let of_set = rows.iter().filter(|r| r[1] == dist && r[2] == set);
                // 2 values of k x (BruteForce, 2 grids, KdTree).
                assert_eq!(of_set.count(), 2 * 4, "{dist}/{set}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "k-NN MISMATCH vs BruteForce")]
    fn knn_verification_catches_a_wrong_tie_order() {
        let mut ds = synthetic("uniform", 2, 0);
        ds.points = vec![Point3::new(1.0, 0.0, 0.0), Point3::new(-1.0, 0.0, 0.0)];
        ds.queries = vec![Point3::default()];
        let brute = BruteForce::build(&ds.points);
        let oracle = knn_oracle(&brute, &ds.queries, 2);
        knn_query_fields(&ds, 2, &oracle, "Broken", |q, k, out, s| {
            brute.knn_query(q, k, out, s);
            out.reverse();
        });
    }

    #[test]
    fn name_hash_distinguishes_names() {
        assert_ne!(name_hash("uniform"), name_hash("clustered"));
        assert_eq!(name_hash("needle"), name_hash("needle"));
    }
}
