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
use crate::datagen::{Rng, clustered_points, needle_points, random_queries, uniform_points};
use crate::grid::UniformGrid;
use crate::hashgrid::HashGrid;
use crate::index::{QueryStats, SpatialIndex};
use crate::kdtree::{KdTree, KdTreeConfig, SplitPolicy};
use crate::pdb::{load_structure, positions};
use crate::point::Point3;

/// Base seed of every dataset, query set and operation sequence.
pub const SEED: u64 = 0x5EED_2026_BE7C_0001;

/// Timed repeats of every build and every query; the median is reported.
pub const REPEATS: usize = 5;

/// Header of scaling.csv, real.csv, grid_sweep.csv and kdtree_sweep.csv.
///
/// - `dist_sq_calls`, `nodes_visited`, `hits`: mean per query (work counts are
///   deterministic, so one pass suffices).
/// - `query_us_median`, `query_us_p95`: each query is timed alone; its latency
///   is the median over `REPEATS`; median and 95th percentile are then taken
///   over the query points.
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
    /// `uniform`, `clustered`, `needle` or `protein`.
    pub distribution: String,
    pub points: Vec<Point3>,
    pub queries: Vec<Point3>,
}

/// Median of `v` (upper median for even length). Sorts `v`. Panics if empty.
pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Nearest-rank percentile `p` in (0, 100] of an ascending slice:
/// the smallest value with at least p% of the samples at or below it.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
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
/// 1. Untimed pass: build, run every query, count work, and compare each
///    result with `oracle` (BruteForce). Panics loudly on any mismatch.
/// 2. `REPEATS` timed builds; `build_ms` is the median.
/// 3. `REPEATS` passes over the queries, each query timed alone (one
///    `Instant` pair, whose overhead of a few tens of ns is part of every
///    sample equally). Per-query median over passes, then median and p95
///    over queries.
///
/// `info` returns `(memory_bytes, params)` of a built index. `memory_bytes` is
/// the index's own `memory_bytes()` estimate: heap structures only (vector
/// lengths or capacities times element size; for HashGrid also the hash map
/// table). The point copy that every index holds is excluded, so BruteForce
/// reports 0. HashGrid and DynamicKdTree have no outside copy and count their
/// owned point slots. `params` must not contain commas.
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
    let nq = ds.queries.len().max(1) as f64;

    // 1. Correctness and work (also warms caches and the output buffer).
    let idx = build(&ds.points);
    let (memory, params) = info(&idx);
    assert!(!params.contains(','), "params must not contain commas");
    let mut out = Vec::new();
    let mut stats = QueryStats::default();
    let mut hits = 0u64;
    for (i, &q) in ds.queries.iter().enumerate() {
        idx.radius_query(q, r, &mut out, &mut stats);
        hits += out.len() as u64;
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
    drop(idx);

    // 2. Build time.
    let mut builds = Vec::with_capacity(REPEATS);
    let mut idx = None;
    for _ in 0..REPEATS {
        drop(idx.take());
        let t = Instant::now();
        let built = black_box(build(black_box(&ds.points)));
        builds.push(t.elapsed().as_secs_f64() * 1e3);
        idx = Some(built);
    }
    let idx = idx.expect("REPEATS > 0");

    // 3. Per-query latency.
    let (q_med, q_p95) = if run.time_queries && !ds.queries.is_empty() {
        let mut samples = vec![Vec::with_capacity(REPEATS); ds.queries.len()];
        let mut scratch = QueryStats::default();
        for _ in 0..REPEATS {
            for (s, &q) in samples.iter_mut().zip(&ds.queries) {
                let t = Instant::now();
                idx.radius_query(black_box(q), r, &mut out, &mut scratch);
                s.push(t.elapsed().as_secs_f64() * 1e6);
                black_box(&out);
            }
        }
        let mut per_query: Vec<f64> = samples.iter_mut().map(|s| median(s)).collect();
        per_query.sort_by(|a, b| a.total_cmp(b));
        (
            format!("{:.4}", percentile_sorted(&per_query, 50.0)),
            format!("{:.4}", percentile_sorted(&per_query, 95.0)),
        )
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
        median(&mut builds),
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

/// Seeded synthetic dataset; `distribution` is `uniform`, `clustered` or `needle`.
pub fn synthetic(distribution: &str, n: usize, num_queries: usize) -> Dataset {
    let mut rng = Rng::new(SEED ^ name_hash(distribution) ^ (n as u64).rotate_left(32));
    let points = match distribution {
        "uniform" => uniform_points(n, &mut rng),
        "clustered" => clustered_points(n, (n / ATOMS_PER_CLUSTER).max(1), &mut rng),
        "needle" => needle_points(n, &mut rng),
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

pub fn policy_name(p: SplitPolicy) -> &'static str {
    match p {
        SplitPolicy::Cyclic => "Cyclic",
        SplitPolicy::LongestSpread => "LongestSpread",
    }
}

/// `cell` is the actual edge (UniformGrid may enlarge it to cap the cell
/// count), `ratio` the requested edge / radius.
fn grid_params(cell: f32, ratio: f32) -> String {
    format!("cell={cell:.3};ratio={ratio:.2}")
}

fn kd_params(c: KdTreeConfig) -> String {
    format!(
        "split={};leaf={}",
        policy_name(c.split_policy),
        c.leaf_capacity
    )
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

fn hash_grid_row(ds: &Dataset, r: f32, oracle: &[Vec<u32>], ratio: f32) -> String {
    measure(
        ds,
        r,
        oracle,
        run("HashGrid"),
        |p| HashGrid::from_points(p, ratio * r),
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

/// The baseline comparison: BruteForce, both grids with cell = r, and the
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
    rows.push(hash_grid_row(ds, r, &oracle, 1.0));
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
                rows.push(hash_grid_row(ds, r, &oracle, ratio));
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(rows.len(), 4);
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
    fn name_hash_distinguishes_names() {
        assert_ne!(name_hash("uniform"), name_hash("clustered"));
        assert_eq!(name_hash("needle"), name_hash("needle"));
    }
}
