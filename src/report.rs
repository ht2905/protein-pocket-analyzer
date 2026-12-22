//! Report benchmark suites: one shared measurement harness, several sweeps,
//! each written as one CSV for the report's tables and charts.
//!
//! Fairness: every index is built from the same points, queried with the same
//! query points and radius, timed by the same code (`measure`), and verified
//! against the same BruteForce answers. All randomness comes from seeded
//! `datagen::Rng`s, so a rerun produces identical data and work counts (only
//! the timings vary).

use std::hint::black_box;
use std::time::Instant;

use crate::brute::BruteForce;
use crate::index::{QueryStats, SpatialIndex};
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
    fn name_hash_distinguishes_names() {
        assert_ne!(name_hash("uniform"), name_hash("clustered"));
        assert_eq!(name_hash("needle"), name_hash("needle"));
    }
}
