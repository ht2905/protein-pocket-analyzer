//! Shared benchmark harness: every index is measured by the same code.

use std::hint::black_box;
use std::time::Instant;

use crate::brute::BruteForce;
use crate::index::{QueryStats, SpatialIndex};
use crate::point::Point3;

/// Timed repeats; the median is reported to reduce noise.
pub const REPEATS: usize = 3;

pub const CSV_HEADER: &str = "index,distribution,n,radius,num_queries,build_ms,query_ms,\
dist_sq_calls,nodes_or_cells_visited,avg_neighbors";

pub struct BenchResult {
    pub n: usize,
    pub num_queries: usize,
    pub radius: f32,
    /// Median over `REPEATS` builds.
    pub build_ms: f64,
    /// Median over `REPEATS` passes of the total time of all queries.
    pub query_ms: f64,
    /// Work summed over all queries of one pass (deterministic, so repeats agree).
    pub stats: QueryStats,
    pub total_neighbors: u64,
}

impl BenchResult {
    pub fn avg_neighbors(&self) -> f64 {
        if self.num_queries == 0 {
            0.0
        } else {
            self.total_neighbors as f64 / self.num_queries as f64
        }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Measures `I` and verifies it against BruteForce.
pub fn bench_index<I: SpatialIndex>(
    points: &[Point3],
    queries: &[Point3],
    radius: f32,
) -> BenchResult {
    bench_index_opts::<I>(points, queries, radius, true)
}

/// Like `bench_index`; `verify = false` skips the untimed correctness pass.
///
/// 1. Warm-up (untimed): build once and run all queries, warming caches and
///    the output buffer.
/// 2. `REPEATS` times: time the build, then time the loop over all queries.
///    Only the loop and a length sum are inside the timed region.
/// 3. Verification (untimed, after timing): the result of every query must
///    equal BruteForce's. Panics on mismatch.
pub fn bench_index_opts<I: SpatialIndex>(
    points: &[Point3],
    queries: &[Point3],
    radius: f32,
    verify: bool,
) -> BenchResult {
    let mut out = Vec::new();
    {
        let warm = I::build(points);
        let mut stats = QueryStats::default();
        for &q in queries {
            warm.radius_query(q, radius, &mut out, &mut stats);
        }
        black_box(&out);
    }

    let mut builds = Vec::with_capacity(REPEATS);
    let mut query_times = Vec::with_capacity(REPEATS);
    let mut stats = QueryStats::default();
    let mut total_neighbors = 0u64;
    let mut last = None;
    for _ in 0..REPEATS {
        let t = Instant::now();
        let idx = black_box(I::build(black_box(points)));
        builds.push(t.elapsed().as_secs_f64() * 1e3);

        stats = QueryStats::default();
        total_neighbors = 0;
        let t = Instant::now();
        for &q in queries {
            idx.radius_query(q, radius, &mut out, &mut stats);
            total_neighbors += out.len() as u64;
        }
        query_times.push(t.elapsed().as_secs_f64() * 1e3);
        black_box(&out);
        last = Some(idx);
    }

    if verify && let Some(idx) = last {
        let oracle = BruteForce::build(points);
        let (mut got, mut want) = (Vec::new(), Vec::new());
        let mut scratch = QueryStats::default();
        for (i, &q) in queries.iter().enumerate() {
            idx.radius_query(q, radius, &mut got, &mut scratch);
            oracle.radius_query(q, radius, &mut want, &mut scratch);
            assert_eq!(
                got, want,
                "mismatch vs BruteForce: query #{i} q={q:?} r={radius}"
            );
        }
    }

    BenchResult {
        n: points.len(),
        num_queries: queries.len(),
        radius,
        build_ms: median(&mut builds),
        query_ms: median(&mut query_times),
        stats,
        total_neighbors,
    }
}

/// One CSV line matching `CSV_HEADER`. Names must not contain commas.
pub fn csv_row(index: &str, distribution: &str, r: &BenchResult) -> String {
    format!(
        "{},{},{},{},{},{:.4},{:.4},{},{},{:.3}",
        index,
        distribution,
        r.n,
        r.radius,
        r.num_queries,
        r.build_ms,
        r.query_ms,
        r.stats.dist_sq_calls,
        r.stats.nodes_or_cells_visited,
        r.avg_neighbors()
    )
}
