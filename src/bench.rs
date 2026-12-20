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
    bench_index_with(I::build, points, queries, radius, verify)
}

/// Like `bench_index_opts`, but accepts a custom builder closure (e.g.
/// `KdTree::with_config` or `UniformGrid::with_cell_size`).
pub fn bench_index_with<I: SpatialIndex, F: Fn(&[Point3]) -> I>(
    build: F,
    points: &[Point3],
    queries: &[Point3],
    radius: f32,
    verify: bool,
) -> BenchResult {
    let mut out = Vec::new();
    {
        let warm = build(points);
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
        let idx = black_box(build(black_box(points)));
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

/// Summary of a k-NN benchmark run (Stages 2-5).
pub struct KnnBenchResult {
    pub n: usize,
    pub num_queries: usize,
    pub k: usize,
    pub build_ms: f64,
    pub query_ms: f64,
    pub stats: QueryStats,
}

fn bench_knn_inner<T, B, Q>(
    build: B,
    query: Q,
    points: &[Point3],
    queries: &[Point3],
    k: usize,
    verify: bool,
) -> KnnBenchResult
where
    B: Fn(&[Point3]) -> T,
    Q: Fn(&T, Point3, usize, &mut Vec<u32>, &mut QueryStats),
{
    let mut out = Vec::new();
    {
        let warm = build(points);
        let mut stats = QueryStats::default();
        for &q in queries {
            query(&warm, q, k, &mut out, &mut stats);
        }
        black_box(&out);
    }

    let mut builds = Vec::with_capacity(REPEATS);
    let mut query_times = Vec::with_capacity(REPEATS);
    let mut stats = QueryStats::default();
    let mut last = None;
    for _ in 0..REPEATS {
        let t = Instant::now();
        let idx = black_box(build(black_box(points)));
        builds.push(t.elapsed().as_secs_f64() * 1e3);

        stats = QueryStats::default();
        let t = Instant::now();
        for &q in queries {
            query(&idx, q, k, &mut out, &mut stats);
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
            query(&idx, q, k, &mut got, &mut scratch);
            oracle.knn_query(q, k, &mut want, &mut scratch);
            assert_eq!(
                got, want,
                "k-NN mismatch vs BruteForce: query #{i} q={q:?} k={k}"
            );
        }
    }

    KnnBenchResult {
        n: points.len(),
        num_queries: queries.len(),
        k,
        build_ms: median(&mut builds),
        query_ms: median(&mut query_times),
        stats,
    }
}

/// Benchmarks `KdTree::knn_query` and optionally verifies against `BruteForce::knn_query`.
pub fn bench_knn_with<F: Fn(&[Point3]) -> crate::kdtree::KdTree>(
    build: F,
    points: &[Point3],
    queries: &[Point3],
    k: usize,
    verify: bool,
) -> KnnBenchResult {
    bench_knn_inner(
        build,
        |idx, q, k, out, stats| idx.knn_query(q, k, out, stats),
        points,
        queries,
        k,
        verify,
    )
}

/// Benchmarks `BruteForce::knn_query` as the k-NN baseline.
pub fn bench_brute_knn(points: &[Point3], queries: &[Point3], k: usize) -> KnnBenchResult {
    bench_knn_inner(
        BruteForce::build,
        |idx, q, k, out, stats| idx.knn_query(q, k, out, stats),
        points,
        queries,
        k,
        false,
    )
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

/// Header for the dynamic comparison. The first columns follow `CSV_HEADER`;
/// the update columns are empty for static indices (UniformGrid has no
/// insert/remove, it can only be rebuilt).
pub const DYNAMIC_CSV_HEADER: &str = "index,distribution,n,radius,num_queries,build_ms,\
avg_insert_us,avg_remove_us,dist_sq_calls,nodes_or_cells_visited,avg_neighbors,cell_size";

/// HashGrid vs UniformGrid vs DynamicKdTree on the same data, queries and cell edge.
/// Returns three CSV rows (`DYNAMIC_CSV_HEADER`). All are verified against BruteForce.
///
/// Dynamic indices: build = `from_points` (median of `REPEATS`); avg insert = a fresh
/// index filled one point at a time; avg remove = removing every atom in id order.
pub fn bench_dynamic_vs_static(
    distribution: &str,
    points: &[Point3],
    queries: &[Point3],
    radius: f32,
    cell_size: f32,
) -> Vec<String> {
    use crate::dynamic_kdtree::DynamicKdTree;
    use crate::grid::UniformGrid;
    use crate::hashgrid::{DynamicIndex, HashGrid};

    let n = points.len().max(1) as f64;
    let mut builds = Vec::new();
    for _ in 0..REPEATS {
        let t = Instant::now();
        black_box(HashGrid::from_points(black_box(points), cell_size));
        builds.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut g = HashGrid::new(cell_size);
    let t = Instant::now();
    for &p in points {
        black_box(g.insert(p));
    }
    let insert_us = t.elapsed().as_secs_f64() * 1e6 / n;

    let mut dk_builds = Vec::new();
    for _ in 0..REPEATS {
        let t = Instant::now();
        black_box(DynamicKdTree::from_points(black_box(points)));
        dk_builds.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut dk = DynamicKdTree::new();
    let t = Instant::now();
    for &p in points {
        black_box(dk.insert(p));
    }
    let dk_insert_us = t.elapsed().as_secs_f64() * 1e6 / n;

    // Query on indices built from points, so ids equal atom indices.
    let hg = HashGrid::from_points(points, cell_size);
    let ug = UniformGrid::with_cell_size(points, cell_size);
    let dk = DynamicKdTree::from_points(points);
    let oracle = BruteForce::build(points);
    let mut out = Vec::new();
    let mut want = Vec::new();
    let mut scratch = QueryStats::default();
    let run = |idx: &dyn SpatialIndex, out: &mut Vec<u32>| {
        let mut stats = QueryStats::default();
        let mut hits = 0u64;
        let t = Instant::now();
        for &q in queries {
            idx.radius_query(q, radius, out, &mut stats);
            hits += out.len() as u64;
        }
        (stats, hits, t.elapsed().as_secs_f64() * 1e3)
    };
    let (hs, hh, _) = run(&hg, &mut out);
    let (us, uh, _) = run(&ug, &mut out);
    let (ds, dh, _) = run(&dk, &mut out);
    for &q in queries {
        oracle.radius_query(q, radius, &mut want, &mut scratch);
        hg.radius_query(q, radius, &mut out, &mut scratch);
        assert_eq!(out, want, "HashGrid mismatch vs BruteForce");
        ug.radius_query(q, radius, &mut out, &mut scratch);
        assert_eq!(out, want, "UniformGrid mismatch vs BruteForce");
        dk.radius_query(q, radius, &mut out, &mut scratch);
        assert_eq!(out, want, "DynamicKdTree mismatch vs BruteForce");
    }

    let mut ug_builds = Vec::new();
    for _ in 0..REPEATS {
        let t = Instant::now();
        black_box(UniformGrid::with_cell_size(black_box(points), cell_size));
        ug_builds.push(t.elapsed().as_secs_f64() * 1e3);
    }

    let mut h = hg;
    let t = Instant::now();
    for id in 0..points.len() as u32 {
        black_box(h.remove(id));
    }
    let remove_us = t.elapsed().as_secs_f64() * 1e6 / n;

    let mut d = dk;
    let t = Instant::now();
    for id in 0..points.len() as u32 {
        black_box(d.remove(id));
    }
    let dk_remove_us = t.elapsed().as_secs_f64() * 1e6 / n;

    let nq = queries.len().max(1) as f64;
    let row = |name: &str, build: f64, ins: String, rem: String, s: QueryStats, hits: u64| {
        format!(
            "{name},{distribution},{},{radius},{},{build:.4},{ins},{rem},{},{},{:.3},{cell_size}",
            points.len(),
            queries.len(),
            s.dist_sq_calls,
            s.nodes_or_cells_visited,
            hits as f64 / nq
        )
    };
    vec![
        row(
            "HashGrid",
            median(&mut builds),
            format!("{insert_us:.4}"),
            format!("{remove_us:.4}"),
            hs,
            hh,
        ),
        row(
            "UniformGrid",
            median(&mut ug_builds),
            String::new(),
            String::new(),
            us,
            uh,
        ),
        row(
            "DynamicKdTree",
            median(&mut dk_builds),
            format!("{dk_insert_us:.4}"),
            format!("{dk_remove_us:.4}"),
            ds,
            dh,
        ),
    ]
}
