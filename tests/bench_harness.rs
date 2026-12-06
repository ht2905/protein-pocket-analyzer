use protein_pocket_analyzer::bench::{
    BenchResult, CSV_HEADER, bench_index, bench_index_opts, csv_row,
};
use protein_pocket_analyzer::datagen::{Rng, clustered_points, random_queries, uniform_points};
use protein_pocket_analyzer::{BruteForce, Point3, QueryStats, SpatialIndex};

/// Deliberately wrong: drops the last hit.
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

#[test]
fn generators_are_deterministic() {
    let a = uniform_points(200, &mut Rng::new(7));
    let b = uniform_points(200, &mut Rng::new(7));
    assert_eq!(a, b);
    let c = clustered_points(200, 4, &mut Rng::new(7));
    let d = clustered_points(200, 4, &mut Rng::new(7));
    assert_eq!(c, d);
    assert_ne!(a, uniform_points(200, &mut Rng::new(8)));
}

#[test]
fn brute_force_work_is_n_times_queries() {
    let mut rng = Rng::new(1);
    let pts = uniform_points(500, &mut rng);
    let qs = random_queries(&pts, 20, &mut rng);
    let res = bench_index::<BruteForce>(&pts, &qs, 5.0);
    assert_eq!(res.stats.dist_sq_calls, 500 * 20);
    assert_eq!(res.stats.nodes_or_cells_visited, 0);
    assert_eq!(res.num_queries, 20);
}

#[test]
#[should_panic(expected = "mismatch vs BruteForce")]
fn verification_catches_wrong_index() {
    let mut rng = Rng::new(2);
    let pts = uniform_points(300, &mut rng);
    let qs = random_queries(&pts, 20, &mut rng);
    bench_index::<Broken>(&pts, &qs, 8.0);
}

#[test]
fn no_verify_skips_check() {
    let mut rng = Rng::new(2);
    let pts = uniform_points(300, &mut rng);
    let qs = random_queries(&pts, 20, &mut rng);
    bench_index_opts::<Broken>(&pts, &qs, 8.0, false);
}

#[test]
fn csv_row_matches_header_columns() {
    let mut rng = Rng::new(3);
    let pts = uniform_points(100, &mut rng);
    let qs = random_queries(&pts, 5, &mut rng);
    let res = bench_index::<BruteForce>(&pts, &qs, 4.0);
    let row = csv_row("BruteForce", "uniform", &res);
    assert_eq!(row.split(',').count(), CSV_HEADER.split(',').count());
}

#[test]
fn empty_inputs_do_not_panic() {
    let res: BenchResult = bench_index::<BruteForce>(&[], &[], 4.0);
    assert_eq!(res.avg_neighbors(), 0.0);
    let qs = random_queries(&[], 3, &mut Rng::new(1));
    let res = bench_index::<BruteForce>(&[], &qs, 4.0);
    assert_eq!(res.total_neighbors, 0);
}
