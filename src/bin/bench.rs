//! Benchmark sweep over distribution, N and radius; writes one CSV row per run.
//!
//! cargo run --release --bin bench -- [output.csv] [--quick] [--no-verify]

use std::fmt::Write as _;
use std::path::Path;

use protein_pocket_analyzer::bench::{
    BenchResult, CSV_HEADER, bench_index_opts, bench_index_with, csv_row,
};
use protein_pocket_analyzer::datagen::{Rng, clustered_points, random_queries, uniform_points};
use protein_pocket_analyzer::{BruteForce, KdTree, Point3, UniformGrid};

const SEED: u64 = 0x5EED_1234_ABCD_0001;
const NUM_CLUSTERS: usize = 8;

/// Runs every index on identical inputs.
fn run_all(
    points: &[Point3],
    queries: &[Point3],
    r: f32,
    verify: bool,
) -> Vec<(&'static str, BenchResult)> {
    vec![
        (
            "BruteForce",
            bench_index_opts::<BruteForce>(points, queries, r, verify),
        ),
        (
            "UniformGrid",
            bench_index_with(
                |p| UniformGrid::with_cell_size(p, r),
                points,
                queries,
                r,
                verify,
            ),
        ),
        (
            "KdTree",
            bench_index_opts::<KdTree>(points, queries, r, verify),
        ),
    ]
}

fn main() {
    let mut path = "results/bench.csv".to_string();
    let (mut quick, mut verify) = (false, true);
    for a in std::env::args().skip(1) {
        match a.as_str() {
            "--quick" => quick = true,
            "--no-verify" => verify = false,
            _ => path = a,
        }
    }
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build, timings are meaningless; use --release");
    }

    let (sizes, radii, num_queries): (&[usize], &[f32], usize) = if quick {
        (&[1_000, 2_000], &[4.0, 8.0], 100)
    } else {
        (
            &[1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000],
            &[2.0, 4.0, 6.0, 8.0, 12.0],
            1_000,
        )
    };

    let mut csv = format!("{CSV_HEADER}\n");
    for dist in ["uniform", "clustered"] {
        for &n in sizes {
            // Data and queries are shared by all indices and radii.
            let mut rng = Rng::new(SEED ^ n as u64);
            let points = if dist == "uniform" {
                uniform_points(n, &mut rng)
            } else {
                clustered_points(n, NUM_CLUSTERS, &mut rng)
            };
            let queries = random_queries(&points, num_queries, &mut rng);
            for &r in radii {
                for (name, res) in run_all(&points, &queries, r, verify) {
                    let row = csv_row(name, dist, &res);
                    eprintln!("{row}");
                    writeln!(csv, "{row}").unwrap();
                }
            }
        }
    }

    if let Some(dir) = Path::new(&path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    {
        std::fs::create_dir_all(dir).expect("create output directory");
    }
    std::fs::write(&path, csv).expect("write CSV");
    eprintln!("wrote {path}");
}
