//! HashGrid and DynamicKdTree vs UniformGrid: build, insert, remove time and query work.
//!
//! cargo run --release --bin bench_dynamic -- [output.csv] [--quick]

use std::fmt::Write as _;

use protein_pocket_analyzer::bench::{DYNAMIC_CSV_HEADER, bench_dynamic_vs_static};
use protein_pocket_analyzer::datagen::{Rng, clustered_points, random_queries, uniform_points};

fn main() {
    let mut path = "results/bench_dynamic.csv".to_string();
    let mut quick = false;
    for a in std::env::args().skip(1) {
        match a.as_str() {
            "--quick" => quick = true,
            _ => path = a,
        }
    }
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build, timings are meaningless; use --release");
    }
    let (sizes, radii, num_queries): (&[usize], &[f32], usize) = if quick {
        (&[1_000, 2_000], &[4.0], 100)
    } else {
        (&[1_000, 10_000, 100_000], &[4.0, 8.0], 1_000)
    };

    let mut csv = format!("{DYNAMIC_CSV_HEADER}\n");
    for dist in ["uniform", "clustered"] {
        for &n in sizes {
            let mut rng = Rng::new(0xD15C ^ n as u64);
            let points = if dist == "uniform" {
                uniform_points(n, &mut rng)
            } else {
                clustered_points(n, 8, &mut rng)
            };
            let queries = random_queries(&points, num_queries, &mut rng);
            for &r in radii {
                // Cell edge equal to the radius, as in the UniformGrid sweep.
                for row in bench_dynamic_vs_static(dist, &points, &queries, r, r) {
                    eprintln!("{row}");
                    writeln!(csv, "{row}").unwrap();
                }
            }
        }
    }
    if let Some(dir) = std::path::Path::new(&path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    {
        std::fs::create_dir_all(dir).expect("create output directory");
    }
    std::fs::write(&path, csv).expect("write CSV");
    eprintln!("wrote {path}");
}
