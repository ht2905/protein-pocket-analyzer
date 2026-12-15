//! 7-stage KD-Tree benchmark pipeline runner:
//!   1. Radius query comparison (synthetic + real PDB/mmCIF) -> kdtree_radius.csv
//!   2. KD-Tree ablations (SplitPolicy x leaf_capacity)      -> kdtree_ablation.csv
//!   3. Exact k-NN comparison (BruteForce vs KdTree)         -> kdtree_knn.csv
//!   4. Protein contact graph & DSU clustering               -> contact_graph.csv
//!
//! cargo run --release --bin bench_kdtree -- [--out-dir results] [--quick] [--no-verify]

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use protein_pocket_analyzer::bench::{
    bench_brute_knn, bench_index_opts, bench_index_with, bench_knn_with,
};
use protein_pocket_analyzer::contact_graph::build_contact_graph;
use protein_pocket_analyzer::datagen::{
    Rng, clustered_points, needle_points, random_queries, uniform_points,
};
use protein_pocket_analyzer::pdb::{load_structure, positions};
use protein_pocket_analyzer::{
    BruteForce, KdTree, KdTreeConfig, Point3, SpatialIndex, SplitPolicy, UniformGrid,
};

const SEED: u64 = 0x5EED_1234_ABCD_0001;
const NUM_CLUSTERS: usize = 8;
const CONTACT_RADIUS: f32 = 4.0;

const RADIUS_HEADER: &str = "index,dataset,n,radius,num_queries,build_ms,query_ms,\
dist_sq_calls,nodes_or_cells_visited,avg_neighbors,num_nodes_or_cells,memory_bytes";

const ABLATION_HEADER: &str = "split_policy,leaf_capacity,dataset,n,radius,num_queries,\
build_ms,query_ms,dist_sq_calls,nodes_or_cells_visited,avg_neighbors,num_nodes,memory_bytes";

const KNN_HEADER: &str = "index,dataset,n,k,num_queries,build_ms,query_ms,\
dist_sq_calls,nodes_or_cells_visited";

const CONTACT_HEADER: &str = "index,dataset,n,contact_radius,build_ms,query_ms,num_edges,\
avg_degree,max_degree,num_components,largest_component,dist_sq_calls,nodes_or_cells_visited";

struct Dataset {
    name: String,
    points: Vec<Point3>,
    queries: Vec<Point3>,
    is_protein: bool,
}

fn load_datasets(quick: bool) -> Vec<Dataset> {
    let mut datasets = Vec::new();
    let (sizes, num_queries): (&[usize], usize) = if quick {
        (&[1_000, 2_000], 100)
    } else {
        (&[1_000, 5_000, 20_000, 100_000], 1_000)
    };

    for &n in sizes {
        for (kind, generator) in [
            (
                "uniform",
                uniform_points as fn(usize, &mut Rng) -> Vec<Point3>,
            ),
            (
                "needle",
                needle_points as fn(usize, &mut Rng) -> Vec<Point3>,
            ),
        ] {
            let mut rng = Rng::new(SEED ^ n as u64 ^ (kind.len() as u64));
            let points = generator(n, &mut rng);
            let queries = random_queries(&points, num_queries, &mut rng);
            datasets.push(Dataset {
                name: format!("{kind}_{n}"),
                points,
                queries,
                is_protein: false,
            });
        }
        let mut rng = Rng::new(SEED ^ n as u64 ^ 0xC105_7E4D);
        let points = clustered_points(n, NUM_CLUSTERS, &mut rng);
        let queries = random_queries(&points, num_queries, &mut rng);
        datasets.push(Dataset {
            name: format!("clustered_{n}"),
            points,
            queries,
            is_protein: false,
        });
    }

    let pdb_files: &[(&str, &str)] = if quick {
        &[("1HSG", "data/raw/1HSG.pdb"), ("4HHB", "data/raw/4HHB.pdb")]
    } else {
        &[
            ("1HSG", "data/raw/1HSG.pdb"),
            ("4HHB", "data/raw/4HHB.pdb"),
            ("1C1G", "data/raw/1C1G.pdb"),
            ("1AON", "data/raw/1AON.pdb"),
            ("4V5D", "data/raw/4V5D.cif.gz"),
        ]
    };

    for &(label, rel_path) in pdb_files {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
        if !path.exists() {
            eprintln!("skipping {label}: {} not found", path.display());
            continue;
        }
        let atoms = load_structure(&path)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
        let points = positions(&atoms);
        let mut rng = Rng::new(SEED ^ points.len() as u64);
        let queries = random_queries(&points, num_queries, &mut rng);
        datasets.push(Dataset {
            name: label.to_string(),
            points,
            queries,
            is_protein: true,
        });
    }

    datasets
}

fn policy_name(policy: SplitPolicy) -> &'static str {
    match policy {
        SplitPolicy::Cyclic => "Cyclic",
        SplitPolicy::LongestSpread => "LongestSpread",
    }
}

fn main() {
    let mut out_dir = "results".to_string();
    let (mut quick, mut verify) = (false, true);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--quick" => quick = true,
            "--no-verify" => verify = false,
            "--out-dir" => {
                out_dir = args.next().expect("--out-dir requires a path");
            }
            _ => out_dir = a,
        }
    }
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build, timings are meaningless; use --release");
    }

    let datasets = load_datasets(quick);
    let radii: &[f32] = if quick {
        &[4.0, 8.0]
    } else {
        &[4.0, 8.0, 12.0]
    };
    let leaf_caps: &[usize] = if quick {
        &[1, 4, 16, 64]
    } else {
        &[1, 4, 8, 16, 32, 64]
    };
    let ks: &[usize] = if quick { &[1, 8] } else { &[1, 8, 16, 32] };

    // 1. Radius query comparison
    let mut radius_csv = format!("{RADIUS_HEADER}\n");
    for ds in &datasets {
        for &r in radii {
            let bf = bench_index_opts::<BruteForce>(&ds.points, &ds.queries, r, false);
            let bf_mem = ds.points.len() * std::mem::size_of::<Point3>();
            writeln!(
                radius_csv,
                "BruteForce,{},{},{},{},{:.4},{:.4},{},{},{:.3},0,{}",
                ds.name,
                bf.n,
                bf.radius,
                bf.num_queries,
                bf.build_ms,
                bf.query_ms,
                bf.stats.dist_sq_calls,
                bf.stats.nodes_or_cells_visited,
                bf.avg_neighbors(),
                bf_mem,
            )
            .unwrap();

            let ug_res = bench_index_with(
                |p| UniformGrid::with_cell_size(p, r),
                &ds.points,
                &ds.queries,
                r,
                verify,
            );
            let ug_meta = UniformGrid::with_cell_size(&ds.points, r);
            writeln!(
                radius_csv,
                "UniformGrid,{},{},{},{},{:.4},{:.4},{},{},{:.3},{},{}",
                ds.name,
                ug_res.n,
                ug_res.radius,
                ug_res.num_queries,
                ug_res.build_ms,
                ug_res.query_ms,
                ug_res.stats.dist_sq_calls,
                ug_res.stats.nodes_or_cells_visited,
                ug_res.avg_neighbors(),
                ug_meta.num_cells(),
                ug_meta.memory_bytes(),
            )
            .unwrap();

            let kd_res = bench_index_opts::<KdTree>(&ds.points, &ds.queries, r, verify);
            let kd_meta = KdTree::build(&ds.points);
            writeln!(
                radius_csv,
                "KdTree,{},{},{},{},{:.4},{:.4},{},{},{:.3},{},{}",
                ds.name,
                kd_res.n,
                kd_res.radius,
                kd_res.num_queries,
                kd_res.build_ms,
                kd_res.query_ms,
                kd_res.stats.dist_sq_calls,
                kd_res.stats.nodes_or_cells_visited,
                kd_res.avg_neighbors(),
                kd_meta.num_nodes(),
                kd_meta.memory_bytes(),
            )
            .unwrap();
        }
    }

    // 2. Stage 6 part 1: KD-Tree ablations (SplitPolicy x leaf_capacity)
    let mut ablation_csv = format!("{ABLATION_HEADER}\n");
    let ablation_r = 4.0f32;
    for ds in &datasets {
        let include =
            ds.is_protein || ds.name.starts_with("needle_") || ds.name.starts_with("clustered_");
        if !include {
            continue;
        }
        for &policy in &[SplitPolicy::Cyclic, SplitPolicy::LongestSpread] {
            for &cap in leaf_caps {
                let cfg = KdTreeConfig {
                    split_policy: policy,
                    leaf_capacity: cap,
                };
                let res = bench_index_with(
                    |p| KdTree::with_config(p, cfg),
                    &ds.points,
                    &ds.queries,
                    ablation_r,
                    verify,
                );
                let meta = KdTree::with_config(&ds.points, cfg);
                writeln!(
                    ablation_csv,
                    "{},{},{},{},{},{},{:.4},{:.4},{},{},{:.3},{},{}",
                    policy_name(policy),
                    cap,
                    ds.name,
                    res.n,
                    res.radius,
                    res.num_queries,
                    res.build_ms,
                    res.query_ms,
                    res.stats.dist_sq_calls,
                    res.stats.nodes_or_cells_visited,
                    res.avg_neighbors(),
                    meta.num_nodes(),
                    meta.memory_bytes(),
                )
                .unwrap();
            }
        }
    }

    // 3. Exact k-NN comparison
    let mut knn_csv = format!("{KNN_HEADER}\n");
    for ds in &datasets {
        for &k in ks {
            let bf = bench_brute_knn(&ds.points, &ds.queries, k);
            writeln!(
                knn_csv,
                "BruteForce,{},{},{},{},{:.4},{:.4},{},{}",
                ds.name,
                bf.n,
                bf.k,
                bf.num_queries,
                bf.build_ms,
                bf.query_ms,
                bf.stats.dist_sq_calls,
                bf.stats.nodes_or_cells_visited,
            )
            .unwrap();

            let kd = bench_knn_with(KdTree::build, &ds.points, &ds.queries, k, verify);
            writeln!(
                knn_csv,
                "KdTree,{},{},{},{},{:.4},{:.4},{},{}",
                ds.name,
                kd.n,
                kd.k,
                kd.num_queries,
                kd.build_ms,
                kd.query_ms,
                kd.stats.dist_sq_calls,
                kd.stats.nodes_or_cells_visited,
            )
            .unwrap();
        }
    }

    // 4. Stage 6 part 2: Protein contact graph & DSU clustering
    let mut contact_csv = format!("{CONTACT_HEADER}\n");
    for ds in datasets.iter().filter(|d| d.is_protein) {
        let t_ug_build = Instant::now();
        let ug = UniformGrid::with_cell_size(&ds.points, CONTACT_RADIUS);
        let ug_build_ms = t_ug_build.elapsed().as_secs_f64() * 1e3;
        let t_ug_query = Instant::now();
        let (ug_edges, ug_sum) = build_contact_graph(&ds.points, &ug, CONTACT_RADIUS);
        let ug_query_ms = t_ug_query.elapsed().as_secs_f64() * 1e3;

        let t_kd_build = Instant::now();
        let kd = KdTree::build(&ds.points);
        let kd_build_ms = t_kd_build.elapsed().as_secs_f64() * 1e3;
        let t_kd_query = Instant::now();
        let (kd_edges, kd_sum) = build_contact_graph(&ds.points, &kd, CONTACT_RADIUS);
        let kd_query_ms = t_kd_query.elapsed().as_secs_f64() * 1e3;

        if verify {
            assert_eq!(
                kd_edges, ug_edges,
                "contact graph edge mismatch on {}",
                ds.name
            );
            assert_eq!(
                kd_sum.component_sizes, ug_sum.component_sizes,
                "contact graph component mismatch on {}",
                ds.name
            );
        }

        if ds.points.len() <= 10_000 {
            let t_bf_build = Instant::now();
            let bf = BruteForce::build(&ds.points);
            let bf_build_ms = t_bf_build.elapsed().as_secs_f64() * 1e3;
            let t_bf_query = Instant::now();
            let (bf_edges, bf_sum) = build_contact_graph(&ds.points, &bf, CONTACT_RADIUS);
            let bf_query_ms = t_bf_query.elapsed().as_secs_f64() * 1e3;
            if verify {
                assert_eq!(bf_edges, ug_edges);
            }
            writeln!(
                contact_csv,
                "BruteForce,{},{},{},{:.4},{:.4},{},{:.3},{},{},{},{},{}",
                ds.name,
                bf_sum.num_atoms,
                CONTACT_RADIUS,
                bf_build_ms,
                bf_query_ms,
                bf_sum.num_edges,
                bf_sum.avg_degree,
                bf_sum.max_degree,
                bf_sum.num_components,
                bf_sum.component_sizes.first().copied().unwrap_or(0),
                bf_sum.query_stats.dist_sq_calls,
                bf_sum.query_stats.nodes_or_cells_visited,
            )
            .unwrap();
        }

        for (name, build_ms, query_ms, sum) in [
            ("UniformGrid", ug_build_ms, ug_query_ms, &ug_sum),
            ("KdTree", kd_build_ms, kd_query_ms, &kd_sum),
        ] {
            writeln!(
                contact_csv,
                "{},{},{},{},{:.4},{:.4},{},{:.3},{},{},{},{},{}",
                name,
                ds.name,
                sum.num_atoms,
                CONTACT_RADIUS,
                build_ms,
                query_ms,
                sum.num_edges,
                sum.avg_degree,
                sum.max_degree,
                sum.num_components,
                sum.component_sizes.first().copied().unwrap_or(0),
                sum.query_stats.dist_sq_calls,
                sum.query_stats.nodes_or_cells_visited,
            )
            .unwrap();
        }
    }

    let out_path = Path::new(&out_dir);
    std::fs::create_dir_all(out_path).expect("create output directory");
    for (filename, content) in [
        ("kdtree_radius.csv", radius_csv),
        ("kdtree_ablation.csv", ablation_csv),
        ("kdtree_knn.csv", knn_csv),
        ("contact_graph.csv", contact_csv),
    ] {
        let full = out_path.join(filename);
        std::fs::write(&full, content).expect("write CSV");
        eprintln!("wrote {}", full.display());
    }
}
