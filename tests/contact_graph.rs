use std::path::Path;

use protein_pocket_analyzer::contact_graph::build_contact_graph;
use protein_pocket_analyzer::datagen::{Rng, clustered_points};
use protein_pocket_analyzer::pdb::{load_pdb, positions};
use protein_pocket_analyzer::{BruteForce, KdTree, SpatialIndex, UniformGrid};

#[test]
fn contact_graph_matches_across_all_indices_synthetic() {
    let mut rng = Rng::new(0xC047_AC70);
    let pts = clustered_points(250, 5, &mut rng);
    let bf = BruteForce::build(&pts);
    let ug = UniformGrid::with_cell_size(&pts, 4.0);
    let kd = KdTree::build(&pts);

    let (bf_edges, bf_sum) = build_contact_graph(&pts, &bf, 4.0);
    let (ug_edges, ug_sum) = build_contact_graph(&pts, &ug, 4.0);
    let (kd_edges, kd_sum) = build_contact_graph(&pts, &kd, 4.0);

    assert_eq!(ug_edges, bf_edges);
    assert_eq!(kd_edges, bf_edges);
    assert_eq!(ug_sum.num_edges, bf_sum.num_edges);
    assert_eq!(kd_sum.num_edges, bf_sum.num_edges);
    assert_eq!(ug_sum.component_sizes, bf_sum.component_sizes);
    assert_eq!(kd_sum.component_sizes, bf_sum.component_sizes);
    assert_eq!(ug_sum.max_degree, bf_sum.max_degree);
    assert_eq!(kd_sum.max_degree, bf_sum.max_degree);
}

#[test]
fn contact_graph_matches_on_real_1hsg() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/raw/1HSG.pdb");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let atoms = load_pdb(&path).unwrap();
    let pts = positions(&atoms);
    let bf = BruteForce::build(&pts);
    let ug = UniformGrid::with_cell_size(&pts, 4.0);
    let kd = KdTree::build(&pts);

    let (bf_edges, bf_sum) = build_contact_graph(&pts, &bf, 4.0);
    let (ug_edges, ug_sum) = build_contact_graph(&pts, &ug, 4.0);
    let (kd_edges, kd_sum) = build_contact_graph(&pts, &kd, 4.0);

    assert_eq!(ug_edges, bf_edges);
    assert_eq!(kd_edges, bf_edges);
    assert_eq!(ug_sum.component_sizes, bf_sum.component_sizes);
    assert_eq!(kd_sum.component_sizes, bf_sum.component_sizes);
    assert!(kd_sum.query_stats.dist_sq_calls < bf_sum.query_stats.dist_sq_calls);
}
