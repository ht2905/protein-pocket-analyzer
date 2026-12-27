use std::path::Path;

use protein_pocket_analyzer::contact_graph::{Dsu, build_contact_graph};
use protein_pocket_analyzer::datagen::{Rng, clustered_points};
use protein_pocket_analyzer::pdb::{load_pdb, positions};
use protein_pocket_analyzer::{
    BruteForce, DynamicKdTree, KdTree, Point3, QueryStats, SpatialIndex, UniformGrid,
};

#[test]
fn contact_graph_matches_across_all_indices_synthetic() {
    let mut rng = Rng::new(0xC047_AC70);
    let pts = clustered_points(250, 5, &mut rng);
    let bf = BruteForce::build(&pts);
    let ug = UniformGrid::with_cell_size(&pts, 4.0);
    let kd = KdTree::build(&pts);
    let dkd = DynamicKdTree::from_points(&pts);

    let (bf_edges, bf_sum) = build_contact_graph(&pts, &bf, 4.0);
    for idx in [&ug as &dyn SpatialIndex, &kd, &dkd] {
        let (mut edges, sum) = build_contact_graph(&pts, idx, 4.0);
        edges.sort_unstable(); // hit order is index-specific
        assert_eq!(edges, bf_edges);
        assert_eq!(sum.num_edges, bf_sum.num_edges);
        assert_eq!(sum.component_sizes, bf_sum.component_sizes);
        assert_eq!(sum.max_degree, bf_sum.max_degree);
    }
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
    let (mut ug_edges, ug_sum) = build_contact_graph(&pts, &ug, 4.0);
    let (mut kd_edges, kd_sum) = build_contact_graph(&pts, &kd, 4.0);
    ug_edges.sort_unstable();
    kd_edges.sort_unstable();

    assert_eq!(ug_edges, bf_edges);
    assert_eq!(kd_edges, bf_edges);
    assert_eq!(ug_sum.component_sizes, bf_sum.component_sizes);
    assert_eq!(kd_sum.component_sizes, bf_sum.component_sizes);
    assert!(kd_sum.query_stats.dist_sq_calls < bf_sum.query_stats.dist_sq_calls);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn dsu_find_out_of_bounds_panics() {
    let mut dsu = Dsu::new(3);
    dsu.find(3);
}

#[test]
#[should_panic(expected = "points.len()")]
fn contact_graph_mismatched_index_panics() {
    let small = [Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
    let big = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(2.0, 0.0, 0.0),
    ];
    let idx = BruteForce::build(&big);
    build_contact_graph(&small, &idx, 5.0);
}

#[test]
fn contact_graph_negative_and_nan_radius_do_no_work() {
    let pts = [Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
    let idx = BruteForce::build(&pts);
    for r in [-2.0, f32::NAN] {
        let (edges, sum) = build_contact_graph(&pts, &idx, r);
        assert!(edges.is_empty());
        assert_eq!(sum.num_components, 2);
        assert_eq!(sum.component_sizes, vec![1, 1]);
        assert_eq!(sum.query_stats, QueryStats::default());
    }
}
