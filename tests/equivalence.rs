//! Every index must return exactly the same neighbor set as an independent
//! oracle. The oracle is written here with its own arithmetic, so BruteForce
//! is checked too and not compared with itself.

use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{BruteForce, Point3, QueryStats, SpatialIndex, UniformGrid};

fn uniform(n: usize, rng: &mut Rng) -> Vec<Point3> {
    (0..n).map(|_| rng.point(0.0, 60.0)).collect()
}

fn clustered(n: usize, rng: &mut Rng) -> Vec<Point3> {
    let centers: Vec<Point3> = (0..5).map(|_| rng.point(0.0, 100.0)).collect();
    (0..n)
        .map(|i| {
            let c = centers[i % centers.len()];
            let d = rng.point(-3.0, 3.0);
            Point3::new(c.x + d.x, c.y + d.y, c.z + d.z)
        })
        .collect()
}

fn duplicate_heavy(n: usize, rng: &mut Rng) -> Vec<Point3> {
    let base: Vec<Point3> = (0..8).map(|_| rng.point(0.0, 20.0)).collect();
    (0..n)
        .map(|i| base[(rng.next_u64() as usize + i) % base.len()])
        .collect()
}

fn oracle(points: &[Point3], q: Point3, r: f32) -> Vec<u32> {
    if r.is_nan() || r < 0.0 {
        return Vec::new();
    }
    let r_sq = r * r;
    let mut v = Vec::new();
    for (i, p) in points.iter().enumerate() {
        let (dx, dy, dz) = (p.x - q.x, p.y - q.y, p.z - q.z);
        if dx * dx + dy * dy + dz * dz <= r_sq {
            v.push(i as u32);
        }
    }
    v
}

fn check_equivalent<I: SpatialIndex>(
    build: &dyn Fn(&[Point3]) -> I,
    points: &[Point3],
    queries: &[Point3],
    radii: &[f32],
) {
    let idx = build(points);
    let mut out = Vec::new();
    for &q in queries {
        for &r in radii {
            let mut stats = QueryStats::default();
            idx.radius_query(q, r, &mut out, &mut stats);
            assert_eq!(out, oracle(points, q, r), "q={q:?} r={r}");
        }
    }
}

fn run_suite<I: SpatialIndex>(build: &dyn Fn(&[Point3]) -> I) {
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
    let radii = [0.0, 0.01, 1.0, 4.0, 6.5, 10.0, 1000.0];
    let sets = [
        uniform(300, &mut rng),
        clustered(300, &mut rng),
        duplicate_heavy(100, &mut rng),
        Vec::new(),
    ];
    for points in &sets {
        // Queries: dataset points, random points inside, and points far outside.
        let mut queries: Vec<Point3> = points.iter().step_by(7).copied().collect();
        queries.extend((0..10).map(|_| rng.point(0.0, 100.0)));
        queries.push(Point3::new(1e4, -1e4, 1e4));
        check_equivalent(build, points, &queries, &radii);
    }
}

#[test]
fn brute_force_matches_oracle() {
    run_suite(&BruteForce::build);
}

#[test]
fn grid_default_cell_size_matches_oracle() {
    run_suite(&UniformGrid::build);
}

#[test]
fn grid_matches_oracle_for_cell_sizes_around_r() {
    let mut rng = Rng::new(42);
    let sets = [
        uniform(400, &mut rng),
        clustered(400, &mut rng),
        duplicate_heavy(100, &mut rng),
    ];
    for points in &sets {
        // Inside the box (dataset points and random points) and outside it.
        let mut queries: Vec<Point3> = points.iter().step_by(11).copied().collect();
        queries.extend((0..10).map(|_| rng.point(0.0, 100.0)));
        queries.extend((0..5).map(|_| rng.point(-80.0, 200.0)));
        queries.push(Point3::new(1e4, -1e4, 1e4));
        for r in [1.0f32, 4.0, 6.5] {
            for cs in [r / 2.0, r, 2.0 * r] {
                let build = |p: &[Point3]| UniformGrid::with_cell_size(p, cs);
                check_equivalent(&build, points, &queries, &[r]);
            }
        }
    }
}

#[test]
fn grid_boundaries_and_exact_distance_r_are_included() {
    // Integer lattice with cell edge 1: every atom sits exactly on a cell
    // corner, and axis neighbors are at distance exactly r = 1.
    let mut points = Vec::new();
    for z in 0..5 {
        for y in 0..5 {
            for x in 0..5 {
                points.push(Point3::new(x as f32, y as f32, z as f32));
            }
        }
    }
    let grid = UniformGrid::with_cell_size(&points, 1.0);
    let center = Point3::new(2.0, 2.0, 2.0);
    let (mut out, mut stats) = (Vec::new(), QueryStats::default());
    grid.radius_query(center, 1.0, &mut out, &mut stats);
    // The center plus its six axis neighbors, all on cell boundaries.
    assert_eq!(out, oracle(&points, center, 1.0));
    assert_eq!(out.len(), 7);
    // 3-4-5 triangle: exactly r = 5 away, in the cell right of a boundary.
    let two = [Point3::new(3.0, 4.0, 0.0), Point3::default()];
    let g = UniformGrid::with_cell_size(&two, 1.0);
    g.radius_query(Point3::default(), 5.0, &mut out, &mut stats);
    assert_eq!(out, vec![0, 1]);
    // And all lattice points, queried from every lattice point, match.
    check_equivalent(
        &|p: &[Point3]| UniformGrid::with_cell_size(p, 1.0),
        &points,
        &points,
        &[0.0, 1.0, 2.0, 5.0],
    );
}

#[test]
fn grid_empty_and_single_atom() {
    let (mut out, mut stats) = (vec![7], QueryStats::default());
    let empty = UniformGrid::build(&[]);
    empty.radius_query(Point3::default(), 10.0, &mut out, &mut stats);
    assert!(out.is_empty());
    assert_eq!(stats, QueryStats::default());

    let p = Point3::new(-3.0, 2.0, 100.0);
    let one = UniformGrid::build(&[p]);
    one.radius_query(p, 0.0, &mut out, &mut stats);
    assert_eq!(out, vec![0]);
    one.radius_query(Point3::new(0.0, 0.0, 0.0), 1.0, &mut out, &mut stats);
    assert!(out.is_empty());
    for r in [-1.0, f32::NAN] {
        one.radius_query(p, r, &mut out, &mut stats);
        assert!(out.is_empty());
    }
}

#[test]
fn grid_cell_count_is_capped_and_still_correct() {
    // Cell edge 0.01 over a 100 A box would need 1e12 cells.
    let mut rng = Rng::new(7);
    let points = uniform(200, &mut rng);
    let grid = UniformGrid::with_cell_size(&points, 0.01);
    assert!(grid.num_cells() <= 4 * 1024 * 1024);
    assert!(grid.cell_size() > 0.01);
    assert_eq!(
        grid.memory_bytes(),
        (grid.num_cells() + 1 + points.len()) * 4
    );
    let queries: Vec<Point3> = points.iter().step_by(9).copied().collect();
    check_equivalent(
        &|p: &[Point3]| UniformGrid::with_cell_size(p, 0.01),
        &points,
        &queries,
        &[1.0, 5.0],
    );
}

#[test]
fn grid_pruning_saves_work() {
    let mut rng = Rng::new(2024);
    let points = uniform(20_000, &mut rng);
    let (r, cs) = (4.0, 4.0);
    let grid = UniformGrid::with_cell_size(&points, cs);
    let brute = BruteForce::build(&points);
    let queries: Vec<Point3> = points.iter().step_by(200).copied().collect();
    let (mut out, mut pruned, mut unpruned, mut base) = (
        Vec::new(),
        QueryStats::default(),
        QueryStats::default(),
        QueryStats::default(),
    );
    for &q in &queries {
        grid.radius_query(q, r, &mut out, &mut pruned);
        let hits = out.clone();
        grid.radius_query_unpruned(q, r, &mut out, &mut unpruned);
        assert_eq!(out, hits);
        brute.radius_query(q, r, &mut out, &mut base);
        assert_eq!(out, hits);
    }
    assert!(pruned.dist_sq_calls <= unpruned.dist_sq_calls);
    assert!(pruned.nodes_or_cells_visited <= unpruned.nodes_or_cells_visited);
    assert!(pruned.dist_sq_calls < base.dist_sq_calls);
    // Not just "less": the grid must do a small fraction of the brute work.
    assert!(pruned.dist_sq_calls * 10 < base.dist_sq_calls);
}
