//! Every index must return exactly the same neighbor set as an independent
//! oracle. The oracle is written here with its own arithmetic, so BruteForce
//! is checked too and not compared with itself.

use protein_pocket_analyzer::{BruteForce, Point3, QueryStats, SpatialIndex};

/// Deterministic xorshift64 PRNG (no external dependency).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [lo, hi).
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + u * (hi - lo)
    }
    fn point(&mut self, lo: f32, hi: f32) -> Point3 {
        Point3::new(self.range(lo, hi), self.range(lo, hi), self.range(lo, hi))
    }
}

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

fn check_equivalent<I: SpatialIndex>(points: &[Point3], queries: &[Point3], radii: &[f32]) {
    let idx = I::build(points);
    let mut out = Vec::new();
    for &q in queries {
        for &r in radii {
            let mut stats = QueryStats::default();
            idx.radius_query(q, r, &mut out, &mut stats);
            assert_eq!(out, oracle(points, q, r), "q={q:?} r={r}");
        }
    }
}

fn run_suite<I: SpatialIndex>() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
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
        check_equivalent::<I>(points, &queries, &radii);
    }
}

#[test]
fn brute_force_matches_oracle() {
    run_suite::<BruteForce>();
}
