//! Seeded synthetic data for benchmarks (no dependencies).
//!
//! Points live in a cube whose side grows with N so that the atom density stays
//! constant (about that of a protein). With constant density a given radius
//! means the same expected neighbor count at every N, so differences between
//! indices come from the algorithm and not from a growing neighbor count.

use crate::point::Point3;

/// Atoms per cubic Angstrom, roughly protein density.
pub const DENSITY: f32 = 0.1;
/// Standard deviation of a cluster in Angstrom.
const CLUSTER_SIGMA: f32 = 3.0;
/// Jitter half-width (Angstrom) for queries derived from dataset points.
const QUERY_JITTER: f32 = 1.0;

/// Deterministic xorshift64 PRNG.
pub struct Rng(u64);

impl Rng {
    /// Seed 0 would be a fixed point of xorshift, so it is remapped.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + u * (hi - lo)
    }

    /// Standard normal via Box-Muller.
    pub fn normal(&mut self) -> f32 {
        let u1 = 1.0 - self.range(0.0, 1.0); // (0, 1], avoids ln(0)
        let u2 = self.range(0.0, 1.0);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Point with each coordinate uniform in [lo, hi).
    pub fn point(&mut self, lo: f32, hi: f32) -> Point3 {
        Point3::new(self.range(lo, hi), self.range(lo, hi), self.range(lo, hi))
    }
}

/// Side length of the cube holding `n` atoms at `DENSITY`.
pub fn box_side(n: usize) -> f32 {
    (n as f32 / DENSITY).cbrt()
}

/// `n` points uniform in the cube `[0, box_side(n))^3`.
pub fn uniform_points(n: usize, rng: &mut Rng) -> Vec<Point3> {
    let side = box_side(n);
    (0..n).map(|_| rng.point(0.0, side)).collect()
}

/// `n` points in Gaussian blobs (sigma 3 A) around `num_clusters` random
/// centers inside the same cube. Local density is far above `DENSITY`, so the
/// same radius yields many more neighbors than for uniform data.
pub fn clustered_points(n: usize, num_clusters: usize, rng: &mut Rng) -> Vec<Point3> {
    let side = box_side(n);
    let centers: Vec<Point3> = (0..num_clusters.max(1))
        .map(|_| rng.point(0.0, side))
        .collect();
    (0..n)
        .map(|i| {
            let c = centers[i % centers.len()];
            Point3::new(
                c.x + CLUSTER_SIGMA * rng.normal(),
                c.y + CLUSTER_SIGMA * rng.normal(),
                c.z + CLUSTER_SIGMA * rng.normal(),
            )
        })
        .collect()
}

/// Aspect ratio of the synthetic elongated needle dataset (`100:1:1`).
const NEEDLE_ASPECT: f32 = 100.0;

/// `n` points uniform in an elongated `100:1:1` rod at `DENSITY`.
/// Strong anisotropy exercises `SplitPolicy::LongestSpread` vs `Cyclic`.
pub fn needle_points(n: usize, rng: &mut Rng) -> Vec<Point3> {
    if n == 0 {
        return Vec::new();
    }
    let width = ((n as f32 / DENSITY) / NEEDLE_ASPECT).cbrt();
    let length = NEEDLE_ASPECT * width;
    (0..n)
        .map(|_| {
            Point3::new(
                rng.range(0.0, length),
                rng.range(0.0, width),
                rng.range(0.0, width),
            )
        })
        .collect()
}

/// `count` query points: alternately uniform in the bounding box of `points`
/// and a dataset point with small jitter. The second kind keeps queries inside
/// dense regions of clustered data, where empty-space queries would understate
/// the work. Empty `points` gives origin queries.
pub fn random_queries(points: &[Point3], count: usize, rng: &mut Rng) -> Vec<Point3> {
    if points.is_empty() {
        return vec![Point3::default(); count];
    }
    let (mut lo, mut hi) = (points[0], points[0]);
    for p in points {
        lo = Point3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Point3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    (0..count)
        .map(|i| {
            if i % 2 == 0 {
                Point3::new(
                    rng.range(lo.x, hi.x),
                    rng.range(lo.y, hi.y),
                    rng.range(lo.z, hi.z),
                )
            } else {
                let p = points[rng.next_u64() as usize % points.len()];
                let j = rng.point(-QUERY_JITTER, QUERY_JITTER);
                Point3::new(p.x + j.x, p.y + j.y, p.z + j.z)
            }
        })
        .collect()
}

/// `count` radii uniform in [lo, hi).
pub fn random_radii(count: usize, lo: f32, hi: f32, rng: &mut Rng) -> Vec<f32> {
    (0..count).map(|_| rng.range(lo, hi)).collect()
}
