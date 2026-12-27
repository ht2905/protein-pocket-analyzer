//! Seeded synthetic data for benchmarks (no dependencies).
//!
//! Points live in a cube whose side grows with N so that the atom density stays
//! constant (about that of a protein). With constant density a given radius
//! means the same expected neighbor count at every N, so differences between
//! indices come from the algorithm and not from a growing neighbor count.

use crate::point::{Point3, dist_sq};
use crate::trace::Aabb;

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

    /// Uniform in [lo, hi). Panics unless `lo` and `hi` are finite with `lo <= hi`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= hi,
            "Rng::range requires finite bounds with lo <= hi, got [{lo}, {hi})"
        );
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

/// Radius (Angstrom) of the dense ball of `extreme_cluster_points`.
pub const EXTREME_BALL_RADIUS: f32 = 4.0;
/// One point in this many is background, the other 90% lie in the ball.
pub const EXTREME_BACKGROUND_EVERY: usize = 10;

/// Center of the dense ball, which is the center of the bounding cube.
pub fn extreme_center(n: usize) -> Point3 {
    let c = 0.5 * box_side(n);
    Point3::new(c, c, c)
}

/// `n` points with extremely skewed density: 90% uniform in one ball of radius
/// `EXTREME_BALL_RADIUS` at the center, 10% uniform in the cube
/// `[0, box_side(n))^3`, the same extent as `uniform_points`.
///
/// The ball volume is fixed, so its density grows with n (about 336 atoms/A^3
/// at n = 1e5, 3000 times `DENSITY`). This is deliberately not physical: it is
/// the adversarial case for a grid, whose one global cell size cannot fit both
/// regions, while median splits adapt to the local density.
pub fn extreme_cluster_points(n: usize, rng: &mut Rng) -> Vec<Point3> {
    let side = box_side(n);
    let center = extreme_center(n);
    (1..=n)
        .map(|i| {
            if i % EXTREME_BACKGROUND_EVERY == 0 {
                rng.point(0.0, side)
            } else {
                random_in_ball(rng, center, EXTREME_BALL_RADIUS)
            }
        })
        .collect()
}

/// Blobs of `multi_density_points`: (sigma in Angstrom, percent of the points).
pub const MULTI_DENSITY_BLOBS: [(f32, usize); 5] =
    [(1.0, 5), (3.0, 10), (8.0, 20), (20.0, 25), (40.0, 35)];

/// `n` points whose local density varies over orders of magnitude: five
/// Gaussian blobs (`MULTI_DENSITY_BLOBS`) around random centers in the cube
/// `[0, box_side(n))^3`, and the remaining 5% uniform in the bounding box of the
/// blobs. Blobs may overlap and reach beyond the cube.
///
/// Peak blob density is `count / (sigma sqrt(2 pi))^3`: at n = 1e5 about 320
/// atoms/A^3 for sigma 1 and 0.035 for sigma 40.
pub fn multi_density_points(n: usize, rng: &mut Rng) -> Vec<Point3> {
    let side = box_side(n);
    let mut pts = Vec::with_capacity(n);
    for (sigma, percent) in MULTI_DENSITY_BLOBS {
        let c = rng.point(0.0, side);
        for _ in 0..n * percent / 100 {
            pts.push(Point3::new(
                c.x + sigma * rng.normal(),
                c.y + sigma * rng.normal(),
                c.z + sigma * rng.normal(),
            ));
        }
    }
    // A handful of points may leave every blob empty; then fall back to the cube.
    let bounds = Aabb::try_of_points(pts.iter().copied())
        .unwrap_or_else(|| Aabb::new(Point3::default(), Point3::new(side, side, side)));
    while pts.len() < n {
        pts.push(uniform_in(&bounds, rng));
    }
    pts
}

/// Uniform random point in the ball of radius `r` around `q` (rejection
/// sampling from the cube; expected 6/pi ~ 1.9 tries).
pub fn random_in_ball(rng: &mut Rng, q: Point3, r: f32) -> Point3 {
    let r = r.max(0.0);
    loop {
        let (x, y, z) = (
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        if x * x + y * y + z * z <= 1.0 {
            return Point3::new(q.x + x * r, q.y + y * r, q.z + z * r);
        }
    }
}

fn uniform_in(aabb: &Aabb, rng: &mut Rng) -> Point3 {
    let (lo, hi) = (aabb.lo, aabb.hi);
    Point3::new(
        rng.range(lo.x, hi.x),
        rng.range(lo.y, hi.y),
        rng.range(lo.z, hi.z),
    )
}

/// A random element of the non-empty `points`, moved by up to `QUERY_JITTER`
/// along each axis.
fn jittered_pick(points: &[Point3], rng: &mut Rng) -> Point3 {
    let p = points[rng.next_u64() as usize % points.len()];
    let j = rng.point(-QUERY_JITTER, QUERY_JITTER);
    Point3::new(p.x + j.x, p.y + j.y, p.z + j.z)
}

/// `count` query points uniform in the bounding box of `points`.
/// Empty `points` gives origin queries.
pub fn background_queries(points: &[Point3], count: usize, rng: &mut Rng) -> Vec<Point3> {
    let aabb = Aabb::of_points(points.iter().copied());
    (0..count).map(|_| uniform_in(&aabb, rng)).collect()
}

/// `count` jittered copies of random members of `points` that lie in the ball
/// (`center`, `radius`). Panics if the ball holds no point.
pub fn cluster_queries(
    points: &[Point3],
    center: Point3,
    radius: f32,
    count: usize,
    rng: &mut Rng,
) -> Vec<Point3> {
    let inside: Vec<Point3> = points
        .iter()
        .copied()
        .filter(|&p| dist_sq(p, center) <= radius * radius)
        .collect();
    assert!(!inside.is_empty(), "no dataset point inside the ball");
    (0..count).map(|_| jittered_pick(&inside, rng)).collect()
}

/// `count` jittered copies of random members of the non-empty `points`. Atoms
/// are drawn uniformly, so a region is queried in proportion to its population.
pub fn atom_queries(points: &[Point3], count: usize, rng: &mut Rng) -> Vec<Point3> {
    (0..count).map(|_| jittered_pick(points, rng)).collect()
}

/// `count` query points: alternately uniform in the bounding box of `points`
/// and a dataset point with small jitter. The second kind keeps queries inside
/// dense regions of clustered data, where empty-space queries would understate
/// the work. Empty `points` gives origin queries.
pub fn random_queries(points: &[Point3], count: usize, rng: &mut Rng) -> Vec<Point3> {
    let Some(aabb) = Aabb::try_of_points(points.iter().copied()) else {
        return vec![Point3::default(); count];
    };
    (0..count)
        .map(|i| {
            if i % 2 == 0 {
                uniform_in(&aabb, rng)
            } else {
                jittered_pick(points, rng)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_is_deterministic_with_the_intended_split() {
        let n = 20_000;
        let pts = extreme_cluster_points(n, &mut Rng::new(5));
        assert_eq!(pts, extreme_cluster_points(n, &mut Rng::new(5)));
        assert_ne!(pts, extreme_cluster_points(n, &mut Rng::new(6)));
        assert_eq!(pts.len(), n);

        // Exactly 90% are drawn in the ball. The epsilon absorbs f32 rounding;
        // about 0.1% of the background falls into the ball by chance.
        let r = EXTREME_BALL_RADIUS + 1e-3;
        let c = extreme_center(n);
        let inside = pts.iter().filter(|&&p| dist_sq(p, c) <= r * r).count();
        assert!((18_000..18_020).contains(&inside), "{inside}");

        // The background spans the same cube as the uniform dataset.
        let side = box_side(n);
        let b = Aabb::of_points(pts.iter().copied());
        for (lo, hi) in b.lo.to_array().into_iter().zip(b.hi.to_array()) {
            assert!(lo >= 0.0 && lo < 0.02 * side, "{lo}");
            assert!(hi <= side && hi > 0.98 * side, "{hi}");
        }
    }

    #[test]
    fn multi_density_is_deterministic_with_the_intended_blobs() {
        let n = 20_000;
        let pts = multi_density_points(n, &mut Rng::new(5));
        assert_eq!(pts, multi_density_points(n, &mut Rng::new(5)));
        assert_ne!(pts, multi_density_points(n, &mut Rng::new(6)));
        for n in [0, 1, 19, 137] {
            assert_eq!(multi_density_points(n, &mut Rng::new(5)).len(), n);
        }
        assert_eq!(pts.len(), n);

        // Blobs are stored one after the other; check each one's spread.
        let mut start = 0;
        for (sigma, percent) in MULTI_DENSITY_BLOBS {
            let blob = &pts[start..start + n * percent / 100];
            let m = blob.len() as f32;
            let mean = blob.iter().map(|p| p.x).sum::<f32>() / m;
            let var = blob.iter().map(|p| (p.x - mean).powi(2)).sum::<f32>() / m;
            assert!((var.sqrt() / sigma - 1.0).abs() < 0.1, "sigma {sigma}");
            start += blob.len();
        }
        assert_eq!(n - start, n / 20, "background share");
        let b = Aabb::of_points(pts[..start].iter().copied());
        assert!(pts[start..].iter().all(|&p| b.contains(p, 0.0)));
    }

    #[test]
    fn extreme_query_sets_target_their_region() {
        let n = 20_000;
        let mut rng = Rng::new(9);
        let pts = extreme_cluster_points(n, &mut rng);
        let c = extreme_center(n);
        let reach = EXTREME_BALL_RADIUS + 3f32.sqrt() * QUERY_JITTER + 1e-3;
        let near = |q: &&Point3| dist_sq(**q, c) <= reach * reach;
        let cluster = cluster_queries(&pts, c, EXTREME_BALL_RADIUS, 200, &mut rng);
        assert_eq!(cluster.iter().filter(near).count(), 200);
        let background = background_queries(&pts, 200, &mut rng);
        assert!(background.iter().filter(near).count() < 10);
        assert_eq!(background_queries(&[], 1, &mut rng), [Point3::default()]);
    }
}
