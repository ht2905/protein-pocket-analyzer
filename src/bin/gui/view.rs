//! Pure view math for the GUI: orthographic projection and screen picking.
//!
//! Nothing here touches an index or `QueryStats`; it is display work only.

use eframe::egui::{Pos2, Rect, pos2};
use protein_pocket_analyzer::{Aabb, Point3};

/// Axis-aligned bounding box `(min, max)` of the points, or `None` if empty.
pub fn bounding_box(points: impl IntoIterator<Item = Point3>) -> Option<(Point3, Point3)> {
    Aabb::try_of_points(points).map(|b| (b.lo, b.hi))
}

/// Orbit camera with an orthographic projection.
///
/// A point is shifted so that `center` is the origin, rotated by `yaw` about the
/// y axis and then by `pitch` about the x axis, and the rotated (x, y) is scaled
/// to pixels. Orthographic: depth does not change the size; it is only returned
/// so the caller can draw back to front.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    /// Multiplies the fitted scale; 1.0 shows the whole bounding sphere.
    pub zoom: f32,
    pub center: Point3,
    /// Radius of the sphere that must fit in the view (half the box diagonal).
    pub radius: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
            center: Point3::default(),
            radius: 1.0,
        }
    }
}

impl Camera {
    /// Camera centered on the bounding box, zoom 1, no rotation.
    pub fn fit(lo: Point3, hi: Point3) -> Self {
        let center = Point3::new(
            0.5 * (lo.x + hi.x),
            0.5 * (lo.y + hi.y),
            0.5 * (lo.z + hi.z),
        );
        let (dx, dy, dz) = (hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
        let radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
        Self {
            center,
            radius: radius.max(1e-3),
            ..Self::default()
        }
    }

    /// Pixels per Angstrom in `rect`.
    pub fn scale(&self, rect: Rect) -> f32 {
        0.5 * rect.width().min(rect.height()) / self.radius * self.zoom
    }

    /// Screen position and depth of `p`. Larger depth means nearer the viewer.
    pub fn project(&self, p: Point3, rect: Rect) -> (Pos2, f32) {
        let (dx, dy, dz) = (
            p.x - self.center.x,
            p.y - self.center.y,
            p.z - self.center.z,
        );
        let (sy, cy) = self.yaw.sin_cos();
        let x1 = cy * dx + sy * dz;
        let z1 = -sy * dx + cy * dz;
        let (sp, cp) = self.pitch.sin_cos();
        let y2 = cp * dy - sp * z1;
        let z2 = sp * dy + cp * z1;
        let s = self.scale(rect);
        let c = rect.center();
        // Screen y grows downwards, so world +y is flipped.
        (pos2(c.x + x1 * s, c.y - y2 * s), z2)
    }

    /// World point under screen position `pos`, on the plane through `center`
    /// perpendicular to the view direction. Inverse of `project` at depth 0: a
    /// click fixes only two coordinates, the plane supplies the third.
    pub fn unproject(&self, pos: Pos2, rect: Rect) -> Point3 {
        let s = self.scale(rect);
        let c = rect.center();
        // Rotated coordinates (x1, y2, z2 = 0), then undo pitch, then yaw.
        let x1 = (pos.x - c.x) / s;
        let y2 = (c.y - pos.y) / s;
        let (sp, cp) = self.pitch.sin_cos();
        let dy = cp * y2;
        let z1 = -sp * y2;
        let (sy, cy) = self.yaw.sin_cos();
        Point3::new(
            self.center.x + cy * x1 - sy * z1,
            self.center.y + dy,
            self.center.z + sy * x1 + cy * z1,
        )
    }

    /// Mouse drag in pixels -> rotation. Pitch is clamped so the view never flips.
    pub fn rotate(&mut self, drag_x: f32, drag_y: f32) {
        const RAD_PER_PX: f32 = 0.01;
        self.yaw += drag_x * RAD_PER_PX;
        self.pitch = (self.pitch + drag_y * RAD_PER_PX).clamp(-1.5, 1.5);
    }

    /// Scroll in pixels -> zoom factor, clamped to a sane range.
    pub fn zoom_by(&mut self, scroll_y: f32) {
        self.zoom = (self.zoom * (scroll_y * 0.002).exp()).clamp(0.1, 50.0);
    }
}

/// Atom whose projected position is nearest to `click`, if within `max_px`.
/// Linear scan, O(n): picking is a UI step, not part of the measured work.
/// Ties go to the first entry.
pub fn pick_nearest(
    projected: impl IntoIterator<Item = (u32, Pos2)>,
    click: Pos2,
    max_px: f32,
) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for (id, p) in projected {
        let d = p.distance_sq(click);
        if d <= max_px * max_px && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((id, d));
        }
    }
    best.map(|(id, _)| id)
}

/// Depth mapped to 0..1 (1 = nearest), for shading. `depth` is in Å along the
/// view axis relative to the camera center, so +/- `radius` spans the structure.
pub fn depth_t(depth: f32, radius: f32) -> f32 {
    (0.5 + 0.5 * depth / radius.max(1e-3)).clamp(0.0, 1.0)
}

/// Whether `depth` lies in the slab of total `thickness` centered on the query's
/// depth (inclusive boundary).
pub fn in_slab(depth: f32, query_depth: f32, thickness: f32) -> bool {
    (depth - query_depth).abs() <= 0.5 * thickness
}

/// Above this many live atoms, context (non-hit) atoms are subsampled.
pub const DRAW_BUDGET: usize = 50_000;

/// Deterministic pseudo-random subsample: keeps about `budget / live` of the ids.
/// The id is hashed (Fibonacci hashing, a multiplicative hash with 2^32 / phi),
/// so the kept set is spread over the structure and is the same on every frame
/// (no flicker). Keeps everything when `live <= budget`.
pub fn keep_in_sample(id: u32, live: usize, budget: usize) -> bool {
    if live <= budget {
        return true;
    }
    let h = id.wrapping_mul(0x9E37_79B9) as u64;
    // Keep if h / 2^32 < budget / live.
    h * (live as u64) < (budget as u64) << 32
}

/// The 12 edges of `b` projected to the screen, for wireframe boxes. Corner
/// `i` takes `hi` on axis a where bit a of `i` is set; an edge joins corners
/// that differ in exactly one bit.
pub fn box_edges(b: &Aabb, cam: &Camera, rect: Rect) -> [(Pos2, Pos2); 12] {
    let corner = |i: usize| {
        let pick = |bit: usize, lo: f32, hi: f32| if i & bit != 0 { hi } else { lo };
        let p = Point3::new(
            pick(1, b.lo.x, b.hi.x),
            pick(2, b.lo.y, b.hi.y),
            pick(4, b.lo.z, b.hi.z),
        );
        cam.project(p, rect).0
    };
    let c: [Pos2; 8] = std::array::from_fn(corner);
    let mut edges = [(Pos2::ZERO, Pos2::ZERO); 12];
    let mut k = 0;
    for i in 0..8 {
        for bit in [1, 2, 4] {
            if i & bit == 0 {
                edges[k] = (c[i], c[i | bit]);
                k += 1;
            }
        }
    }
    edges
}

/// Convex hull of `pts` in counter-clockwise screen order (Andrew's monotone
/// chain, O(m log m)); used to fill a projected box, whose outline is the hull
/// of its 8 projected corners.
pub fn convex_hull(pts: &[Pos2]) -> Vec<Pos2> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: Pos2, a: Pos2, b: Pos2| (a - o).x * (b - o).y - (a - o).y * (b - o).x;
    let mut hull: Vec<Pos2> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &Pos2>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for &q in iter {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0
            {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop(); // the last point starts the other chain
    }
    hull
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_of_square_with_inner_points() {
        let pts = [
            pos2(0.0, 0.0),
            pos2(2.0, 0.0),
            pos2(1.0, 1.0),
            pos2(2.0, 2.0),
            pos2(0.0, 2.0),
            pos2(0.5, 1.5),
            pos2(2.0, 2.0),
        ];
        let h = convex_hull(&pts);
        assert_eq!(h.len(), 4);
        for c in [
            pos2(0.0, 0.0),
            pos2(2.0, 0.0),
            pos2(2.0, 2.0),
            pos2(0.0, 2.0),
        ] {
            assert!(h.contains(&c));
        }
        assert_eq!(convex_hull(&[pos2(1.0, 1.0); 3]).len(), 1);
    }

    #[test]
    fn box_edges_front_view() {
        // Unrotated camera: x right, y up, z towards the viewer. A box seen
        // head-on projects onto its front square; every edge has length 0
        // (along z) or the side length in pixels.
        let r = Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 100.0));
        let cam = Camera {
            radius: 10.0,
            ..Camera::default()
        };
        let b = Aabb::new(Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 2.0, 2.0));
        let edges = box_edges(&b, &cam, r);
        let px = 2.0 * cam.scale(r);
        let mut zero = 0;
        for (a, c) in edges {
            let len = a.distance(c);
            assert!(len < 1e-3 || (len - px).abs() < 1e-3, "edge length {len}");
            zero += usize::from(len < 1e-3);
        }
        assert_eq!(zero, 4, "the 4 depth edges collapse to points");
        let (o, _) = cam.project(Point3::default(), r);
        assert!(edges.iter().any(|&(a, c)| a == o || c == o));
    }

    #[test]
    fn depth_t_clamps_and_is_monotone() {
        assert_eq!(depth_t(0.0, 10.0), 0.5);
        assert_eq!(depth_t(10.0, 10.0), 1.0);
        assert_eq!(depth_t(-10.0, 10.0), 0.0);
        assert_eq!(depth_t(99.0, 10.0), 1.0);
        assert_eq!(depth_t(-99.0, 10.0), 0.0);
        assert!(depth_t(2.0, 10.0) > depth_t(1.0, 10.0));
    }

    #[test]
    fn slab_boundary_is_inclusive() {
        assert!(in_slab(3.0, 0.0, 6.0));
        assert!(in_slab(-3.0, 0.0, 6.0));
        assert!(!in_slab(3.01, 0.0, 6.0));
        assert!(in_slab(12.0, 10.0, 4.0));
        assert!(!in_slab(7.9, 10.0, 4.0));
    }

    #[test]
    fn sample_keeps_all_under_budget() {
        assert!((0..1000).all(|id| keep_in_sample(id, 1000, 1000)));
        assert!((0..10).all(|id| keep_in_sample(id, 10, 50_000)));
    }

    #[test]
    fn sample_keeps_about_budget_over_live() {
        let live = 100_000;
        for budget in [10_000, 50_000, 90_000] {
            let kept = (0..live as u32)
                .filter(|&id| keep_in_sample(id, live, budget))
                .count();
            let err = (kept as f64 - budget as f64).abs() / budget as f64;
            assert!(err < 0.1, "budget {budget}: kept {kept}");
        }
    }

    fn rect() -> Rect {
        Rect::from_min_max(pos2(0.0, 0.0), pos2(200.0, 100.0))
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn bounding_box_of_points() {
        assert_eq!(bounding_box(Vec::new()), None);
        let pts = [Point3::new(1.0, -2.0, 3.0), Point3::new(-1.0, 4.0, 0.0)];
        let (lo, hi) = bounding_box(pts).unwrap();
        assert_eq!(lo, Point3::new(-1.0, -2.0, 0.0));
        assert_eq!(hi, Point3::new(1.0, 4.0, 3.0));
    }

    #[test]
    fn center_projects_to_rect_center() {
        let mut cam = Camera::fit(Point3::new(-2.0, 0.0, 1.0), Point3::new(4.0, 6.0, 3.0));
        cam.rotate(37.0, -12.0);
        let (p, depth) = cam.project(cam.center, rect());
        assert!(close(p.x, 100.0) && close(p.y, 50.0) && close(depth, 0.0));
    }

    #[test]
    fn unproject_inverts_project_on_the_center_plane() {
        let mut cam = Camera::fit(Point3::new(-12.0, 0.0, 1.0), Point3::new(14.0, 6.0, 33.0));
        for (drag_x, drag_y, zoom) in [(0.0, 0.0, 1.0), (37.0, -52.0, 0.7), (250.0, 140.0, 6.0)] {
            cam.rotate(drag_x, drag_y);
            cam.zoom = zoom;
            for click in [pos2(0.0, 0.0), pos2(13.0, 88.0), pos2(170.0, 20.0)] {
                let (back, depth) = cam.project(cam.unproject(click, rect()), rect());
                assert!(back.distance(click) < 1e-2, "{click:?} -> {back:?}");
                assert!(close(depth, 0.0), "off the plane by {depth}");
            }
        }
    }

    #[test]
    fn unproject_known_positions() {
        let mut cam = Camera::fit(Point3::new(-1.0, -1.0, 4.0), Point3::new(1.0, 1.0, 6.0));
        assert_eq!(cam.unproject(rect().center(), rect()), cam.center);
        // 10 px right and 20 px up, unrotated: +x and +y at the center's z.
        let s = cam.scale(rect());
        let click = pos2(110.0, 30.0);
        let p = cam.unproject(click, rect());
        assert!(close(p.x, 10.0 / s) && close(p.y, 20.0 / s) && close(p.z, 5.0));
        // Quarter yaw: screen right is world +z.
        cam.yaw = std::f32::consts::FRAC_PI_2;
        let p = cam.unproject(click, rect());
        assert!(close(p.x, 0.0) && close(p.y, 20.0 / s) && close(p.z, 5.0 + 10.0 / s));
    }

    #[test]
    fn fitted_sphere_fills_the_short_side() {
        // Box diagonal 2*sqrt(3) -> radius sqrt(3); a point at +radius on x
        // lands on the edge of the 100 px high rect (50 px from the center).
        let cam = Camera::fit(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0));
        let (p, _) = cam.project(Point3::new(3f32.sqrt(), 0.0, 0.0), rect());
        assert!(close(p.x, 150.0) && close(p.y, 50.0));
    }

    #[test]
    fn world_up_is_screen_up() {
        let cam = Camera::fit(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0));
        let (p, _) = cam.project(Point3::new(0.0, 1.0, 0.0), rect());
        assert!(p.y < 50.0);
    }

    #[test]
    fn pure_yaw_keeps_screen_y() {
        let mut cam = Camera::fit(Point3::new(-5.0, -5.0, -5.0), Point3::new(5.0, 5.0, 5.0));
        let p = Point3::new(1.0, 2.0, 3.0);
        let (before, _) = cam.project(p, rect());
        cam.rotate(80.0, 0.0);
        let (after, _) = cam.project(p, rect());
        assert!(close(before.y, after.y));
        assert!(!close(before.x, after.x));
    }

    #[test]
    fn quarter_yaw_turns_z_into_x() {
        let mut cam = Camera::fit(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0));
        cam.yaw = std::f32::consts::FRAC_PI_2;
        let s = cam.scale(rect());
        let (p, depth) = cam.project(Point3::new(0.0, 0.0, 1.0), rect());
        assert!(close(p.x, 100.0 + s) && close(depth, 0.0));
    }

    #[test]
    fn zoom_scales_distance_from_center() {
        let mut cam = Camera::fit(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0));
        let p = Point3::new(0.5, 0.25, 0.0);
        let (a, _) = cam.project(p, rect());
        cam.zoom = 2.0;
        let (b, _) = cam.project(p, rect());
        let c = rect().center();
        assert!(close(b.distance(c), 2.0 * a.distance(c)));
    }

    #[test]
    fn depth_orders_front_and_back() {
        let cam = Camera::fit(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0));
        let (_, near) = cam.project(Point3::new(0.0, 0.0, 1.0), rect());
        let (_, far) = cam.project(Point3::new(0.0, 0.0, -1.0), rect());
        assert!(near > far);
    }

    #[test]
    fn pitch_is_clamped_and_zoom_bounded() {
        let mut cam = Camera::default();
        cam.rotate(0.0, 10_000.0);
        assert!(cam.pitch <= 1.5);
        cam.zoom_by(1e6);
        assert!(cam.zoom <= 50.0);
        cam.zoom_by(-1e6);
        assert!(cam.zoom >= 0.1);
    }

    #[test]
    fn pick_returns_nearest_within_threshold() {
        let pts = [
            (7, pos2(10.0, 10.0)),
            (3, pos2(14.0, 10.0)),
            (9, pos2(50.0, 50.0)),
        ];
        assert_eq!(pick_nearest(pts, pos2(13.0, 10.0), 5.0), Some(3));
        assert_eq!(pick_nearest(pts, pos2(11.0, 10.0), 5.0), Some(7));
        assert_eq!(pick_nearest(pts, pos2(30.0, 30.0), 5.0), None);
        assert_eq!(pick_nearest([], pos2(0.0, 0.0), 5.0), None);
    }

    #[test]
    fn pick_tie_goes_to_first() {
        let pts = [(1, pos2(0.0, 0.0)), (2, pos2(2.0, 0.0))];
        assert_eq!(pick_nearest(pts, pos2(1.0, 0.0), 5.0), Some(1));
    }
}
