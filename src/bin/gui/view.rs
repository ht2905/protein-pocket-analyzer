//! Pure view math for the GUI: orthographic projection and screen picking.
//!
//! Nothing here touches an index or `QueryStats`; it is display work only.

use eframe::egui::{Pos2, Rect, pos2};
use protein_pocket_analyzer::Point3;

/// Axis-aligned bounding box `(min, max)` of the points, or `None` if empty.
pub fn bounding_box(points: impl IntoIterator<Item = Point3>) -> Option<(Point3, Point3)> {
    let mut it = points.into_iter();
    let first = it.next()?;
    let (mut lo, mut hi) = (first, first);
    for p in it {
        lo = Point3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Point3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    Some((lo, hi))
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
pub fn pick_nearest(projected: &[(u32, Pos2)], click: Pos2, max_px: f32) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for &(id, p) in projected {
        let d = p.distance_sq(click);
        if d <= max_px * max_px && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((id, d));
        }
    }
    best.map(|(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(pick_nearest(&pts, pos2(13.0, 10.0), 5.0), Some(3));
        assert_eq!(pick_nearest(&pts, pos2(11.0, 10.0), 5.0), Some(7));
        assert_eq!(pick_nearest(&pts, pos2(30.0, 30.0), 5.0), None);
        assert_eq!(pick_nearest(&[], pos2(0.0, 0.0), 5.0), None);
    }

    #[test]
    fn pick_tie_goes_to_first() {
        let pts = [(1, pos2(0.0, 0.0)), (2, pos2(2.0, 0.0))];
        assert_eq!(pick_nearest(&pts, pos2(1.0, 0.0), 5.0), Some(1));
    }
}
