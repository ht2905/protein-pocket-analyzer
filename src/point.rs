//! 3D point type for atom coordinates (Angstroms).

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Point3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Point3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn coord(self, axis: u8) -> f32 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    pub fn assert_finite(self) {
        assert!(
            self.is_finite(),
            "point has non-finite coordinate: {self:?}"
        );
    }
}

/// Squared Euclidean distance. Pure and uncounted: index code must not call
/// this directly but go through `QueryStats::within`, so that every distance
/// computation is counted and compared identically.
///
/// Squared distances avoid the sqrt; comparing against r^2 is equivalent.
#[inline]
pub fn dist_sq(a: Point3, b: Point3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_triple() {
        let a = Point3::new(0.0, 0.0, 0.0);
        let b = Point3::new(3.0, 4.0, 0.0);
        assert_eq!(dist_sq(a, b), 25.0);
    }

    #[test]
    fn symmetric_and_zero_for_identical() {
        let a = Point3::new(1.5, -2.0, 7.25);
        let b = Point3::new(-4.0, 0.5, 3.0);
        assert_eq!(dist_sq(a, b), dist_sq(b, a));
        assert_eq!(dist_sq(a, a), 0.0);
    }

    #[test]
    fn new_and_default() {
        let p = Point3::new(1.0, 2.0, 3.0);
        assert_eq!((p.x, p.y, p.z), (1.0, 2.0, 3.0));
        assert_eq!(p.to_array(), [1.0, 2.0, 3.0]);
        assert_eq!((p.coord(0), p.coord(1), p.coord(2)), (1.0, 2.0, 3.0));
        assert!(p.is_finite());
        assert!(!Point3::new(f32::NAN, 0.0, 0.0).is_finite());
        assert!(!Point3::new(0.0, f32::INFINITY, 0.0).is_finite());
        assert_eq!(Point3::default(), Point3::new(0.0, 0.0, 0.0));
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn assert_finite_panics_on_nan() {
        Point3::new(0.0, 0.0, f32::NAN).assert_finite();
    }
}
