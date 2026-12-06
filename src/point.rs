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
}

/// Squared Euclidean distance. Pure and uncounted: index code must not call
/// this directly but go through `QueryStats::within`, so that every distance
/// computation is counted and compared identically.
///
/// Squared distances avoid the sqrt; comparing against r^2 is equivalent.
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
        assert_eq!(Point3::default(), Point3::new(0.0, 0.0, 0.0));
    }
}
