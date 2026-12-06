//! Spatial indices for 3D radius-neighbor queries on protein atom coordinates.

pub mod bench;
pub mod brute;
pub mod datagen;
pub mod index;
pub mod point;

pub use brute::BruteForce;
pub use index::{QueryStats, SpatialIndex};
pub use point::Point3;
