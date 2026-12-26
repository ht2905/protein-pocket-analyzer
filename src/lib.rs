//! Spatial indices for 3D radius-neighbor queries on protein atom coordinates.

pub mod brute;
pub mod contact_graph;
pub mod datagen;
pub mod dynamic_kdtree;
pub mod grid;
pub mod hashgrid;
pub mod index;
pub mod kdtree;
pub mod pdb;
pub mod point;
pub mod report;
pub mod trace;

pub use brute::BruteForce;
pub use contact_graph::{ContactGraphSummary, Dsu, build_contact_graph};
pub use dynamic_kdtree::{DEFAULT_REBUILD_RATIO, DynamicKdTree};
pub use grid::UniformGrid;
pub use hashgrid::{DynamicIndex, HashGrid};
pub use index::{QueryStats, SpatialIndex};
pub use kdtree::{KdTree, KdTreeConfig, SplitPolicy};
pub use pdb::{
    Atom, PdbError, PdbOptions, load_pdb, load_structure, load_structure_with, parse_mmcif,
    parse_mmcif_with, parse_pdb, parse_pdb_reader,
};
pub use point::Point3;
pub use trace::{Aabb, Region, RegionKind, SearchTrace, TracedQuery};
