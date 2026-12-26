//! Optional search-trace recording: which regions of an index a query touched.
//!
//! The trace exists to *show* the algorithmic work: the cells or leaves whose
//! atoms were distance-tested, and the subtrees a KD-tree skipped. It is not a
//! metric; `QueryStats` stays the single source of the work counters.
//!
//! Zero cost when off: each index has one private query body generic over
//! `T: Tracer`. `radius_query` instantiates it with `NoTrace`, whose cell type is
//! `()` and whose methods are empty and inlined, so that copy compiles to the
//! same code as before. `TracedQuery::radius_query_traced` instantiates it with
//! `SearchTrace`. Both run the same logic, so hits and counters are identical.

use crate::index::{QueryStats, SpatialIndex};
use crate::point::Point3;

/// Axis-aligned box with closed bounds `[lo, hi]` on every axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub lo: Point3,
    pub hi: Point3,
}

impl Aabb {
    pub const fn new(lo: Point3, hi: Point3) -> Self {
        Self { lo, hi }
    }

    /// Bounding box of `points`, or `None` if empty.
    pub fn try_of_points(points: impl IntoIterator<Item = Point3>) -> Option<Self> {
        let mut it = points.into_iter();
        let first = it.next()?;
        Some(it.fold(Self::new(first, first), |b, p| {
            Self::new(
                Point3::new(b.lo.x.min(p.x), b.lo.y.min(p.y), b.lo.z.min(p.z)),
                Point3::new(b.hi.x.max(p.x), b.hi.y.max(p.y), b.hi.z.max(p.z)),
            )
        }))
    }

    /// Bounding box of `points`; a degenerate box at the origin if empty.
    pub fn of_points(points: impl IntoIterator<Item = Point3>) -> Self {
        Self::try_of_points(points)
            .unwrap_or_else(|| Self::new(Point3::default(), Point3::default()))
    }

    /// Whether `p` lies in the box widened by `eps` on every side.
    pub fn contains(&self, p: Point3, eps: f32) -> bool {
        (self.lo.x - eps..=self.hi.x + eps).contains(&p.x)
            && (self.lo.y - eps..=self.hi.y + eps).contains(&p.y)
            && (self.lo.z - eps..=self.hi.z + eps).contains(&p.z)
    }

    /// Cuts the box with the plane `axis = v` into (lower, upper) halves. Both
    /// halves keep the plane (closed bounds), so points on it lie in both.
    pub fn split(&self, axis: usize, v: f32) -> (Self, Self) {
        debug_assert!(axis < 3, "axis must be 0, 1, or 2");
        let (mut lower, mut upper) = (*self, *self);
        match axis {
            0 => (lower.hi.x, upper.lo.x) = (v, v),
            1 => (lower.hi.y, upper.lo.y) = (v, v),
            _ => (lower.hi.z, upper.lo.z) = (v, v),
        }
        (lower, upper)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionKind {
    /// A grid cell or tree leaf whose atoms were distance-tested.
    Scanned,
    /// A KD-tree subtree skipped because its half-space is farther than r.
    Pruned,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub aabb: Aabb,
    pub kind: RegionKind,
    /// Tree depth of the node (root = 0); 0 for grid cells.
    pub depth: u32,
    /// Distance computations done inside this region (0 if pruned).
    pub tested: u64,
    /// Atoms inside this region that were within r (0 if pruned).
    pub hits: u64,
}

/// The recorded trace of one query. Every pruned subtree is stored (at most
/// one per visited internal node, so the trace is O(visited nodes) in size);
/// a viewer picks which depths to draw.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SearchTrace {
    pub regions: Vec<Region>,
}

impl SearchTrace {
    pub fn clear(&mut self) {
        self.regions.clear();
    }

    pub fn pruned(&self) -> impl Iterator<Item = &Region> + '_ {
        self.regions.iter().filter(|r| r.kind == RegionKind::Pruned)
    }

    pub fn num_pruned(&self) -> usize {
        self.pruned().count()
    }

    pub fn scanned(&self) -> impl Iterator<Item = &Region> + '_ {
        self.regions
            .iter()
            .filter(|r| r.kind == RegionKind::Scanned)
    }

    pub fn num_scanned(&self) -> usize {
        self.scanned().count()
    }
}

/// Recording hook used inside the private query bodies.
///
/// `Cell` is the geometry carried down a traversal: `Aabb` when tracing, `()`
/// otherwise, so the untraced path computes no boxes at all.
pub(crate) trait Tracer {
    type Cell: Copy;
    /// Box of a region; `f` runs only when tracing.
    fn cell(f: impl FnOnce() -> Aabb) -> Self::Cell;
    /// Cut by the plane `axis = v` into (lower, upper).
    fn split(cell: Self::Cell, axis: usize, v: f32) -> (Self::Cell, Self::Cell);
    fn scanned(&mut self, cell: Self::Cell, depth: u32, tested: u64, hits: u64);
    fn pruned(&mut self, cell: Self::Cell, depth: u32);
}

/// The tracer of the normal query path: records nothing.
pub(crate) struct NoTrace;

impl Tracer for NoTrace {
    type Cell = ();
    #[inline(always)]
    fn cell(_: impl FnOnce() -> Aabb) {}
    #[inline(always)]
    fn split(_: (), _: usize, _: f32) -> ((), ()) {
        ((), ())
    }
    #[inline(always)]
    fn scanned(&mut self, _: (), _: u32, _: u64, _: u64) {}
    #[inline(always)]
    fn pruned(&mut self, _: (), _: u32) {}
}

impl Tracer for SearchTrace {
    type Cell = Aabb;
    fn cell(f: impl FnOnce() -> Aabb) -> Aabb {
        f()
    }
    fn split(cell: Aabb, axis: usize, v: f32) -> (Aabb, Aabb) {
        cell.split(axis, v)
    }
    fn scanned(&mut self, aabb: Aabb, depth: u32, tested: u64, hits: u64) {
        self.regions.push(Region {
            aabb,
            kind: RegionKind::Scanned,
            depth,
            tested,
            hits,
        });
    }
    fn pruned(&mut self, aabb: Aabb, depth: u32) {
        self.regions.push(Region {
            aabb,
            kind: RegionKind::Pruned,
            depth,
            tested: 0,
            hits: 0,
        });
    }
}

/// A radius query that also records its search trace. A separate trait, so
/// `SpatialIndex` and its normal query path are unchanged.
pub trait TracedQuery: SpatialIndex {
    /// Same contract, result and counter updates as `radius_query`; in
    /// addition clears `trace` and fills it with the regions the query touched.
    fn radius_query_traced(
        &self,
        q: Point3,
        r: f32,
        out: &mut Vec<u32>,
        stats: &mut QueryStats,
        trace: &mut SearchTrace,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_keeps_plane_in_both_halves() {
        let b = Aabb::new(Point3::new(0.0, 0.0, 0.0), Point3::new(4.0, 2.0, 2.0));
        let (lo, hi) = b.split(0, 1.0);
        let on_plane = Point3::new(1.0, 1.0, 1.0);
        assert!(lo.contains(on_plane, 0.0) && hi.contains(on_plane, 0.0));
        assert!(!lo.contains(Point3::new(1.5, 1.0, 1.0), 0.0));
        assert_eq!(hi.hi, b.hi);
    }

    #[test]
    fn of_points_and_contains() {
        let b = Aabb::of_points([Point3::new(1.0, -2.0, 3.0), Point3::new(-1.0, 2.0, 0.0)]);
        assert_eq!(b.lo, Point3::new(-1.0, -2.0, 0.0));
        assert_eq!(b.hi, Point3::new(1.0, 2.0, 3.0));
        assert!(!b.contains(Point3::new(1.1, 0.0, 0.0), 0.0));
        assert!(b.contains(Point3::new(1.1, 0.0, 0.0), 0.2));
    }

    #[test]
    fn records_and_clears_regions() {
        let mut t = SearchTrace::default();
        let b = Aabb::of_points([Point3::default()]);
        Tracer::pruned(&mut t, b, 1);
        Tracer::pruned(&mut t, b, 7);
        Tracer::scanned(&mut t, b, 8, 3, 1);
        assert_eq!((t.num_pruned(), t.num_scanned()), (2, 1));
        t.clear();
        assert!(t.regions.is_empty());
    }
}
