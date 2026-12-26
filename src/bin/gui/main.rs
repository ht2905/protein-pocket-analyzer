//! Interactive demo: load a structure, run radius/k-NN queries on any index,
//! view hits in a rotatable orthographic projection, compare all indexes, and
//! insert/delete atoms in the dynamic indexes.
//!
//! cargo run --release --bin gui
//!
//! Index work runs only in action handlers (see `engine`). The paint loop only
//! projects and draws; projections are cached until the camera, the view rect,
//! or the atom set changes.

mod canvas;
mod engine;
mod panels;
mod view;

use std::collections::HashSet;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Pos2, Rect};
use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{KdTreeConfig, Point3, SplitPolicy, load_structure, pdb};

use engine::{
    CompareRow, Engine, HitDiff, IndexKind, LigandPocket, Params, QueryMode, RunResult,
    SyntheticKind, TraceRun, diff_sorted, ligand_pockets, random_in_ball, synthetic_points,
};
use view::{Camera, bounding_box};

pub(crate) const DATA_DIR: &str = "data/raw";
/// Loaded at startup if present (paths are relative to the repository root).
const DEFAULT_FILE: &str = "1HSG.pdb";
/// The query re-runs once the radius slider has been still for this long.
const RADIUS_DEBOUNCE: Duration = Duration::from_millis(150);
const RADIUS_DEBOUNCE_LARGE: Duration = Duration::from_millis(400);
const LARGE_STRUCTURE_ATOMS: usize = 50_000;
pub(crate) const DIFF_RED: Color32 = Color32::from_rgb(255, 40, 40);
/// Default tree levels of pruned subtrees drawn from the shallowest prune.
const PRUNED_LEVELS: u32 = 3;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_maximized(true)
            .with_title("Protein Pocket Geometry Analyzer"),
        ..Default::default()
    };
    eframe::run_native(
        "Protein Pocket Geometry Analyzer",
        options,
        Box::new(|_cc| Ok(Box::new(App::new()))),
    )
}

/// What was loaded, for the info line.
pub(crate) struct Loaded {
    pub(crate) name: String,
    pub(crate) atoms: usize,
    pub(crate) lo: Point3,
    pub(crate) hi: Point3,
    pub(crate) load_time: Duration,
}

/// Cached projection of the live atoms, sorted far to near.
#[derive(Default)]
pub(crate) struct Projection {
    pub(crate) key: Option<(Camera, Rect, u64)>,
    pub(crate) atoms: Vec<(u32, Pos2, f32)>,
    /// `(id, pos)` for picking.
    pub(crate) pick: Vec<(u32, Pos2)>,
}

pub(crate) struct App {
    pub(crate) path: String,
    pub(crate) data_files: Vec<String>,
    pub(crate) status: Result<String, String>,
    pub(crate) loaded: Option<Loaded>,
    /// Original atom positions of the loaded structure/cloud, for "Reset edits".
    pub(crate) base_points: Vec<Point3>,
    /// Non-standard residue centroids detected in the loaded PDB/mmCIF file.
    pub(crate) ligands: Vec<LigandPocket>,
    pub(crate) selected_ligand: Option<usize>,
    pub(crate) synthetic_kind: SyntheticKind,
    pub(crate) synthetic_n: usize,
    pub(crate) engine: Option<Engine>,

    pub(crate) query_mode: QueryMode,
    pub(crate) kind: IndexKind,
    pub(crate) radius: f32,
    pub(crate) knn_k: usize,
    /// Display radius of the k-th nearest neighbor (for the 3D circle in k-NN mode).
    pub(crate) knn_radius: f32,
    pub(crate) cell_size: f32,
    pub(crate) split: SplitPolicy,
    pub(crate) leaf_capacity: usize,

    pub(crate) query_atom: u32,
    pub(crate) query: Option<Point3>,

    pub(crate) last: Option<RunResult>,
    /// O(1) hit lookup table indexed by atom slot id, kept in sync with `last`.
    hit_mask: Vec<bool>,
    /// Inputs `last` was computed for (used to detect stale results).
    pub(crate) last_key: Option<(QueryMode, IndexKind, Point3, f32, usize, Params)>,
    /// Set when the radius/k slider or query atom changed; cleared on re-run.
    pub(crate) query_dirty_since: Option<Instant>,
    pub(crate) compare: Vec<CompareRow>,
    /// Query inputs the comparison table was computed for.
    pub(crate) compare_key: Option<(QueryMode, Point3, f32, usize, Params)>,
    /// "Show diff vs BruteForce" and the diff of the last run.
    pub(crate) show_diff: bool,
    pub(crate) diff: Option<HitDiff>,
    /// "Show search trace" and the trace of the last run.
    pub(crate) show_trace: bool,
    pub(crate) show_trace_scanned: bool,
    pub(crate) show_trace_pruned: bool,
    pub(crate) pruned_levels: u32,
    pub(crate) trace: Option<TraceRun>,
    /// Ids added by the dynamic demo (drawn in their own color).
    pub(crate) inserted: HashSet<u32>,
    rng: Rng,

    pub(crate) camera: Camera,
    /// Draw only hits (plus diff atoms and the query marker).
    pub(crate) hits_only: bool,
    /// Draw only context atoms within a depth slice around the query.
    pub(crate) slab: bool,
    pub(crate) slab_thickness: f32,
    /// Use an alabaster light canvas for classroom projection.
    pub(crate) light_canvas: bool,
    /// Scale viewport overlay/legend text to 1.25x for projection.
    pub(crate) presenter_scale: bool,
    /// Bumped whenever the atom set changes, to invalidate the projection.
    pub(crate) model_version: u64,
    pub(crate) projection: Projection,
}

impl App {
    fn new() -> Self {
        let defaults = Params::default();
        let mut data_files: Vec<String> = std::fs::read_dir(DATA_DIR)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| {
                let n = n.to_ascii_lowercase();
                n.ends_with(".pdb") || n.ends_with(".cif") || n.ends_with(".cif.gz")
            })
            .collect();
        data_files.sort();
        let mut app = Self {
            path: format!("{DATA_DIR}/{DEFAULT_FILE}"),
            data_files,
            status: Ok("Enter a .pdb / .cif / .cif.gz path and press Load.".into()),
            loaded: None,
            base_points: Vec::new(),
            ligands: Vec::new(),
            selected_ligand: None,
            synthetic_kind: SyntheticKind::Needle,
            synthetic_n: 10_000,
            engine: None,
            query_mode: QueryMode::Radius,
            kind: IndexKind::KdTree,
            radius: 8.0,
            knn_k: 15,
            knn_radius: 0.0,
            cell_size: defaults.cell_size,
            split: defaults.kd.split_policy,
            leaf_capacity: defaults.kd.leaf_capacity,
            query_atom: 0,
            query: None,
            last: None,
            hit_mask: Vec::new(),
            last_key: None,
            query_dirty_since: None,
            compare: Vec::new(),
            compare_key: None,
            show_diff: false,
            diff: None,
            show_trace: true,
            show_trace_scanned: true,
            show_trace_pruned: true,
            pruned_levels: PRUNED_LEVELS,
            trace: None,
            inserted: HashSet::new(),
            rng: Rng::new(0x0D15_EA5E),
            camera: Camera::default(),
            hits_only: false,
            slab: false,
            slab_thickness: 6.0,
            light_canvas: false,
            presenter_scale: false,
            model_version: 0,
            projection: Projection::default(),
        };
        if std::path::Path::new(&app.path).is_file() {
            app.load();
        }
        app
    }

    pub(crate) fn params(&self) -> Params {
        Params {
            cell_size: self.cell_size,
            kd: KdTreeConfig {
                split_policy: self.split,
                leaf_capacity: self.leaf_capacity,
            },
        }
    }

    #[inline]
    pub(crate) fn is_hit(&self, id: u32) -> bool {
        self.hit_mask.get(id as usize).copied().unwrap_or(false)
    }

    fn sync_hit_mask(&mut self) {
        let slots = self.engine.as_ref().map_or(0, Engine::num_slots);
        self.hit_mask.clear();
        self.hit_mask.resize(slots, false);
        if let Some(last) = &self.last {
            for &id in &last.hits {
                if let Some(slot) = self.hit_mask.get_mut(id as usize) {
                    *slot = true;
                }
            }
        }
    }

    // ---- actions (the only places that touch indexes) ----

    pub(crate) fn load(&mut self) {
        let t = Instant::now();
        match load_structure(self.path.trim()) {
            Ok(atoms) => {
                let load_time = t.elapsed();
                let ligands = ligand_pockets(&atoms);
                let points = pdb::positions(&atoms);
                self.finish_load(self.path.trim().to_string(), points, ligands, load_time);
            }
            Err(e) => self.status = Err(format!("Load failed: {e}")),
        }
    }

    pub(crate) fn load_synthetic(&mut self) {
        let t = Instant::now();
        let points = synthetic_points(self.synthetic_kind, self.synthetic_n);
        let load_time = t.elapsed();
        let name = format!(
            "synthetic: {} (N = {})",
            self.synthetic_kind.name(),
            self.synthetic_n
        );
        self.finish_load(name, points, Vec::new(), load_time);
    }

    fn finish_load(
        &mut self,
        name: String,
        points: Vec<Point3>,
        ligands: Vec<LigandPocket>,
        load_time: Duration,
    ) {
        let Some((lo, hi)) = bounding_box(points.iter().copied()) else {
            self.status = Err("Structure contains no atoms.".into());
            return;
        };
        let engine = Engine::new(&points, self.params());
        let center = Point3::new(
            0.5 * (lo.x + hi.x),
            0.5 * (lo.y + hi.y),
            0.5 * (lo.z + hi.z),
        );
        self.query_atom = engine.nearest_live_to(center).unwrap_or(0);
        self.query = engine.point(self.query_atom);
        self.engine = Some(engine);
        self.loaded = Some(Loaded {
            name,
            atoms: points.len(),
            lo,
            hi,
            load_time,
        });
        self.base_points = points;
        self.ligands = ligands;
        self.selected_ligand = None;
        self.camera = Camera::fit(lo, hi);
        self.last = None;
        self.hit_mask.clear();
        self.last_key = None;
        self.query_dirty_since = None;
        self.diff = None;
        self.trace = None;
        self.knn_radius = 0.0;
        self.compare.clear();
        self.compare_key = None;
        self.inserted.clear();
        self.model_version += 1;
        self.status = Ok(format!("Loaded {} atoms.", self.base_points.len()));
        self.run_query();
        self.compare_all();
    }

    pub(crate) fn jump_to_ligand(&mut self, idx: usize) {
        let Some(pocket) = self.ligands.get(idx).cloned() else {
            return;
        };
        if let Some(engine) = &self.engine
            && let Some(id) = engine.nearest_live_to(pocket.centroid)
        {
            self.selected_ligand = Some(idx);
            self.query_atom = id;
            self.query = engine.point(id);
            self.query_dirty_since = None;
            self.status = Ok(format!(
                "Jumped to {} {}:{} pocket centroid {} (atom {id}).",
                pocket.res_name,
                pocket.chain,
                pocket.res_seq,
                fmt_point(pocket.centroid)
            ));
            self.run_query();
        }
    }

    pub(crate) fn run_query(&mut self) {
        let params = self.params();
        if let (Some(engine), Some(q)) = (self.engine.as_mut(), self.query) {
            engine.set_params(params);
            let res = match self.query_mode {
                QueryMode::Radius => engine.run(self.kind, q, self.radius),
                QueryMode::Knn => {
                    let kind = if self.kind.supports_knn() {
                        self.kind
                    } else {
                        IndexKind::KdTree
                    };
                    let r = engine.run_knn(kind, q, self.knn_k);
                    self.knn_radius = engine.max_distance(q, &r.hits);
                    r
                }
            };
            let ran_kind = res.kind;
            self.last = Some(res);
            self.last_key = Some((
                self.query_mode,
                ran_kind,
                q,
                self.radius,
                self.knn_k,
                params,
            ));
        }
        self.sync_hit_mask();
        self.update_diff();
        self.update_trace();
    }

    /// Traced run of the selected index on the current query (untimed).
    pub(crate) fn update_trace(&mut self) {
        self.trace = None;
        if !self.show_trace || self.query_mode != QueryMode::Radius {
            return;
        }
        if let (Some(engine), Some(q)) = (&self.engine, self.query) {
            self.trace = Some(engine.trace(self.kind, q, self.radius));
        }
    }

    /// Diff of the last run against BruteForce on the same query.
    pub(crate) fn update_diff(&mut self) {
        self.diff = None;
        if !self.show_diff {
            return;
        }
        if let (Some(engine), Some(q), Some(last)) = (&self.engine, self.query, &self.last) {
            let brute = match self.query_mode {
                QueryMode::Radius => engine.run(IndexKind::BruteForce, q, self.radius),
                QueryMode::Knn => engine.run_knn(IndexKind::BruteForce, q, self.knn_k),
            };
            self.diff = Some(diff_sorted(&last.hits, &brute.hits));
        }
    }

    pub(crate) fn compare_all(&mut self) {
        let params = self.params();
        if let (Some(engine), Some(q)) = (self.engine.as_mut(), self.query) {
            engine.set_params(params);
            self.compare = match self.query_mode {
                QueryMode::Radius => engine.compare_all(q, self.radius),
                QueryMode::Knn => engine.compare_knn(q, self.knn_k),
            };
            self.compare_key = Some((self.query_mode, q, self.radius, self.knn_k, params));
        }
    }

    pub(crate) fn insert_batch(&mut self, count: usize) {
        let params = self.params();
        if let (Some(engine), Some(q)) = (self.engine.as_mut(), self.query) {
            engine.set_params(params);
            let mut last_id = 0;
            for _ in 0..count {
                let p = random_in_ball(&mut self.rng, q, self.radius);
                let id = engine.insert(p);
                self.inserted.insert(id);
                last_id = id;
            }
            let msg = if count == 1 {
                format!("Inserted atom {last_id} near {}", fmt_point(q))
            } else {
                format!("Inserted {count} atoms near {}", fmt_point(q))
            };
            self.after_edit(msg);
        }
    }

    pub(crate) fn delete_batch(&mut self, count: usize) {
        let params = self.params();
        if let Some(engine) = self.engine.as_mut() {
            engine.set_params(params);
            let mut targets: Vec<u32> = Vec::with_capacity(count);
            if engine.point(self.query_atom).is_some() {
                targets.push(self.query_atom);
            }
            if targets.len() < count {
                let skip = targets.first().copied();
                for (id, _) in engine.live() {
                    if Some(id) == skip {
                        continue;
                    }
                    targets.push(id);
                    if targets.len() >= count {
                        break;
                    }
                }
            }
            let mut removed = 0;
            for id in targets {
                if engine.remove(id) {
                    self.inserted.remove(&id);
                    removed += 1;
                }
            }
            if removed > 0 {
                self.after_edit(format!("Deleted {removed} atom(s) (query point kept)."));
            } else {
                self.status = Err("No live atoms to delete.".into());
            }
        }
    }

    pub(crate) fn reset_edits(&mut self) {
        if self.base_points.is_empty() {
            return;
        }
        let engine = Engine::new(&self.base_points, self.params());
        if engine.point(self.query_atom).is_none() {
            self.query_atom = 0;
        }
        self.query = engine.point(self.query_atom);
        self.engine = Some(engine);
        self.inserted.clear();
        self.after_edit(format!(
            "Reset edits to {} base atoms.",
            self.base_points.len()
        ));
    }

    fn after_edit(&mut self, msg: String) {
        self.model_version += 1;
        self.status = Ok(msg);
        self.run_query();
        self.compare_all();
    }

    pub(crate) fn select_atom(&mut self, id: u32) {
        self.query_atom = id;
        if let Some(p) = self.engine.as_ref().and_then(|e| e.point(id)) {
            self.query = Some(p);
            self.query_dirty_since = Some(Instant::now());
        }
    }

    fn query_debounce(&mut self, ctx: &egui::Context) {
        let Some(since) = self.query_dirty_since else {
            return;
        };
        let large = self
            .engine
            .as_ref()
            .is_some_and(|e| e.live_count() > LARGE_STRUCTURE_ATOMS);
        let delay = if large {
            RADIUS_DEBOUNCE_LARGE
        } else {
            RADIUS_DEBOUNCE
        };
        let elapsed = since.elapsed();
        if elapsed >= delay {
            self.query_dirty_since = None;
            self.run_query();
        } else {
            ctx.request_repaint_after(delay - elapsed);
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.query_debounce(ui.ctx());
        egui::Panel::left("controls")
            .resizable(true)
            .default_size(560.0)
            .min_size(380.0)
            .max_size(900.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| self.view(ui));
    }
}

pub(crate) fn fmt_point(p: Point3) -> String {
    format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z)
}
