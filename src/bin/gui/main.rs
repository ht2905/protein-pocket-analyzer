//! Interactive demo: load a structure, run radius/k-NN queries on any index,
//! view hits in a rotatable orthographic projection, compare all indexes, and
//! insert/delete atoms in the dynamic index.
//!
//! cargo run --release --bin gui
//!
//! Index work runs in action handlers and in `App::refresh_if_stale`, which
//! recomputes the results at a limited rate after an input changed. Painting
//! only projects and draws; projections are cached until the camera, the view
//! rect, or the atom set changes.

mod canvas;
mod engine;
mod panels;
mod view;

use std::collections::HashSet;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Pos2, Rect};
use protein_pocket_analyzer::datagen::{Rng, random_in_ball};
use protein_pocket_analyzer::{KdTreeConfig, Point3, SplitPolicy, load_structure, pdb};

use engine::{
    CompareRow, Engine, HitDiff, IndexKind, LigandPocket, Params, QueryMode, RunResult,
    SyntheticKind, TraceRun, diff_sorted, ligand_pockets, synthetic_points,
};
use view::{Camera, bounding_box};

pub(crate) const DATA_DIR: &str = "data/raw";
/// Loaded at startup if present (paths are relative to the repository root).
const DEFAULT_FILE: &str = "1HSG.pdb";
/// Minimum pause between two automatic recomputations (e.g. during a drag).
const REFRESH_PAUSE: Duration = Duration::from_millis(150);
/// The pause is also at least this many times the last recomputation, so index
/// work takes at most ~1/5 of the time however large the structure is.
const REFRESH_PAUSE_FACTOR: u32 = 4;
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
}

/// Everything the comparison table depends on. Results whose key differs from
/// the current one are stale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QueryKey {
    mode: QueryMode,
    q: Point3,
    radius: f32,
    knn_k: usize,
    params: Params,
    model_version: u64,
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

    /// Atom the query point was taken from; `None` for a free point.
    pub(crate) query_atom: Option<u32>,
    pub(crate) query: Option<Point3>,

    pub(crate) last: Option<RunResult>,
    /// O(1) hit lookup table indexed by atom slot id, kept in sync with `last`.
    hit_mask: Vec<bool>,
    /// Inputs `last` was computed for (used to detect stale results).
    last_key: Option<(QueryKey, IndexKind)>,
    /// End and duration of the last automatic recomputation.
    last_refresh: Option<(Instant, Duration)>,
    pub(crate) compare: Vec<CompareRow>,
    /// Query inputs the comparison table was computed for.
    compare_key: Option<QueryKey>,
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
            query_atom: None,
            query: None,
            last: None,
            hit_mask: Vec::new(),
            last_key: None,
            last_refresh: None,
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

    /// Key of the current inputs; `None` without a query point.
    fn query_key(&self) -> Option<QueryKey> {
        self.query.map(|q| QueryKey {
            mode: self.query_mode,
            q,
            radius: self.radius,
            knn_k: self.knn_k,
            params: self.params(),
            model_version: self.model_version,
        })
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
        self.query_atom = engine.nearest_live_to(center);
        self.query = self.query_atom.and_then(|id| engine.point(id));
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
            self.query_atom = Some(id);
            self.query = engine.point(id);
            self.status = Ok(format!(
                "Jumped to {} {}:{} pocket centroid {} (atom {id}).",
                pocket.res_name,
                pocket.chain,
                pocket.res_seq,
                fmt_point(pocket.centroid)
            ));
            self.run_query();
            self.compare_all();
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
            self.last = Some(res);
        }
        self.last_key = self.query_key().map(|k| (k, self.kind));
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
        }
        self.compare_key = self.query_key();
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

    /// Deletes the selected atom (if any) and then the lowest live ids.
    pub(crate) fn delete_batch(&mut self, count: usize) {
        let params = self.params();
        if let Some(engine) = self.engine.as_mut() {
            engine.set_params(params);
            let mut removed = 0;
            for id in engine.delete_targets(self.query_atom, count) {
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

    /// The selected atom if it is still live; `None` for a free query point.
    pub(crate) fn live_selection(&self) -> Option<u32> {
        let engine = self.engine.as_ref()?;
        self.query_atom.filter(|&id| engine.point(id).is_some())
    }

    /// Deletes the selected atom only; does nothing for a free query point.
    pub(crate) fn delete_selected(&mut self) {
        if self.live_selection().is_some() {
            self.delete_batch(1);
        }
    }

    pub(crate) fn reset_edits(&mut self) {
        if self.base_points.is_empty() {
            return;
        }
        let engine = Engine::new(&self.base_points, self.params());
        // A free query point stays; a selected atom that was inserted later no
        // longer exists, so fall back to atom 0.
        if let Some(id) = self.query_atom {
            let id = if engine.point(id).is_some() { id } else { 0 };
            self.query_atom = Some(id);
            self.query = engine.point(id);
        }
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
        self.query_atom = Some(id);
        if let Some(p) = self.engine.as_ref().and_then(|e| e.point(id)) {
            self.query = Some(p);
        }
    }

    /// Queries at `q`, which need not be an atom.
    pub(crate) fn select_free_point(&mut self, q: Point3) {
        self.query_atom = None;
        self.query = Some(q);
    }

    /// Brings the query result and the comparison table up to date with the
    /// inputs. Throttled: while an input keeps changing (slider drag) this runs
    /// at most every `REFRESH_PAUSE`, and the last change is always picked up.
    fn refresh_if_stale(&mut self, ctx: &egui::Context) {
        let key = self.query_key();
        let query_stale = self.last_key != key.map(|k| (k, self.kind));
        let compare_stale = self.compare_key != key;
        if self.engine.is_none() || !(query_stale || compare_stale) {
            return;
        }
        if let Some((end, took)) = self.last_refresh {
            let pause = REFRESH_PAUSE.max(took * REFRESH_PAUSE_FACTOR);
            let since = end.elapsed();
            if since < pause {
                ctx.request_repaint_after(pause - since);
                return;
            }
        }
        let start = Instant::now();
        if query_stale {
            self.run_query();
        }
        if compare_stale {
            self.compare_all();
        }
        self.last_refresh = Some((Instant::now(), start.elapsed()));
        ctx.request_repaint(); // show the new results
    }

    fn show(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("controls")
            .resizable(true)
            .default_size(660.0)
            .min_size(380.0)
            .max_size(900.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| self.view(ui));
        self.refresh_if_stale(ui.ctx());
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.show(ui);
    }
}

pub(crate) fn fmt_point(p: Point3) -> String {
    format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, PointerButton, RawInput, vec2};

    const SCREEN: egui::Vec2 = vec2(1400.0, 900.0);

    /// One headless frame with the given input events.
    fn frame(app: &mut App, ctx: &egui::Context, events: Vec<Event>) {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SCREEN)),
            events,
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| app.show(ui));
        output.textures_delta.clear(); // nothing is painted; egui insists
    }

    fn click(app: &mut App, ctx: &egui::Context, pos: Pos2) {
        frame(app, ctx, vec![Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            let press = Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            frame(app, ctx, vec![press]);
        }
    }

    /// App showing a small extreme cloud, after the first frames.
    fn app(ctx: &egui::Context) -> App {
        let mut app = App::new();
        app.synthetic_kind = SyntheticKind::Extreme;
        app.synthetic_n = 2_000;
        app.load_synthetic();
        frame(&mut app, ctx, vec![]);
        frame(&mut app, ctx, vec![]);
        app
    }

    fn canvas(app: &App) -> Rect {
        app.projection.key.expect("canvas was drawn").1
    }

    /// Lets the throttle expire and runs one frame.
    fn settle(app: &mut App, ctx: &egui::Context) {
        app.last_refresh = None;
        frame(app, ctx, vec![]);
        assert_eq!(app.compare_key, app.query_key());
        assert_eq!(app.last_key, app.query_key().map(|k| (k, app.kind)));
        assert!(app.compare.iter().all(|r| r.matches_brute));
    }

    #[test]
    fn click_on_empty_canvas_sets_a_free_query_point() {
        let ctx = egui::Context::default();
        let mut app = app(&ctx);
        assert!(app.query_atom.is_some());
        app.show_diff = true;

        let rect = canvas(&app);
        let corner = rect.left_top() + vec2(30.0, 60.0);
        click(&mut app, &ctx, corner);
        assert_eq!(app.query_atom, None);
        let q = app.query.unwrap();
        assert_eq!(q, app.camera.unproject(corner, rect));
        settle(&mut app, &ctx);
        assert_eq!(
            app.trace.as_ref().unwrap().hits,
            app.last.as_ref().unwrap().hits
        );
        assert!(app.diff.as_ref().unwrap().is_empty());

        app.query_mode = QueryMode::Knn;
        settle(&mut app, &ctx);
        assert_eq!(app.compare.len(), IndexKind::KNN_ALL.len());
        assert_eq!(app.last.as_ref().unwrap().hits.len(), app.knn_k);

        // Editing with a free query point: no atom to delete, inserts go near q.
        app.query_mode = QueryMode::Radius;
        app.kind = IndexKind::DynamicKdTree;
        let live = |app: &App| app.engine.as_ref().unwrap().live_count();
        app.delete_selected();
        assert_eq!(live(&app), 2_000);
        app.insert_batch(3);
        assert_eq!(app.last.as_ref().unwrap().hits.len(), 3);
        app.delete_batch(25);
        assert_eq!(live(&app), 1_978);
        app.reset_edits();
        assert_eq!((live(&app), app.query), (2_000, Some(q)));
        settle(&mut app, &ctx);
    }

    #[test]
    fn click_on_an_atom_selects_it_and_it_can_be_deleted() {
        let ctx = egui::Context::default();
        let mut app = app(&ctx);
        app.select_free_point(Point3::default());
        let (id, pos, _) = app.projection.atoms[0];
        click(&mut app, &ctx, pos);
        assert_eq!(app.query_atom, Some(id));
        assert_eq!(app.query, app.engine.as_ref().unwrap().point(id));
        settle(&mut app, &ctx);

        app.delete_selected();
        assert_eq!(app.engine.as_ref().unwrap().live_count(), 1_999);
        assert_eq!(app.live_selection(), None);
        app.delete_selected(); // already gone: must not delete another atom
        assert_eq!(app.engine.as_ref().unwrap().live_count(), 1_999);
    }

    #[test]
    fn hidden_atoms_do_not_block_a_free_point() {
        let ctx = egui::Context::default();
        let mut app = app(&ctx);
        app.hits_only = true;
        app.radius = 1.0;
        settle(&mut app, &ctx);
        let hidden = app
            .projection
            .atoms
            .iter()
            .find(|&&(id, p, _)| !app.is_hit(id) && p.distance(canvas(&app).center()) > 200.0);
        let pos = hidden.expect("a background atom").1;
        click(&mut app, &ctx, pos);
        assert_eq!(app.query_atom, None);
    }

    #[test]
    fn slider_changes_are_throttled_but_never_lost() {
        let ctx = egui::Context::default();
        let mut app = app(&ctx);
        settle(&mut app, &ctx);
        app.last_refresh = Some((Instant::now(), Duration::from_secs(60)));
        let before = app.compare_key;
        app.radius = 5.5;
        frame(&mut app, &ctx, vec![]);
        assert_eq!(app.compare_key, before, "inside the pause: no index work");
        settle(&mut app, &ctx);
        assert_eq!(app.compare_key.unwrap().radius, 5.5);

        app.cell_size = 9.0;
        app.kind = IndexKind::UniformGrid;
        settle(&mut app, &ctx);
    }
}
