//! Interactive demo: load a structure, run radius queries on any index, view
//! the hits in a rotatable orthographic projection, compare all indexes, and
//! insert/delete atoms in the dynamic indexes.
//!
//! cargo run --release --bin gui
//!
//! Index work runs only in button handlers (see `engine`). The paint loop only
//! projects and draws; projections are cached until the camera, the view rect or
//! the atom set changes.

mod engine;
mod view;

use std::collections::HashSet;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke};
use protein_pocket_analyzer::datagen::Rng;
use protein_pocket_analyzer::{KdTreeConfig, Point3, RegionKind, SplitPolicy, load_structure, pdb};

use engine::{
    CompareRow, Engine, HitDiff, IndexKind, Params, QUERY_REPEATS, RunResult, TraceRun, Verdict,
    diff_sorted, random_in_ball, verdict, work_ratio,
};
use view::{
    Camera, DRAW_BUDGET, bounding_box, box_edges, convex_hull, depth_t, in_slab, keep_in_sample,
    pick_nearest,
};

const DATA_DIR: &str = "data/raw";
/// Loaded at startup if present (paths are relative to the repository root).
const DEFAULT_FILE: &str = "1HSG.pdb";
const PICK_RADIUS_PX: f32 = 8.0;
/// The query re-runs once the radius slider has been still for this long
/// (longer for large structures, where a run rebuilds a static index).
const RADIUS_DEBOUNCE: Duration = Duration::from_millis(150);
const RADIUS_DEBOUNCE_LARGE: Duration = Duration::from_millis(400);
const LARGE_STRUCTURE_ATOMS: usize = 50_000;
const DIFF_RED: Color32 = Color32::from_rgb(255, 40, 40);
/// Search-trace colours: scanned with a hit, scanned without a hit, pruned.
const TRACE_HIT: Color32 = Color32::from_rgba_premultiplied(60, 170, 90, 190);
const TRACE_EMPTY: Color32 = Color32::from_rgba_premultiplied(60, 90, 130, 140);
const TRACE_PRUNED: Color32 = Color32::from_rgba_premultiplied(150, 90, 210, 210);
/// Translucent fill of pruned subtrees: the space the query never looked at.
const TRACE_PRUNED_FILL: Color32 = Color32::from_rgba_premultiplied(12, 7, 18, 20);
/// Pruned subtrees are drawn for this many tree levels, starting at the
/// shallowest level where the query pruned: the largest skipped regions. (At
/// small r a KD-tree rarely prunes right below the root, so a fixed depth
/// window would often be empty.)
const PRUNED_LEVELS: u32 = 3;
/// At most this many trace boxes are drawn per frame (12 line segments each).
const TRACE_BOX_BUDGET: usize = 4000;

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
struct Loaded {
    name: String,
    atoms: usize,
    lo: Point3,
    hi: Point3,
    load_time: Duration,
}

/// Cached projection of the live atoms, sorted far to near.
#[derive(Default)]
struct Projection {
    key: Option<(Camera, Rect, u64)>,
    atoms: Vec<(u32, Pos2, f32)>,
    /// `(id, pos)` for picking.
    pick: Vec<(u32, Pos2)>,
}

struct App {
    path: String,
    data_files: Vec<String>,
    status: Result<String, String>,
    loaded: Option<Loaded>,
    engine: Option<Engine>,

    kind: IndexKind,
    radius: f32,
    cell_size: f32,
    split: SplitPolicy,
    leaf_capacity: usize,

    query_atom: u32,
    query: Option<Point3>,

    last: Option<RunResult>,
    /// Set when the radius slider moved; cleared when the debounced re-run fires.
    radius_dirty_since: Option<Instant>,
    compare: Vec<CompareRow>,
    /// Query point and radius the comparison table was computed for.
    compare_key: Option<(Point3, f32)>,
    /// "Show diff vs BruteForce" and the diff of the last run (computed on
    /// button press / checkbox toggle, never in the paint loop).
    show_diff: bool,
    diff: Option<HitDiff>,
    /// "Show search trace" and the trace of the last run (computed in actions).
    show_trace: bool,
    trace: Option<TraceRun>,
    /// Ids added by the dynamic demo (drawn in their own color).
    inserted: HashSet<u32>,
    rng: Rng,

    camera: Camera,
    /// Draw only hits (plus diff atoms and the query marker).
    hits_only: bool,
    /// Draw only context atoms within a depth slice around the query.
    slab: bool,
    slab_thickness: f32,
    /// Bumped whenever the atom set changes, to invalidate the projection.
    model_version: u64,
    projection: Projection,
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
            engine: None,
            kind: IndexKind::KdTree,
            radius: 8.0,
            cell_size: defaults.cell_size,
            split: defaults.kd.split_policy,
            leaf_capacity: defaults.kd.leaf_capacity,
            query_atom: 0,
            query: None,
            last: None,
            radius_dirty_since: None,
            compare: Vec::new(),
            compare_key: None,
            show_diff: false,
            diff: None,
            show_trace: true,
            trace: None,
            inserted: HashSet::new(),
            rng: Rng::new(0x0D15_EA5E),
            camera: Camera::default(),
            hits_only: false,
            slab: false,
            slab_thickness: 6.0,
            model_version: 0,
            projection: Projection::default(),
        };
        // Open ready for the demo: 1HSG, r = 8 Å, query near the centre, query
        // and Compare all already run.
        if std::path::Path::new(&app.path).is_file() {
            app.load();
        }
        app
    }

    fn params(&self) -> Params {
        Params {
            cell_size: self.cell_size,
            kd: KdTreeConfig {
                split_policy: self.split,
                leaf_capacity: self.leaf_capacity,
            },
        }
    }

    // ---- actions (the only places that touch indexes) ----

    fn load(&mut self) {
        let t = Instant::now();
        match load_structure(self.path.trim()) {
            Ok(atoms) => {
                let load_time = t.elapsed();
                let points = pdb::positions(&atoms);
                let Some((lo, hi)) = bounding_box(points.iter().copied()) else {
                    self.status = Err("File parsed but contains no atoms.".into());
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
                    name: self.path.trim().to_string(),
                    atoms: points.len(),
                    lo,
                    hi,
                    load_time,
                });
                self.camera = Camera::fit(lo, hi);
                self.last = None;
                self.diff = None;
                self.trace = None;
                self.compare.clear();
                self.inserted.clear();
                self.model_version += 1;
                self.status = Ok(format!("Loaded {} atoms.", points.len()));
                self.run_query();
                self.compare_all();
            }
            Err(e) => self.status = Err(format!("Load failed: {e}")),
        }
    }

    fn run_query(&mut self) {
        let params = self.params();
        if let (Some(engine), Some(q)) = (self.engine.as_mut(), self.query) {
            engine.set_params(params);
            self.last = Some(engine.run(self.kind, q, self.radius));
        }
        self.update_diff();
        self.update_trace();
    }

    /// Traced run of the selected index on the current query (one extra,
    /// untimed query; only called from actions).
    fn update_trace(&mut self) {
        self.trace = None;
        if !self.show_trace {
            return;
        }
        if let (Some(engine), Some(q)) = (&self.engine, self.query) {
            self.trace = Some(engine.trace(self.kind, q, self.radius));
        }
    }

    /// Diff of the last run against BruteForce on the same query (runs
    /// BruteForce once more; only called from actions).
    fn update_diff(&mut self) {
        self.diff = None;
        if !self.show_diff {
            return;
        }
        if let (Some(engine), Some(q), Some(last)) = (&self.engine, self.query, &self.last) {
            let brute = engine.run(IndexKind::BruteForce, q, self.radius);
            self.diff = Some(diff_sorted(&last.hits, &brute.hits));
        }
    }

    fn compare_all(&mut self) {
        let params = self.params();
        if let (Some(engine), Some(q)) = (self.engine.as_mut(), self.query) {
            engine.set_params(params);
            self.compare = engine.compare_all(q, self.radius);
            self.compare_key = Some((q, self.radius));
        }
    }

    fn insert_near_query(&mut self) {
        let params = self.params();
        if let (Some(engine), Some(q)) = (self.engine.as_mut(), self.query) {
            engine.set_params(params);
            let p = random_in_ball(&mut self.rng, q, self.radius);
            let id = engine.insert(p);
            self.inserted.insert(id);
            self.after_edit(format!("Inserted atom {id} at {}", fmt_point(p)));
        }
    }

    fn delete_selected(&mut self) {
        let params = self.params();
        let id = self.query_atom;
        if let Some(engine) = self.engine.as_mut() {
            engine.set_params(params);
            if engine.remove(id) {
                self.inserted.remove(&id);
                self.after_edit(format!("Deleted atom {id} (query point kept)."));
            } else {
                self.status = Err(format!("Atom {id} is not live."));
            }
        }
    }

    /// After an insert/delete: re-run the query and Compare all, so the verdict
    /// banner shows that the updated dynamic indexes still agree with BruteForce.
    fn after_edit(&mut self, msg: String) {
        self.model_version += 1;
        self.status = Ok(msg);
        self.run_query();
        self.compare_all();
    }

    fn select_atom(&mut self, id: u32) {
        self.query_atom = id;
        if let Some(p) = self.engine.as_ref().and_then(|e| e.point(id)) {
            self.query = Some(p);
        }
    }

    // ---- UI ----

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Protein Pocket Geometry Analyzer: 3D spatial indexing");
        ui.separator();
        self.structure_section(ui);
        if self.engine.is_none() {
            return;
        }
        ui.separator();
        self.query_section(ui);
        ui.separator();
        self.compare_section(ui);
        ui.separator();
        self.result_section(ui);
        ui.separator();
        self.dynamic_section(ui);
    }

    fn structure_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("1. Structure");
            let load = ui.button("Load");
            ui.add(egui::TextEdit::singleline(&mut self.path).desired_width(f32::INFINITY));
            if load.clicked() {
                self.load();
            }
        });
        if !self.data_files.is_empty() {
            ui.horizontal_wrapped(|ui| {
                let mut chosen = None;
                for f in &self.data_files {
                    if ui.small_button(f.as_str()).clicked() {
                        chosen = Some(format!("{DATA_DIR}/{f}"));
                    }
                }
                if let Some(path) = chosen {
                    self.path = path;
                    self.load();
                }
            });
        }
        match (&self.status, &self.loaded) {
            (Err(s), _) => {
                ui.colored_label(Color32::LIGHT_RED, s);
            }
            (Ok(_), Some(l)) => {
                let (dx, dy, dz) = (l.hi.x - l.lo.x, l.hi.y - l.lo.y, l.hi.z - l.lo.z);
                egui::CollapsingHeader::new(format!(
                    "{} atoms, {dx:.0} x {dy:.0} x {dz:.0} Å, parsed in {}",
                    l.atoms,
                    fmt_dur(l.load_time)
                ))
                .id_salt("structure_details")
                .show(ui, |ui| {
                    if let Ok(s) = &self.status {
                        ui.label(s);
                    }
                    ui.label(&l.name);
                    ui.label(format!(
                        "bbox min {}  max {}",
                        fmt_point(l.lo),
                        fmt_point(l.hi)
                    ));
                });
            }
            (Ok(s), None) => {
                ui.label(s);
            }
        }
    }

    fn query_section(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("2. Query");
            let kind_before = self.kind;
            egui::ComboBox::from_id_salt("index")
                .selected_text(self.kind.name())
                .show_ui(ui, |ui| {
                    for k in IndexKind::ALL {
                        ui.selectable_value(&mut self.kind, k, k.name());
                    }
                });
            if self.kind != kind_before {
                // Keep result, diff and trace in step with the selected index.
                self.run_query();
            }
            if ui
                .add(egui::Slider::new(&mut self.radius, 0.5..=20.0).text("r (Å)"))
                .changed()
            {
                self.radius_dirty_since = Some(Instant::now());
            }
        });
        let num_slots = self.engine.as_ref().map_or(0, Engine::num_slots);
        let mut id = self.query_atom;
        ui.horizontal(|ui| {
            ui.label("query atom");
            ui.add(egui::DragValue::new(&mut id).range(0..=num_slots.saturating_sub(1) as u32))
                .on_hover_text("Or click an atom in the view.");
            let live = self.engine.as_ref().and_then(|e| e.point(self.query_atom));
            match (live, self.query) {
                (Some(_), Some(q)) => ui.label(format!("q = {}", fmt_point(q))),
                (None, Some(q)) => ui.colored_label(
                    Color32::YELLOW,
                    format!("deleted; q kept at {}", fmt_point(q)),
                ),
                _ => ui.label("no query point"),
            };
        });
        if id != self.query_atom {
            self.select_atom(id);
        }

        egui::CollapsingHeader::new(format!(
            "Build parameters (cell {:.1} Å, {}, leaf {})",
            self.cell_size,
            split_name(self.split),
            self.leaf_capacity
        ))
        .id_salt("build_params")
        .show(ui, |ui| {
            ui.add_enabled_ui(self.kind.uses_cell_size(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("grid cell size");
                    ui.add(
                        egui::DragValue::new(&mut self.cell_size)
                            .range(0.5..=50.0)
                            .speed(0.1)
                            .suffix(" Å"),
                    );
                });
            });
            ui.add_enabled_ui(self.kind.uses_kd_config(), |ui| {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_label("split")
                        .selected_text(split_name(self.split))
                        .show_ui(ui, |ui| {
                            for s in [SplitPolicy::LongestSpread, SplitPolicy::Cyclic] {
                                ui.selectable_value(&mut self.split, s, split_name(s));
                            }
                        });
                    ui.label("leaf");
                    ui.add(egui::DragValue::new(&mut self.leaf_capacity).range(1..=256));
                });
            });
            ui.small("Changes apply on Run query / Compare all.");
        });

        ui.horizontal_wrapped(|ui| {
            if ui.button("Run query").clicked() {
                self.run_query();
            }
            if ui.button("Compare all indexes").clicked() {
                self.compare_all();
            }
            if ui
                .checkbox(&mut self.show_diff, "Diff vs BruteForce")
                .changed()
            {
                self.update_diff();
            }
        });
        if let Some(d) = &self.diff {
            let text = format!(
                "missing {}, extra {} (vs BruteForce)",
                d.missing.len(),
                d.extra.len()
            );
            let color = if d.is_empty() {
                Color32::LIGHT_GREEN
            } else {
                DIFF_RED
            };
            ui.colored_label(color, text);
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("view:");
            if ui
                .checkbox(&mut self.show_trace, "Show search trace")
                .changed()
            {
                self.update_trace();
            }
            ui.checkbox(&mut self.hits_only, "Hits only");
            ui.checkbox(&mut self.slab, "Slab");
            if ui.button("Reset view").clicked()
                && let Some(l) = &self.loaded
            {
                self.camera = Camera::fit(l.lo, l.hi);
            }
        });
        if self.slab && !self.hits_only {
            ui.add(egui::Slider::new(&mut self.slab_thickness, 1.0..=30.0).text("slab (Å)"));
        }
    }

    fn compare_section(&mut self, ui: &mut egui::Ui) {
        if self.compare.is_empty() {
            ui.label("Press \"Compare all indexes\".");
            return;
        }
        let stale = self
            .compare_key
            .filter(|&(q, r)| Some(q) != self.query || r != self.radius);
        // A stale verdict is greyed out so it is not read as the current one.
        let (agree, mismatch) = if stale.is_some() {
            (Color32::GRAY, Color32::GRAY)
        } else {
            (Color32::LIGHT_GREEN, DIFF_RED)
        };
        match verdict(&self.compare) {
            Verdict::AllAgree { indexes, hits } => ui.label(
                RichText::new(format!(
                    "All {indexes} indexes agree with BruteForce: {hits} hits"
                ))
                .size(17.0)
                .strong()
                .color(agree),
            ),
            Verdict::Mismatch(names) => ui.label(
                RichText::new(format!("MISMATCH: {}", names.join(", ")))
                    .size(17.0)
                    .strong()
                    .color(mismatch),
            ),
        };
        if let Some((q, r)) = stale {
            ui.colored_label(
                Color32::YELLOW,
                format!(
                    "Table is for r = {r:.1} Å at {}; press Compare all to update.",
                    fmt_point(q)
                ),
            );
        }
        let brute_calls = self
            .compare
            .iter()
            .find(|r| r.result.kind == IndexKind::BruteForce)
            .map_or(0, |r| r.result.stats.dist_sq_calls);
        // Wider than the panel at its minimum width: scroll sideways instead of
        // forcing the panel wider (which made the splitter snap back).
        egui::ScrollArea::horizontal()
            .id_salt("compare_scroll")
            .show(ui, |ui| {
                egui::Grid::new("compare").striped(true).show(ui, |ui| {
                    let headers = [
                        ("index", ""),
                        ("hits", ""),
                        ("dist_sq", "Distance computations (main work metric)."),
                        ("x fewer", "BruteForce dist_sq / this index's dist_sq."),
                        ("visited", "Tree nodes or grid cells visited."),
                        (
                            "build",
                            "HashGrid / DynamicKdTree: last full rebuild \
                             (they are updated in place).",
                        ),
                        (
                            "query",
                            "Median of the timed runs; counters come from a single run.",
                        ),
                        (
                            "memory",
                            "Index arrays only; * includes the index's own point copy.",
                        ),
                        ("", ""),
                    ];
                    for (h, tip) in headers {
                        let r = ui.strong(h);
                        if !tip.is_empty() {
                            r.on_hover_text(tip);
                        }
                    }
                    ui.end_row();
                    for row in &self.compare {
                        let r = &row.result;
                        ui.label(r.kind.name());
                        ui.monospace(r.hits.len().to_string());
                        ui.monospace(r.stats.dist_sq_calls.to_string());
                        ui.monospace(match work_ratio(brute_calls, r.stats.dist_sq_calls) {
                            Some(x) => format!("{x:.1}x"),
                            None => "n/a".into(),
                        });
                        ui.monospace(r.stats.nodes_or_cells_visited.to_string());
                        ui.monospace(fmt_dur(r.build_time));
                        ui.monospace(fmt_dur(r.query_time));
                        ui.monospace(fmt_mem(r));
                        if row.matches_brute {
                            ui.colored_label(Color32::LIGHT_GREEN, "ok");
                        } else {
                            ui.colored_label(Color32::RED, "MISMATCH");
                        }
                        ui.end_row();
                    }
                });
            });
        ui.small(format!(
            "query time: median of {QUERY_REPEATS} runs. Hover headers for details."
        ));
    }

    fn result_section(&mut self, ui: &mut egui::Ui) {
        let Some(r) = &self.last else {
            ui.label("Press \"Run query\".");
            return;
        };
        ui.strong(format!("3. Selected index: {}", r.kind.name()));
        let mut rows = vec![
            ("hits".to_string(), r.hits.len().to_string()),
            ("dist_sq_calls".into(), r.stats.dist_sq_calls.to_string()),
            (
                "nodes/cells visited".into(),
                r.stats.nodes_or_cells_visited.to_string(),
            ),
            ("build time".into(), fmt_build(r)),
            ("query (median)".into(), fmt_dur(r.query_time)),
            ("memory".into(), fmt_mem(r)),
        ];
        if let Some(t) = &self.trace {
            // hits and dist_sq are already listed; keep the trace-only counters.
            rows.extend(
                trace_counters(t)
                    .into_iter()
                    .filter(|(k, _)| k.contains("scanned") || k.contains("pruned")),
            );
        }
        // Two key/value pairs per row halves the height.
        egui::Grid::new("result")
            .num_columns(4)
            .striped(true)
            .show(ui, |ui| {
                for pair in rows.chunks(2) {
                    for (k, v) in pair {
                        ui.label(k);
                        ui.monospace(v);
                    }
                    ui.end_row();
                }
            });
    }

    fn dynamic_section(&mut self, ui: &mut egui::Ui) {
        ui.strong("4. Dynamic demo");
        let dynamic = self.kind.is_dynamic();
        let (live, pending, tombstones, cells) = self.engine.as_ref().map_or((0, 0, 0, 0), |e| {
            let (p, t) = e.dkd_state();
            (e.live_count(), p, t, e.hash_cells())
        });
        let inserted = self.inserted.len();
        ui.horizontal_wrapped(|ui| {
            let tip = "Select HashGrid or DynamicKdTree to enable. \
                       Insert/Delete re-run the query and Compare all.";
            if ui
                .add_enabled(dynamic, egui::Button::new("Insert near query"))
                .on_hover_text(tip)
                .on_disabled_hover_text(tip)
                .clicked()
            {
                self.insert_near_query();
            }
            if ui
                .add_enabled(dynamic, egui::Button::new("Delete selected atom"))
                .on_hover_text(tip)
                .on_disabled_hover_text(tip)
                .clicked()
            {
                self.delete_selected();
            }
            ui.label(format!("live {live}, inserted {inserted}"));
        });
        ui.small(format!(
            "HashGrid: {cells} occupied cells. DynamicKdTree: {pending} pending, \
             {tombstones} tombstones."
        ));
    }

    fn view(&mut self, ui: &mut egui::Ui) {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, Color32::from_gray(18));
        let Some(engine) = &self.engine else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Load a structure to begin.",
                egui::FontId::proportional(18.0),
                Color32::GRAY,
            );
            return;
        };

        // Camera input.
        if resp.dragged() {
            let d = resp.drag_delta();
            self.camera.rotate(d.x, d.y);
        }
        if resp.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.camera.zoom_by(scroll);
            }
        }

        // Re-project only when something visible changed.
        let key = (self.camera, rect, self.model_version);
        if self.projection.key != Some(key) {
            let cam = self.camera;
            let mut atoms: Vec<(u32, Pos2, f32)> = engine
                .live()
                .map(|(id, p)| {
                    let (s, d) = cam.project(p, rect);
                    (id, s, d)
                })
                .collect();
            atoms.sort_by(|a, b| a.2.total_cmp(&b.2));
            self.projection.pick = atoms.iter().map(|&(id, p, _)| (id, p)).collect();
            self.projection.atoms = atoms;
            self.projection.key = Some(key);
        }

        // Picking (display work only, not counted in QueryStats).
        let mut picked = None;
        if resp.clicked()
            && let Some(pos) = resp.interact_pointer_pos()
        {
            picked = pick_nearest(&self.projection.pick, pos, PICK_RADIUS_PX);
        }

        // Atoms back to front. Context (non-hit) atoms are dim and pass through
        // the view filters; hits are bright and always drawn, on top. Depth
        // shading: nearer atoms are brighter and larger.
        let hits: &[u32] = self.last.as_ref().map_or(&[], |r| &r.hits);
        let is_hit = |id: u32| hits.binary_search(&id).is_ok();
        let radius = self.camera.radius;
        let live = self.projection.atoms.len();
        let sampling = live > DRAW_BUDGET;
        let query_depth = self.query.map(|q| self.camera.project(q, rect).1);
        let slab = if self.slab { query_depth } else { None };
        let mut drawn_context = 0usize;
        if !self.hits_only {
            for &(id, p, d) in &self.projection.atoms {
                if is_hit(id)
                    || slab.is_some_and(|qd| !in_slab(d, qd, self.slab_thickness))
                    || (sampling && !keep_in_sample(id, live, DRAW_BUDGET))
                {
                    continue;
                }
                let t = depth_t(d, radius);
                let color = if self.inserted.contains(&id) {
                    scale_rgb([80, 200, 255], 0.5 + 0.5 * t)
                } else {
                    Color32::from_gray((45.0 + 85.0 * t) as u8)
                };
                painter.circle_filled(p, 1.0 + 1.2 * t, color);
                drawn_context += 1;
            }
        }
        if self.show_trace
            && let Some(t) = &self.trace
        {
            draw_trace(&painter, t, &self.camera, rect);
        }
        for &(id, p, d) in &self.projection.atoms {
            if is_hit(id) {
                let t = depth_t(d, radius);
                painter.circle_filled(p, 2.5 + 2.0 * t, scale_rgb([255, 170, 40], 0.6 + 0.4 * t));
            }
        }
        if sampling && !self.hits_only {
            painter.text(
                rect.left_top() + egui::vec2(8.0, 8.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "{live} atoms: drawing a fixed subsample of ~{DRAW_BUDGET} context atoms \
                     ({drawn_context} shown); hits are always drawn"
                ),
                egui::FontId::proportional(13.0),
                Color32::GRAY,
            );
        }

        // Diff atoms (missing or extra vs BruteForce) in red, on top of everything.
        if let Some(d) = &self.diff {
            for &id in d.missing.iter().chain(&d.extra) {
                if let Some(p) = engine.point(id) {
                    let (c, _) = self.camera.project(p, rect);
                    painter.circle_filled(c, 3.5, DIFF_RED);
                    painter.circle_stroke(c, 7.0, Stroke::new(1.5, DIFF_RED));
                }
            }
        }

        // Query point and the outline of the query sphere (orthographic: a circle).
        if let Some(q) = self.query {
            let (c, _) = self.camera.project(q, rect);
            let s = self.camera.scale(rect);
            let red = Stroke::new(1.5, Color32::from_rgb(255, 60, 60));
            painter.circle_stroke(
                c,
                self.radius * s,
                Stroke::new(1.0, Color32::from_rgb(255, 60, 60)),
            );
            painter.line_segment([c - egui::vec2(7.0, 0.0), c + egui::vec2(7.0, 0.0)], red);
            painter.line_segment([c - egui::vec2(0.0, 7.0), c + egui::vec2(0.0, 7.0)], red);
        }

        painter.text(
            rect.left_bottom() + egui::vec2(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            "drag: rotate   scroll: zoom   click: pick query atom\n\
             orange: hits   red: query + sphere, diff vs brute   blue: inserted",
            egui::FontId::proportional(13.0),
            Color32::GRAY,
        );

        painter.text(
            rect.right_top() + egui::vec2(-8.0, 8.0),
            egui::Align2::RIGHT_TOP,
            format!(
                "zoom {:.1}x  ({:.1} px/Å)",
                self.camera.zoom,
                self.camera.scale(rect)
            ),
            egui::FontId::proportional(13.0),
            Color32::GRAY,
        );

        if self.show_trace
            && let Some(t) = &self.trace
        {
            draw_trace_legend(&painter, t, rect);
        }

        if let Some(id) = picked {
            self.select_atom(id);
        }
    }
}

/// Wireframe boxes of the trace: pruned subtrees first (faint), then scanned
/// regions without hits, then scanned regions with hits on top.
fn draw_trace(painter: &egui::Painter, t: &TraceRun, cam: &Camera, rect: Rect) {
    let layers = [
        (RegionKind::Pruned, false, TRACE_PRUNED, 1.0),
        (RegionKind::Scanned, false, TRACE_EMPTY, 1.0),
        (RegionKind::Scanned, true, TRACE_HIT, 1.5),
    ];
    let mut budget = TRACE_BOX_BUDGET;
    let drawn_depths = pruned_depths(t);
    for (kind, with_hits, color, width) in layers {
        let stroke = Stroke::new(width, color);
        let regions = t.trace.regions.iter().filter(|g| {
            g.kind == kind
                && match kind {
                    RegionKind::Pruned => {
                        drawn_depths.as_ref().is_some_and(|d| d.contains(&g.depth))
                    }
                    RegionKind::Scanned => (g.hits > 0) == with_hits,
                }
        });
        for g in regions {
            if budget == 0 {
                return;
            }
            budget -= 1;
            let edges = box_edges(&g.aabb, cam, rect);
            if kind == RegionKind::Pruned {
                let corners: Vec<Pos2> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
                painter.add(egui::Shape::convex_polygon(
                    convex_hull(&corners),
                    TRACE_PRUNED_FILL,
                    Stroke::NONE,
                ));
            }
            for (a, b) in edges {
                painter.line_segment([a, b], stroke);
            }
        }
    }
}

/// Legend and work counters of the trace, top-right of the view.
fn draw_trace_legend(painter: &egui::Painter, t: &TraceRun, rect: Rect) {
    let mut rows: Vec<(String, Option<Color32>)> =
        vec![(format!("Search trace: {}", t.kind.name()), None)];
    let unit = trace_unit(t.kind);
    if t.kind == IndexKind::BruteForce {
        rows.push((
            format!("scans all {} atoms, nothing is pruned", t.atoms),
            None,
        ));
        rows.push(("box: bounding box of all atoms".into(), Some(TRACE_HIT)));
    } else {
        rows.push((format!("{unit} scanned, with a hit"), Some(TRACE_HIT)));
        rows.push((format!("{unit} scanned, no hit"), Some(TRACE_EMPTY)));
        if t.kind.uses_kd_config() {
            let text = match pruned_depths(t) {
                Some(d) => format!("subtree pruned (largest: depth {}-{})", d.start(), d.end()),
                None => "subtree pruned (none)".into(),
            };
            rows.push((text, Some(TRACE_PRUNED)));
        }
    }
    rows.extend(
        trace_counters(t)
            .into_iter()
            .map(|(k, v)| (format!("{k}: {v}"), None)),
    );
    let drawable = drawable_regions(t);
    if drawable > TRACE_BOX_BUDGET {
        rows.push((
            format!("drawing {TRACE_BOX_BUDGET} of {drawable} boxes"),
            None,
        ));
    }

    // Backdrop so the text stays readable over boxes and atoms.
    const ROW: f32 = 17.0;
    const WIDTH: f32 = 300.0;
    let (x, y0) = (rect.right() - WIDTH, rect.top() + 30.0);
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(x - 8.0, y0 - 6.0),
            egui::vec2(WIDTH, rows.len() as f32 * ROW + 10.0),
        ),
        4.0,
        Color32::from_black_alpha(190),
    );
    let font = egui::FontId::proportional(13.0);
    for (i, (text, swatch)) in rows.into_iter().enumerate() {
        let y = y0 + i as f32 * ROW;
        if let Some(c) = swatch {
            let r = Rect::from_min_size(Pos2::new(x, y + 2.0), egui::vec2(12.0, 10.0));
            painter.rect_stroke(r, 0.0, Stroke::new(2.0, c), egui::StrokeKind::Inside);
        }
        painter.text(
            Pos2::new(x + 18.0, y),
            egui::Align2::LEFT_TOP,
            text,
            font.clone(),
            Color32::LIGHT_GRAY,
        );
    }
}

/// Number of trace boxes `draw_trace` would draw without the budget.
fn drawable_regions(t: &TraceRun) -> usize {
    let depths = pruned_depths(t);
    t.trace
        .regions
        .iter()
        .filter(|g| {
            g.kind == RegionKind::Scanned || depths.as_ref().is_some_and(|d| d.contains(&g.depth))
        })
        .count()
}

/// Tree depths of the pruned subtrees that are drawn: `PRUNED_LEVELS` levels
/// from the shallowest prune. `None` if nothing was pruned.
fn pruned_depths(t: &TraceRun) -> Option<std::ops::RangeInclusive<u32>> {
    let min = t.trace.pruned().map(|g| g.depth).min()?;
    Some(min..=min + PRUNED_LEVELS - 1)
}

/// What a scanned region is for each index.
fn trace_unit(kind: IndexKind) -> &'static str {
    match kind {
        IndexKind::BruteForce => "atoms",
        IndexKind::UniformGrid | IndexKind::HashGrid => "cells",
        IndexKind::KdTree => "leaves",
        IndexKind::DynamicKdTree => "leaves (+ pending buffer)",
    }
}

/// Counters shown next to the trace; atoms tested is `dist_sq_calls`.
fn trace_counters(t: &TraceRun) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    if t.kind != IndexKind::BruteForce {
        rows.push((
            format!("{} scanned", trace_unit(t.kind)),
            t.trace.num_scanned().to_string(),
        ));
    }
    if t.kind.uses_kd_config() {
        rows.push(("subtrees pruned".into(), t.trace.num_pruned().to_string()));
    }
    rows.push((
        "atoms tested (dist_sq)".into(),
        t.stats.dist_sq_calls.to_string(),
    ));
    rows.push(("hits".into(), t.hits.len().to_string()));
    rows
}

impl App {
    /// Debounced re-run after a radius change: fires once the slider has been
    /// still for the debounce delay, so dragging does not query every frame.
    /// Compare all is not re-run here (it rebuilds every static index); its
    /// table is marked stale instead.
    fn radius_debounce(&mut self, ctx: &egui::Context) {
        let Some(since) = self.radius_dirty_since else {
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
            self.radius_dirty_since = None;
            self.run_query();
        } else {
            // No input may arrive while waiting; make sure a frame runs.
            ctx.request_repaint_after(delay - elapsed);
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.radius_debounce(ui.ctx());
        // Resizable splitter. The scroll area must not shrink to its content:
        // a panel sizes itself to its content, so a shrinking or overly wide
        // content would override the dragged width.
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

fn split_name(s: SplitPolicy) -> &'static str {
    match s {
        SplitPolicy::LongestSpread => "LongestSpread",
        SplitPolicy::Cyclic => "Cyclic",
    }
}

fn fmt_point(p: Point3) -> String {
    format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z)
}

fn fmt_dur(d: Duration) -> String {
    let us = d.as_secs_f64() * 1e6;
    if us < 1000.0 {
        format!("{us:.1} µs")
    } else {
        format!("{:.2} ms", us / 1000.0)
    }
}

fn fmt_build(r: &RunResult) -> String {
    if r.kind.is_dynamic() {
        format!("{} (last)", fmt_dur(r.build_time))
    } else {
        fmt_dur(r.build_time)
    }
}

fn fmt_mem(r: &RunResult) -> String {
    let kib = r.memory_bytes as f64 / 1024.0;
    let star = if r.kind.memory_includes_points() {
        "*"
    } else {
        ""
    };
    format!("{kib:.1} KiB{star}")
}

/// Color with each channel multiplied by `f` (0..1), for depth shading.
fn scale_rgb(rgb: [u8; 3], f: f32) -> Color32 {
    let c = |v: u8| (v as f32 * f.clamp(0.0, 1.0)) as u8;
    Color32::from_rgb(c(rgb[0]), c(rgb[1]), c(rgb[2]))
}
