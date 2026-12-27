//! Left control panel UI sections and display formatters for the GUI.

use std::time::Duration;

use eframe::egui::{self, Color32, RichText};
use protein_pocket_analyzer::SplitPolicy;

use crate::canvas::trace_counters;
use crate::engine::{
    CompareRow, Engine, IndexKind, QUERY_REPEATS, QueryMode, RunResult, SyntheticKind, Verdict,
    verdict, work_ratio,
};
use crate::view::Camera;
use crate::{App, DATA_DIR, DIFF_RED, fmt_point};

/// Preset atom counts for the synthetic point-cloud loader.
const SYNTHETIC_SIZES: [usize; 3] = [2_000, 10_000, 50_000];

impl App {
    pub(crate) fn controls(&mut self, ui: &mut egui::Ui) {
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
        ui.horizontal_wrapped(|ui| {
            ui.label("synthetic:");
            egui::ComboBox::from_id_salt("synthetic_kind")
                .selected_text(self.synthetic_kind.name())
                .show_ui(ui, |ui| {
                    for s in SyntheticKind::ALL {
                        ui.selectable_value(&mut self.synthetic_kind, s, s.name());
                    }
                });
            egui::ComboBox::from_id_salt("synthetic_n")
                .selected_text(format!("N = {}k", self.synthetic_n / 1_000))
                .show_ui(ui, |ui| {
                    for n in SYNTHETIC_SIZES {
                        ui.selectable_value(
                            &mut self.synthetic_n,
                            n,
                            format!("N = {}k", n / 1_000),
                        );
                    }
                });
            if ui.button("Generate").clicked() {
                self.load_synthetic();
            }
        });
        if !self.ligands.is_empty() {
            let mut jump = None;
            ui.horizontal(|ui| {
                ui.label("ligand pocket:");
                let selected_text = self
                    .selected_ligand
                    .and_then(|i| self.ligands.get(i))
                    .map(|p| {
                        format!(
                            "{} {}:{} ({} atoms)",
                            p.res_name, p.chain, p.res_seq, p.count
                        )
                    })
                    .unwrap_or_else(|| "Select ligand…".into());
                egui::ComboBox::from_id_salt("ligand_pocket")
                    .selected_text(selected_text)
                    .show_ui(ui, |ui| {
                        for (i, p) in self.ligands.iter().enumerate() {
                            if ui
                                .selectable_label(
                                    self.selected_ligand == Some(i),
                                    format!(
                                        "{} {}:{} ({} atoms)",
                                        p.res_name, p.chain, p.res_seq, p.count
                                    ),
                                )
                                .clicked()
                            {
                                jump = Some(i);
                            }
                        }
                    });
            });
            if let Some(i) = jump {
                self.jump_to_ligand(i);
            }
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
        ui.horizontal_wrapped(|ui| {
            ui.strong("2. Query");
            ui.selectable_value(&mut self.query_mode, QueryMode::Radius, "Radius");
            ui.selectable_value(&mut self.query_mode, QueryMode::Knn, "k-NN");
            if self.query_mode == QueryMode::Knn && !self.kind.supports_knn() {
                self.kind = IndexKind::KdTree;
            }
            let kinds: &[IndexKind] = match self.query_mode {
                QueryMode::Radius => &IndexKind::ALL,
                QueryMode::Knn => &IndexKind::KNN_ALL,
            };
            egui::ComboBox::from_id_salt("index")
                .selected_text(self.kind.name())
                .show_ui(ui, |ui| {
                    for &k in kinds {
                        ui.selectable_value(&mut self.kind, k, k.name());
                    }
                });
            match self.query_mode {
                QueryMode::Radius => {
                    ui.add(egui::Slider::new(&mut self.radius, 0.5..=20.0).text("r (Å)"))
                }
                QueryMode::Knn => ui.add(egui::Slider::new(&mut self.knn_k, 1..=200).text("k")),
            };
        });
        let num_slots = self.engine.as_ref().map_or(0, Engine::num_slots);
        // The field edits an i64 so that -1 can stand for "free point".
        let current = self.query_atom.map_or(-1, i64::from);
        let mut id = current;
        ui.horizontal(|ui| {
            ui.label("query atom");
            let last_slot = num_slots.saturating_sub(1) as i64;
            ui.add(
                egui::DragValue::new(&mut id)
                    .range(current.min(0)..=last_slot)
                    .custom_formatter(|v, _| {
                        if v < 0.0 {
                            "free point".into()
                        } else {
                            format!("{v:.0}")
                        }
                    }),
            )
            .on_hover_text(
                "Atom id. Or click in the view: an atom selects it, \
                 empty space places a free query point.",
            );
            match (self.live_selection(), self.query) {
                (None, Some(q)) if self.query_atom.is_some() => ui.colored_label(
                    Color32::YELLOW,
                    format!("deleted; q kept at {}", fmt_point(q)),
                ),
                (_, Some(q)) => ui.label(format!("q = {}", fmt_point(q))),
                _ => ui.label("no query point"),
            };
        });
        if id != current
            && let Ok(id) = u32::try_from(id)
        {
            self.select_atom(id);
        }

        egui::CollapsingHeader::new(format!(
            "Build parameters (cell {:.1} Å, {}, leaf {})",
            self.cell_size,
            self.split.name(),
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
                        .selected_text(self.split.name())
                        .show_ui(ui, |ui| {
                            for s in [SplitPolicy::LongestSpread, SplitPolicy::Cyclic] {
                                ui.selectable_value(&mut self.split, s, s.name());
                            }
                        });
                    ui.label("leaf");
                    ui.add(egui::DragValue::new(&mut self.leaf_capacity).range(1..=256));
                });
            });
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
            ui.checkbox(&mut self.light_canvas, "Light canvas");
            if ui.button("Reset view").clicked()
                && let Some(l) = &self.loaded
            {
                self.camera = Camera::fit(l.lo, l.hi);
            }
        });
        if self.show_trace && self.query_mode == QueryMode::Radius {
            ui.horizontal_wrapped(|ui| {
                ui.label("trace:");
                ui.checkbox(&mut self.show_trace_scanned, "Scanned");
                ui.checkbox(&mut self.show_trace_pruned, "Pruned");
                ui.add_enabled(
                    self.show_trace_pruned && self.kind.uses_kd_config(),
                    egui::Slider::new(&mut self.pruned_levels, 1..=10).text("pruned levels"),
                );
            });
        }
        if self.slab && !self.hits_only {
            ui.add(egui::Slider::new(&mut self.slab_thickness, 1.0..=30.0).text("slab (Å)"));
        }
    }

    fn compare_section(&mut self, ui: &mut egui::Ui) {
        if self.compare.is_empty() {
            ui.label("Press \"Compare all indexes\".");
            return;
        }
        match verdict(&self.compare) {
            Verdict::AllAgree { indexes, hits } => ui.label(
                RichText::new(format!(
                    "All {indexes} indexes agree with BruteForce: {hits} hits"
                ))
                .size(17.0)
                .strong()
                .color(Color32::LIGHT_GREEN),
            ),
            Verdict::Mismatch(names) => ui.label(
                RichText::new(format!("MISMATCH: {}", names.join(", ")))
                    .size(17.0)
                    .strong()
                    .color(DIFF_RED),
            ),
        };
        let brute_calls = self
            .compare
            .iter()
            .find(|r| r.result.kind == IndexKind::BruteForce)
            .map_or(0, |r| r.result.stats.dist_sq_calls);
        let fastest = self.compare.iter().map(|r| r.result.query_time).min();
        egui::ScrollArea::horizontal()
            .id_salt("compare_scroll")
            .show(ui, |ui| {
                egui::Grid::new("compare").striped(true).show(ui, |ui| {
                    let headers = [
                        ("index", ""),
                        ("hits", ""),
                        (
                            "distance tests",
                            "Point-to-point distance computations (dist_sq_calls, \
                             the main work metric).",
                        ),
                        (
                            "tests vs brute",
                            "How many times fewer distance tests than BruteForce: \
                             BruteForce's count / this index's count.",
                        ),
                        ("nodes/cells", "Tree nodes or grid cells visited."),
                        (
                            "build",
                            "DynamicKdTree: last full rebuild \
                             (it is updated in place).",
                        ),
                        (
                            "query",
                            &format!(
                                "Median of {QUERY_REPEATS} timed runs, fastest in bold; \
                                 counters come from a single run."
                            ),
                        ),
                        (
                            "wins after",
                            "Queries needed for total time (build + Q × query) to beat \
                             the other static index (KdTree vs UniformGrid).\n\
                             Typical queries/build: 1 (one-shot), 200–10,000 \
                             (benchmarking/pocket scanning), 10³–10⁶ (docking).",
                        ),
                        ("memory", "Index arrays only, except where marked *."),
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
                        if Some(r.query_time) == fastest {
                            bold_monospace(ui, &fmt_dur(r.query_time));
                        } else {
                            ui.monospace(fmt_dur(r.query_time));
                        }
                        let (be_text, be_tip) = break_even_cell(r, &self.compare);
                        let be_label = ui.monospace(be_text);
                        if let Some(tip) = be_tip {
                            be_label.on_hover_text(tip);
                        }
                        memory_label(ui, r);
                        if !row.matches_brute {
                            ui.colored_label(DIFF_RED, "MISMATCH");
                        }
                        ui.end_row();
                    }
                });
            });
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
            (MEMORY_ROW.into(), String::new()), // drawn by `memory_label`
        ];
        if let Some(t) = &self.trace {
            rows.extend(
                trace_counters(t)
                    .into_iter()
                    .filter(|(k, _)| k.contains("scanned") || k.contains("pruned")),
            );
        }
        egui::Grid::new("result")
            .num_columns(4)
            .striped(true)
            .show(ui, |ui| {
                for pair in rows.chunks(2) {
                    for (k, v) in pair {
                        ui.label(k);
                        if k == MEMORY_ROW {
                            memory_label(ui, r);
                        } else {
                            ui.monospace(v);
                        }
                    }
                    ui.end_row();
                }
            });
    }

    fn dynamic_section(&mut self, ui: &mut egui::Ui) {
        ui.strong("4. Dynamic demo");
        let dynamic = self.kind.is_dynamic() && self.query_mode == QueryMode::Radius;
        let (live, pending, tombstones, rebuilds) =
            self.engine.as_ref().map_or((0, 0, 0, 0), |e| {
                let (p, t) = e.dkd_state();
                (e.live_count(), p, t, e.dkd_rebuild_count())
            });
        let dirty = !self.inserted.is_empty()
            || live != self.base_points.len()
            || pending > 0
            || tombstones > 0
            || rebuilds > 0;
        ui.horizontal_wrapped(|ui| {
            let tip = "Select DynamicKdTree (in Radius mode) to enable. \
                       Edits re-run the query and Compare all.";
            if ui
                .add_enabled(dynamic, egui::Button::new("Insert 1"))
                .on_hover_text(tip)
                .on_disabled_hover_text(tip)
                .clicked()
            {
                self.insert_batch(1);
            }
            if ui
                .add_enabled(dynamic, egui::Button::new("+25"))
                .on_hover_text("Insert 25 atoms near the query point.")
                .on_disabled_hover_text(tip)
                .clicked()
            {
                self.insert_batch(25);
            }
            if ui
                .add_enabled(dynamic, egui::Button::new("+100"))
                .on_hover_text("Insert 100 atoms near the query point.")
                .on_disabled_hover_text(tip)
                .clicked()
            {
                self.insert_batch(100);
            }
            let has_atom = self.live_selection().is_some();
            if ui
                .add_enabled(dynamic && has_atom, egui::Button::new("Delete selected"))
                .on_hover_text(tip)
                .on_disabled_hover_text(if has_atom {
                    tip
                } else {
                    "No live atom is selected (free query point or deleted atom)."
                })
                .clicked()
            {
                self.delete_selected();
            }
            if ui
                .add_enabled(dynamic, egui::Button::new("-25"))
                .on_hover_text("Delete up to 25 live atoms (the selected atom first, if any).")
                .on_disabled_hover_text(tip)
                .clicked()
            {
                self.delete_batch(25);
            }
            if ui
                .add_enabled(dirty, egui::Button::new("Reset edits"))
                .on_hover_text("Restore the originally loaded structure/cloud.")
                .clicked()
            {
                self.reset_edits();
            }
        });
    }
}

fn break_even_cell(r: &RunResult, rows: &[CompareRow]) -> (String, Option<String>) {
    let other_kind = match r.kind {
        IndexKind::KdTree => IndexKind::UniformGrid,
        IndexKind::UniformGrid => IndexKind::KdTree,
        _ => return ("—".into(), None),
    };
    let Some(other) = rows
        .iter()
        .find(|row| row.result.kind == other_kind)
        .map(|row| &row.result)
    else {
        return ("—".into(), None);
    };
    let (rb, ob) = (r.build_time.as_secs_f64(), other.build_time.as_secs_f64());
    let (rq, oq) = (r.query_time.as_secs_f64(), other.query_time.as_secs_f64());
    if rq < oq && rb > ob {
        let q = ((rb - ob) / (oq - rq)).ceil() as u64;
        (
            format!("{q} q"),
            Some(format!(
                "Beats {} in total time (build + Q × query) after {q} queries.",
                other_kind.name()
            )),
        )
    } else if rq > oq && rb < ob {
        let q = ((ob - rb) / (rq - oq)).ceil() as u64;
        (
            "—".into(),
            Some(format!(
                "Builds faster than {}, but loses after {q} queries.",
                other_kind.name()
            )),
        )
    } else if rq <= oq && rb <= ob && (rq < oq || rb < ob) {
        (
            "always".into(),
            Some(format!(
                "Faster than {} on both build and query time.",
                other_kind.name()
            )),
        )
    } else if rq >= oq && rb >= ob && (rq > oq || rb > ob) {
        (
            "—".into(),
            Some(format!(
                "Slower than {} on both build and query time.",
                other_kind.name()
            )),
        )
    } else {
        ("—".into(), None)
    }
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

/// Label of the memory row in the result section.
const MEMORY_ROW: &str = "memory";

/// Memory estimate; the asterisk of DynamicKdTree is explained on hover.
fn memory_label(ui: &mut egui::Ui, r: &RunResult) {
    let label = ui.monospace(fmt_mem(r));
    if r.kind.memory_includes_points() {
        label.on_hover_text("includes its own copy of the points");
    }
}

/// Bold monospace text. egui ships no bold font, so the text is painted a
/// second time, shifted by a fraction of a pixel.
fn bold_monospace(ui: &mut egui::Ui, text: &str) {
    let label = ui.label(RichText::new(text).monospace().strong());
    ui.painter().text(
        label.rect.min + egui::vec2(0.7, 0.0),
        egui::Align2::LEFT_TOP,
        text,
        egui::TextStyle::Monospace.resolve(ui.style()),
        ui.visuals().strong_text_color(),
    );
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
