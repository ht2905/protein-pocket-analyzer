//! 3D orthographic viewport and search-trace overlay rendering.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke};
use protein_pocket_analyzer::{Point3, RegionKind};

use crate::engine::{IndexKind, QueryMode, TraceRun};
use crate::view::{
    Camera, DRAW_BUDGET, box_edges, convex_hull, depth_t, in_slab, keep_in_sample, pick_nearest,
};
use crate::{App, DIFF_RED};

const PICK_RADIUS_PX: f32 = 8.0;
/// Search-trace colours: scanned with a hit, scanned without a hit, pruned.
const TRACE_HIT: Color32 = Color32::from_rgba_premultiplied(60, 170, 90, 190);
const TRACE_EMPTY: Color32 = Color32::from_rgba_premultiplied(60, 90, 130, 140);
const TRACE_PRUNED: Color32 = Color32::from_rgba_premultiplied(150, 90, 210, 210);
/// Translucent fill of pruned subtrees: the space the query never looked at.
const TRACE_PRUNED_FILL: Color32 = Color32::from_rgba_premultiplied(12, 7, 18, 20);
/// Light (alabaster) canvas palette matching the editorial slide deck.
const CANVAS_LIGHT: Color32 = Color32::from_rgb(0xFA, 0xF8, 0xF5);
const TRACE_HIT_LIGHT: Color32 = Color32::from_rgba_premultiplied(27, 120, 55, 220);
const TRACE_EMPTY_LIGHT: Color32 = Color32::from_rgba_premultiplied(60, 85, 115, 175);
const TRACE_PRUNED_LIGHT: Color32 = Color32::from_rgba_premultiplied(120, 55, 175, 210);
const TRACE_PRUNED_FILL_LIGHT: Color32 = Color32::from_rgba_premultiplied(120, 70, 180, 18);
const OVERLAY_FONT_PX: f32 = 13.0;
const QUERY_RED: Color32 = Color32::from_rgb(255, 60, 60);
/// At most this many trace boxes are drawn per frame (12 line segments each).
const TRACE_BOX_BUDGET: usize = 4000;

impl App {
    pub(crate) fn view(&mut self, ui: &mut egui::Ui) {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = resp.rect;
        let palette = CanvasPalette::for_theme(self.light_canvas);
        let overlay_font = egui::FontId::proportional(OVERLAY_FONT_PX);
        painter.rect_filled(rect, 0.0, palette.bg);
        let Some(engine) = &self.engine else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Load a structure to begin.",
                egui::FontId::proportional(18.0),
                palette.overlay_text,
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
            self.projection.atoms = atoms;
            self.projection.key = Some(key);
        }

        // Single far-to-near pass over projected atoms using O(1) hit_mask:
        // draw context atoms immediately and collect hit atoms (preserving
        // depth order) to paint on top of the search-trace boxes.
        let radius = self.camera.radius;
        let live = self.projection.atoms.len();
        let sampling = live > DRAW_BUDGET;
        let query_depth = self.query.map(|q| self.camera.project(q, rect).1);
        let slab = if self.slab { query_depth } else { None };
        let mut drawn_context = 0usize;
        let mut hit_draws: Vec<(Pos2, f32)> =
            Vec::with_capacity(self.last.as_ref().map_or(0, |r| r.hits.len()));

        for &(id, p, d) in &self.projection.atoms {
            if self.is_hit(id) {
                hit_draws.push((p, d));
                continue;
            }
            if self.hits_only
                || slab.is_some_and(|qd| !in_slab(d, qd, self.slab_thickness))
                || (sampling && !keep_in_sample(id, live, DRAW_BUDGET))
            {
                continue;
            }
            let t = depth_t(d, radius);
            let color = if self.inserted.contains(&id) {
                scale_rgb(
                    palette.inserted_rgb,
                    palette.inserted_base + (1.0 - palette.inserted_base) * t,
                )
            } else {
                Color32::from_gray((palette.context_base + palette.context_span * t) as u8)
            };
            painter.circle_filled(p, 1.0 + 1.2 * t, color);
            drawn_context += 1;
        }

        // Picking (display work only, not counted in QueryStats). A visible atom
        // near the click wins; atoms hidden by "Hits only" or "Slab" do not
        // count. Otherwise the click places a free query point.
        let clicked = resp
            .interact_pointer_pos()
            .filter(|_| resp.clicked())
            .map(|pos| {
                let hidden = |id, d| {
                    !self.is_hit(id)
                        && (self.hits_only
                            || slab.is_some_and(|qd| !in_slab(d, qd, self.slab_thickness)))
                };
                let visible = self
                    .projection
                    .atoms
                    .iter()
                    .filter(|&&(id, _, d)| !hidden(id, d))
                    .map(|&(id, p, _)| (id, p));
                match pick_nearest(visible, pos, PICK_RADIUS_PX) {
                    Some(id) => Clicked::Atom(id),
                    None => Clicked::Empty(self.camera.unproject(pos, rect)),
                }
            });

        let trace_opts = TraceOpts {
            show_scanned: self.show_trace_scanned,
            show_pruned: self.show_trace_pruned,
            pruned_levels: self.pruned_levels,
        };
        if self.show_trace
            && let Some(t) = &self.trace
        {
            draw_trace(&painter, t, &self.camera, rect, &palette, trace_opts);
        }
        for (p, d) in hit_draws {
            let t = depth_t(d, radius);
            painter.circle_filled(
                p,
                2.5 + 2.0 * t,
                scale_rgb(
                    palette.hit_rgb,
                    palette.hit_base + (1.0 - palette.hit_base) * t,
                ),
            );
        }
        if sampling && !self.hits_only {
            painter.text(
                rect.left_top() + egui::vec2(8.0, 8.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "{live} atoms: drawing a fixed subsample of ~{DRAW_BUDGET} context atoms \
                     ({drawn_context} shown); hits are always drawn"
                ),
                overlay_font.clone(),
                palette.overlay_text,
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
            let draw_r = match self.query_mode {
                QueryMode::Radius => self.radius,
                QueryMode::Knn => self.knn_radius,
            };
            let red = Stroke::new(1.5, QUERY_RED);
            if draw_r > 0.0 {
                painter.circle_stroke(c, draw_r * s, Stroke::new(1.0, QUERY_RED));
            }
            painter.line_segment([c - egui::vec2(7.0, 0.0), c + egui::vec2(7.0, 0.0)], red);
            painter.line_segment([c - egui::vec2(0.0, 7.0), c + egui::vec2(0.0, 7.0)], red);
        }

        // Compact colour legend.
        let mut at = rect.left_bottom() + egui::vec2(14.0, -16.0);
        for (color, text) in [
            (scale_rgb(palette.hit_rgb, 1.0), "hits"),
            (QUERY_RED, "query + sphere"),
            (scale_rgb(palette.inserted_rgb, 1.0), "inserted"),
        ] {
            painter.circle_filled(at, 4.0, color);
            let label = painter.text(
                at + egui::vec2(9.0, 0.0),
                egui::Align2::LEFT_CENTER,
                text,
                overlay_font.clone(),
                palette.overlay_text,
            );
            at.x = label.right() + 18.0;
        }

        let mode_label = match self.query_mode {
            QueryMode::Radius => format!("r = {:.1} Å", self.radius),
            QueryMode::Knn => format!("k = {} (r_k = {:.2} Å)", self.knn_k, self.knn_radius),
        };
        painter.text(
            rect.right_top() + egui::vec2(-8.0, 8.0),
            egui::Align2::RIGHT_TOP,
            format!(
                "{mode_label}   zoom {:.1}x  ({:.1} px/Å)",
                self.camera.zoom,
                self.camera.scale(rect)
            ),
            overlay_font,
            palette.overlay_text,
        );

        if self.show_trace
            && let Some(t) = &self.trace
        {
            draw_trace_legend(&painter, t, rect, &palette, trace_opts);
        }

        match clicked {
            Some(Clicked::Atom(id)) => self.select_atom(id),
            Some(Clicked::Empty(q)) => self.select_free_point(q),
            None => {}
        }
    }
}

/// What a click on the canvas landed on.
enum Clicked {
    Atom(u32),
    /// No visible atom nearby; the unprojected world position.
    Empty(Point3),
}

/// Colours for the 3D viewport in dark and light (alabaster) modes.
struct CanvasPalette {
    bg: Color32,
    context_base: f32,
    context_span: f32,
    inserted_rgb: [u8; 3],
    inserted_base: f32,
    hit_rgb: [u8; 3],
    hit_base: f32,
    overlay_text: Color32,
    legend_bg: Color32,
    legend_border: Stroke,
    legend_text: Color32,
    trace_hit: Color32,
    trace_empty: Color32,
    trace_pruned: Color32,
    trace_pruned_fill: Color32,
}

impl CanvasPalette {
    fn for_theme(light: bool) -> Self {
        if light {
            Self {
                bg: CANVAS_LIGHT,
                context_base: 185.0,
                context_span: -95.0,
                inserted_rgb: [20, 120, 185],
                inserted_base: 0.65,
                hit_rgb: [215, 105, 15],
                hit_base: 0.75,
                overlay_text: Color32::from_rgb(0x3D, 0x4A, 0x52),
                legend_bg: Color32::from_rgba_unmultiplied(0xFA, 0xF8, 0xF5, 235),
                legend_border: Stroke::new(1.0, Color32::from_rgb(0xC8, 0xC4, 0xBC)),
                legend_text: Color32::from_rgb(0x1A, 0x20, 0x24),
                trace_hit: TRACE_HIT_LIGHT,
                trace_empty: TRACE_EMPTY_LIGHT,
                trace_pruned: TRACE_PRUNED_LIGHT,
                trace_pruned_fill: TRACE_PRUNED_FILL_LIGHT,
            }
        } else {
            Self {
                bg: Color32::from_gray(18),
                context_base: 45.0,
                context_span: 85.0,
                inserted_rgb: [80, 200, 255],
                inserted_base: 0.5,
                hit_rgb: [255, 170, 40],
                hit_base: 0.6,
                overlay_text: Color32::GRAY,
                legend_bg: Color32::from_black_alpha(190),
                legend_border: Stroke::NONE,
                legend_text: Color32::LIGHT_GRAY,
                trace_hit: TRACE_HIT,
                trace_empty: TRACE_EMPTY,
                trace_pruned: TRACE_PRUNED,
                trace_pruned_fill: TRACE_PRUNED_FILL,
            }
        }
    }
}

/// Allocate `budget` across trace layers in reverse priority
/// (`Scanned+Hit` -> `Scanned+Empty` -> `Pruned`) and return counts to draw.
fn trace_layer_quotas(
    hit: usize,
    empty: usize,
    pruned: usize,
    budget: usize,
) -> (usize, usize, usize) {
    let take_hit = hit.min(budget);
    let rem = budget - take_hit;
    let take_empty = empty.min(rem);
    let take_pruned = pruned.min(rem - take_empty);
    (take_hit, take_empty, take_pruned)
}

#[derive(Clone, Copy)]
struct TraceOpts {
    show_scanned: bool,
    show_pruned: bool,
    pruned_levels: u32,
}

fn draw_trace(
    painter: &egui::Painter,
    t: &TraceRun,
    cam: &Camera,
    rect: Rect,
    palette: &CanvasPalette,
    opts: TraceOpts,
) {
    let drawn_depths = pruned_depths(t, opts.pruned_levels);
    let mut hit = Vec::new();
    let mut empty = Vec::new();
    let mut pruned = Vec::new();
    for g in &t.trace.regions {
        match g.kind {
            RegionKind::Scanned if opts.show_scanned && g.hits > 0 => hit.push(g),
            RegionKind::Scanned if opts.show_scanned => empty.push(g),
            RegionKind::Pruned
                if opts.show_pruned
                    && drawn_depths.as_ref().is_some_and(|d| d.contains(&g.depth)) =>
            {
                pruned.push(g);
            }
            _ => {}
        }
    }
    let (take_hit, take_empty, take_pruned) =
        trace_layer_quotas(hit.len(), empty.len(), pruned.len(), TRACE_BOX_BUDGET);
    let layers = [
        (&pruned[..take_pruned], palette.trace_pruned, 1.0, true),
        (&empty[..take_empty], palette.trace_empty, 1.0, false),
        (&hit[..take_hit], palette.trace_hit, 1.5, false),
    ];
    for (regions, color, width, fill_pruned) in layers {
        let stroke = Stroke::new(width, color);
        for g in regions {
            let edges = box_edges(&g.aabb, cam, rect);
            if fill_pruned {
                let corners: Vec<Pos2> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
                painter.add(egui::Shape::convex_polygon(
                    convex_hull(&corners),
                    palette.trace_pruned_fill,
                    Stroke::NONE,
                ));
            }
            for (a, b) in edges {
                painter.line_segment([a, b], stroke);
            }
        }
    }
}

fn draw_trace_legend(
    painter: &egui::Painter,
    t: &TraceRun,
    rect: Rect,
    palette: &CanvasPalette,
    opts: TraceOpts,
) {
    let mut rows: Vec<(String, Option<Color32>)> =
        vec![(format!("Search trace: {}", t.kind.name()), None)];
    let unit = trace_unit(t.kind);
    if t.kind == IndexKind::BruteForce {
        rows.push((
            format!("scans all {} atoms, nothing is pruned", t.atoms),
            None,
        ));
        if opts.show_scanned {
            rows.push((
                "box: bounding box of all atoms".into(),
                Some(palette.trace_hit),
            ));
        } else {
            rows.push(("box: bounding box (hidden)".into(), None));
        }
    } else {
        if opts.show_scanned {
            rows.push((
                format!("{unit} scanned, with a hit"),
                Some(palette.trace_hit),
            ));
            rows.push((format!("{unit} scanned, no hit"), Some(palette.trace_empty)));
        } else {
            rows.push((format!("{unit} scanned (hidden)"), None));
        }
        if t.kind.uses_kd_config() {
            if opts.show_pruned {
                let text = match pruned_depths(t, opts.pruned_levels) {
                    Some(d) => format!("subtree pruned (largest: depth {}-{})", d.start(), d.end()),
                    None => "subtree pruned (none)".into(),
                };
                rows.push((text, Some(palette.trace_pruned)));
            } else {
                rows.push(("subtree pruned (hidden)".into(), None));
            }
        }
    }
    rows.extend(
        trace_counters(t)
            .into_iter()
            .map(|(k, v)| (format!("{k}: {v}"), None)),
    );
    let drawable = drawable_regions(t, opts);
    if drawable > TRACE_BOX_BUDGET {
        rows.push((
            format!("drawing {TRACE_BOX_BUDGET} of {drawable} boxes"),
            None,
        ));
    }

    let row_h = (OVERLAY_FONT_PX + 4.0).ceil();
    let width = 300.0;
    let (x, y0) = (rect.right() - width, rect.top() + 30.0);
    let bg_rect = Rect::from_min_size(
        Pos2::new(x - 8.0, y0 - 6.0),
        egui::vec2(width, rows.len() as f32 * row_h + 10.0),
    );
    painter.rect_filled(bg_rect, 4.0, palette.legend_bg);
    if palette.legend_border != Stroke::NONE {
        painter.rect_stroke(
            bg_rect,
            4.0,
            palette.legend_border,
            egui::StrokeKind::Inside,
        );
    }
    let font = egui::FontId::proportional(OVERLAY_FONT_PX);
    for (i, (text, swatch)) in rows.into_iter().enumerate() {
        let y = y0 + i as f32 * row_h;
        if let Some(c) = swatch {
            let r = Rect::from_min_size(Pos2::new(x, y + 2.0), egui::vec2(12.0, 10.0));
            painter.rect_stroke(r, 0.0, Stroke::new(2.0, c), egui::StrokeKind::Inside);
        }
        painter.text(
            Pos2::new(x + 18.0, y),
            egui::Align2::LEFT_TOP,
            text,
            font.clone(),
            palette.legend_text,
        );
    }
}

fn drawable_regions(t: &TraceRun, opts: TraceOpts) -> usize {
    let depths = pruned_depths(t, opts.pruned_levels);
    t.trace
        .regions
        .iter()
        .filter(|g| match g.kind {
            RegionKind::Scanned => opts.show_scanned,
            RegionKind::Pruned => {
                opts.show_pruned && depths.as_ref().is_some_and(|d| d.contains(&g.depth))
            }
        })
        .count()
}

fn pruned_depths(t: &TraceRun, levels: u32) -> Option<std::ops::RangeInclusive<u32>> {
    let min = t.trace.pruned().map(|g| g.depth).min()?;
    let span = levels.max(1) - 1;
    Some(min..=min + span)
}

fn trace_unit(kind: IndexKind) -> &'static str {
    match kind {
        IndexKind::BruteForce => "atoms",
        IndexKind::UniformGrid => "cells",
        IndexKind::KdTree => "leaves",
        IndexKind::DynamicKdTree => "leaves (+ pending buffer)",
    }
}

pub(crate) fn trace_counters(t: &TraceRun) -> Vec<(String, String)> {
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

fn scale_rgb(rgb: [u8; 3], f: f32) -> Color32 {
    let c = |v: u8| (v as f32 * f.clamp(0.0, 1.0)) as u8;
    Color32::from_rgb(c(rgb[0]), c(rgb[1]), c(rgb[2]))
}

#[cfg(test)]
mod tests {
    use super::trace_layer_quotas;

    #[test]
    fn trace_budget_prioritizes_hit_then_empty_then_pruned() {
        assert_eq!(trace_layer_quotas(120, 500, 5000, 4000), (120, 500, 3380));
        assert_eq!(trace_layer_quotas(120, 4500, 5000, 4000), (120, 3880, 0));
        assert_eq!(trace_layer_quotas(4200, 500, 5000, 4000), (4000, 0, 0));
        assert_eq!(trace_layer_quotas(10, 20, 30, 4000), (10, 20, 30));
    }
}
