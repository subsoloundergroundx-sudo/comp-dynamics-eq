//! Minimal dark GUI: spectrum, EQ curve with draggable nodes, and a strip for dynamics.
//!  - drag a node: horizontal = frequency, vertical = max gain
//!  - scroll over a node: Q
//!  - double-click a node: on / off

use crate::dsp::{NUM_BANDS, band_response_db};
use crate::{CompDynamicsEqParams, RING_SIZE, Shared};
use nice_plug::context::gui::GuiContext;
use nice_plug::prelude::*;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use nice_plug_egui::{EguiNiceSettings, NiceEguiApp};
use realfft::{RealFftPlanner, RealToComplex};
use realfft::num_complex::Complex;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const FFT_N: usize = 4096;
const FREQ_MIN: f32 = 20.0;
const FREQ_MAX: f32 = 20_000.0;
const DB_MIN: f32 = -24.0;
const DB_MAX: f32 = 24.0;
const SPEC_DB_MIN: f32 = -100.0;
const SPEC_DB_MAX: f32 = 0.0;
const PLOT_H: f32 = 300.0;

const BG: Color32 = Color32::from_rgb(11, 13, 16);
const GRID: Color32 = Color32::from_rgb(30, 34, 41);
const ZERO: Color32 = Color32::from_rgb(58, 64, 74);
const SPEC: Color32 = Color32::from_rgba_premultiplied(90, 110, 130, 150);
const CURVE: Color32 = Color32::from_rgb(230, 236, 244);
const NODE: Color32 = Color32::from_rgb(120, 200, 255);
const NODE_OFF: Color32 = Color32::from_rgb(70, 76, 86);
const LIVE: Color32 = Color32::from_rgb(255, 120, 90);
const TEXT: Color32 = Color32::from_rgb(150, 158, 170);

pub fn settings() -> EguiNiceSettings {
    EguiNiceSettings::default().with_tile("Comp Dynamics EQ")
}

pub struct EqGui {
    params: Arc<CompDynamicsEqParams>,
    shared: Arc<Shared>,
    gui_ctx: Option<GuiContext>,
    fft: Arc<dyn RealToComplex<f32>>,
    fft_in: Vec<f32>,
    fft_out: Vec<Complex<f32>>,
    spec_db: Vec<f32>,
    window: Vec<f32>,
    selected: usize,
    dragging: bool,
    update: crate::updater::SharedState,
    update_started: bool,
    update_hidden: bool,
    popup_band: Option<usize>,
    last_rect: Rect,
}

impl EqGui {
    pub fn new(params: Arc<CompDynamicsEqParams>, shared: Arc<Shared>) -> Self {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(FFT_N);
        let window = (0..FFT_N)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (FFT_N as f32 - 1.0)).cos())
            .collect();
        Self {
            params,
            shared,
            gui_ctx: None,
            fft_in: fft.make_input_vec(),
            fft_out: fft.make_output_vec(),
            fft,
            spec_db: vec![SPEC_DB_MIN; FFT_N / 2 + 1],
            window,
            selected: 0,
            dragging: false,
            update: crate::updater::new_state(),
            update_started: false,
            update_hidden: false,
            popup_band: None,
            last_rect: Rect::from_min_size(Pos2::ZERO, Vec2::ZERO),
        }
    }

    fn band_popup(&mut self, ctx: &egui::Context) {
        let Some(b) = self.popup_band else { return };
        let anchor = self.node_pos(self.last_rect, b) + Vec2::new(14.0, -60.0);
        let live_now = f32::from_bits(self.shared.live_gain_db[b].load(Ordering::Relaxed));
        let mut open = true;
        let frame = egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(22, 26, 32, 215))
            .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(140, 190, 235, 110)))
            .corner_radius(10.0)
            .inner_margin(12.0);
        egui::Window::new(format!("Dynamic EQ · Band {}", b + 1))
            .open(&mut open)
            .frame(frame)
            .collapsible(false)
            .resizable(false)
            .fixed_pos(anchor)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(format!("Dynamic gain  {:+.1} dB", live_now)).color(LIVE));
                let band = &self.params.bands[b];
                let mut thr = band.threshold.value();
                if ui.add(egui::Slider::new(&mut thr, -60.0..=0.0).text("Threshold").suffix(" dB")).changed() {
                    self.set_float(&band.threshold, thr);
                }
                let mut ratio = band.ratio.value();
                if ui.add(egui::Slider::new(&mut ratio, 1.0..=20.0).text("Ratio")).changed() {
                    self.set_float(&band.ratio, ratio);
                }
                let mut att = band.attack.value();
                if ui.add(egui::Slider::new(&mut att, 0.1..=200.0).text("Attack").suffix(" ms")).changed() {
                    self.set_float(&band.attack, att);
                }
                let mut rel = band.release.value();
                if ui.add(egui::Slider::new(&mut rel, 5.0..=2000.0).text("Release").suffix(" ms")).changed() {
                    self.set_float(&band.release, rel);
                }
            });
        if !open {
            self.popup_band = None;
        }
    }

    fn update_bar(&mut self, ctx: &egui::Context) {
        use crate::updater::UpdateState;
        let state = self.update.lock().map(|g| g.clone()).unwrap_or(UpdateState::Idle);
        let (title, body, url) = match &state {
            UpdateState::Available { build, url } => (
                "Atualização disponível",
                format!("Build {build} do Comp Dynamics EQ está no GitHub."),
                Some(url.clone()),
            ),
            UpdateState::Downloading => ("Atualizando", "Baixando a nova versão…".to_string(), None),
            UpdateState::Ready => ("Atualizado", "Reinicie a DAW para carregar a nova versão.".to_string(), None),
            UpdateState::Error(e) => ("Falha na atualização", e.clone(), None),
            _ => return,
        };
        if self.update_hidden {
            return;
        }
        let mut open = true;
        egui::Window::new(title)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .collapsible(false)
            .resizable(false)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(body).size(12.0).color(TEXT));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if let Some(url) = &url {
                        if ui.button("Atualizar agora").clicked() {
                            crate::updater::install_in_background(self.update.clone(), url.clone());
                        }
                        if ui.button("Depois").clicked() {
                            self.update_hidden = true;
                        }
                    } else if ui.button("OK").clicked() {
                        self.update_hidden = true;
                    }
                });
            });
        if !open {
            self.update_hidden = true;
        }
    }

    // ---- parameter writes (gesture wrapped per call) ----
    fn set_float(&self, p: &FloatParam, v: f32) {
        if let Some(ctx) = &self.gui_ctx {
            let setter = ctx.param_setter();
            setter.begin_set_parameter(p);
            setter.set_parameter(p, v);
            setter.end_set_parameter(p);
        }
    }

    fn set_bool(&self, p: &BoolParam, v: bool) {
        if let Some(ctx) = &self.gui_ctx {
            let setter = ctx.param_setter();
            setter.begin_set_parameter(p);
            setter.set_parameter(p, v);
            setter.end_set_parameter(p);
        }
    }

    // ---- mapping helpers ----
    fn x_of(rect: Rect, f: f32) -> f32 {
        rect.left() + rect.width() * (f / FREQ_MIN).ln() / (FREQ_MAX / FREQ_MIN).ln()
    }

    fn freq_of(rect: Rect, x: f32) -> f32 {
        let t = ((x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        FREQ_MIN * (FREQ_MAX / FREQ_MIN).powf(t)
    }

    fn y_of(rect: Rect, db: f32, lo: f32, hi: f32) -> f32 {
        let t = ((db - lo) / (hi - lo)).clamp(0.0, 1.0);
        rect.bottom() - t * rect.height()
    }

    fn db_of(rect: Rect, y: f32, lo: f32, hi: f32) -> f32 {
        let t = ((rect.bottom() - y) / rect.height()).clamp(0.0, 1.0);
        lo + t * (hi - lo)
    }

    fn node_pos(&self, rect: Rect, b: usize) -> Pos2 {
        let band = &self.params.bands[b];
        Pos2::new(
            Self::x_of(rect, band.freq.value()),
            Self::y_of(rect, band.max_gain.value(), DB_MIN, DB_MAX),
        )
    }

    fn nearest_node(&self, rect: Rect, p: Pos2) -> Option<usize> {
        (0..NUM_BANDS)
            .map(|b| (b, self.node_pos(rect, b).distance(p)))
            .filter(|(_, d)| *d < 14.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(b, _)| b)
    }

    // ---- spectrum from the audio ring buffer (GUI thread) ----
    fn update_spectrum(&mut self) {
        let end = self.shared.write_pos.load(Ordering::Acquire);
        for i in 0..FFT_N {
            // oldest-to-newest ending at `end`
            let idx = (end + RING_SIZE - FFT_N + i) & (RING_SIZE - 1);
            let s = f32::from_bits(self.shared.ring[idx].load(Ordering::Relaxed));
            self.fft_in[i] = s * self.window[i];
        }
        if self.fft.process(&mut self.fft_in, &mut self.fft_out).is_err() {
            return;
        }
        let norm = 2.0 / FFT_N as f32;
        for (k, c) in self.fft_out.iter().enumerate() {
            let mag = c.norm() * norm;
            let db = 20.0 * mag.max(1e-9).log10();
            let prev = self.spec_db[k];
            // fast attack, slow release
            self.spec_db[k] = if db > prev { db } else { prev * 0.85 + db * 0.15 };
        }
    }

    fn band_settings(&self, b: usize) -> crate::dsp::BandSettings {
        self.params.bands[b].settings()
    }
}

impl NiceEguiApp for EqGui {
    fn build(
        &mut self,
        egui_ctx: egui::Context,
        nice_gui_ctx: GuiContext,
        _frame: &mut nice_plug_egui::Frame,
    ) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        self.gui_ctx = Some(nice_gui_ctx);
        {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "inter".to_owned(),
                std::sync::Arc::new(egui::FontData::from_static(include_bytes!("../assets/fonts/Inter-Regular.ttf"))),
            );
            fonts.font_data.insert(
                "inter_semibold".to_owned(),
                std::sync::Arc::new(egui::FontData::from_static(include_bytes!("../assets/fonts/Inter-SemiBold.ttf"))),
            );
            fonts.families.entry(egui::FontFamily::Proportional).or_default().insert(0, "inter".to_owned());
            fonts.families.entry(egui::FontFamily::Name("semibold".into())).or_default().push("inter_semibold".to_owned());
            egui_ctx.set_fonts(fonts);
        }
        if !self.update_started {
            self.update_started = true;
            crate::updater::check_in_background(self.update.clone());
        }
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG;
        visuals.window_fill = BG;
        visuals.extreme_bg_color = Color32::from_rgb(20, 23, 28);
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(28, 32, 38);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(40, 46, 55);
        visuals.selection.bg_fill = Color32::from_rgb(70, 110, 150);
        egui_ctx.set_visuals(visuals);
        Ok(())
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut nice_plug_egui::Frame) {
        self.update_bar(ui.ctx());
        self.band_popup(ui.ctx());
        let sample_rate = self.shared.sample_rate.load(Ordering::Relaxed) as f32;
        self.update_spectrum();

        let width = ui.available_width();
        let (outer, resp) = ui.allocate_exact_size(Vec2::new(width, PLOT_H), Sense::click_and_drag());
        let rect = outer.shrink2(Vec2::new(10.0, 10.0));
        self.last_rect = rect;
        let painter = ui.painter_at(outer);

        painter.rect_filled(outer, 6.0, BG);

        // grid
        for f in [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0] {
            let x = Self::x_of(rect, f);
            painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, GRID));
        }
        for db in [-18.0, -12.0, -6.0, 6.0, 12.0, 18.0] {
            let y = Self::y_of(rect, db, DB_MIN, DB_MAX);
            painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1.0, GRID));
        }
        let zy = Self::y_of(rect, 0.0, DB_MIN, DB_MAX);
        painter.line_segment([Pos2::new(rect.left(), zy), Pos2::new(rect.right(), zy)], Stroke::new(1.0, ZERO));

        // spectrum (background, faint)
        let bin_hz = sample_rate / FFT_N as f32;
        let mut spec_pts = Vec::with_capacity(rect.width() as usize);
        for px in 0..(rect.width() as usize) {
            let x = rect.left() + px as f32;
            let f = Self::freq_of(rect, x);
            let k = ((f / bin_hz).round() as usize).clamp(1, self.spec_db.len() - 1);
            let y = Self::y_of(rect, self.spec_db[k], SPEC_DB_MIN, SPEC_DB_MAX);
            spec_pts.push(Pos2::new(x, y));
        }
        painter.add(egui::Shape::line(spec_pts, Stroke::new(1.2, SPEC)));

        // combined static curve
        let mut curve = Vec::with_capacity(rect.width() as usize / 2);
        let settings: Vec<_> = (0..NUM_BANDS).map(|b| self.band_settings(b)).collect();
        for px in (0..(rect.width() as usize)).step_by(2) {
            let x = rect.left() + px as f32;
            let f = Self::freq_of(rect, x);
            let db: f32 = settings.iter().map(|s| band_response_db(s, sample_rate, f)).sum();
            curve.push(Pos2::new(x, Self::y_of(rect, db.clamp(DB_MIN, DB_MAX), DB_MIN, DB_MAX)));
        }
        painter.add(egui::Shape::line(curve, Stroke::new(1.8, CURVE)));

        // live dynamic gain: a curve that moves with compression, plus a marker per node
        let live: Vec<f32> = (0..NUM_BANDS)
            .map(|b| f32::from_bits(self.shared.live_gain_db[b].load(Ordering::Relaxed)))
            .collect();
        if live.iter().any(|v| v.abs() > 0.05) {
            let mut dyn_settings = settings.clone();
            for b in 0..NUM_BANDS {
                dyn_settings[b].max_gain_db += live[b];
            }
            let mut dcurve = Vec::with_capacity(rect.width() as usize / 2);
            for px in (0..(rect.width() as usize)).step_by(2) {
                let x = rect.left() + px as f32;
                let f = Self::freq_of(rect, x);
                let db: f32 = dyn_settings.iter().map(|s| band_response_db(s, sample_rate, f)).sum();
                dcurve.push(Pos2::new(x, Self::y_of(rect, db.clamp(DB_MIN, DB_MAX), DB_MIN, DB_MAX)));
            }
            painter.add(egui::Shape::line(dcurve, Stroke::new(1.2, LIVE)));
        }
        for b in 0..NUM_BANDS {
            if settings[b].enabled && live[b].abs() > 0.05 {
                let p = self.node_pos(rect, b);
                let ly = Self::y_of(rect, self.params.bands[b].max_gain.value() + live[b], DB_MIN, DB_MAX);
                painter.line_segment([p, Pos2::new(p.x, ly)], Stroke::new(2.0, LIVE));
                painter.circle_filled(Pos2::new(p.x, ly), 3.0, LIVE);
            }
        }

        // nodes
        for b in 0..NUM_BANDS {
            let p = self.node_pos(rect, b);
            let on = settings[b].enabled;
            let r = if b == self.selected { 6.5 } else { 5.0 };
            let col = if on { NODE } else { NODE_OFF };
            painter.circle_filled(p, r, col);
            if b == self.selected {
                painter.circle_stroke(p, r + 3.0, Stroke::new(1.0, col));
            }
            painter.text(
                p + Vec2::new(0.0, -14.0),
                egui::Align2::CENTER_CENTER,
                format!("{}", b + 1),
                egui::FontId::proportional(11.0),
                TEXT,
            );
        }

        // readout for the selected band
        let sel = &self.params.bands[self.selected];
        painter.text(
            Pos2::new(rect.left(), outer.top() + 2.0),
            egui::Align2::LEFT_TOP,
            format!(
                "{}   {:.0} Hz   Q {:.2}   {:+.1} dB",
                self.selected + 1,
                sel.freq.value(),
                sel.q.value(),
                sel.max_gain.value()
            ),
            egui::FontId::proportional(12.0),
            CURVE,
        );

        // mouse: node interaction
        if let Some(pos) = resp.interact_pointer_pos() {
            if resp.drag_started() {
                if let Some(b) = self.nearest_node(rect, pos) {
                    self.selected = b;
                    self.dragging = true;
                }
            }
            if resp.double_clicked() {
                if let Some(b) = self.nearest_node(rect, pos) {
                    let on = self.params.bands[b].on.value();
                    self.set_bool(&self.params.bands[b].on, !on);
                }
            }
            if self.dragging && resp.dragged() {
                let f = Self::freq_of(rect, pos.x);
                let g = Self::db_of(rect, pos.y, DB_MIN, DB_MAX);
                let band = &self.params.bands[self.selected];
                self.set_float(&band.freq, f);
                self.set_float(&band.max_gain, g);
            }
        }
        if resp.drag_stopped() {
            self.dragging = false;
        }
        if resp.secondary_clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.popup_band = self.nearest_node(rect, pos);
            }
        }
        if let Some(pos) = resp.hover_pos() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                if let Some(b) = self.nearest_node(rect, pos) {
                    let band = &self.params.bands[b];
                    let q = (band.q.value() * (1.0 + scroll * 0.01)).clamp(0.1, 18.0);
                    self.set_float(&band.q, q);
                }
            }
        }

        ui.add_space(10.0);

        // dynamics strip for the selected band
        ui.horizontal(|ui| {
            let band = &self.params.bands[self.selected];
            ui.label(egui::RichText::new("Threshold").color(TEXT));
            let mut thr = band.threshold.value();
            if ui.add(egui::Slider::new(&mut thr, -60.0..=0.0).suffix(" dB")).changed() {
                self.set_float(&band.threshold, thr);
            }
            ui.label(egui::RichText::new("Ratio").color(TEXT));
            let mut ratio = band.ratio.value();
            if ui.add(egui::Slider::new(&mut ratio, 1.0..=20.0)).changed() {
                self.set_float(&band.ratio, ratio);
            }
            ui.label(egui::RichText::new("Attack").color(TEXT));
            let mut att = band.attack.value();
            if ui.add(egui::Slider::new(&mut att, 0.1..=200.0).suffix(" ms")).changed() {
                self.set_float(&band.attack, att);
            }
            ui.label(egui::RichText::new("Release").color(TEXT));
            let mut rel = band.release.value();
            if ui.add(egui::Slider::new(&mut rel, 5.0..=2000.0).suffix(" ms")).changed() {
                self.set_float(&band.release, rel);
            }
        });
        ui.horizontal(|ui| {
            let band = &self.params.bands[self.selected];
            ui.label(egui::RichText::new("Mode").color(TEXT));
            let mut mode = band.mode.value();
            let before = mode;
            egui::ComboBox::from_id_salt("mode")
                .selected_text(format!("{:?}", mode))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut mode, crate::ModeParam::Static, "Static");
                    ui.selectable_value(&mut mode, crate::ModeParam::Down, "Down");
                    ui.selectable_value(&mut mode, crate::ModeParam::Up, "Up");
                    ui.selectable_value(&mut mode, crate::ModeParam::Spiff, "Spiff");
                    ui.selectable_value(&mut mode, crate::ModeParam::AntiTransient, "Anti-transient");
                });
            if mode != before {
                if let Some(ctx) = &self.gui_ctx {
                    let setter = ctx.param_setter();
                    setter.begin_set_parameter(&band.mode);
                    setter.set_parameter(&band.mode, mode);
                    setter.end_set_parameter(&band.mode);
                }
            }
            ui.add_space(16.0);
            ui.label(egui::RichText::new("Engine").color(TEXT));
            let mut eng = self.params.engine.value();
            let before_eng = eng;
            egui::ComboBox::from_id_salt("engine")
                .selected_text(match eng {
                    crate::EngineParam::ZeroLatency => "Zero Latency",
                    crate::EngineParam::Granular => "Granular",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut eng, crate::EngineParam::ZeroLatency, "Zero Latency");
                    ui.selectable_value(&mut eng, crate::EngineParam::Granular, "Granular");
                });
            if eng != before_eng {
                if let Some(ctx) = &self.gui_ctx {
                    let setter = ctx.param_setter();
                    setter.begin_set_parameter(&self.params.engine);
                    setter.set_parameter(&self.params.engine, eng);
                    setter.end_set_parameter(&self.params.engine);
                }
            }
            ui.label(egui::RichText::new("Resolution").color(TEXT));
            let mut res = self.params.resolution.value();
            let before_res = res;
            egui::ComboBox::from_id_salt("resolution")
                .selected_text(match res {
                    crate::ResolutionParam::R1024 => "1024",
                    crate::ResolutionParam::R2048 => "2048",
                    crate::ResolutionParam::R4096 => "4096",
                    crate::ResolutionParam::R8192 => "8192",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut res, crate::ResolutionParam::R1024, "1024");
                    ui.selectable_value(&mut res, crate::ResolutionParam::R2048, "2048");
                    ui.selectable_value(&mut res, crate::ResolutionParam::R4096, "4096");
                    ui.selectable_value(&mut res, crate::ResolutionParam::R8192, "8192");
                });
            if res != before_res {
                if let Some(ctx) = &self.gui_ctx {
                    let setter = ctx.param_setter();
                    setter.begin_set_parameter(&self.params.resolution);
                    setter.set_parameter(&self.params.resolution, res);
                    setter.end_set_parameter(&self.params.resolution);
                }
            }
            ui.add_space(16.0);
            ui.label(egui::RichText::new("Output").color(TEXT));
            let mut out = self.params.output.value();
            if ui.add(egui::Slider::new(&mut out, -24.0..=24.0).suffix(" dB")).changed() {
                self.set_float(&self.params.output, out);
            }
        });
    }
}
