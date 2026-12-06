//! Comp Dynamics EQ: zero-latency multiband dynamic EQ, CLAP only.

mod dsp;
mod granular;
mod td_compander;
mod gui;
mod updater;

use nice_plug::editor::dpi::LogicalSize;
use nice_plug::prelude::*;
use nice_plug_egui::{EguiEditor, EguiEditorState, RepaintNotifier, create_egui_editor};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use dsp::{BandSettings, DynamicEq, Mode, NUM_BANDS};
use granular::Granular;

pub const RING_SIZE: usize = 8192; // power of two, audio -> GUI sample history

/// Data shared between the audio thread and the GUI. All lock-free.
pub struct Shared {
    /// Mono output samples (f32 bits), written by the audio thread.
    pub ring: Vec<AtomicU32>,
    pub write_pos: AtomicUsize,
    /// Host sample rate in Hz, for the GUI's frequency mapping.
    pub sample_rate: AtomicU32,
    /// Live dynamic gain per band in dB (f32 bits), for the GUI.
    pub live_gain_db: [AtomicU32; NUM_BANDS],
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            ring: (0..RING_SIZE).map(|_| AtomicU32::new(0)).collect(),
            write_pos: AtomicUsize::new(0),
            sample_rate: AtomicU32::new(48_000),
            live_gain_db: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }
}

#[derive(Enum, Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModeParam {
    #[name = "Static"]
    Static,
    #[name = "Down"]
    Down,
    #[name = "Up"]
    Up,
    #[name = "Spiff"]
    Spiff,
    #[name = "Anti-transient"]
    AntiTransient,
}

#[derive(Enum, Clone, Copy, PartialEq, Eq, Debug)]
pub enum EngineParam {
    #[name = "Zero Latency"]
    ZeroLatency,
    #[name = "Granular"]
    Granular,
}

#[derive(Enum, Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResolutionParam {
    #[name = "1024"]
    R1024,
    #[name = "2048"]
    R2048,
    #[name = "4096"]
    R4096,
    #[name = "8192"]
    R8192,
}

impl ResolutionParam {
    pub fn index(self) -> usize {
        match self {
            ResolutionParam::R1024 => 0,
            ResolutionParam::R2048 => 1,
            ResolutionParam::R4096 => 2,
            ResolutionParam::R8192 => 3,
        }
    }
}

#[derive(Params)]
pub struct BandParams {
    #[id = "on"]
    pub on: BoolParam,
    #[id = "freq"]
    pub freq: FloatParam,
    #[id = "q"]
    pub q: FloatParam,
    #[id = "gain"]
    pub max_gain: FloatParam,
    #[id = "thr"]
    pub threshold: FloatParam,
    #[id = "ratio"]
    pub ratio: FloatParam,
    #[id = "att"]
    pub attack: FloatParam,
    #[id = "rel"]
    pub release: FloatParam,
    #[id = "mode"]
    pub mode: EnumParam<ModeParam>,
}

impl BandParams {
    fn new(default_freq: f32) -> Self {
        let freq_range = FloatRange::Skewed {
            min: 20.0,
            max: 20_000.0,
            factor: FloatRange::skew_factor(-2.0),
        };
        Self {
            on: BoolParam::new("On", true),
            freq: FloatParam::new("Freq", default_freq, freq_range)
                .with_unit(" Hz")
                .with_value_to_string(formatters::v2s_f32_rounded(0)),
            q: FloatParam::new("Q", 1.0, FloatRange::Skewed { min: 0.1, max: 18.0, factor: FloatRange::skew_factor(-1.0) })
                .with_value_to_string(formatters::v2s_f32_rounded(2)),
            max_gain: FloatParam::new("Gain", 0.0, FloatRange::Linear { min: -24.0, max: 24.0 })
                .with_unit(" dB")
                .with_value_to_string(formatters::v2s_f32_rounded(1)),
            threshold: FloatParam::new("Threshold", -20.0, FloatRange::Linear { min: -60.0, max: 0.0 })
                .with_unit(" dB")
                .with_value_to_string(formatters::v2s_f32_rounded(1)),
            ratio: FloatParam::new("Ratio", 2.0, FloatRange::Skewed { min: 1.0, max: 20.0, factor: FloatRange::skew_factor(-1.0) })
                .with_value_to_string(formatters::v2s_f32_rounded(1)),
            attack: FloatParam::new("Attack", 10.0, FloatRange::Skewed { min: 0.1, max: 200.0, factor: FloatRange::skew_factor(-1.0) })
                .with_unit(" ms")
                .with_value_to_string(formatters::v2s_f32_rounded(1)),
            release: FloatParam::new("Release", 100.0, FloatRange::Skewed { min: 5.0, max: 2000.0, factor: FloatRange::skew_factor(-1.0) })
                .with_unit(" ms")
                .with_value_to_string(formatters::v2s_f32_rounded(0)),
            mode: EnumParam::new("Mode", ModeParam::Static),
        }
    }

    fn settings(&self) -> BandSettings {
        BandSettings {
            enabled: self.on.value(),
            freq: self.freq.value(),
            q: self.q.value(),
            max_gain_db: self.max_gain.value(),
            threshold_db: self.threshold.value(),
            ratio: self.ratio.value(),
            attack_ms: self.attack.value(),
            release_ms: self.release.value(),
            mode: match self.mode.value() {
                ModeParam::Static => Mode::Static,
                ModeParam::Down => Mode::Down,
                ModeParam::Up => Mode::Up,
                ModeParam::Spiff => Mode::Spiff,
                ModeParam::AntiTransient => Mode::AntiTransient,
            },
        }
    }
}

#[derive(Params)]
pub struct CompDynamicsEqParams {
    #[nested(array, group = "Bands")]
    pub bands: [BandParams; NUM_BANDS],

    #[id = "out"]
    pub output: FloatParam,

    #[id = "engine"]
    pub engine: EnumParam<EngineParam>,

    #[id = "res"]
    pub resolution: EnumParam<ResolutionParam>,
}

impl Default for CompDynamicsEqParams {
    fn default() -> Self {
        // Default centre frequencies spread across the audible range.
        let defaults = [40.0, 90.0, 180.0, 350.0, 700.0, 1400.0, 2500.0, 4000.0, 6000.0, 8500.0, 12000.0, 16000.0];
        Self {
            bands: std::array::from_fn(|i| BandParams::new(defaults[i])),
            output: FloatParam::new("Output", 0.0, FloatRange::Linear { min: -24.0, max: 24.0 })
                .with_unit(" dB")
                .with_value_to_string(formatters::v2s_f32_rounded(1)),
            engine: EnumParam::new("Engine", EngineParam::ZeroLatency),
            resolution: EnumParam::new("Resolution", ResolutionParam::R4096),
        }
    }
}

pub struct CompDynamicsEq {
    params: Arc<CompDynamicsEqParams>,
    /// GUI window state. Not persisted: the window always opens at its default size.
    editor_state: Arc<EguiEditorState>,
    shared: Arc<Shared>,
    dsp: DynamicEq,
    granular: Box<Granular>,
    reported_latency: u32,
    sample_rate: f32,
}

impl Default for CompDynamicsEq {
    fn default() -> Self {
        Self {
            params: Arc::new(CompDynamicsEqParams::default()),
            editor_state: EguiEditorState::from_size(LogicalSize::new(820.0, 480.0), 1.0),
            shared: Arc::new(Shared::default()),
            dsp: DynamicEq::default(),
            granular: Box::new(Granular::new()),
            reported_latency: 0,
            sample_rate: 48_000.0,
        }
    }
}

impl Plugin for CompDynamicsEq {
    const NAME: &'static str = "Comp Dynamics EQ";
    const VENDOR: &'static str = "subsolo";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::None;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();
    type Editor = EguiEditor<gui::EqGui>;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        updater::cleanup_old();
        create_egui_editor(
            self.editor_state.clone(),
            RepaintNotifier::default(),
            gui::settings(),
            gui::EqGui::new(self.params.clone(), self.shared.clone()),
        )
    }

    fn activate(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl ActivateContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate;
        self.shared.sample_rate.store(self.sample_rate as u32, Ordering::Relaxed);
        self.dsp.set_sample_rate(self.sample_rate);
        self.granular.set_sample_rate(self.sample_rate);
        true
    }

    fn reset(&mut self) {
        self.dsp.reset();
        self.granular.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        // Snapshot band settings once per block (no allocations on the audio thread).
        let settings: [BandSettings; NUM_BANDS] = std::array::from_fn(|i| self.params.bands[i].settings());
        let out_gain = 10f32.powf(self.params.output.value() * 0.05);

        let channels = buffer.as_slice();
        if channels.len() < 2 {
            return ProcessStatus::Normal;
        }
        let (head, tail) = channels.split_at_mut(1);
        let left: &mut [f32] = &mut *head[0];
        let right: &mut [f32] = &mut *tail[0];

        let granular_on = self.params.engine.value() == EngineParam::Granular;
        let latency = if granular_on {
            self.granular.set_fft_index(self.params.resolution.value().index());
            self.granular.latency()
        } else {
            0
        };
        if latency != self.reported_latency {
            context.set_latency_samples(latency);
            self.reported_latency = latency;
        }

        if granular_on {
            for i in 0..left.len().min(right.len()) {
                let (a, b) = self.granular.process_sample(left[i], right[i], &settings);
                left[i] = a;
                right[i] = b;
            }
        } else {
            self.dsp.process(left, right, &settings);
        }
        // publish per-band dynamic gain for the GUI (dB, negative = cut)
        for b in 0..self.shared.live_gain_db.len() {
            let v = if granular_on { 0.0 } else { self.dsp.live_gain_db(b) };
            self.shared.live_gain_db[b].store(v.to_bits(), Ordering::Relaxed);
        }

        // Output gain and ring-buffer feed for the spectrum (mono sum).
        let n = left.len().min(right.len());
        let mut pos = self.shared.write_pos.load(Ordering::Relaxed);
        for i in 0..n {
            left[i] *= out_gain;
            right[i] *= out_gain;
            let mono = 0.5 * (left[i] + right[i]);
            self.shared.ring[pos].store(mono.to_bits(), Ordering::Relaxed);
            pos = (pos + 1) & (RING_SIZE - 1);
        }
        self.shared.write_pos.store(pos, Ordering::Release);

        for b in 0..NUM_BANDS {
            self.shared.live_gain_db[b].store(self.dsp.live_gain_db(b).to_bits(), Ordering::Relaxed);
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for CompDynamicsEq {
    const CLAP_ID: &'static str = "com.subsolo.comp-dynamics-eq";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Zero-latency multiband dynamic EQ");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Equalizer,
        ClapFeature::Compressor,
        ClapFeature::Stereo,
    ];
}

nice_export_clap!(CompDynamicsEq);
