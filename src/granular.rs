//! Granular FFT engine: the same band settings as the zero-latency engine, applied per FFT bin.
//!
//! STFT with Hann analysis and synthesis, 75 % overlap (hop = N/4), overlap-add.
//! Each bin gets a static gain (the node's bell response) or a dynamic gain driven by a
//! per-bin envelope, using the same threshold / ratio law as the zero-latency engine.
//! Latency is N - 1 samples, where N is the FFT size; the host is told through `set_latency_samples`.
//!
//! Limitation (v0): the envelope uses fixed attack and release (10 ms / 100 ms), not the per-band
//! attack and release values. Those only apply to the zero-latency engine for now.

use crate::dsp::{BandSettings, Mode, NUM_BANDS, band_response_db};
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const FFT_SIZES: [usize; 4] = [1024, 2048, 4096, 8192];
pub const MAX_FFT: usize = 8192;
const RING: usize = 2 * MAX_FFT;
const MAX_BINS: usize = MAX_FFT / 2 + 1;

struct Plan {
    n: usize,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
}

pub struct Granular {
    fs: f32,
    plans: Vec<Plan>,
    cur: usize,
    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    acc_l: Vec<f32>,
    acc_r: Vec<f32>,
    in_pos: usize,
    hop_count: usize,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    spec_l: Vec<Complex32>,
    spec_r: Vec<Complex32>,
    scratch_f: Vec<Complex32>,
    scratch_i: Vec<Complex32>,
    env_db: Vec<f32>,
    gain_db: Vec<f32>,
    /// Static response of each band in dB, per bin.
    shape_db: Vec<Vec<f32>>,
    /// Response divided by the band's max gain (0..1 shape), per bin.
    shape_norm: Vec<Vec<f32>>,
    last_bands: Option<[BandSettings; NUM_BANDS]>,
    last_fs: f32,
}

impl Granular {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let plans: Vec<Plan> = FFT_SIZES
            .iter()
            .map(|&n| {
                let fwd = planner.plan_fft_forward(n);
                let inv = planner.plan_fft_inverse(n);
                let window = (0..n)
                    .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())
                    .collect();
                Plan { n, fwd, inv, window }
            })
            .collect();

        // Scratch sized for the largest plan, so nothing allocates on the audio thread.
        let max_fwd = plans.iter().map(|p| p.fwd.get_scratch_len()).max().unwrap_or(0);
        let max_inv = plans.iter().map(|p| p.inv.get_scratch_len()).max().unwrap_or(0);

        Self {
            fs: 48_000.0,
            plans,
            cur: 2,
            ring_l: vec![0.0; RING],
            ring_r: vec![0.0; RING],
            acc_l: vec![0.0; RING],
            acc_r: vec![0.0; RING],
            in_pos: 0,
            hop_count: 0,
            buf_l: vec![0.0; MAX_FFT],
            buf_r: vec![0.0; MAX_FFT],
            spec_l: vec![Complex32::new(0.0, 0.0); MAX_BINS],
            spec_r: vec![Complex32::new(0.0, 0.0); MAX_BINS],
            scratch_f: vec![Complex32::new(0.0, 0.0); max_fwd],
            scratch_i: vec![Complex32::new(0.0, 0.0); max_inv],
            env_db: vec![-120.0; MAX_BINS],
            gain_db: vec![0.0; MAX_BINS],
            shape_db: vec![vec![0.0; MAX_BINS]; NUM_BANDS],
            shape_norm: vec![vec![0.0; MAX_BINS]; NUM_BANDS],
            last_bands: None,
            last_fs: 0.0,
        }
    }

    pub fn n(&self) -> usize {
        self.plans[self.cur].n
    }

    /// Latency in samples that the host must compensate for.
    pub fn latency(&self) -> u32 {
        (self.n() - 1) as u32
    }

    pub fn set_sample_rate(&mut self, fs: f32) {
        self.fs = fs;
        self.reset();
    }

    /// Select the FFT size from `FFT_SIZES`. Only reset the state if the size really changed.
    pub fn set_fft_index(&mut self, idx: usize) {
        let idx = idx.min(FFT_SIZES.len() - 1);
        if idx != self.cur {
            self.cur = idx;
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.ring_l.iter_mut().for_each(|v| *v = 0.0);
        self.ring_r.iter_mut().for_each(|v| *v = 0.0);
        self.acc_l.iter_mut().for_each(|v| *v = 0.0);
        self.acc_r.iter_mut().for_each(|v| *v = 0.0);
        self.env_db.iter_mut().for_each(|v| *v = -120.0);
        self.gain_db.iter_mut().for_each(|v| *v = 0.0);
        self.in_pos = 0;
        self.hop_count = 0;
        self.last_bands = None;
    }

    /// Recompute the per-bin band shapes when any setting has changed.
    fn refresh_shapes(&mut self, bands: &[BandSettings; NUM_BANDS]) {
        if self.last_bands.as_ref() == Some(bands) && self.last_fs == self.fs {
            return;
        }
        let n = self.n();
        let bins = n / 2 + 1;
        for (b, s) in bands.iter().enumerate() {
            for k in 0..bins {
                let f = k as f32 * self.fs / n as f32;
                let resp = band_response_db(s, self.fs, f);
                self.shape_db[b][k] = resp;
                self.shape_norm[b][k] = if s.max_gain_db.abs() > 1e-3 {
                    resp / s.max_gain_db
                } else {
                    0.0
                };
            }
        }
        self.last_bands = Some(*bands);
        self.last_fs = self.fs;
    }

    fn process_frame(&mut self, bands: &[BandSettings; NUM_BANDS]) {
        self.refresh_shapes(bands);

        let n = self.n();
        let bins = n / 2 + 1;
        let start = (self.in_pos + RING - n) % RING;

        // Analysis window and forward FFT, both channels.
        {
            let plan = &self.plans[self.cur];
            for i in 0..n {
                let idx = (start + i) % RING;
                let w = plan.window[i];
                self.buf_l[i] = self.ring_l[idx] * w;
                self.buf_r[i] = self.ring_r[idx] * w;
            }
            plan.fwd
                .process_with_scratch(&mut self.buf_l[..n], &mut self.spec_l[..bins], &mut self.scratch_f)
                .ok();
            plan.fwd
                .process_with_scratch(&mut self.buf_r[..n], &mut self.spec_r[..bins], &mut self.scratch_f)
                .ok();
        }

        // Per-bin level (stereo-linked), envelope in dB with fixed attack and release.
        let norm = 2.0 / n as f32;
        let (att, rel) = (0.5f32, 0.99f32); // per-frame coefficients for the hop rate
        for k in 0..bins {
            let m = 0.5 * (self.spec_l[k].norm() + self.spec_r[k].norm()) * norm;
            let lvl = 20.0 * m.max(1e-7).log10();
            let c = if lvl > self.env_db[k] { att } else { rel };
            self.env_db[k] = c * self.env_db[k] + (1.0 - c) * lvl;
        }

        // Target gain per bin: sum of all enabled bands.
        for k in 0..bins {
            let env = self.env_db[k];
            let mut target = 0.0f32;
            for (b, s) in bands.iter().enumerate() {
                if !s.enabled {
                    continue;
                }
                match s.mode {
                    // Transient modes are zero-latency only for now; granular treats them as Static.
                    Mode::Static | Mode::Spiff | Mode::AntiTransient => target += self.shape_db[b][k],
                    Mode::Down => {
                        let slope = 1.0 - 1.0 / s.ratio.max(1.0);
                        let over = (env - s.threshold_db).max(0.0);
                        let cut = (over * slope).min(s.max_gain_db.abs());
                        target -= cut * self.shape_norm[b][k];
                    }
                    Mode::Up => {
                        let slope = 1.0 - 1.0 / s.ratio.max(1.0);
                        let under = (s.threshold_db - env).max(0.0);
                        let boost = (under * slope).min(s.max_gain_db.abs());
                        target += boost * self.shape_norm[b][k];
                    }
                }
            }
            // Smooth across frames to avoid zipper noise.
            self.gain_db[k] += 0.5 * (target - self.gain_db[k]);
        }

        // Apply gain, inverse FFT, synthesis window and overlap-add.
        for k in 0..bins {
            let g = 10f32.powf(self.gain_db[k] * 0.05);
            self.spec_l[k] *= g;
            self.spec_r[k] *= g;
        }
        self.spec_l[0].im = 0.0;
        self.spec_r[0].im = 0.0;
        self.spec_l[bins - 1].im = 0.0;
        self.spec_r[bins - 1].im = 0.0;

        let plan = &self.plans[self.cur];
        plan.inv
            .process_with_scratch(&mut self.spec_l[..bins], &mut self.buf_l[..n], &mut self.scratch_i)
            .ok();
        plan.inv
            .process_with_scratch(&mut self.spec_r[..bins], &mut self.buf_r[..n], &mut self.scratch_i)
            .ok();

        // Synthesis window with the Hann overlap-add normalisation for hop = N/4 (sum of w^2 = 1.5).
        let scale = 1.0 / (n as f32);
        let hop_norm = 2.0 / 3.0;
        for i in 0..n {
            let idx = (start + i) % RING;
            let w = plan.window[i] * scale * hop_norm;
            self.acc_l[idx] += self.buf_l[i] * w;
            self.acc_r[idx] += self.buf_r[i] * w;
        }
    }

    /// Process one stereo sample. Output lags input by `latency()` samples.
    #[inline]
    pub fn process_sample(&mut self, l: f32, r: f32, bands: &[BandSettings; NUM_BANDS]) -> (f32, f32) {
        self.ring_l[self.in_pos] = l;
        self.ring_r[self.in_pos] = r;
        self.in_pos = (self.in_pos + 1) % RING;
        self.hop_count += 1;

        let n = self.n();
        let hop = n / 4;
        if self.hop_count == hop {
            self.hop_count = 0;
            self.process_frame(bands);
        }

        // Read the oldest finished sample and clear it for the next overlap-add.
        let ridx = (self.in_pos + RING - n) % RING;
        let out = (self.acc_l[ridx], self.acc_r[ridx]);
        self.acc_l[ridx] = 0.0;
        self.acc_r[ridx] = 0.0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band(freq: f32, gain: f32) -> BandSettings {
        BandSettings {
            enabled: true,
            freq,
            q: 1.0,
            max_gain_db: gain,
            threshold_db: -20.0,
            ratio: 2.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            mode: Mode::Static,
        }
    }

    fn run(g: &mut Granular, input: &[f32], bands: &[BandSettings; NUM_BANDS]) -> Vec<f32> {
        input.iter().map(|&x| g.process_sample(x, x, bands).0).collect()
    }

    #[test]
    fn zero_gain_is_transparent_after_latency() {
        let fs = 48_000.0;
        let mut g = Granular::new();
        g.set_sample_rate(fs);
        let bands = [band(1000.0, 0.0); NUM_BANDS];
        let input: Vec<f32> = (0..24_000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / fs).sin() * 0.5).collect();
        let out = run(&mut g, &input, &bands);
        let lat = g.latency() as usize;
        let mut max_err = 0.0f32;
        for i in 8192..(input.len() - lat) {
            max_err = max_err.max((out[i + lat] - input[i]).abs());
        }
        assert!(max_err < 1e-3, "max error {max_err}");
    }

    #[test]
    fn static_boost_raises_level_at_centre() {
        let fs = 48_000.0;
        let f = 1000.0;
        let mut g = Granular::new();
        g.set_sample_rate(fs);
        let mut bands = [band(f, 0.0); NUM_BANDS];
        bands[0] = band(f, 12.0);
        for b in bands.iter_mut().skip(1) {
            b.enabled = false;
        }
        let input: Vec<f32> = (0..32_000).map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / fs).sin() * 0.1).collect();
        let out = run(&mut g, &input, &bands);
        let lat = g.latency() as usize;
        let tail = 16_000;
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let gain_db = 20.0 * (rms(&out[lat + tail..lat + tail + 8000]) / rms(&input[tail..tail + 8000])).log10();
        assert!(gain_db > 9.0 && gain_db < 13.0, "measured {gain_db} dB");
    }

    #[test]
    fn latency_matches_fft_size() {
        let mut g = Granular::new();
        g.set_fft_index(0);
        assert_eq!(g.latency(), 1023);
        g.set_fft_index(3);
        assert_eq!(g.latency(), 8191);
    }

    #[test]
    fn downward_mode_cuts_loud_tone() {
        let fs = 48_000.0;
        let f = 1000.0;
        let mut g = Granular::new();
        g.set_sample_rate(fs);
        let mut bands = [band(f, -12.0); NUM_BANDS];
        for b in bands.iter_mut().skip(1) {
            b.enabled = false;
        }
        bands[0].mode = Mode::Down;
        bands[0].threshold_db = -30.0;
        let input: Vec<f32> = (0..32_000).map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / fs).sin() * 0.5).collect();
        let out = run(&mut g, &input, &bands);
        let lat = g.latency() as usize;
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let gain_db = 20.0 * (rms(&out[lat + 16_000..lat + 24_000]) / rms(&input[16_000..24_000])).log10();
        assert!(gain_db < -6.0, "loud tone should be cut, got {gain_db} dB");
    }
}
