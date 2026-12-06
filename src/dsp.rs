//! Zero-latency multiband dynamic EQ.
//!
//! Per band: sidechain band-pass -> envelope follower -> dynamic gain -> peaking biquad.
//! Only recursive IIR filters are used, so the audio path adds no latency and no lookahead.

use std::f32::consts::PI;

pub const NUM_BANDS: usize = 12;
const COEF_UPDATE: usize = 32; // dynamic gain refresh interval, in samples

/// RBJ-cookbook biquad, transposed direct form II.
#[derive(Clone, Copy, Default)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub fn set_peak(&mut self, fs: f32, f0: f32, q: f32, gain_db: f32) {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f0 / fs;
        let alpha = w0.sin() / (2.0 * q);
        let cw = w0.cos();
        let a0 = 1.0 + alpha / a;
        self.set_norm(
            (1.0 + alpha * a) / a0,
            (-2.0 * cw) / a0,
            (1.0 - alpha * a) / a0,
            (-2.0 * cw) / a0,
            (1.0 - alpha / a) / a0,
        );
    }

    pub fn set_bandpass(&mut self, fs: f32, f0: f32, q: f32) {
        let w0 = 2.0 * PI * f0 / fs;
        let alpha = w0.sin() / (2.0 * q);
        let cw = w0.cos();
        let a0 = 1.0 + alpha;
        self.set_norm(alpha / a0, 0.0, -alpha / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0);
    }

    fn set_norm(&mut self, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
    }

    /// Copy only the coefficients, keeping this filter's state.
    pub fn copy_coefs_from(&mut self, other: &Biquad) {
        self.b0 = other.b0;
        self.b1 = other.b1;
        self.b2 = other.b2;
        self.a1 = other.a1;
        self.a2 = other.a2;
    }

    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Magnitude response in dB at frequency `f` (for drawing the curve).
    pub fn magnitude_db(&self, fs: f32, f: f32) -> f32 {
        let w = 2.0 * PI * f / fs;
        let (c1, s1) = (w.cos(), -w.sin());
        let (c2, s2) = ((2.0 * w).cos(), -(2.0 * w).sin());
        // numerator and denominator as complex numbers
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = self.b1 * s1 + self.b2 * s2;
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        let mag = ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt();
        20.0 * mag.max(1e-9).log10()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Static,
    Down,
    Up,
    /// Boosts the attack of transients in the band (fast envelope above slow).
    Spiff,
    /// Cuts the attack of transients in the band.
    AntiTransient,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandSettings {
    pub enabled: bool,
    pub freq: f32,
    pub q: f32,
    pub max_gain_db: f32,
    pub threshold_db: f32,
    pub ratio: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub mode: Mode,
}

#[derive(Clone, Copy)]
struct BandState {
    detector: [Biquad; 2],
    peak: [Biquad; 2],
    env_db: f32,
    attack_coef: f32,
    release_coef: f32,
    live_gain_db: f32,
    fast_lin: f32,
    slow_lin: f32,
}

impl Default for BandState {
    fn default() -> Self {
        Self {
            detector: [Biquad::default(); 2],
            peak: [Biquad::default(); 2],
            env_db: -120.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            live_gain_db: 0.0,
            fast_lin: 0.0,
            slow_lin: 0.0,
        }
    }
}

pub struct DynamicEq {
    fs: f32,
    bands: [BandState; NUM_BANDS],
}

impl Default for DynamicEq {
    fn default() -> Self {
        Self { fs: 48_000.0, bands: [BandState::default(); NUM_BANDS] }
    }
}

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db * 0.05)
}

#[inline]
fn lin_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-6).log10()
}

#[inline]
fn time_coef(fs: f32, ms: f32) -> f32 {
    if ms <= 0.0 {
        0.0
    } else {
        (-1.0 / (fs * ms * 0.001)).exp()
    }
}

impl DynamicEq {
    pub fn set_sample_rate(&mut self, fs: f32) {
        self.fs = fs;
        self.reset();
    }

    pub fn reset(&mut self) {
        for b in self.bands.iter_mut() {
            b.detector = [Biquad::default(); 2];
            b.peak = [Biquad::default(); 2];
            b.env_db = -120.0;
            b.live_gain_db = 0.0;
        }
    }

    pub fn live_gain_db(&self, band: usize) -> f32 {
        self.bands[band].live_gain_db
    }

    /// Configure one band. Called once per block from the audio thread (no allocations).
    pub fn configure(&mut self, band: usize, s: &BandSettings) {
        let fs = self.fs;
        let st = &mut self.bands[band];
        st.attack_coef = time_coef(fs, s.attack_ms);
        st.release_coef = time_coef(fs, s.release_ms);
        for d in st.detector.iter_mut() {
            d.set_bandpass(fs, s.freq.clamp(20.0, 20_000.0), s.q.max(0.1));
        }
    }

    /// Process a stereo block in place. `settings` must be the same for the whole block.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32], settings: &[BandSettings; NUM_BANDS]) {
        let n = left.len().min(right.len());
        let fast_a = 1.0 - (-1.0 / (0.001 * self.fs)).exp();
        let fast_r = 1.0 - (-1.0 / (0.010 * self.fs)).exp();
        let slow_a = 1.0 - (-1.0 / (0.030 * self.fs)).exp();
        let slow_r = 1.0 - (-1.0 / (0.300 * self.fs)).exp();
        for (band, s) in settings.iter().enumerate() {
            if !s.enabled {
                self.bands[band].live_gain_db = 0.0;
                continue;
            }
            self.configure(band, s);

            let mut start = 0;
            while start < n {
                let end = (start + COEF_UPDATE).min(n);

                // 1) envelope from the band-limited sidechain (stereo-linked peak)
                {
                    let st = &mut self.bands[band];
                    for i in start..end {
                        let dl = st.detector[0].tick(left[i]).abs();
                        let dr = st.detector[1].tick(right[i]).abs();
                        let peak = dl.max(dr);
                        let env_lin = db_to_lin(st.env_db);
                        let coef = if peak > env_lin { st.attack_coef } else { st.release_coef };
                        st.env_db = lin_to_db(coef * env_lin + (1.0 - coef) * peak);
                        let fc = if peak > st.fast_lin { fast_a } else { fast_r };
                        st.fast_lin = fc * st.fast_lin + (1.0 - fc) * peak;
                        let sc = if peak > st.slow_lin { slow_a } else { slow_r };
                        st.slow_lin = sc * st.slow_lin + (1.0 - sc) * peak;
                    }
                }

                // 2) dynamic gain for this sub-block
                let st = &mut self.bands[band];
                // Static: the band applies its gain directly.
                // Down: cuts by up to |gain| when above threshold. Up: boosts by up to |gain| when below.
                // The mode sets the direction; the gain magnitude only sets the limit.
                let limit = s.max_gain_db.abs();
                let slope = 1.0 - 1.0 / s.ratio.max(1.0);
                let dyn_db = match s.mode {
                    Mode::Static => s.max_gain_db,
                    Mode::Down => {
                        let over = (st.env_db - s.threshold_db).max(0.0);
                        -(over * slope).min(limit)
                    }
                    Mode::Up => {
                        let under = (s.threshold_db - st.env_db).max(0.0);
                        (under * slope).min(limit)
                    }
                    Mode::Spiff | Mode::AntiTransient => {
                        let t = (lin_to_db(st.fast_lin.max(1e-6)) - lin_to_db(st.slow_lin.max(1e-6))).max(0.0);
                        let amt = (t * slope).min(limit);
                        if s.mode == Mode::Spiff { amt } else { -amt }
                    }
                };
                st.live_gain_db = dyn_db;

                // 3) update the peaking stage and apply it (zero latency)
                let mut peak = Biquad::default();
                peak.set_peak(self.fs, s.freq.clamp(20.0, 20_000.0), s.q.max(0.1), dyn_db);
                for p in st.peak.iter_mut() {
                    p.copy_coefs_from(&peak);
                }
                for i in start..end {
                    left[i] = st.peak[0].tick(left[i]);
                    right[i] = st.peak[1].tick(right[i]);
                }

                start = end;
            }
        }
    }
}

/// Static response of one band (dB), used to draw the curve in the GUI.
pub fn band_response_db(s: &BandSettings, fs: f32, f: f32) -> f32 {
    if !s.enabled {
        return 0.0;
    }
    let mut b = Biquad::default();
    b.set_peak(fs, s.freq.clamp(20.0, 20_000.0), s.q.max(0.1), s.max_gain_db);
    b.magnitude_db(fs, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn static_band(freq: f32, gain: f32) -> BandSettings {
        BandSettings {
            enabled: true,
            freq,
            q: 1.0,
            max_gain_db: gain,
            threshold_db: -20.0,
            ratio: 2.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            mode: Mode::Static,
        }
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn zero_gain_is_transparent() {
        let fs = 48_000.0;
        let mut eq = DynamicEq::default();
        eq.set_sample_rate(fs);
        let settings = [static_band(1000.0, 0.0); NUM_BANDS];
        let mut l: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let mut r = l.clone();
        let orig = l.clone();
        eq.process(&mut l, &mut r, &settings);
        for (a, b) in orig.iter().zip(l.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn boost_raises_level_at_centre_frequency() {
        let fs = 48_000.0;
        let f = 1000.0;
        let mut eq = DynamicEq::default();
        eq.set_sample_rate(fs);
        let mut settings = [static_band(f, 0.0); NUM_BANDS];
        settings[0] = static_band(f, 12.0);
        for s in settings.iter_mut().skip(1) {
            s.enabled = false;
        }
        let n = 8192;
        let tone: Vec<f32> = (0..n).map(|i| (2.0 * PI * f * i as f32 / fs).sin() * 0.1).collect();
        let mut l = tone.clone();
        let mut r = tone.clone();
        let in_rms = rms(&tone[4096..]);
        eq.process(&mut l, &mut r, &settings);
        let out_rms = rms(&l[4096..]);
        let gain_db = 20.0 * (out_rms / in_rms).log10();
        assert!(gain_db > 10.0 && gain_db < 13.0, "measured {gain_db} dB");
    }

    #[test]
    fn downward_mode_reduces_loud_signal_only() {
        let fs = 48_000.0;
        let f = 1000.0;
        let mut eq = DynamicEq::default();
        eq.set_sample_rate(fs);
        let mut settings = [static_band(f, -12.0); NUM_BANDS];
        for s in settings.iter_mut().skip(1) {
            s.enabled = false;
        }
        settings[0].mode = Mode::Down;
        settings[0].threshold_db = -30.0;
        let n = 16384;
        let loud: Vec<f32> = (0..n).map(|i| (2.0 * PI * f * i as f32 / fs).sin() * 0.5).collect();
        let mut l = loud.clone();
        let mut r = loud.clone();
        eq.process(&mut l, &mut r, &settings);
        let gain_db = 20.0 * (rms(&l[12000..]) / rms(&loud[12000..])).log10();
        assert!(gain_db < -6.0, "loud signal should be cut, got {gain_db} dB");
        assert!(eq.live_gain_db(0) < -1.0);
    }
}
