//! Time-domain compander: "Pseudo multiresolução (time domain, sem latência)".
//!
//! Port of the maths in JamesDSP `Effects/dynamic.c` (`tfresolution == 3`), written from the
//! equations rather than copied line by line:
//!
//!   * 16 ERB-spaced first-order complex gammatone resonators (40 Hz to 20 kHz, 3 ERB wide).
//!   * Per band: level in dB, slow one-pole average (time constant `fgt_facT`), and a band gain
//!     = max(0, level - average) * strength, where strength = the drawn curve at the band's
//!     centre frequency, clamped to +-1.2 (`DREmult`). The gain is clipped to a headroom.
//!   * The 7-node curve is interpolated with a monotone pchip spline, then sampled at each band.
//!   * Adjacent band gains become slopes; each slope drives a 2nd-order high-shelf state-variable
//!     filter. The 15 shelves are cascaded, and their coefficients glide toward the targets
//!     every 2 samples. No FFT, no lookahead, zero latency.

use std::f64::consts::PI;

pub const NUM_BANDS: usize = 16;
pub const NUM_NODES: usize = 7;
const SECTIONS: usize = NUM_BANDS - 1;
const UPDATE_PER_N: usize = 2;

/// Monotone piecewise-cubic curve through 9 points (0 Hz, 7 nodes, 24 kHz).
#[derive(Clone)]
struct Pchip {
    x: [f64; NUM_NODES + 2],
    y: [f64; NUM_NODES + 2],
    s: [f64; NUM_NODES + 2],
}

impl Pchip {
    fn new() -> Self {
        Self { x: [0.0; NUM_NODES + 2], y: [0.0; NUM_NODES + 2], s: [0.0; NUM_NODES + 2] }
    }

    /// Build the spline. `x` must be strictly increasing.
    fn build(&mut self) {
        let n = NUM_NODES + 2;
        let x = self.x;
        let y = self.y;
        self.s[0] = (y[1] - y[0]) / (x[1] - x[0]);
        for k in 1..n - 1 {
            let hkm1 = x[k] - x[k - 1];
            let dkm1 = (y[k] - y[k - 1]) / hkm1;
            let hk = x[k + 1] - x[k];
            let dk = (y[k + 1] - y[k]) / hk;
            let w1 = 2.0 * hk + hkm1;
            let w2 = hk + 2.0 * hkm1;
            self.s[k] = if (dk > 0.0 && dkm1 < 0.0) || (dk < 0.0 && dkm1 > 0.0) || dk == 0.0 || dkm1 == 0.0 {
                0.0
            } else {
                (w1 + w2) / (w1 / dkm1 + w2 / dk)
            };
        }
        self.s[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
    }

    /// Cubic Hermite evaluation, same segment rule as `getValueAt`.
    fn eval(&self, xq: f64) -> f64 {
        let n = NUM_NODES + 2;
        if xq == self.x[n - 1] {
            return self.y[n - 1];
        }
        // first index whose x is greater than xq
        let mut it = self.x.iter().position(|&v| v > xq).unwrap_or(n);
        if it == 0 {
            it = 1;
        }
        if it == n {
            it = n - 1;
        }
        let (x0, x1) = (self.x[it - 1], self.x[it]);
        let (y0, y1) = (self.y[it - 1], self.y[it]);
        let (s0, s1) = (self.s[it - 1], self.s[it]);
        let dx = x1 - x0;
        let t = (xq - x0) / dx;
        (1.0 - t) * (1.0 - t) * (y0 * (1.0 + 2.0 * t) + s0 * (xq - x0)) + t * t * (y1 * (3.0 - 2.0 * t) + dx * s1 * (t - 1.0))
    }
}

/// Linear interpolation of the strength-vs-average lookup (`lerp1DNoExtrapo`).
fn avg_rate(val: f32) -> f32 {
    const OX: [f32; 11] = [-1.2, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.2];
    const OY: [f32; 11] = [0.05, 0.09, 0.15, 0.17, 0.2, 0.25, 0.1, 0.05, 0.008, 0.005, 0.003];
    if val <= OX[0] {
        return OY[0];
    }
    if val >= OX[10] {
        return OY[10];
    }
    let mut j = 1;
    while OX[j] < val {
        j += 1;
    }
    (val - OX[j - 1]) / (OX[j] - OX[j - 1]) * (OY[j] - OY[j - 1]) + OY[j - 1]
}

/// Second-order high-shelf SVF coefficients (`HSHOSVF2nd`). `trigo` = [tan, tan², sin, cos].
fn shelf(gain_db: f64, trigo: &[f64; 4]) -> (f32, f32, f32, f32) {
    let si = std::f64::consts::FRAC_1_SQRT_2;
    let gb = 10f64.powf((1.0 / 2f64.sqrt()) * gain_db / 20.0);
    let g = 10f64.powf(gain_db / 20.0);
    let gr = if gain_db.abs() < 8.0 * f64::EPSILON { 0.0 } else { (g * g - gb * gb) / (gb * gb - 1.0) };
    let rat_ord = gr.sqrt();
    let rat_ro = gr.sqrt().sqrt();
    let gp1 = g.sqrt();
    let (t0, t1, t2, t3) = (trigo[0], trigo[1], trigo[2], trigo[3]);
    let c1 = 2.0 - 2.0 * (t1 - rat_ord) / (t1 + rat_ord - 2.0 * rat_ro * t0 * si);
    let c2 = (rat_ro * t3) / (rat_ro * t3 - si * t2);
    let d0 = (rat_ord + g * t1 - 2.0 * gp1 * rat_ro * t0 * si) / (t1 + rat_ord - 2.0 * rat_ro * t0 * si);
    let d1 = (rat_ro * t3 - gp1 * si * t2) / (rat_ro * t3 - si * t2);
    (c1 as f32, c2 as f32, d0 as f32, d1 as f32)
}

/// Overall gain of the first section (`HSHOSVF2nd`, unity gain part).
fn overall_gain(overall_db: f64) -> f32 {
    10f64.powf(overall_db / 20.0) as f32
}

fn precompute_trigo(fs: f64, fc: f64) -> [f64; 4] {
    let dw = PI * (fc / fs - 0.5);
    let nt = dw.tan();
    [nt, nt * nt, dw.sin(), dw.cos()]
}

pub struct TdCompander {
    fs: f64,
    gm_freq: [f64; NUM_BANDS],
    b_re: [f32; NUM_BANDS],
    a_re: [f32; NUM_BANDS],
    a_im: [f32; NUM_BANDS],
    zre: [f32; NUM_BANDS * 2],
    zim: [f32; NUM_BANDS * 2],
    old_buf: [f32; NUM_BANDS],
    drem: [f32; NUM_BANDS],
    headroom_db: f32,
    fgt_fac: f32,
    interp_gain: [f32; NUM_BANDS + 2],
    diff_gain: [f32; NUM_BANDS],
    c1: [f32; SECTIONS],
    c2: [f32; SECTIONS],
    d0: [f32; SECTIONS],
    d1: [f32; SECTIONS],
    c1s: [f32; SECTIONS],
    c2s: [f32; SECTIONS],
    d0s: [f32; SECTIONS],
    d1s: [f32; SECTIONS],
    overall: f32,
    overall_step: f32,
    z1_al: [f32; SECTIONS],
    z2_al: [f32; SECTIONS],
    z1_ar: [f32; SECTIONS],
    z2_ar: [f32; SECTIONS],
    trigo: [[f64; 4]; NUM_BANDS],
    ds_sm: f32,
    alpha: f32,
    update_idx: usize,
    granularity: u32,
    curve: Pchip,
}

impl TdCompander {
    pub fn new(fs: f64) -> Self {
        // 16 bands spaced evenly on the ERB scale, 40 Hz to 20 kHz.
        let erb = |f: f64| 9.265 * (1.0 + f / (24.7 * 9.265)).ln();
        let erb_inv = |e: f64| 24.7 * 9.265 * ((e / 9.265).exp() - 1.0);
        let (e_lo, e_hi) = (erb(40.0), erb(20_000.0));
        let mut gm_freq = [0.0; NUM_BANDS];
        let d = (e_hi - e_lo) / (NUM_BANDS as f64 - 1.0);
        for (i, g) in gm_freq.iter_mut().enumerate() {
            *g = erb_inv(e_lo + i as f64 * d);
        }

        let mut b_re = [0f32; NUM_BANDS];
        let mut a_re = [0f32; NUM_BANDS];
        let mut a_im = [0f32; NUM_BANDS];
        for i in 0..NUM_BANDS {
            // first-order complex gammatone, bandwidth 3 ERB
            let bw_hz = 3.0 * (24.7 + 0.108 * gm_freq[i]);
            b_re[i] = (1.0 - (-2.0 * PI * bw_hz / fs).exp()) as f32;
            let r = (-2.0 * PI * bw_hz / fs).exp();
            let th = -2.0 * PI * gm_freq[i] / fs;
            a_re[i] = (-(r * th.cos())) as f32;
            a_im[i] = (-(r * th.sin())) as f32;
        }

        let mut trigo = [[0f64; 4]; NUM_BANDS];
        trigo[0] = precompute_trigo(fs, gm_freq[0]);
        for sb in 1..SECTIONS {
            let design = (gm_freq[sb + 1] + gm_freq[sb]) * 0.5;
            trigo[sb] = precompute_trigo(fs, design);
        }

        let mut s = Self {
            fs,
            gm_freq,
            b_re,
            a_re,
            a_im,
            zre: [0.0; NUM_BANDS * 2],
            zim: [0.0; NUM_BANDS * 2],
            old_buf: [-20.0; NUM_BANDS],
            drem: [0.0; NUM_BANDS],
            headroom_db: 10.0,
            fgt_fac: 0.0,
            interp_gain: [0.0; NUM_BANDS + 2],
            diff_gain: [0.0; NUM_BANDS],
            c1: [0.0; SECTIONS],
            c2: [0.0; SECTIONS],
            d0: [0.0; SECTIONS],
            d1: [0.0; SECTIONS],
            c1s: [0.0; SECTIONS],
            c2s: [0.0; SECTIONS],
            d0s: [0.0; SECTIONS],
            d1s: [0.0; SECTIONS],
            overall: 1.0,
            overall_step: 0.0,
            z1_al: [0.0; SECTIONS],
            z2_al: [0.0; SECTIONS],
            z1_ar: [0.0; SECTIONS],
            z2_ar: [0.0; SECTIONS],
            trigo,
            ds_sm: 1.0 / (1.0 + UPDATE_PER_N as f32),
            alpha: 0.5 / UPDATE_PER_N as f32,
            update_idx: 0,
            granularity: 4,
            curve: Pchip::new(),
        };

        // Flat initial shelves.
        let (c1, c2, d0, d1) = shelf(0.0, &s.trigo[0]);
        s.c1[0] = c1;
        s.c2[0] = c2;
        s.d0[0] = d0;
        s.d1[0] = d1;
        for i in 1..SECTIONS {
            let (c1, c2, d0, d1) = shelf(0.0, &s.trigo[i]);
            s.c1[i] = c1;
            s.c2[i] = c2;
            s.d0[i] = d0;
            s.d1[i] = d1;
        }
        s.set_time_constant(0.3);
        s.set_curve(&[95.0, 200.0, 400.0, 800.0, 1600.0, 3400.0, 7500.0], &[0.0; NUM_NODES]);
        s
    }

    /// `fgt_facT` in seconds: time constant of the slow per-band average.
    pub fn set_time_constant(&mut self, seconds: f32) {
        self.fgt_fac = 1.0 - (-1.0 / (seconds.max(1e-4) as f64 * self.fs)).exp() as f32;
    }

    /// Granularity 0..=4, as in the original (it scales the adaptation rate).
    pub fn set_granularity(&mut self, g: u32) {
        self.granularity = g.min(4);
        let freqs = self.curve_freqs();
        let gains = self.curve_gains();
        self.set_curve(&freqs, &gains);
    }

    fn curve_freqs(&self) -> [f64; NUM_NODES] {
        let mut f = [0.0; NUM_NODES];
        f.copy_from_slice(&self.curve.x[1..=NUM_NODES]);
        f
    }

    fn curve_gains(&self) -> [f64; NUM_NODES] {
        let mut g = [0.0; NUM_NODES];
        g.copy_from_slice(&self.curve.y[1..=NUM_NODES]);
        g
    }

    /// Set the 7 curve nodes (Hz and strength). Strength is the DREmult value, clamped to +-1.2.
    pub fn set_curve(&mut self, freqs: &[f64; NUM_NODES], gains: &[f64; NUM_NODES]) {
        let c = &mut self.curve;
        c.x[0] = 0.0;
        c.y[0] = gains[0];
        for i in 0..NUM_NODES {
            c.x[i + 1] = freqs[i];
            c.y[i + 1] = gains[i];
        }
        c.x[NUM_NODES + 1] = 24_000.0;
        c.y[NUM_NODES + 1] = gains[NUM_NODES - 1];
        c.build();

        let mut sum = 0.0f32;
        for i in 0..NUM_BANDS {
            let v = self.curve.eval(self.gm_freq[i]).clamp(-1.2, 1.2) as f32;
            self.drem[i] = v;
            sum += v;
        }
        let avg = sum / NUM_BANDS as f32;

        let mut rate = avg_rate(avg);
        rate *= match self.granularity {
            0 => 0.9,
            1 => 0.95,
            3 => 0.99,
            _ => 1.0,
        };
        self.alpha = rate / UPDATE_PER_N as f32;

        let mut head = 10.0f32;
        for &v in self.drem.iter() {
            head = head.max(v * 12.0);
        }
        self.headroom_db = head;
    }

    /// Process one stereo sample in place and return the result. Zero latency.
    #[inline]
    pub fn process(&mut self, xl: f32, xr: f32) -> (f32, f32) {
        // 1) band analysis, envelope, per-band gain in dB
        for sb in 0..NUM_BANDS {
            let (yre_l, yim_l) = filter2(&mut self.zre[sb], &mut self.zim[sb], self.b_re[sb], self.a_re[sb], self.a_im[sb], xl);
            let mag_l = yre_l.hypot(yim_l);
            let (yre_r, yim_r) = filter2(
                &mut self.zre[sb + NUM_BANDS],
                &mut self.zim[sb + NUM_BANDS],
                self.b_re[sb],
                self.a_re[sb],
                self.a_im[sb],
                xr,
            );
            let mag_r = yre_r.hypot(yim_r);
            let mag_db = 20.0 * ((mag_l + mag_r) * 0.5 + 1e-5).log10();

            self.old_buf[sb] += self.fgt_fac * (mag_db - self.old_buf[sb]);
            let mut mult = mag_db - self.old_buf[sb];
            if mult < 0.0 {
                mult = 0.0;
            }
            mult *= self.drem[sb];
            if mult > self.headroom_db {
                mult = self.headroom_db;
            }
            self.interp_gain[sb + 1] = mult;
        }
        self.interp_gain[0] = self.interp_gain[1];
        self.interp_gain[NUM_BANDS + 1] = self.interp_gain[NUM_BANDS];

        // 2) slopes between neighbouring bands, smoothed
        let gn = |i: usize| self.interp_gain[i + 1];
        self.diff_gain[0] = gn(0) + self.ds_sm * (self.diff_gain[0] - gn(0));
        for sb in 0..SECTIONS {
            let diff = gn(sb + 1) - gn(sb);
            self.diff_gain[sb + 1] = diff + self.ds_sm * (self.diff_gain[sb + 1] - diff);
        }

        // 3) every UPDATE_PER_N samples, retarget the shelves
        self.update_idx = (self.update_idx + 1) % UPDATE_PER_N;
        if self.update_idx == 0 {
            let (c1, c2, d0, d1) = shelf(self.diff_gain[1] as f64, &self.trigo[0]);
            let unity = overall_gain(self.diff_gain[0] as f64);
            self.d0s[0] = (d0 - self.d0[0]) * self.alpha;
            self.d1s[0] = (d1 - self.d1[0]) * self.alpha;
            self.c1s[0] = (c1 - self.c1[0]) * self.alpha;
            self.c2s[0] = (c2 - self.c2[0]) * self.alpha;
            self.overall_step = (unity - self.overall) * self.alpha;
            for sb in 1..SECTIONS {
                let (c1, c2, d0, d1) = shelf(self.diff_gain[sb + 1] as f64, &self.trigo[sb]);
                self.d0s[sb] = (d0 - self.d0[sb]) * self.alpha;
                self.d1s[sb] = (d1 - self.d1[sb]) * self.alpha;
                self.c1s[sb] = (c1 - self.c1[sb]) * self.alpha;
                self.c2s[sb] = (c2 - self.c2[sb]) * self.alpha;
            }
        }
        for sb in 0..SECTIONS {
            self.d0[sb] += self.d0s[sb];
            self.d1[sb] += self.d1s[sb];
            self.c1[sb] += self.c1s[sb];
            self.c2[sb] += self.c2s[sb];
        }
        self.overall += self.overall_step;

        // 4) cascade of shelf SVFs, left and right
        let mut x1 = xl;
        let mut x2 = xr;
        for i in 0..SECTIONS {
            let y1 = x1 - self.z1_al[i] - self.z2_al[i];
            x1 = self.d0[i] * y1 + self.d1[i] * self.z1_al[i] + self.z2_al[i];
            self.z2_al[i] += self.c2[i] * self.z1_al[i];
            self.z1_al[i] += self.c1[i] * y1;

            let y2 = x2 - self.z1_ar[i] - self.z2_ar[i];
            x2 = self.d0[i] * y2 + self.d1[i] * self.z1_ar[i] + self.z2_ar[i];
            self.z2_ar[i] += self.c2[i] * self.z1_ar[i];
            self.z1_ar[i] += self.c1[i] * y2;
        }
        (x1 * self.overall, x2 * self.overall)
    }
}

/// Complex one-pole section (`filter2` in the original).
#[inline]
fn filter2(zre: &mut f32, zim: &mut f32, b_re: f32, a_re: f32, a_im: f32, xi: f32) -> (f32, f32) {
    let yre = b_re * xi + *zre;
    let yim = *zim;
    *zre = -a_re * yre - (-a_im) * yim;
    *zim = -a_re * yim + (-a_im) * yre;
    (yre, yim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn flat_curve_is_transparent() {
        let fs = 48_000.0;
        let mut c = TdCompander::new(fs);
        let input: Vec<f32> = (0..48_000).map(|i| (2.0 * PI as f32 * 1000.0 * i as f32 / fs as f32).sin() * 0.3).collect();
        let mut max_err = 0.0f32;
        for &x in &input {
            let (y, _) = c.process(x, x);
            max_err = max_err.max((y - x).abs());
        }
        assert!(max_err < 1e-4, "max error {max_err}");
    }

    #[test]
    fn output_stays_finite_with_extreme_curve() {
        let fs = 48_000.0;
        let mut c = TdCompander::new(fs);
        c.set_curve(&[95.0, 200.0, 400.0, 800.0, 1600.0, 3400.0, 7500.0], &[1.2, -1.2, 1.2, -1.2, 1.2, -1.2, 1.2]);
        c.set_time_constant(0.05);
        c.set_granularity(4);
        let mut seed = 1u32;
        for _ in 0..96_000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 0.8;
            let (l, r) = c.process(x, x);
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() < 50.0 && r.abs() < 50.0, "blew up: {l}");
        }
    }

    #[test]
    fn positive_strength_boosts_a_level_rise_at_its_frequency() {
        let fs = 48_000.0;
        let f = 1000.0;
        let tone = |amp: f32, n: usize| -> Vec<f32> {
            (0..n).map(|i| (2.0 * PI as f32 * f * i as f32 / fs as f32).sin() * amp).collect()
        };
        // quiet, then a jump to loud, measured right after the jump
        let mut quiet = tone(0.01, 24_000);
        quiet.extend(tone(0.3, 12_000));

        let run = |strength: f64| {
            let mut c = TdCompander::new(fs);
            c.set_time_constant(0.3);
            c.set_curve(&[95.0, 200.0, 400.0, 800.0, 1000.0, 3400.0, 7500.0], &[0.0, 0.0, 0.0, 0.0, strength, 0.0, 0.0]);
            quiet.iter().map(|&x| c.process(x, x).0).collect::<Vec<f32>>()
        };
        let flat = run(0.0);
        let boosted = run(1.2);
        // compare the first 200 ms after the jump
        let a = rms(&flat[24_000..24_000 + 9_600]);
        let b = rms(&boosted[24_000..24_000 + 9_600]);
        assert!(b > a * 1.05, "boost expected: flat {a}, boosted {b}");
    }
}
