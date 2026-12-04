# Engine notes: JamesDSP dynamic range compander

Source studied: `Main/libjamesdsp/jni/jamesdsp/jdsp/Effects/dynamic.c` (james34602/JamesDSPManager, commit 5aed6a4), with state layout in `Main/libjamesdsp/jni/jamesdsp/jdsp/jdsp_header.h`.

Licence of the source: the `VeryOldOpen_source_edition` tree is GPL v2 only. This project must therefore be GPL-2.0-only if it ports this logic.

## 1. What the engine is

A compander that applies a **drawn EQ curve dynamically**. The curve (7 nodes, `NUMPTS_DRS`) does not set a static gain. It sets a per-frequency **strength** for how much each band reacts to its own level. Each band gets a gain that depends on how far its level sits above its slow average.

Four processing paths, chosen by `tfresolution`:

| `tfresolution` | Path | FFT / filter size | Latency |
|---|---|---|---|
| 0 | STFT (`regularSTFT`) | 2048, 8× overlap | block (overlap-add) |
| 1 | CWT (`CWTFrameInversion`) | 4096, 8× overlap | block |
| 2 | CWT + STFT inverse (`CWTFrameSTFTInversion`) | 4096, 8× overlap | block |
| 3 | Time domain (`CompressorProcess`, gammatone) | none | **zero** |

Mode 3 is the zero-latency path. It is the one this project should use for the "sem latência" mode.

## 2. Zero-latency path (mode 3), step by step

Setup (`CompressorSetParam`, `CompressorSetGain`, the time-domain block in `FFTCompanderInit`):

1. **Band layout.** 16 bands (`DYN_BANDS_GAMMATONE`), spaced evenly on the ERB scale from 40 Hz to 20 kHz. Conversions: `erb = 9.265 * ln(1 + f / (24.7 * 9.265))`, and the inverse. Centre frequencies go in `gmtFreq[]`.
2. **Analysis filters.** One complex first-order gammatone resonator per band (`gammatoneAPFirstOrder`). Bandwidth is `3.0` ERB (`fb_bwERBs`). Coefficients: `b = 1 - exp(-2π·bw/fs)`, and the pole is `-exp(-2π·bw/fs - j2π·fc/fs)`. This is a complex IIR bandpass, so it adds no latency.
3. **Envelope per band.** Each sample: pass L and R through the resonator, take the magnitude of each, average them (`(leftMag + rightMag) * 0.5`), convert to dB (`mag2dB`).
4. **Slow average.** `oldBuf[sb] += fgt_fac * (level - oldBuf[sb])`, a one-pole smoother. `fgt_fac = 1 - exp(-1 / (fgt_facT · fs))`, where `fgt_facT` is the time constant set by the user.
5. **Band gain (dB).** `processfftCompdB`:
   - `dev = max(0, level_dB − oldBuf)` (only upward deviation counts here).
   - `gain = dev × DREmult[band]`, where `DREmult` comes from the drawn curve, and is clamped to ±1.2.
   - Clamp the result to `headRoomdB`, which is `max(10, 12 × max(DREmult))`.
   - So the curve value acts as a **ratio or strength** per frequency, not a gain in dB.
6. **Curve interpolation.** The 7 user nodes are interpolated with **pchip** (`pchip(&cm->pch…)`, `ierper`). The result is sampled at each band's `gmtFreq`. Nodes are at 95, 200, 400, 800, 1600, 3400, 7500 Hz by default. Freq endpoints are at 0 Hz and 24 kHz.
7. **Smoothing across bands.** `interpolatedGain[]` is turned into `diffGain[]` (differences between neighbouring bands). These drive the filters.
8. **Shelf cascade.** Each adjacent band pair gets a 2nd-order **high-shelf SVF** (`HSHOSVF2nd` / `HSHOSVF2ndNoOverallGain`), using precomputed `trigo[]` values per band. Filter coefficients (`c1, c2, d0, d1`) are recomputed every `updatePerNSmps = 2` samples. They move toward their target with step `alpha`, so changes are click-free. Output is `x · overallGain`.
9. **Rate.** `alpha` is scaled by the average curve value (`avgGain`) using a small lookup (`oX/oY`), then multiplied by a granularity factor (0.9, 0.95, 0.99 or 1.0).

Net effect: a multiband dynamic tilt. Each band is pushed up or down in proportion to how loud it is compared with its own slow average, and the curve sets how strongly that happens per frequency.

## 3. FFT paths (modes 0–2), outline

- **Framing.** Input goes into `mInput[2][FFTSIZE]`. When `mInputSamplesNeeded` hits zero, `process()` runs. Output is read from `mOutputBuffer` with overlap-add. Latency is about one hop (`ovpLen`).
- **STFT (`regularSTFT`).** Hann-type analysis window (`analysisWnd`), an FHT via `fft(buf, mSineTab)`, and bit-reversal via `mBitRev`. Per-bin magnitudes are computed for both channels. The magnitudes are averaged on an **octave-like grid** (`octaveSmooth`, built with `avgBW` from granularity). The same deviation rule as above is applied per grid cell (`DREmult` interpolated to the grid), and the result is spread back to bins with `ShrinkGridSpectralInterpolator` / the spectral interpolator.
- **CWT (`CWTFrameInversion`).** Uses Gaussian kernels (`gauss_c1`, `gauss_c2`, `gauss_b`) across `PREPAD + HALFWNDLEN + POSPAD` points. Pre/post padding sets the initial conditions. A thresholding step (`thetas1`) limits the coefficients. An IIR smoother (`bCoef`, `alph`) removes oscillation around the threshold corner.
- **CWT + STFT inverse (mode 2).** Same CWT analysis, but synthesis goes through STFT framing.

Not yet read in detail: the spectral interpolator internals (`EstimateMemorySpectralInterpolator`, `ShrinkGridSpectralInterpolator`), the full CWT body (lines ~344–755), and the STFT tail (lines ~800–928). These need a second pass before porting.

## 4. Parameters (as exposed by `CompressorSetParam`)

- `fgt_facT`: time constant of the slow average, in seconds (sets `fgt_fac`).
- `granularity` (0–4): sets the band averaging width `avgBW` for FFT modes (1.65, 1.45, 1.2, 1.15, 1.08) and the rate multiplier for mode 3.
- `tfresolution`: path (0–3).

Curve: 7 nodes, interpolated with pchip, each node in the range ±1.2 (DREmult units). The UI maps this to a dB-like scale.

## 5. Plan for our port

1. **Mode 3 first** (zero-latency). Keep the same maths: gammatone bank → envelope → `oldBuf` → `DREmult` from the curve → shelf SVF cascade. Write it from the equations above, not as a line-by-line copy of the C, and reference this file in comments.
2. **Modes 0 and 2** as high-resolution options. Report latency to the host through `context.set_latency_samples`. Start with STFT (mode 0). CWT comes after.
3. **GUI:** 7 pchip nodes on the log-frequency axis (like `multimodalEQ`). Live per-band gain shown as the band's current dynamic gain.
4. **Licence:** GPL-2.0-only in `Cargo.toml`, `LICENSE` file, and README.

## 6. Open points

- The curve's range is ±1.2 in DREmult units. The GUI needs a sensible mapping to show it, for example a 0–100 % strength per node.
- Whether to keep the time-domain bands at 16 (as in the source) or make them configurable.
