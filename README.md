# Comp Dynamics EQ

Multiband dynamic EQ, CLAP only, written in Rust (nice-plug + egui).

- **Two engines.** *Zero Latency* (IIR bands, no lookahead) and *Granular* (STFT, per-bin gain, resolution 1024 / 2048 / 4096 / 8192).
- **Latency.** Zero in Zero Latency mode. In Granular mode it is N − 1 samples (N = FFT size, so 1023 to 8191), reported to the host.
- **Zero latency details.** Each band is a sidechain bandpass → envelope → dynamic gain → peaking biquad, with only IIR filters. Each band: sidechain band-pass → envelope follower → dynamic gain → peaking biquad. Only IIR filters, no lookahead, no FFT on the audio thread.
- **Spectrum** (post-EQ) is computed on the GUI thread from a lock-free ring buffer, so it adds no latency and no audio CPU.
- **6 bands.** Each has On, Freq, Q, Gain (max amount), Threshold, Ratio, Attack, Release and Mode (Static / Down / Up).
- **GUI:** drag a node for frequency and gain; scroll over a node for Q; double-click to turn a band on or off. The red tick from a node shows its live dynamic gain.

## Status

Version 0.1.0. Seven DSP unit tests cover both engines (transparency at 0 dB, boost level, downward cut, latency). Compiles and passes tests in Linux. Not yet tested in a DAW.

Granular engine v0: fixed envelope attack and release (not the per-band values). No CWT mode yet. The engine is written from the STFT and envelope maths, not copied from any commercial plugin.

The JamesDSP compander design that the zero-latency and granular modes draw on is described in `docs/ENGINE.md`.

## Build

Requires Rust 1.88+ (`rustup`).

```bash
cargo test --lib
cargo build --release
```

The plugin library is at `target/release/comp_dynamics_eq.dll` (Windows) or `libcomp_dynamics_eq.so` (Linux). Rename it to `Comp Dynamics EQ.clap` and copy it into your CLAP folder (on Windows: `C:\Program Files\Common Files\CLAP\`).

GitHub Actions builds the `.clap` for Windows and Linux and uploads it as an artifact.

## Licence

GPL-2.0-only (set in `Cargo.toml`). Required because the engine logic derives from JamesDSP, which is GPL v2 only. See `docs/ENGINE.md`.
