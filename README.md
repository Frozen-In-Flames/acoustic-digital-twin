# Acoustic Digital Twin

**Frozen In Flames, Lucid Triangulation Records** · © 2026 Aries Hilton · Apache-2.0 (core, web, eval; plugin wrapper see license boundary below)

A self-calibrating, real-time acoustic model of a recording space. It listens to
ordinary recordings (speech, music, impulses, optional calibration sweep),
infers a hybrid room model — physically interpretable early reflections plus a
frequency-dependent late-reverb tail — and lets you play through that model
while moving a virtual source and listener. When the recording does not support
a reliable estimate, it reports **Insufficient data** and falls back to a
generic damped tail instead of inventing geometry.

Live playable app: https://frozen-in-flames.github.io/acoustic-digital-twin/
Robotics acoustic-perception mode (simulation): https://frozen-in-flames.github.io/acoustic-digital-twin/robotics.html

## Playable first

The first screen is the instrument: a top-down room with draggable source and
listener, specular reflection paths drawn live, and a built-in procedural
musical source (beat, bass, keys) that plays with no microphone and no file.
Drag the source or listener and hear direct path, early reflections, stereo
image, and decay change. Room presets (booth / studio / hall / cathedral),
room dimensions and absorption, room mix, and decay trim are on the surface.
Calibration (synthetic clap self-check, sweep, uploaded recording, or
permission-gated microphone), impulse-response WAV export, and model JSON
export are one tap away. Backend inspection — STFT spectrogram, per-band RT60
table with provenance, reflection table, method and limits — is behind the
**Inspect** toggle, closed by default.

## Robotics mode — drones and other robotics

The same echo physics is a robot perception sense. The robotics mode is a
playable **simulation** plus a live phone mode (**Ping my room**: phone
speaker chirps, phone mic hears echoes, movement builds the map; mono
honestly labeled, range yes and instant bearing no; real iPhone mic/array
unverified until played on device): drag a drone in a room, it emits chirp pulses, estimates wall and
obstacle range/bearing from echo delay/level/ITD, builds a log-odds
occupancy map, localizes an external sound source by 4-mic TDOA, and fuses
acoustic 360° mapping with a forward lidar/sonar range sector and an IMU
motion prior. Motor and wind noise sliders drive it into an honest
**Insufficient data** state where the map stops updating instead of
inventing walls. Seeded evaluation (`node eval/robotics-eval.mjs --seed
20261228`, [eval/ROBOTICS-RESULTS.md](eval/ROBOTICS-RESULTS.md)): fused map
IoU beats acoustic-only and lidar-only in every layout with reflectors
(studio 0.51 vs 0.47 / 0.44); range MAE 0.037 m and bearing MAE 0.8° in
quiet conditions; anechoic, open-field, motor-noise, and wind cases all
collapse to insufficient data. Where it helps, hard limits (motor
self-noise, Doppler, wind, single-mic ambiguity, multipath), and the
offline multimodal state-vector interface: [docs/ROBOTICS.md](docs/ROBOTICS.md).
All three surfaces (room instrument, robotics simulation, live mic) emit
`acoustic-measurement/1` contract frames
([docs/MEASUREMENT-CONTRACT.md](docs/MEASUREMENT-CONTRACT.md)) feeding the
offline multimodal fusion through one adapter, proven end to end in CI by
`web/integration.test.js`. Native distribution (Capacitor wrapper,
permissions declared, unsigned CI, submission gated on Aries's word):
[docs/NATIVE.md](docs/NATIVE.md).

## Architecture

- **Hybrid model.** Sparse image-source early reflections (delay, gain,
  azimuth, elevation) plus a late field parameterized by octave-band RT60
  (125 Hz–8 kHz), diffusion, and wet mix. Source/listener positions are model
  parameters, smoothed per sample in the C++ engine and with
  `setTargetAtTime` in the web app, so movement is continuous and click-free.
  Model swaps crossfade over at most 2 ms with a raised-cosine ramp.
- **Estimator (real DSP, no placeholder).** Exponential-sweep generation and
  regularized deconvolution to an impulse response; early-reflection peak
  picking; band-wise RT60 by Schroeder energy-decay regression; blind RT60
  from decay segments after offsets in ordinary recordings; confidence from
  SNR, decay-fit R², band coverage, and segment consistency. Below threshold:
  `insufficient_data`, generic fallback, no fabricated reflections. Early
  reflections are never claimed from ordinary recordings.
- **Real-time core (C++17).** Lock-free SPSC ring buffer from capture to a
  worker thread; 1024-point STFT, 50% overlap, in-repo radix-2 FFT;
  double-buffered model publishing; no allocation, blocking, or locking in
  `process()` (allocation-counter tested); 44.1/48/96 kHz, block sizes
  1–4096, mono/stereo; 0-sample dry-path latency. Measured on the build VM at
  48 kHz stereo: ≈2.6% of one core, p99 block 110 µs at block 128
  (budget 2667 µs). CLI standalone: `analyze`, `render`, `sweep`, `bench`.
- **ONNX worker skeleton.** `IInferenceBackend` with the DSP estimator as the
  default backend and an ONNX Runtime backend stub behind
  `ACOUSTIC_TWIN_WITH_ONNX=OFF`. Tensor contract in
  [cpp/docs/onnx-contract.md](cpp/docs/onnx-contract.md). No trained network is
  bundled and no neural performance is claimed; a learned encoder is future
  work to be measured on held-out rooms before any claim.
- **Plugin route.** JUCE 8.0.15 VST3 + Standalone (+ AU on Apple) wrapper
  skeleton in `cpp/plugin/`, reusing the estate plugin pattern, **off by
  default**. JUCE 8 is AGPLv3/commercial dual-licensed, so the plugin target
  carries that boundary; the core, web app, and eval are Apache-2.0. The
  plugin compiles and links (VST3 + Standalone, Linux) in CI with the
  X11/ALSA/FreeType/GL dev packages installed in the workflow, and the
  VST3 exports `GetPluginFactory`; that is compile proof only.
  DAW-load/audible proof is **UNVERIFIED**.

## Evaluation

`eval/` ships a reproducible synthetic-room generator (shoebox image-source to
order ≤4, per-band absorption, 10 material presets, L-shaped and coupled
approximations, stereo pair) and an estimator that is structurally barred from
seeing ground truth (import-tested). 14 rooms (7 train / 7 held-out) × 14
signal cells = 196 cells, seed 20261228:

| group | cells | ok | RT60 band MAE | coverage | azimuth MAE | coherence MAE | early delay MAE |
|---|---|---|---|---|---|---|---|
| overall estimable | 154 | 109 | 0.207 s | 0.64 | 6.7° | 0.218 | 0.43 ms |
| known excitation | 70 | 66 | 0.180 s | 0.92 | 0.5° | 0.119 | 0.43 ms |
| blind (speech/music) | 84 | 43 | 0.258 s | 0.41 | 16.3° | 0.301 | n/a |
| held-out rooms | 77 | 49 | 0.273 s | 0.59 | 5.2° | — | — |

Failure detection precision 0.48 / recall 1.00 (abstentions on low-SNR
estimable cells are the false positives, all listed in
[eval/RESULTS.md](eval/RESULTS.md)). Sweep at SNR 30 dB: RT60 MAE 0.042 s.
Blind speech at SNR 30: 0.156 s. Blind estimation tries a noise-floor
power-subtracted envelope first (raw envelope fallback), which moved
blind coverage 0.32 → 0.41 and blind RT60 MAE 0.384 s → 0.258 s on this
seed with known-excitation and failure-detection recall unchanged;
speech at SNR 0 is partially recovered (6/14, RT60 MAE 0.173 s, but
azimuth MAE 35° on those cells, which is why blind azimuth MAE rose),
while speech SNR −5 and music SNR 0 still abstain.
These are synthetic-room numbers; real-room accuracy is **UNPROVEN** until
measured in a known space.

Reproduce: `cd eval && python3 -m unittest discover -s tests -v && python3 evaluate.py --seed 20261228`

## Tests

- Web logic: 42/42 (`cd web && node --test`) — known-RT60 recovery within
  20%, blind estimate within 35%, sweep deconvolution within 25%,
  silence/noise → insufficient; robotics chirp pulse compression, motor
  harmonic cancellation, TDOA localization, occupancy IoU, fusion beating
  single senses, confidence collapse under noise.
- C++: 3 CTest suites, 589 checks, 0 failures; 0 allocations across 400
  `process()` calls including crossfade; click test max delta 1.24× steady.
  Clean under ASan/UBSan.
- Eval: 14/14 unittest, including estimator anti-cheat import test and sweep
  deconvolution IR correlation > 0.90.

## Proof

- [proof/web-phone.png](proof/web-phone.png),
  [proof/web-desktop.png](proof/web-desktop.png) — playable first screen,
  headless Chromium, visually verified.
- [proof/dry-source.wav](proof/dry-source.wav) rendered through the C++ CLI
  with the source near-left ([proof/twin-near-left.wav](proof/twin-near-left.wav))
  and far-right ([proof/twin-far-right.wav](proof/twin-far-right.wav)):
  dry-vs-twin RMS difference 0.0417, near-vs-far RMS difference 0.0141,
  stereo balance shifts with position. Model JSONs beside them.
- A continuous screen recording with audible reaction is **owed**; rendered
  audio proof above is what is shipped. Real microphone in a real room and
  real DAW host remain **UNVERIFIED**.

## Patent research

[docs/PATENT-RESEARCH.md](docs/PATENT-RESEARCH.md): 27 verified
patents/applications (11 expired/ceased, 15 active/pending), including the
Cakewalk/BandLab SONAR line (one verified Cakewalk patent, expired; SONAR
convolution reverb and delay compensation were licensed product features, not
verified Cakewalk claims). Techniques learned from expired patents and
textbook methods (Jot FDN, head/tail convolution split, Griesinger
time-variant tail, Schroeder, Allen & Berkley, Farina sweep); active claims
(especially blind RT60 estimation) noted with concrete design-arounds.
Research notes only, not legal advice, no claim of patent coverage.

## Honest limits

Shoebox specular model only: no diffraction, furniture, or modal
low-frequency behavior. Single absorption coefficient and Sabine RT60 are
approximations. Stereo rendering is constant-power pan plus ITD/ILD proxy,
not measured HRTF convolution. Blind estimation needs audible decay offsets
into quiet and refuses dense or continuous material. Web late-field IR
regenerates debounced (300 ms) with a 180 ms crossfade; direct and early
paths track drags continuously. Browser-reported latency is shown in Inspect;
device buffering is not visible to the page.

## Layout

```
web/    playable app (vanilla JS + Web Audio, no runtime CDN)
cpp/    C++17 core, CLI, ONNX skeleton, plugin wrapper (off by default)
eval/   synthetic-room generator + evaluation suite + RESULTS.md
docs/   patent research notes, robotics perception notes
proof/  screenshots, rendered A/B audio, model JSONs
```

Inventory reused from the estate: Channel Strip worklet/microphone/WAV-export
patterns, Frozen In Flames Studio web-audio structure, the JUCE VST3 plugin
build pattern, fif-ears measurement-with-confidence discipline.
