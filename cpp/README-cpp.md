# Acoustic Digital Twin — C++ core, CLI, plugin skeleton

Section file for the coordinator to merge into the top-level README.
Technical copy only; unproven items are labeled.

## What is implemented
- `acoustic_twin_core` (C++17, no external dependencies, no runtime
  downloads in the core build): SPSC ring buffer, `AcousticModel`,
  `HybridEngine` (sparse early-reflection taps with constant-power
  azimuth pan and elevation brightness proxy; 4 modulated feedback combs
  per channel per bank + 2 allpass diffusers; double-buffered model
  publish with sequence check; <=2 ms raised-cosine crossfade;
  confidence gate to a generic Schroeder-style fallback with wet capped
  at 0.15; per-sample smoothed source/listener; 44.1/48/96 kHz and
  block sizes 1..4096; mono/stereo; 0-sample dry-path latency).
- STFT: 1024-point, hop 512, periodic Hann, in-repo radix-2 FFT,
  magnitude/phase frames, octave band energies 125 Hz-8 kHz.
- Estimator (not a placeholder): exponential sweep generation +
  inverse-filter deconvolution; early-reflection peak picking with
  stereo ITD azimuth (mono: azimuth 0, low spatial confidence); blind
  band RT60 by Schroeder energy-decay regression on post-offset decay
  segments with fit R^2; confidence from SNR, fit quality, length and
  decay segments; `insufficient_data` for silence, stationary noise and
  too-short input.
- Capture resampler to 48 kHz: linear interpolation with a one-pole
  low-pass pre-filter when downsampling. Stated honestly: this is not a
  polyphase anti-aliasing resampler; alias suppression is modest.
  Analysis path only, never the render path.
- Inference worker: capture ring buffer -> STFT -> backend ->
  `publish_model`. Default backend is the DSP estimator. ONNX backend
  is a skeleton behind `ACOUSTIC_TWIN_WITH_ONNX=OFF` (default); no
  trained network and no weights are bundled, and it fabricates no
  output. Tensor contract: `docs/onnx-contract.md`.
- CLI `acoustic-twin`: `analyze in.wav --out model.json [--ir |
  --sweep-response]`, `render in.wav model.json out.wav`,
  `sweep out.wav`, `bench`. WAV IO in-repo: 16/24-bit PCM and float32
  read, 16-bit write.
- Plugin skeleton (`plugin/`, OFF by default): JUCE 8.0.15 FetchContent,
  VST3 + Standalone, AU on Apple; parameters wet, confidence threshold,
  source/listener XYZ, calibration mode (flag only; estimator wiring is
  a later integration step); minimal editor.

## License boundary
The core, CLI, tests and docs in `cpp/` are Apache-2.0. JUCE is
GPLv3/commercial dual-licensed: enabling `ACOUSTIC_TWIN_BUILD_PLUGIN`
pulls JUCE into the plugin target only, and distributing that plugin
requires choosing the GPLv3 terms or a commercial JUCE licence. The
core library does not depend on JUCE and keeps its Apache-2.0 terms
either way.

## Build and test
```
cmake -S cpp -B cpp/build
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure
cpp/build/acoustic-twin bench
```

## Measured on the build VM (shared, 4 vCPU)
- Tests: 3 CTest suites, 589 checks in the core suite, all passing;
  also clean under AddressSanitizer/UBSan (separate build).
- Allocation test (global `operator new` counter): 0 allocations across
  400 `process()` calls including a model-swap crossfade.
- Click test (model swap + source/listener jump on a 220 Hz sine):
  max sample-to-sample delta 0.0224 vs 0.0180 steady (ratio 1.24).
- Estimator, synthetic shoebox IR (known RT60 0.600 s, 6 first-order
  image sources): band RT60 0.594-0.620 s (mid-band error 0.7%);
  early-reflection delay error <=0.44 ms. Sweep deconvolution path:
  RT60 0.596 s. Blind path (noise bursts through the same IR):
  RT60 0.587-0.616 s, 1 kHz error 2.1%. These are synthetic-input
  numbers, not room measurements.
- Bench (48 kHz stereo, thread CPU time, excludes VM preemption):
  block 128: ~2.7% of one core, p99 block ~135 us of a 2667 us budget;
  block 256: ~2.6% of one core, p99 block ~210-270 us of 5333 us.
  Worst single CPU-time block observed 0.68-3.24 ms across runs on this
  shared VM; treat worst-case as VM-dependent, UNVERIFIED on target
  hardware. Dry-path latency 0 samples.

## Starter bugs fixed
1. Crossfade double-write: each bank now owns its ER delay line and
   comb/allpass state; input is written once per bank line and each
   bank renders at most once per sample.
2. Ring buffer full/empty ambiguity: monotonic 64-bit head/tail
   counters; all capacity slots usable; wraparound tested.
3. Incomplete model-change detection: `models_differ` compares every
   field (all ER parameters, RT60/absorption bands, room dims,
   positions, confidence, flags).
4. Comb modulation indexing: fractional modulated read with explicit
   modulo on both interpolation indices, always in range.
5. Placeholder estimator replaced (see above).

## Honest limits / UNVERIFIED
- Plugin: build attempted on this VM and blocked at JUCE's `juceaide`
  by missing X11 development headers (`X11/extensions/Xrandr.h`);
  package lists on the VM are stale so the headers could not be
  installed in-session. Plugin code is therefore UNCOMPILED here, and
  DAW load / audible behaviour are UNVERIFIED regardless.
- ONNX: skeleton only; no model, no weights, session creation not
  implemented.
- Estimator accuracy is proven only on the synthetic shoebox above;
  real-room accuracy is UNVERIFIED. Blind path does not estimate early
  reflections (it does not invent them). Elevation is not estimated
  (0 from the estimator; brightness proxy only in rendering).
- Single publisher thread for `publish_model`; single consumer
  `process()`. Multi-publisher use is not supported.
- Inactive bank comb state is not kept warm; on crossfade the new
  bank's tail builds from its preserved (possibly stale/silent) state
  over the 2 ms fade. ER history is always fed for both banks.
