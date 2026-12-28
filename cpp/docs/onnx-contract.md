# ONNX inference contract (skeleton, no model bundled)

Status: interface and worker implemented; no trained network, no weights,
no fake output. `OnnxBackend::init()` fails explicitly until a real
exported model and ONNX Runtime integration exist. The DSP estimator
(`DspEstimatorBackend`) is the default backend.

## Input tensor
- Name: `log_magnitude`
- Type: float32, shape `[1, frames, 513]`
- Frames: consecutive STFT frames, 1024-point Hann window, hop 512,
  48 kHz mono capture (resampled by `CaptureResampler` before the ring
  buffer). Value: `log(|X[k]| + 1e-8)`, k = 0..512.
- The worker accumulates ~2 s (about 187 frames) per inference; a model
  must accept dynamic `frames` or the worker must be changed to its fixed
  frame count. That choice belongs to whoever trains/exports the model.

## Output tensor
- Name: `model_params`
- Type: float32, shape `[1, 78]`, layout:
  - `[0..47]` 12 early reflections x (delay_ms, gain, azimuth_rad, elevation_rad)
  - `[48..53]` RT60 seconds, bands 125/250/500/1000/2000/4000 Hz
  - `[54..59]` absorption 0..1, same bands
  - `[60..62]` room_dims_m (width, height, depth)
  - `[63]` diffusion 0..1, `[64]` wet_mix 0..1
  - `[65..67]` source xyz (m), `[68..70]` listener xyz (m)
  - `[71]` confidence 0..1, `[72]` spatial_confidence 0..1
  - `[73]` insufficient_data logit (>0 means insufficient)
  - `[74..77]` reserved, must be zero
- The worker stamps `version=1` and a monotonic `sequence` itself; the
  network does not emit them.

## Enabling
CMake option `ACOUSTIC_TWIN_WITH_ONNX=ON` (default OFF) compiles the
skeleton with the macro defined. It does not fetch ONNX Runtime: vendor
the SDK locally and implement session creation in `src/inference.cpp`
where marked. Core build has no runtime downloads.
