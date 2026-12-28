# Acoustic digital twin — synthetic evaluation (Python track)

Synthetic-room generator + DSP estimator + evaluation suite. Technical
copy only; unproven items are labelled UNPROVEN. This track is
independent of the C++/web tracks (shared concepts, separate code).

## Files

| file | role |
|---|---|
| `rooms.py` | Generator: shoebox image-source IRs (order ≤ 4), per-octave-band absorption (125 Hz–8 kHz), material presets, irregular-room approximations (L / coupled), stereo pair (0.17 m), ground truth (early reflections, Sabine + measured RT60, direct azimuth) |
| `signals.py` | Synthesised excitations (speech-like, music-like, impulse, clap, exp sweep, pink/white noise, silence, short/sparse), FFT-convolution rendering, stated-SNR noise. No external data |
| `estimator.py` | Estimator. Imports nothing from the generator; receives only the recording + known excitation where applicable |
| `evaluate.py` | CLI harness: 14 rooms (7 train / 7 held-out) × 14 cells, metrics, writes `RESULTS.md` + `results.json` |
| `tests/test_eval.py` | unittest suite (pytest not installed in this environment) |
| `RESULTS.md` | Generated results for the reported run |
| `results.json` | Generated per-cell data for the reported run |

## Reproduce exactly

```sh
cd eval
python3 -m unittest discover -s tests -v
python3 evaluate.py --seed 20261228
```

Fixed seed ⇒ identical rooms, signals, noise, and metrics (wall-time
fields excepted). `--quick` runs 4 rooms as a smoke test only; it is
not the reported evaluation.

## Anti-cheat contract

The starter evaluation regenerated ground truth inside the estimator.
That bug is eliminated here structurally: `estimator.py` imports
nothing from `rooms.py`/`signals.py` (a test asserts this) and its API
is `estimate(recording, sr, excitation=None, kind=..., mic_spacing=...)`.
Ground truth is used only in `evaluate.py`, after estimation, for
scoring. No estimator threshold was fitted on the evaluation rooms
(all hand-set a priori, listed in `estimator.py`); the train/held-out
split is reported for transparency.

## Method summary

- **Generator**: Allen–Berkley image enumeration, total order ≤ 4;
  per-band reflection gains combined through a partition-of-unity
  octave filter bank; opposite-wall-pair geometric-mean reflection
  coefficients; hybrid diffuse late tail (per-band decay = Sabine
  RT60, energy = diffuse-field reverberant energy minus early ISM
  energy, stereo coherence approximated by common/independent noise
  mixing). Irregular rooms: scaled second-volume ISM with extra delay
  (approximation, stated per room).
- **Estimator, known excitation** (sweep/impulse/clap/noise):
  regularised spectral deconvolution (frequency-smoothed division for
  noise), direct-peak detection, early-reflection envelope peak
  picking (≤ 50 ms), per-band Schroeder RT60 with capped noise
  compensation and a 0.04–6 s plausibility bound, GCC-PHAT ITD
  azimuth (direct + per early peak), Welch band coherence.
- **Estimator, blind** (speech/music/unknown): decay-segment RT60 from
  per-band envelopes (robust median, confidence from segment count,
  fit R², SNR estimate), onset-window ITD azimuth, no blind early
  reflections (labelled `not_estimated_blind`), explicit
  `insufficient_data` decision (silence, < 0.8 s, too few decay
  segments/bands).
- **Scoring**: RT60 vs measured-from-IR RT60 (Sabine alongside);
  early-delay matching after merging GT reflections < 0.7 ms apart
  (energy-sum gain), 2 ms tolerance; early IR normalised L2 error
  (−1…80 ms, direct-aligned, left channel, known-excitation only);
  azimuth MAE; coherence MAE vs IR coherence (same Welch definition);
  failure-detection precision/recall; estimator runtime per audio
  second. RT60 MAE is reported with coverage so abstentions cannot
  hide.

## Limits

Synthetic only — UNPROVEN on real rooms, real speech, real
microphones/loudspeakers. No diffraction, source directivity, or air
absorption. Material curves are representative model inputs. One
source/pair position per room, front-hemisphere sources only. See
RESULTS.md for measured failure modes.
