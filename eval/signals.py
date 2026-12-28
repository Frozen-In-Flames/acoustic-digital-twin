"""Synthetic excitation signals.  No external data: everything is
synthesised here so the evaluation is exactly reproducible from a seed.

Signal types (mono float arrays, peak-normalised to <= ~0.9):
  speech_like   harmonic bursts with formant weighting, syllable-rate
                amplitude envelope and pauses (NOT real speech; a
                speech-like probe with speech-like gaps/decays)
  music_like    chord arpeggio (harmonic tones) + periodic beat
  impulse       single impulse (known excitation)
  clap          short filtered-noise burst (known excitation if supplied)
  sweep         exponential sine sweep (known excitation)
  pink_noise / white_noise   (known excitation if supplied, else blind)
  silence       zeros (failure case)
  short_sparse  0.35 s, two short bursts (failure case: too little data)

Rendering: FFT convolution of the mono excitation with each mic IR,
plus optional additive noise at a stated SNR (dB, RMS of the reverberant
signal vs RMS of the noise, per channel independent noise).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

try:
    from rooms import SR
except ImportError:  # package-style import
    from .rooms import SR


def _normalise(x, peak=0.9):
    m = np.max(np.abs(x)) if len(x) else 0.0
    return x * (peak / m) if m > 0 else x


def speech_like(duration_s=4.0, seed=0, sr=SR):
    """Formant-weighted harmonic bursts with pauses."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    x = np.zeros(n)
    t = 0.05
    formants = np.array([500.0, 1500.0, 2500.0])
    while t < duration_s - 0.15:
        burst = rng.uniform(0.12, 0.28)          # syllable-ish burst
        pause = rng.uniform(0.06, 0.35)          # gap -> decay observable
        f0 = rng.uniform(90, 190)
        nb = int(burst * sr)
        tt = np.arange(nb) / sr
        # slight f0 glide inside the burst
        phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.06 * np.sin(2 * np.pi * 3 * tt))) / sr
        sig = np.zeros(nb)
        for h in range(1, 40):
            fh = h * f0
            if fh > 8000:
                break
            amp = 1.0 / h
            for fc in formants:                   # formant emphasis
                amp *= 1.0 + 2.5 * np.exp(-0.5 * ((fh - fc) / 250.0) ** 2)
            sig += amp * np.sin(h * phase + rng.uniform(0, 0.3))
        env = np.hanning(nb) ** 0.7
        env[: int(0.01 * sr)] *= np.linspace(0, 1, int(0.01 * sr))
        start = int(t * sr)
        end = min(n, start + nb)
        x[start:end] += sig[: end - start] * env[: end - start]
        t += burst + pause
    return _normalise(x)


def music_like(duration_s=4.0, seed=0, sr=SR):
    """Chord arpeggio (A minor colour) + beat every 0.5 s."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    x = np.zeros(n)
    roots = [110.0, 130.81, 164.81, 220.0, 261.63, 329.63, 440.0]
    step = 0.25
    t = 0.0
    i = 0
    while t < duration_s - step:
        f0 = roots[(i * 2 + (i // 4)) % len(roots)]
        nb = int(step * 1.8 * sr)
        tt = np.arange(nb) / sr
        sig = sum((1.0 / h) * np.sin(2 * np.pi * h * f0 * tt) for h in range(1, 8))
        env = np.exp(-tt * 6.0) * np.minimum(1.0, tt / 0.005)
        start = int(t * sr)
        end = min(n, start + nb)
        x[start:end] += 0.6 * sig[: end - start] * env[: end - start]
        t += step
        i += 1
    # beat: low sine thump + click, every 0.5 s
    for bt in np.arange(0.0, duration_s, 0.5):
        nb = int(0.15 * sr)
        tt = np.arange(nb) / sr
        kick = np.sin(2 * np.pi * (120 * np.exp(-tt * 25) + 45) * tt) * np.exp(-tt * 18)
        start = int(bt * sr)
        end = min(n, start + nb)
        x[start:end] += 0.8 * kick[: end - start]
    _ = rng  # deterministic by construction; seed kept for API symmetry
    return _normalise(x)


def impulse(duration_s=0.5, sr=SR, at_s=0.05):
    x = np.zeros(int(duration_s * sr))
    x[int(at_s * sr)] = 0.9
    return x


def clap(duration_s=0.5, seed=0, sr=SR, at_s=0.05):
    rng = np.random.default_rng(seed)
    x = np.zeros(int(duration_s * sr))
    nb = int(0.04 * sr)
    burst = rng.standard_normal(nb)
    # crude band emphasis 800 Hz - 4 kHz via FFT shaping
    spec = np.fft.rfft(burst)
    freqs = np.fft.rfftfreq(nb, 1 / sr)
    spec *= np.exp(-0.5 * ((np.log2(np.maximum(freqs, 20)) - np.log2(1800)) / 1.2) ** 2)
    burst = np.fft.irfft(spec, nb) * np.exp(-np.arange(nb) / (0.008 * sr))
    start = int(at_s * sr)
    x[start:start + nb] = _normalise(burst)
    return x


def exp_sweep(duration_s=3.0, f0=30.0, f1=14000.0, sr=SR):
    """Exponential sine sweep with short raised-cosine fades."""
    n = int(duration_s * sr)
    t = np.arange(n) / sr
    k = duration_s / np.log(f1 / f0)
    phase = 2 * np.pi * f0 * k * (np.exp(t / k) - 1.0)
    x = 0.8 * np.sin(phase)
    fade = int(0.01 * sr)
    x[:fade] *= np.linspace(0, 1, fade)
    x[-fade:] *= np.linspace(1, 0, fade)
    return x


def white_noise(duration_s=3.0, seed=0, sr=SR):
    rng = np.random.default_rng(seed)
    return _normalise(rng.standard_normal(int(duration_s * sr)), 0.7)


def pink_noise(duration_s=3.0, seed=0, sr=SR):
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    spec[1:] /= np.sqrt(freqs[1:] / 1000.0)
    spec[0] = 0
    return _normalise(np.fft.irfft(spec, n), 0.7)


def silence(duration_s=3.0, sr=SR):
    return np.zeros(int(duration_s * sr))


def short_sparse(duration_s=0.35, seed=0, sr=SR):
    """Failure case: too short / too sparse to estimate a room."""
    x = speech_like(duration_s=duration_s, seed=seed, sr=sr)
    return x


GENERATORS = {
    "speech": lambda seed, sr=SR: speech_like(4.0, seed, sr),
    "music": lambda seed, sr=SR: music_like(4.0, seed, sr),
    "impulse": lambda seed, sr=SR: impulse(0.5, sr),
    "clap": lambda seed, sr=SR: clap(0.5, seed, sr),
    "sweep": lambda seed, sr=SR: exp_sweep(3.0, sr=sr),
    "pink_noise": lambda seed, sr=SR: pink_noise(3.0, seed, sr),
    "white_noise": lambda seed, sr=SR: white_noise(3.0, seed, sr),
    "silence": lambda seed, sr=SR: silence(3.0, sr),
    "short_sparse": lambda seed, sr=SR: short_sparse(0.35, seed, sr),
}

# Which signal kinds hand the estimator the known excitation waveform.
KNOWN_EXCITATION_KINDS = {"sweep", "impulse", "clap", "pink_noise", "white_noise"}


def render(excitation, ir_stereo, snr_db=None, seed=0, noise_kind="pink"):
    """Convolve mono excitation with stereo IR; add noise at stated SNR.

    Returns stereo recording (n, 2).  Noise is independent per channel.
    SNR is RMS(reverberant signal) / RMS(noise) in dB, computed on the
    left channel and applied to both.  For a silent excitation the
    "signal" is zero; callers wanting noise-only should pass snr_db=None
    and add noise explicitly with add_noise_only().
    """
    left = fftconvolve(excitation, ir_stereo[:, 0])
    right = fftconvolve(excitation, ir_stereo[:, 1])
    rec = np.column_stack([left, right])
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        sig_rms = float(np.sqrt(np.mean(rec[:, 0] ** 2)))
        if sig_rms > 0:
            dur = len(rec) / SR
            gen = pink_noise if noise_kind == "pink" else white_noise
            noise = np.column_stack([
                gen(dur, seed=int(rng.integers(1 << 30))),
                gen(dur, seed=int(rng.integers(1 << 30))),
            ])[: len(rec)]
            noise_rms = float(np.sqrt(np.mean(noise[:, 0] ** 2)))
            target = sig_rms / (10 ** (snr_db / 20.0))
            rec = rec + noise * (target / max(noise_rms, 1e-12))
    return rec


def add_noise_only(recording, level_rms=0.02, seed=0):
    """Add pink noise at an absolute RMS level (noise-only failure case)."""
    rng = np.random.default_rng(seed)
    dur = len(recording) / SR
    noise = np.column_stack([
        pink_noise(dur, seed=int(rng.integers(1 << 30))),
        pink_noise(dur, seed=int(rng.integers(1 << 30))),
    ])[: len(recording)]
    rms = float(np.sqrt(np.mean(noise[:, 0] ** 2)))
    return recording + noise * (level_rms / max(rms, 1e-12))
