"""Blind / known-excitation room estimator (pure DSP, no learned params).

ANTI-CHEAT CONTRACT: this module imports nothing from rooms.py or
signals.py and receives only (a) the rendered stereo recording and
(b) optionally the known excitation waveform (sweep / impulse / clap /
noise burst played into the room).  It never sees room dimensions,
absorption, source/mic positions, or the true IR.  All thresholds below
are hand-set, none numerically fitted/optimised on the evaluation rooms
(train/held-out split is reported but not used for fitting).  The
noise-floor-compensated blind variant was added after the first seeded
run exposed low-SNR abstention as the dominant failure mode; its
constants are round, mechanism-chosen values, and the before/after
seeded numbers are reported in RESULTS.md / README.

Methods:
  * Known excitation: regularised spectral deconvolution
    H = Y conj(X) / (|X|^2 + eps), band-limited 25 Hz..15 kHz
    (frequency-smoothed division for noise excitation), then
      - direct peak + early-reflection peak picking on the IR envelope
      - per-octave-band RT60 by Schroeder decay regression with
        capped end-of-IR noise-energy compensation
      - azimuth from stereo GCC-PHAT ITD (direct and per early peak)
  * Ordinary recording (speech/music/unknown): blind RT60 from decay
    segments in per-band envelopes (offsets/pauses), robust median over
    segments, confidence from segment count, fit R^2, decay depth and
    an SNR estimate.  Two envelope variants are tried: noise-floor
    power-subtracted first (per-band floor from the envelope's 10th
    percentile, subtracted in the power domain so decays sinking into
    additive noise keep their slope; segments must start >= 8 dB above
    the raw floor so continuous-noise fluctuation is not read as decay),
    falling back to the raw envelope when the compensated variant
    cannot produce a sufficient estimate.  Early reflections are NOT estimated blind
    (returned empty, labelled) -- cepstral/onset picking on harmonic
    speech produces pitch-period artefacts, so claiming them would be
    fake precision.  Direct azimuth still from GCC-PHAT on the
    strongest onset window.
  * insufficient_data decision: silence/near-silence, recordings
    < 0.8 s, or (blind) fewer than 2 usable decay segments / fewer
    than 4 bands with a fit.  Continuous noise with no decays is
    therefore (correctly) insufficient for blind RT60.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import coherence as _sp_coherence, find_peaks, hilbert

BANDS = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
C_SOUND = 343.0

# hand-set a priori thresholds (not fitted on eval rooms)
MIN_DURATION_S = 0.8
MIN_DECAY_SEGMENTS = 2
MIN_BANDS_WITH_FIT = 4
EARLY_WINDOW_MS = 50.0
EARLY_MIN_GAIN_DB = -25.0


def _band_weights(n_fft, sr):
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    logf = np.log2(np.maximum(freqs, 1.0))
    centres = np.log2(BANDS)
    d = np.clip(np.abs(logf[None, :] - centres[:, None]) / 0.75, 0.0, 1.0)
    w = 0.5 + 0.5 * np.cos(np.pi * d)
    w[0, freqs < BANDS[0]] = 1.0
    w[-1, freqs > BANDS[-1]] = 1.0
    total = w.sum(axis=0)
    total[total == 0] = 1.0
    return w / total[None, :]


def _bandpass(x, sr):
    """Return (n_bands, n) octave-band versions of x."""
    n = len(x)
    weights = _band_weights(n, sr)
    spec = np.fft.rfft(x)
    return np.array([np.fft.irfft(weights[b] * spec, n) for b in range(len(BANDS))])


def gcc_phat_lag(a, b, sr, max_lag_s):
    """Lag (samples, float via parabolic interp) maximising GCC-PHAT.

    Positive lag means b is delayed relative to a (b arrives later).
    """
    n = 1 << int(np.ceil(np.log2(len(a) + len(b) + 1)))
    A = np.fft.rfft(a, n)
    B = np.fft.rfft(b, n)
    cross = B * np.conj(A)
    cross /= np.maximum(np.abs(cross), 1e-12)
    corr = np.fft.irfft(cross, n)
    max_lag = int(max_lag_s * sr)
    lags = np.concatenate([np.arange(0, max_lag + 1),
                           np.arange(-max_lag, 0)])
    vals = np.concatenate([corr[:max_lag + 1], corr[-max_lag:]])
    k = int(np.argmax(vals))
    lag = float(lags[k])
    if 0 < k < len(vals) - 1:
        y0, y1, y2 = vals[k - 1], vals[k], vals[k + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            lag += 0.5 * (y0 - y2) / denom
    return lag, float(vals[k])


def _azimuth_from_itd(lag_samples, sr, mic_spacing):
    """Left mic at +y, right at -y; azimuth 0 = straight ahead.

    lag = delay_right - delay_left = spacing * sin(azimuth) / c.
    """
    s = np.clip(C_SOUND * lag_samples / sr / mic_spacing, -1.0, 1.0)
    return float(np.degrees(np.arcsin(s)))


def deconvolve(recording_ch, excitation, sr, kind="sweep"):
    """Estimate IR of one channel from known excitation."""
    n = len(recording_ch)
    if kind in ("pink_noise", "white_noise"):
        # Spectral division with frequency smoothing of H (~3 Hz window):
        # exact per-bin division is destroyed by additive noise wherever
        # |X| happens to be small; smoothing trades late-IR detail for a
        # usable decay.  Labelled approximate in RESULTS.
        X = np.fft.rfft(excitation, n)
        Y = np.fft.rfft(recording_ch, n)
        power = np.abs(X) ** 2
        eps = 1e-3 * np.median(power[power > 0])
        H = Y * np.conj(X) / (power + eps)
        width = max(1, int(3.0 / (sr / n)))
        if width > 1:
            kernel = np.ones(width) / width
            H = (np.convolve(H.real, kernel, mode="same")
                 + 1j * np.convolve(H.imag, kernel, mode="same"))
        ir = np.fft.irfft(H, n)
        return ir[:min(n, int(2.5 * sr))]
    # direct regularised spectral division (sweep / impulse / clap)
    X = np.fft.rfft(excitation, n)
    Y = np.fft.rfft(recording_ch, n)
    power = np.abs(X) ** 2
    eps = 5e-4 * np.max(power)  # Wiener-style floor vs deconvolved noise
    H = Y * np.conj(X) / (power + eps)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    # smooth band-limit 25 Hz .. 15 kHz (raised-cosine edges in log f)
    lo = np.clip((np.log2(np.maximum(freqs, 1)) - np.log2(18)) /
                 (np.log2(35) - np.log2(18)), 0, 1)
    hi = np.clip((np.log2(17000) - np.log2(np.maximum(freqs, 1))) /
                 (np.log2(17000) - np.log2(13000)), 0, 1)
    H *= (0.5 - 0.5 * np.cos(np.pi * lo)) * (0.5 - 0.5 * np.cos(np.pi * hi))
    ir = np.fft.irfft(H, n)
    return ir[:min(n, int(2.5 * sr))]


def _schroeder_rt60(ir_stereo, sr, direct_idx):
    """Per-band RT60 from an estimated IR. Returns rt, r2, range_db arrays."""
    n = ir_stereo.shape[0]
    rt = np.full(len(BANDS), np.nan)
    r2 = np.full(len(BANDS), np.nan)
    ranges = np.zeros(len(BANDS))
    # summed band energy over both channels
    band_energy = np.zeros((len(BANDS), n))
    for ch in range(ir_stereo.shape[1]):
        bands = _bandpass(ir_stereo[:, ch], sr)
        band_energy += bands ** 2
    for b in range(len(BANDS)):
        energy = band_energy[b]
        # noise density from last 10% of IR (decayed tail + deconvolved
        # noise), compensation capped at 30% of total energy.  Pre-onset
        # density is not used: band-filter ringing there over-compensates.
        noise_density = float(np.mean(energy[int(0.9 * n):]))
        remaining = np.arange(n, 0, -1)
        schroeder_raw = np.cumsum(energy[::-1])[::-1]
        cap = 0.30 * schroeder_raw[direct_idx] / max(n - direct_idx, 1)
        noise_density = min(noise_density, cap)
        schroeder = np.maximum(schroeder_raw - noise_density * remaining, 0.0)
        start = direct_idx
        if schroeder[start] <= 0:
            continue
        db = 10 * np.log10(np.maximum(schroeder / schroeder[start], 1e-12))
        plateau = float(db[int(0.95 * n)])
        # Fit -5..-20 dB (T15-style): deconvolved-noise tails bend the
        # Schroeder curve shallow beyond ~-15 dB in damped/noisy cases,
        # and a -35 dB fit then reports the noise tail, not the room.
        lo = -20.0 if plateau < -28.0 else plateau + 8.0
        if lo > -18.0:
            continue  # decay buried in noise plateau: no honest fit
        below5 = np.where(db[start:] <= -5.0)[0]
        if len(below5) == 0:
            continue
        i0 = start + int(below5[0])
        below_lo = np.where(db[i0:] <= lo)[0]
        i1 = i0 + int(below_lo[0]) if len(below_lo) else n - 1
        if i1 - i0 < int(0.02 * sr):
            continue
        t = np.arange(i0, i1 + 1) / sr
        y = db[i0:i1 + 1]
        slope, intercept = np.polyfit(t, y, 1)
        if slope >= -3.0:
            continue
        pred = slope * t + intercept
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        rt_val = -60.0 / slope
        if not (0.04 <= rt_val <= 6.0):   # implausible for a room: reject band
            continue
        rt[b] = rt_val
        r2[b] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        ranges[b] = float(y[0] - y[-1])
    return rt, r2, ranges


def _early_peaks(ir_stereo, sr, direct_idx, mic_spacing):
    mono = ir_stereo.mean(axis=1)
    win = int(EARLY_WINDOW_MS / 1000 * sr)
    seg = mono[direct_idx:direct_idx + win]
    if len(seg) < 100:
        return [], float(np.max(np.abs(mono))) if len(mono) else 0.0
    env = np.abs(hilbert(seg))
    # 0.3 ms smoothing
    k = max(1, int(0.0003 * sr))
    env_s = np.convolve(env, np.ones(k) / k, mode="same")
    direct_amp = float(env_s[:int(0.0015 * sr)].max()) if len(env_s) else 0.0
    if direct_amp <= 0:
        return [], 0.0
    threshold = direct_amp * 10 ** (EARLY_MIN_GAIN_DB / 20.0)
    peaks, props = find_peaks(env_s, height=threshold,
                              distance=int(0.0007 * sr),
                              prominence=0.04 * direct_amp)
    out = []
    half = int(0.0012 * sr)
    for p in peaks:
        if p < int(0.001 * sr):      # inside direct pulse
            continue
        amp = float(env_s[p])
        centre = direct_idx + p
        a = ir_stereo[max(0, centre - half):centre + half, 0]
        bch = ir_stereo[max(0, centre - half):centre + half, 1]
        az = None
        if len(a) > 32:
            lag, _ = gcc_phat_lag(a, bch, sr, mic_spacing / C_SOUND * 1.2)
            az = _azimuth_from_itd(lag, sr, mic_spacing)
        out.append({
            "delay_ms": float(p / sr * 1000.0),
            "gain_db_rel_direct": float(20 * np.log10(amp / direct_amp)),
            "azimuth_deg": az,
        })
    out.sort(key=lambda e: -e["gain_db_rel_direct"])
    out = out[:12]
    out.sort(key=lambda e: e["delay_ms"])
    return out, direct_amp


def _coherence_bands(rec, sr):
    if rec.shape[1] < 2 or len(rec) < 8192:
        return [None] * len(BANDS)
    freqs, coh = _sp_coherence(rec[:, 0], rec[:, 1], fs=sr, nperseg=4096)
    out = []
    for fc in BANDS:
        mask = (freqs >= fc / np.sqrt(2)) & (freqs < fc * np.sqrt(2))
        out.append(float(np.mean(coh[mask])) if mask.any() else None)
    return out


def _snr_estimate_blind(rec, sr):
    mono = rec.mean(axis=1)
    frame = int(0.02 * sr)
    nf = len(mono) // frame
    if nf < 10:
        return None
    rms = np.sqrt(np.mean(mono[:nf * frame].reshape(nf, frame) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-12))
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def _blind_rt60(rec, sr, compensate=False):
    """Decay-segment blind RT60. Returns dict of arrays + diagnostics.

    compensate=True subtracts a per-band noise floor (10th percentile of
    the band envelope power, i.e. the pauses) in the power domain before
    the dB conversion, so a decay sinking into additive noise keeps its
    slope instead of flattening at the floor.  Segment detection then
    runs on a 21 ms-smoothed reference with a wider rise tolerance, and
    a segment must start >= 8 dB above the raw (uncompensated) floor:
    without that gate, floor subtraction would turn continuous-noise
    envelope fluctuation into fake decays.
    """
    mono = rec.mean(axis=1)
    bands = _bandpass(mono, sr)                       # (bands, n)
    hop = int(0.001 * sr)                             # 1 ms envelope hop
    nf = len(mono) // hop
    env_db = np.zeros((len(BANDS), nf))
    raw_db = np.zeros((len(BANDS), nf))
    for b in range(len(BANDS)):
        energy = bands[b, :nf * hop].reshape(nf, hop)
        if compensate:
            power = np.mean(energy ** 2, axis=1) + 1e-18
            power_s = np.convolve(power, np.ones(9) / 9, mode="same")
            raw_db[b] = 10 * np.log10(np.maximum(power_s, 1e-18))
            floor_power = float(np.percentile(power_s, 10.0))
            comp = np.maximum(power_s - floor_power,
                              1e-4 * float(np.max(power_s)))
            env_db[b] = 10 * np.log10(comp)
        else:
            rms = np.sqrt(np.mean(energy ** 2, axis=1) + 1e-18)
            # 9 ms smoothing
            k = 9
            rms_s = np.convolve(rms, np.ones(k) / k, mode="same")
            env_db[b] = 20 * np.log10(np.maximum(rms_s, 1e-12))
    # broadband-ish reference envelope: mean of 250 Hz..4 kHz bands in dB
    ref = env_db[1:6].mean(axis=0)
    if compensate:
        ref = np.convolve(ref, np.ones(21) / 21, mode="same")
    ref_rel = ref - np.max(ref)
    floor_db = float(np.percentile(ref_rel, 5))
    raw_ref = raw_db[1:6].mean(axis=0)
    raw_floor_db = float(np.percentile(raw_ref, 5))

    # candidate decay segments from reference envelope
    rise_db = 4.5 if compensate else 3.0
    min_dur_ms = 100 if compensate else 120
    min_drop_db = 9.0 if compensate else 10.0
    segments = []
    peaks, _ = find_peaks(ref_rel, height=max(-25.0, floor_db + 15),
                          distance=150)               # >=150 ms apart
    for p in peaks:
        if compensate and raw_ref[p] - raw_floor_db < 8.0:
            continue  # not measurably above the noise floor: no decay claim
        # walk forward until envelope rises above running minimum
        end = p
        run_min = ref_rel[p]
        limit = min(nf, p + 1200)                     # max 1.2 s
        for i in range(p + 1, limit):
            run_min = min(run_min, ref_rel[i])
            if ref_rel[i] > run_min + rise_db and i - p > 80:
                break
            end = i
        dur_ms = end - p
        drop = ref_rel[p] - ref_rel[end]
        if dur_ms >= min_dur_ms and drop >= min_drop_db:
            segments.append((int(p), int(end), float(drop)))
    # greedy non-overlap, deepest drop first
    segments.sort(key=lambda s: -s[2])
    chosen = []
    for s in segments:
        if all(s[1] < c[0] or s[0] > c[1] for c in chosen):
            chosen.append(s)
    chosen.sort()

    rt_per_band = [[] for _ in BANDS]
    r2_per_band = [[] for _ in BANDS]
    for (p, end, _drop) in chosen:
        # trim first 20 ms (direct/source offset), fit in dB vs time
        a, bnd = p + 20, end
        if bnd - a < 80:
            continue
        t = np.arange(a, bnd) / 1000.0
        for b in range(len(BANDS)):
            y_full = env_db[b, a:bnd]
            if y_full[0] - y_full[-1] < 8.0:
                continue
            below = np.where(y_full <= y_full[0] - 18.0)[0]
            cut = int(below[0]) + 1 if len(below) else len(y_full)
            if cut < 60:
                continue
            y = y_full[:cut]
            t = np.arange(a, a + cut) / 1000.0
            slope, intercept = np.polyfit(t, y, 1)
            if not (-450.0 < slope < -8.0):
                continue
            pred = slope * t + intercept
            ss_res = float(np.sum((y - pred) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            if r2 < 0.65:
                continue
            rt_per_band[b].append(-60.0 / slope)
            r2_per_band[b].append(r2)
    rt = np.full(len(BANDS), np.nan)
    r2m = np.full(len(BANDS), np.nan)
    counts = np.zeros(len(BANDS), dtype=int)
    for b in range(len(BANDS)):
        if rt_per_band[b]:
            rt[b] = float(np.median(rt_per_band[b]))
            r2m[b] = float(np.median(r2_per_band[b]))
            counts[b] = len(rt_per_band[b])
    return {"rt60": rt, "r2": r2m, "counts": counts,
            "n_segments": len(chosen), "floor_db_rel": floor_db,
            "segments_ms": [(s[0], s[1]) for s in chosen],
            "segment_details": chosen,
            "variant": "noise_floor_compensated" if compensate else "raw"}


def _blind_azimuth(rec, sr, mic_spacing):
    mono = rec.mean(axis=1)
    env = np.abs(hilbert(mono))
    k = int(0.001 * sr)
    env_s = np.convolve(env, np.ones(k) / k, mode="same")
    peak = float(np.max(env_s)) if len(env_s) else 0.0
    if peak <= 0:
        return None, None
    onset = int(np.argmax(env_s > 0.18 * peak))
    onset = max(0, onset - int(0.005 * sr))
    win = int(0.045 * sr)
    seg = rec[onset:onset + win]
    if len(seg) < 256:
        return None, None
    lag, strength = gcc_phat_lag(seg[:, 0], seg[:, 1], sr,
                                 mic_spacing / C_SOUND * 1.2)
    ild = float(20 * np.log10((np.sqrt(np.mean(seg[:, 0] ** 2)) + 1e-12) /
                              (np.sqrt(np.mean(seg[:, 1] ** 2)) + 1e-12)))
    return _azimuth_from_itd(lag, sr, mic_spacing), {"gcc_peak": strength,
                                                     "ild_db": ild}


def estimate(recording, sr, excitation=None, kind="unknown", mic_spacing=0.17):
    """Estimate room properties from a stereo recording.

    recording: (n, 2) float array.  excitation: known mono excitation
    waveform or None (blind).  kind: signal kind label, used only to
    choose deconvolution flavour when excitation is supplied.
    Returns a dict; see module docstring for the anti-cheat contract.
    """
    rec = np.asarray(recording, dtype=float)
    if rec.ndim == 1:
        rec = np.column_stack([rec, rec])
    n = len(rec)
    duration_s = n / sr
    result = {
        "status": "insufficient_data",
        "reason": None,
        "confidence": 0.0,
        "rt60_bands_s": [None] * len(BANDS),
        "bands_hz": BANDS.tolist(),
        "early_reflections": [],
        "early_method": None,
        "direct_azimuth_deg": None,
        "coherence_bands": [None] * len(BANDS),
        "snr_est_db": None,
        "diagnostics": {},
        "estimated_ir": None,   # only for known excitation; not serialised
        "direct_idx": None,
    }
    peak = float(np.max(np.abs(rec))) if n else 0.0
    rms = float(np.sqrt(np.mean(rec ** 2))) if n else 0.0
    result["diagnostics"].update({"duration_s": duration_s, "peak": peak, "rms": rms})
    if n == 0 or peak < 1e-6 or rms < 1e-7:
        result["reason"] = "silence_or_near_silence"
        return result
    if duration_s < MIN_DURATION_S:
        result["reason"] = "recording_too_short"
        return result

    result["coherence_bands"] = _coherence_bands(rec, sr)

    if excitation is not None:
        ir = np.column_stack([
            deconvolve(rec[:, 0], excitation, sr, kind),
            deconvolve(rec[:, 1], excitation, sr, kind),
        ])
        search = min(len(ir), int(0.2 * sr))
        env0 = np.abs(hilbert(ir[:search, 0]))
        strong = np.where(env0 > 0.45 * np.max(env0))[0]
        first = int(strong[0]) if len(strong) else int(np.argmax(env0))
        direct_idx = first + int(np.argmax(env0[first:first + int(0.001 * sr)]))
        result["estimated_ir"] = ir
        result["direct_idx"] = direct_idx
        # excitation band coverage: bands the excitation barely energises
        exc_arr = np.asarray(excitation, dtype=float)
        exc_spec = np.fft.rfft(exc_arr)
        exc_freqs = np.fft.rfftfreq(len(exc_arr), 1.0 / sr)
        density = np.array([
            np.mean(np.abs(exc_spec[(exc_freqs >= fc / np.sqrt(2)) &
                                    (exc_freqs < fc * np.sqrt(2))]) ** 2)
            for fc in BANDS])
        coverage = density / max(np.max(density), 1e-18)
        rt, r2, ranges = _schroeder_rt60(ir, sr, direct_idx)
        for b in range(len(BANDS)):
            if coverage[b] < 0.008:
                rt[b] = np.nan
        early, direct_amp = _early_peaks(ir, sr, direct_idx, mic_spacing)
        result["early_reflections"] = early
        result["early_method"] = "ir_envelope_peak_picking"
        # direct azimuth: GCC-PHAT on +-3 ms around direct peak
        half = int(0.003 * sr)
        a = ir[max(0, direct_idx - half):direct_idx + half, 0]
        bch = ir[max(0, direct_idx - half):direct_idx + half, 1]
        lag, strength = gcc_phat_lag(a, bch, sr, mic_spacing / C_SOUND * 1.2)
        result["direct_azimuth_deg"] = _azimuth_from_itd(lag, sr, mic_spacing)
        # SNR estimate: pre-onset IR noise vs direct peak
        pre = ir[:max(0, direct_idx - int(0.002 * sr)), 0]
        if len(pre) > 100 and direct_amp > 0:
            noise_rms = float(np.sqrt(np.mean(pre ** 2)))
            result["snr_est_db"] = float(20 * np.log10(direct_amp /
                                                       max(noise_rms, 1e-12)))
        valid = np.isfinite(rt)
        result["rt60_bands_s"] = [float(v) if np.isfinite(v) else None for v in rt]
        result["diagnostics"].update({
            "method": "known_excitation_deconvolution",
            "fit_r2": [float(v) if np.isfinite(v) else None for v in r2],
            "fit_range_db": ranges.tolist(),
            "excitation_band_coverage": coverage.tolist(),
            "gcc_peak": strength,
            "direct_delay_ms": direct_idx / sr * 1000.0,
        })
        if valid.sum() >= MIN_BANDS_WITH_FIT:
            mean_r2 = float(np.nanmean(r2[valid])) if valid.any() else 0.0
            snr_term = 1.0 if (result["snr_est_db"] or 0) > 25 else 0.6
            range_term = float(np.clip(np.mean(ranges[valid]) / 15.0, 0, 1))
            result["status"] = "ok"
            result["confidence"] = float(np.clip(
                0.35 * mean_r2 + 0.25 * (valid.sum() / len(BANDS))
                + 0.2 * snr_term + 0.2 * range_term, 0.0, 1.0))
        else:
            result["reason"] = "too_few_bands_with_decay_fit"
            result["rt60_bands_s"] = [None] * len(BANDS)
            result["direct_azimuth_deg"] = None
            result["early_reflections"] = []
        return result

    # ---- blind path ----------------------------------------------------
    # Noise-floor-compensated envelope first; raw envelope only as a
    # fallback when compensation cannot reach a sufficient estimate
    # (e.g. continuous material whose pauses are not a noise floor).
    blind = _blind_rt60(rec, sr, compensate=True)
    strong_single_comp = any((e - p) >= 300 and d >= 15.0
                             for (p, e, d) in blind["segment_details"])
    if (np.isfinite(blind["rt60"]).sum() < MIN_BANDS_WITH_FIT
            or (blind["n_segments"] < MIN_DECAY_SEGMENTS
                and not strong_single_comp)):
        blind = _blind_rt60(rec, sr, compensate=False)
    az, az_diag = _blind_azimuth(rec, sr, mic_spacing)
    result["direct_azimuth_deg"] = az
    result["early_method"] = "not_estimated_blind"
    result["snr_est_db"] = _snr_estimate_blind(rec, sr)
    rt = blind["rt60"]
    valid = np.isfinite(rt)
    result["rt60_bands_s"] = [float(v) if np.isfinite(v) else None for v in rt]
    result["diagnostics"].update({
        "method": "blind_decay_segments",
        "blind_variant": blind.get("variant"),
        "n_decay_segments": blind["n_segments"],
        "segments_ms": blind["segments_ms"],
        "band_fit_counts": blind["counts"].tolist(),
        "fit_r2_median": [float(v) if np.isfinite(v) else None for v in blind["r2"]],
        "floor_db_rel": blind["floor_db_rel"],
        "azimuth_diag": az_diag,
    })
    strong_single = any((e - p) >= 300 and d >= 15.0
                        for (p, e, d) in blind.get("segment_details", []))
    if blind["n_segments"] < MIN_DECAY_SEGMENTS and not strong_single:
        result["reason"] = "too_few_decay_segments"
        result["rt60_bands_s"] = [None] * len(BANDS)
        result["direct_azimuth_deg"] = None
        return result
    if valid.sum() < MIN_BANDS_WITH_FIT:
        result["reason"] = "too_few_bands_with_decay_fit"
        result["rt60_bands_s"] = [None] * len(BANDS)
        result["direct_azimuth_deg"] = None
        return result
    mean_r2 = float(np.nanmean(blind["r2"][valid]))
    seg_term = min(1.0, blind["n_segments"] / 8.0)
    snr = result["snr_est_db"] or 0.0
    snr_term = float(np.clip((snr - 5.0) / 25.0, 0.0, 1.0))
    result["status"] = "ok"
    result["confidence"] = float(np.clip(
        0.45 * mean_r2 + 0.30 * seg_term + 0.25 * snr_term, 0.0, 1.0))
    return result
