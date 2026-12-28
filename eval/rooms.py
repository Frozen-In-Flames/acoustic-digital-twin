"""Synthetic room generator for the acoustic digital twin evaluation.

Method (stated, not hidden):
  * Rectangular shoebox, image-source method (Allen-Berkley enumeration),
    total reflection order <= MAX_ORDER (4, i.e. >= 3 as required).
  * Frequency-dependent absorption in 7 octave bands, 125 Hz .. 8 kHz.
    Each image contributes one impulse per band with that band's reflection
    gain; the band impulse responses are combined with a partition-of-unity
    octave filter bank (FFT domain), so the summed IR has smoothly
    frequency-dependent reflection gains.  Opposite wall pairs use the
    geometric-mean reflection coefficient per axis (the image enumeration
    gives a reflection count per axis, not per individual wall).
  * A diffuse late tail (hybrid ISM + statistical tail, a standard
    construction) starts after 50 ms: per-band exponentially decaying
    noise whose decay rate is the Sabine RT60 of that band and whose total
    energy targets the diffuse-field reverberant energy
    E_rev = E_direct * 16*pi*r^2 / A  (A = Sabine absorption area),
    minus the energy already present in the image-source part.
    Stereo tail noise is mixed common/independent per band to approximate
    diffuse-field coherence sinc(2*pi*f*d/c).
  * Irregular rooms are approximations, stated per room:
      - "L": ISM of the main sub-rectangle plus a scaled (0.5) ISM of the
        leg sub-rectangle with an extra path delay.
      - "coupled": ISM of the main volume plus a scaled (0.35) ISM of the
        second volume (its own materials, hence its own decay) with an
        extra path delay.
    Sabine values for irregular rooms use total volume / total surface.
  * Ground-truth RT60 is reported two ways: Sabine prediction and
    measured from the generated IR (Schroeder decay regression).
    Evaluation scores against the MEASURED value.

Coordinates: x east, y north, z up, metres.  The stereo pair faces -x
(sources are west of the mics in every room below); azimuth 0 deg = -x
(straight ahead), positive toward +y (listener's left).  Left mic at
+y offset.
Sources are placed in the front hemisphere (|azimuth| < 90 deg) so the
ITD azimuth is identifiable without front/back ambiguity.

This module is generator + ground truth ONLY.  The estimator
(estimator.py) must never import it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

SR = 32000
C_SOUND = 343.0
BANDS = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
MAX_ORDER = 4
MIC_SPACING = 0.17  # metres, stated stereo spacing

# Absorption coefficients per octave band [125..8000] Hz.
# Representative published-style values; they are model inputs, not
# measurements of any specific real product.
MATERIALS = {
    "concrete": [0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.04],
    "brick":    [0.03, 0.03, 0.03, 0.04, 0.05, 0.07, 0.08],
    "glass":    [0.35, 0.25, 0.18, 0.12, 0.07, 0.04, 0.03],
    "drywall":  [0.29, 0.10, 0.05, 0.04, 0.07, 0.09, 0.10],
    "wood":     [0.15, 0.11, 0.10, 0.07, 0.06, 0.07, 0.08],
    "carpet":   [0.02, 0.06, 0.14, 0.37, 0.60, 0.65, 0.70],
    "curtain":  [0.07, 0.31, 0.49, 0.75, 0.70, 0.60, 0.55],
    "foam":     [0.15, 0.35, 0.65, 0.90, 0.95, 0.95, 0.95],
    "tile":     [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03],
    "bookshelf":[0.20, 0.30, 0.40, 0.45, 0.45, 0.40, 0.35],
}
for _m, _a in MATERIALS.items():
    assert len(_a) == len(BANDS) and all(0.0 <= v <= 1.0 for v in _a), _m


@dataclass
class Room:
    name: str
    dims: tuple            # (Lx, Ly, Lz) main volume, metres
    surfaces: tuple        # materials [x0, x1, y0, y1, z0(floor), z1(ceil)]
    source: tuple          # (x, y, z)
    mic: tuple             # stereo pair centre (x, y, z)
    split: str = "train"   # "train" | "heldout"
    shape: str = "shoebox" # "shoebox" | "L" | "coupled"
    # irregular-room approximation parameters
    extra_dims: tuple | None = None      # second sub-volume dims
    extra_surfaces: tuple | None = None  # its materials
    extra_gain: float = 0.0
    extra_delay_s: float = 0.0
    note: str = ""

    @property
    def volume(self) -> float:
        v = float(np.prod(self.dims))
        if self.extra_dims is not None:
            v += float(np.prod(self.extra_dims))
        return v

    def surface_areas(self, dims=None):
        lx, ly, lz = dims or self.dims
        return np.array([ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly])

    def absorption_area(self) -> np.ndarray:
        """Sabine absorption area A(f) = sum_i S_i * alpha_i(f), per band."""
        a = np.zeros(len(BANDS))
        areas = self.surface_areas()
        for area, mat in zip(areas, self.surfaces):
            a += area * np.array(MATERIALS[mat])
        if self.extra_dims is not None:
            areas = self.surface_areas(self.extra_dims)
            for area, mat in zip(areas, self.extra_surfaces):
                a += area * np.array(MATERIALS[mat])
        return a

    def sabine_rt60(self) -> np.ndarray:
        """Sabine RT60 per band: 0.161 * V / A.  No air-absorption term."""
        return 0.161 * self.volume / np.maximum(self.absorption_area(), 1e-9)


def _axis_images(length, s, max_order):
    """Image positions along one axis: list of (position, reflection_count)."""
    out = []
    for ell in range(-max_order, max_order + 1):
        out.append((2 * ell * length + s, abs(2 * ell)))
        out.append((2 * ell * length - s, abs(2 * ell - 1)))
    # de-duplicate identical positions keeping the smaller count
    best = {}
    for pos, cnt in out:
        if pos not in best or cnt < best[pos]:
            best[pos] = cnt
    return [(p, c) for p, c in best.items() if c <= max_order]


def _images(dims, surfaces, source, mic_pos, max_order=MAX_ORDER):
    """All images with total order <= max_order.

    Returns list of dicts: pos (image source xyz), order, dist to mic,
    delay s, band gains (reflection part only, before 1/d), azimuth deg
    of the image as seen from the mic centre reference passed in `mic_pos`
    is the actual receiving mic; azimuth uses that mic position.
    """
    # per-axis geometric-mean reflection coefficient per band
    beta = []
    for axis, (m0, m1) in enumerate([(surfaces[0], surfaces[1]),
                                     (surfaces[2], surfaces[3]),
                                     (surfaces[4], surfaces[5])]):
        a0 = np.array(MATERIALS[m0]); a1 = np.array(MATERIALS[m1])
        beta.append(np.sqrt(np.maximum(1 - a0, 0) * np.maximum(1 - a1, 0)))
    per_axis = [_axis_images(dims[i], source[i], max_order) for i in range(3)]
    mic = np.array(mic_pos, dtype=float)
    images = []
    for px, cx in per_axis[0]:
        for py, cy in per_axis[1]:
            for pz, cz in per_axis[2]:
                order = cx + cy + cz
                if order > max_order:
                    continue
                pos = np.array([px, py, pz])
                d = float(np.linalg.norm(pos - mic))
                if d < 1e-6:
                    continue
                gains = (beta[0] ** cx) * (beta[1] ** cy) * (beta[2] ** cz)
                images.append({
                    "pos": pos, "order": order, "dist": d,
                    "delay_s": d / C_SOUND, "band_gains": gains,
                    "azimuth_deg": float(np.degrees(np.arctan2(pos[1] - mic[1],
                                                                -(pos[0] - mic[0])))),
                })
    images.sort(key=lambda im: im["delay_s"])
    return images


def _band_weights(n_fft, sr=SR):
    """Partition-of-unity octave weights, shape (n_bands, n_rfft_bins)."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    logf = np.log2(np.maximum(freqs, 1.0))
    centres = np.log2(BANDS)
    d = np.clip(np.abs(logf[None, :] - centres[:, None]) / 0.75, 0.0, 1.0)
    w = 0.5 + 0.5 * np.cos(np.pi * d)
    # extend edge bands flat to DC / Nyquist so weights sum to 1 everywhere
    w[0, freqs < BANDS[0]] = 1.0
    w[-1, freqs > BANDS[-1]] = 1.0
    total = w.sum(axis=0)
    total[total == 0] = 1.0
    return w / total[None, :]


def _frac_impulse(ir, delay_s, amp, sr=SR, taps=16):
    """Add a fractional-delay impulse (windowed sinc) into ir in place."""
    centre = delay_s * sr
    start = int(np.floor(centre)) - taps // 2
    idx = np.arange(start, start + taps)
    valid = (idx >= 0) & (idx < len(ir))
    if not np.any(valid):
        return
    idx = idx[valid]
    x = idx - centre
    kernel = np.sinc(x) * np.hanning(taps)[valid] if False else np.sinc(x)
    # mild window to limit ringing, renormalised to preserve DC gain
    win = 0.5 + 0.5 * np.cos(np.pi * np.clip(x / (taps / 2), -1, 1))
    kernel = kernel * win
    s = kernel.sum()
    if abs(s) > 1e-12:
        kernel = kernel / s
    ir[idx] += amp * kernel


def _ism_band_irs(dims, surfaces, source, mic_pos, n, gain_scale=1.0,
                  delay_offset_s=0.0, max_order=MAX_ORDER):
    """Per-band IRs (n_bands, n) from image sources only (no diffuse tail)."""
    band_irs = np.zeros((len(BANDS), n))
    for im in _images(dims, surfaces, source, mic_pos, max_order):
        delay = im["delay_s"] + delay_offset_s
        if delay * SR >= n:
            continue
        for b in range(len(BANDS)):
            _frac_impulse(band_irs[b], delay,
                          gain_scale * im["band_gains"][b] / im["dist"])
    return band_irs


def _combine_bands(band_irs):
    """Sum per-band IRs through the partition-of-unity octave filter bank."""
    n = band_irs.shape[1]
    weights = _band_weights(n)
    spec = np.zeros(n // 2 + 1, dtype=complex)
    for b in range(len(BANDS)):
        spec += weights[b] * np.fft.rfft(band_irs[b])
    return np.fft.irfft(spec, n)


def _diffuse_tail(room, mic_positions, early_band_irs, direct_dist, n, rng):
    """Per-mic diffuse tail waveforms (list of arrays), hybrid-ISM style.

    early_band_irs: list (per mic) of (n_bands, n) image-source band IRs,
    used only to avoid double-counting reverberant energy.
    """
    rt = room.sabine_rt60()
    absorb = room.absorption_area()
    t = np.arange(n) / SR
    onset, ramp = 0.050, 0.020
    gate = np.clip((t - onset) / ramp, 0.0, 1.0)
    weights = _band_weights(n)
    tails = []
    # common (shared) noise per band for stereo coherence
    common = [rng.standard_normal(n) for _ in BANDS]
    indep = [[rng.standard_normal(n) for _ in BANDS] for _ in mic_positions]
    for m in range(len(mic_positions)):
        spec = np.zeros(n // 2 + 1, dtype=complex)
        for b in range(len(BANDS)):
            # target reverberant energy in this band (diffuse field);
            # direct-impulse energy in this band is the broadband direct
            # energy times the band's Parseval fraction of a flat spectrum
            frac_b = float(2.0 * np.sum(weights[b] ** 2) / n)
            e_direct = (1.0 / direct_dist) ** 2 * frac_b
            e_rev = e_direct * 16.0 * np.pi * direct_dist ** 2 / max(absorb[b], 1e-9)
            e_early = frac_b * max(float(np.sum(early_band_irs[m][b] ** 2)) - (1.0 / direct_dist) ** 2, 0.0)
            e_tail = max(0.15 * e_rev, e_rev - max(e_early, 0.0))
            rho = float(np.sinc(2.0 * BANDS[b] * MIC_SPACING / C_SOUND))
            rho = np.clip(rho, -0.95, 0.95)
            noise = (np.sqrt(abs(rho)) * np.sign(rho if rho != 0 else 1.0) * common[b]
                     + np.sqrt(1.0 - abs(rho)) * indep[m][b])
            envelope = np.exp(-6.9078 * t / max(rt[b], 0.05)) * gate
            band_wave = np.fft.irfft(weights[b] * np.fft.rfft(noise * envelope), n)
            energy = float(np.sum(band_wave ** 2))
            if energy > 0:
                band_wave *= np.sqrt(e_tail / energy)
            spec += np.fft.rfft(band_wave)
        tails.append(np.fft.irfft(spec, n))
    return tails


def measured_rt60_from_ir(ir, sr=SR):
    """Schroeder-decay RT60 per band measured from a generated IR.

    Regression over the contiguous decay segment from -5 dB down to
    -35 dB when reached, else down to 6 dB above the end-of-IR plateau
    (T20/T10-style extrapolation; plateau comes from adjacent-band
    leakage / truncation).  Contiguity matters: including the plateau
    points beyond the decay would flatten the slope absurdly.
    Returns (rt60 array, fit_range_db array).
    """
    n = len(ir)
    weights = _band_weights(n, sr)
    spec = np.fft.rfft(ir)
    rt = np.full(len(BANDS), np.nan)
    ranges = np.zeros(len(BANDS))
    # first strong arrival (direct), generic peak search, no GT used
    search = min(n, int(0.2 * sr))
    env = np.abs(ir[:search])
    strong = np.where(env > 0.45 * np.max(env))[0]
    start0 = int(strong[0]) if len(strong) else 0
    for b in range(len(BANDS)):
        band = np.fft.irfft(weights[b] * spec, n)
        energy = band ** 2
        schroeder = np.cumsum(energy[::-1])[::-1]
        if schroeder[start0] <= 0:
            continue
        db = 10.0 * np.log10(np.maximum(schroeder / schroeder[start0], 1e-12))
        plateau = float(db[int(0.95 * n)])
        lo = -35.0 if plateau < -41.0 else max(-30.0, plateau + 6.0)
        if lo > -15.0:
            lo = -15.0
        below5 = np.where(db[start0:] <= -5.0)[0]
        if len(below5) == 0:
            continue
        i0 = start0 + int(below5[0])
        below_lo = np.where(db[i0:] <= lo)[0]
        i1 = i0 + int(below_lo[0]) if len(below_lo) else n - 1
        if i1 - i0 < int(0.02 * sr):
            continue
        t = np.arange(i0, i1 + 1) / sr
        slope, _ = np.polyfit(t, db[i0:i1 + 1], 1)
        if slope < -3.0:
            rt[b] = -60.0 / slope
            ranges[b] = float(db[i0] - db[i1])
    return rt, ranges


@dataclass
class RoomIR:
    room: Room
    ir_stereo: np.ndarray          # (n, 2) left, right
    sr: int
    ground_truth: dict = field(default_factory=dict)


def generate_room_ir(room: Room, seed: int = 0, ir_duration_s: float = 2.5) -> RoomIR:
    """Generate stereo RIR + ground truth for one room. Deterministic in seed."""
    rng = np.random.default_rng(seed)
    n = int(ir_duration_s * SR)
    mic = np.array(room.mic, dtype=float)
    mic_positions = [mic + np.array([0, MIC_SPACING / 2, 0]),
                     mic - np.array([0, MIC_SPACING / 2, 0])]
    src = np.array(room.source, dtype=float)
    direct_dist = float(np.linalg.norm(src - mic))

    early_band_irs, irs = [], []
    for mp in mic_positions:
        band_irs = _ism_band_irs(room.dims, room.surfaces, room.source, mp, n)
        if room.extra_dims is not None:
            # secondary volume: same relative source/mic clamped inside it
            es = tuple(np.clip(src[i], 0.3, room.extra_dims[i] - 0.3) for i in range(3))
            em = tuple(np.clip(mp[i], 0.3, room.extra_dims[i] - 0.3) for i in range(3))
            band_irs = band_irs + _ism_band_irs(
                room.extra_dims, room.extra_surfaces, es, em, n,
                gain_scale=room.extra_gain, delay_offset_s=room.extra_delay_s)
        early_band_irs.append(band_irs)
        irs.append(_combine_bands(band_irs))

    tails = _diffuse_tail(room, mic_positions, early_band_irs, direct_dist, n, rng)
    ir_stereo = np.column_stack([irs[0] + tails[0], irs[1] + tails[1]])

    # ---- ground truth -------------------------------------------------
    images = _images(room.dims, room.surfaces, room.source, mic)
    direct = min(images, key=lambda im: im["order"])
    early = []
    for im in images:
        if im["order"] == 0:
            continue
        rel_delay_ms = (im["delay_s"] - direct["delay_s"]) * 1000.0
        if im["order"] <= 2 and rel_delay_ms <= 80.0:
            gain_rel = (im["band_gains"][3] / im["dist"]) / (1.0 / direct["dist"])
            early.append({
                "delay_ms": float(rel_delay_ms),
                "abs_delay_ms": float(im["delay_s"] * 1000.0),
                "gain_db_rel_direct": float(20 * np.log10(max(gain_rel, 1e-9))),
                "azimuth_deg": im["azimuth_deg"],
                "order": int(im["order"]),
            })
    early.sort(key=lambda e: e["delay_ms"])
    measured, fit_ranges = measured_rt60_from_ir(ir_stereo[:, 0])
    gt = {
        "room": room.name, "shape": room.shape, "split": room.split,
        "dims_m": list(room.dims), "volume_m3": room.volume,
        "surfaces": list(room.surfaces),
        "source": list(room.source), "mic_centre": list(room.mic),
        "mic_spacing_m": MIC_SPACING,
        "direct_delay_ms": float(direct["delay_s"] * 1000.0),
        "direct_dist_m": direct_dist,
        "direct_azimuth_deg": float(np.degrees(np.arctan2(src[1] - mic[1],
                                                           -(src[0] - mic[0])))),
        "early_reflections": early,
        "rt60_sabine_s": room.sabine_rt60().tolist(),
        "rt60_measured_s": measured.tolist(),
        "rt60_fit_range_db": fit_ranges.tolist(),
        "bands_hz": BANDS.tolist(),
        "ism_max_order": MAX_ORDER,
        "note": room.note,
    }
    return RoomIR(room=room, ir_stereo=ir_stereo, sr=SR, ground_truth=gt)


def default_rooms():
    """14 rooms: 7 train / 7 held-out, incl. L-shaped and coupled."""
    R = Room
    return [
        # ---- train ----
        R("studio_foam", (4.0, 3.0, 2.6),
          ("foam", "foam", "foam", "curtain", "carpet", "foam"),
          (1.0, 1.8, 1.4), (3.0, 1.4, 1.3), "train"),
        R("bedroom", (4.5, 3.5, 2.7),
          ("drywall", "drywall", "drywall", "curtain", "carpet", "drywall"),
          (1.2, 2.4, 1.5), (3.4, 1.6, 1.3), "train"),
        R("living_room", (6.0, 4.5, 2.8),
          ("drywall", "glass", "bookshelf", "drywall", "wood", "drywall"),
          (1.5, 3.2, 1.5), (4.6, 2.0, 1.3), "train"),
        R("bathroom_tile", (2.5, 2.0, 2.4),
          ("tile", "tile", "tile", "glass", "tile", "drywall"),
          (0.6, 1.3, 1.5), (1.9, 0.9, 1.4), "train"),
        R("wood_cabin", (5.0, 4.0, 2.6),
          ("wood", "wood", "wood", "wood", "wood", "wood"),
          (1.2, 2.8, 1.4), (3.8, 1.8, 1.3), "train"),
        R("classroom", (9.0, 6.0, 3.2),
          ("drywall", "glass", "drywall", "bookshelf", "carpet", "drywall"),
          (2.0, 4.2, 1.6), (6.5, 2.8, 1.4), "train"),
        R("l_apartment", (6.0, 4.0, 2.7),
          ("drywall", "drywall", "drywall", "curtain", "wood", "drywall"),
          (1.4, 2.8, 1.5), (4.8, 1.8, 1.3), "train", shape="L",
          extra_dims=(3.0, 2.5, 2.7),
          extra_surfaces=("drywall", "drywall", "drywall", "drywall", "carpet", "drywall"),
          extra_gain=0.5, extra_delay_s=0.012,
          note="L-shape approximated as main rectangle + scaled leg ISM."),
        # ---- held out ----
        R("concrete_hall", (12.0, 8.0, 4.0),
          ("concrete", "concrete", "brick", "concrete", "wood", "drywall"),
          (3.0, 5.5, 1.7), (8.5, 3.8, 1.5), "heldout"),
        R("glass_office", (5.5, 4.0, 2.8),
          ("glass", "glass", "drywall", "glass", "carpet", "drywall"),
          (1.4, 2.9, 1.5), (4.2, 1.9, 1.3), "heldout"),
        R("curtain_theatre", (10.0, 7.0, 4.5),
          ("curtain", "curtain", "curtain", "brick", "wood", "drywall"),
          (2.5, 5.0, 1.8), (7.5, 3.4, 1.5), "heldout"),
        R("brick_loft", (8.0, 5.0, 3.4),
          ("brick", "brick", "brick", "glass", "wood", "drywall"),
          (2.0, 3.6, 1.6), (6.0, 2.4, 1.4), "heldout"),
        R("small_booth", (2.0, 1.8, 2.4),
          ("foam", "foam", "foam", "foam", "carpet", "foam"),
          (0.5, 1.15, 1.4), (1.5, 0.85, 1.3), "heldout"),
        R("corridor", (10.0, 2.0, 2.6),
          ("drywall", "drywall", "drywall", "drywall", "tile", "drywall"),
          (1.5, 1.3, 1.5), (7.0, 0.9, 1.4), "heldout"),
        R("coupled_hall", (8.0, 6.0, 3.5),
          ("drywall", "brick", "drywall", "bookshelf", "wood", "drywall"),
          (2.0, 4.2, 1.6), (6.0, 2.8, 1.4), "heldout", shape="coupled",
          extra_dims=(6.0, 5.0, 3.5),
          extra_surfaces=("concrete", "concrete", "brick", "concrete", "concrete", "concrete"),
          extra_gain=0.35, extra_delay_s=0.020,
          note="Coupled volume approximated as scaled second-volume ISM."),
    ]
