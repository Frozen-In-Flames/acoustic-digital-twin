/* Acoustic Digital Twin — pure model logic (no DOM, no Web Audio).
 * Hybrid room model: sparse early reflections (image-source, shoebox room)
 * + frequency-dependent late reverberation (octave-band RT60).
 * Estimation: Schroeder energy-decay regression for impulse/sweep IRs;
 * blind decay-segment regression for ordinary recordings.
 * Everything here is unit-tested with `node --test`.
 */

export const SPEED_OF_SOUND = 343; // m/s, ~20 C dry air
export const BANDS_HZ = [125, 250, 500, 1000, 2000, 4000, 8000];

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const dbToGain = (db) => Math.pow(10, db / 20);
export const gainToDb = (g) => 20 * Math.log10(Math.max(g, 1e-12));

/** Deterministic RNG so synthesized IRs and tests are reproducible. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---------------- Room geometry: direct path + image-source reflections ----
 * Coordinates: x east (0..width), y south (0..depth), z up (0..height), metres.
 * Listener faces north (-y). Azimuth 0 = ahead, + = to the right.
 */
export function azimuthPan(from, listener) {
  const dx = from.x - listener.x;
  const dy = from.y - listener.y;
  const azimuth = Math.atan2(dx, -dy); // 0 ahead (north), + right
  return { azimuth, pan: clamp(Math.sin(azimuth), -1, 1) };
}

export function directPath(source, listener) {
  const d = Math.hypot(source.x - listener.x, source.y - listener.y, source.z - listener.z);
  const { azimuth, pan } = azimuthPan(source, listener);
  return {
    kind: "direct", wall: null, order: 0,
    distance: d, delaySec: d / SPEED_OF_SOUND,
    gain: 1 / Math.max(d, 0.25), azimuth, pan,
  };
}

const WALLS = [
  { name: "west", axis: "x", at: (r) => 0 },
  { name: "east", axis: "x", at: (r) => r.width },
  { name: "north", axis: "y", at: (r) => 0 },
  { name: "south", axis: "y", at: (r) => r.depth },
  { name: "floor", axis: "z", at: () => 0 },
  { name: "ceiling", axis: "z", at: (r) => r.height },
];

function reflectPoint(p, wall, room) {
  const q = { ...p };
  q[wall.axis] = 2 * wall.at(room) - p[wall.axis];
  return q;
}

/**
 * Image-source early reflections, order 1 (6 walls) + order 2 (wall pairs,
 * skipping same-wall and opposite-wall duplicates that collapse to order 0/1
 * translations are kept only when they are genuine two-bounce paths).
 * Gain: (1-absorption)^order / distance, 1 m reference. This is a shoebox
 * approximation: no diffraction, no furniture, specular only. Labeled as such.
 */
export function imageSourceReflections(room, source, listener, absorption, maxOrder = 2) {
  const beta = clamp(1 - absorption, 0.02, 0.98); // pressure reflection coeff approx
  const out = [];
  const seen = new Set();
  const push = (img, order, wallName) => {
    const key = `${img.x.toFixed(3)},${img.y.toFixed(3)},${img.z.toFixed(3)}`;
    if (seen.has(key)) return;
    seen.add(key);
    const d = Math.hypot(img.x - listener.x, img.y - listener.y, img.z - listener.z);
    const { azimuth, pan } = azimuthPan(img, listener);
    out.push({
      kind: "reflection", wall: wallName, order,
      image: img, distance: d, delaySec: d / SPEED_OF_SOUND,
      gain: Math.pow(beta, order) / Math.max(d, 0.25),
      azimuth, pan,
      // HF loss grows with distance and bounces (air + surface); used as a
      // one-pole/biquad lowpass corner in the live graph and IR synthesis.
      lowpassHz: clamp(16000 * Math.exp(-d * 0.045) * Math.pow(0.82, order), 900, 16000),
    });
  };
  for (const w of WALLS) push(reflectPoint(source, w, room), 1, w.name);
  if (maxOrder >= 2) {
    for (const a of WALLS) {
      for (const b of WALLS) {
        if (a === b || a.axis === b.axis) continue; // same/opposite axis pairs excluded
        push(reflectPoint(reflectPoint(source, a, room), b, room), 2, `${a.name}+${b.name}`);
      }
    }
  }
  out.sort((p, q) => p.delaySec - q.delaySec);
  return out;
}

/** Specular reflection point on a vertical wall, for drawing the path. */
export function reflectionPointOnWall(room, source, listener, wallName) {
  const wall = WALLS.find((w) => w.name === wallName);
  if (!wall || wall.axis === "z") return null;
  const img = reflectPoint(source, wall, room);
  const c = wall.at(room);
  const t = (c - img[wall.axis]) / (listener[wall.axis] - img[wall.axis]);
  if (!isFinite(t) || t < 0 || t > 1) return null;
  return {
    x: img.x + t * (listener.x - img.x),
    y: img.y + t * (listener.y - img.y),
  };
}

/* ---------------- RT60 model (Sabine, band-dependent absorption) --------- */
// Typical surfaces absorb more at HF; scale the broadband coefficient per band.
const BAND_ABSORPTION_FACTOR = [0.55, 0.72, 0.88, 1.0, 1.12, 1.22, 1.3];

export function sabineRT60Bands(room, absorption) {
  const V = room.width * room.depth * room.height;
  const S = 2 * (room.width * room.depth + room.width * room.height + room.depth * room.height);
  return BANDS_HZ.map((hz, i) => {
    const alpha = clamp(absorption * BAND_ABSORPTION_FACTOR[i], 0.02, 0.97);
    const rt = (0.161 * V) / (S * alpha);
    return { hz, rt60: clamp(rt, 0.08, 12) };
  });
}

export function broadbandRT60(bands) {
  // Mid-band (500 Hz, 1 kHz) average is the conventional single number.
  const mid = bands.filter((b) => b.hz === 500 || b.hz === 1000);
  return mid.reduce((s, b) => s + b.rt60, 0) / Math.max(mid.length, 1);
}

/* ---------------- Biquad helpers (RBJ), pure sample processing ------------ */
export function biquadBandpass(freq, q, sampleRate) {
  const w0 = (2 * Math.PI * freq) / sampleRate;
  const alpha = Math.sin(w0) / (2 * q);
  const cos = Math.cos(w0);
  const a0 = 1 + alpha;
  return {
    b0: alpha / a0, b1: 0, b2: -alpha / a0,
    a1: (-2 * cos) / a0, a2: (1 - alpha) / a0,
  };
}

export function applyBiquad(signal, c) {
  const out = new Float32Array(signal.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let n = 0; n < signal.length; n++) {
    const x = signal[n];
    const y = c.b0 * x + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2;
    out[n] = y; x2 = x1; x1 = x; y2 = y1; y1 = y;
  }
  return out;
}

/** Octave band filter: two cascaded bandpass sections (Q ~ sqrt(2)). */
export function bandFilter(signal, hz, sampleRate) {
  const c = biquadBandpass(hz, Math.SQRT2, sampleRate);
  return applyBiquad(applyBiquad(signal, c), c);
}

/* ---------------- Impulse-response synthesis ------------------------------ */
/**
 * Stereo IR: direct + early impulses (constant-power pan, short smoothing
 * kernel standing in for surface HF loss) + late field made of decorrelated
 * octave-band noise, each band decaying at its own RT60, with a short
 * build-up ramp so the late field does not start as a click.
 */
export function synthesizeIR({
  sampleRate = 48000, durationSec = null, direct = null, reflections = [],
  rt60Bands, lateGain = 0.5, earlyGain = 1, seed = 1234,
}) {
  const maxRT = Math.max(...rt60Bands.map((b) => b.rt60));
  const dur = durationSec ?? clamp(maxRT * 1.15 + 0.1, 0.35, 6);
  const N = Math.floor(dur * sampleRate);
  const left = new Float32Array(N);
  const right = new Float32Array(N);
  const rng = mulberry32(seed);

  const addImpulse = (delaySec, gain, pan, lowpassHz) => {
    const at = Math.round(delaySec * sampleRate);
    if (at >= N) return;
    const gl = gain * Math.cos(((pan + 1) * Math.PI) / 4);
    const gr = gain * Math.sin(((pan + 1) * Math.PI) / 4);
    // Smoothing kernel width grows as the corner frequency falls.
    const width = lowpassHz ? clamp(Math.round(sampleRate / lowpassHz / 2), 1, 24) : 1;
    let norm = 0;
    const taps = [];
    for (let k = 0; k < width; k++) { const w = Math.exp(-k / (width / 2)); taps.push(w); norm += w; }
    for (let k = 0; k < width && at + k < N; k++) {
      left[at + k] += (gl * taps[k]) / norm;
      right[at + k] += (gr * taps[k]) / norm;
    }
  };

  if (direct) addImpulse(direct.delaySec, direct.gain, direct.pan, 18000);
  for (const r of reflections) addImpulse(r.delaySec, r.gain * earlyGain, r.pan, r.lowpassHz);

  // Late field. Onset after the direct arrival, 25 ms build-up.
  const onset = direct ? direct.delaySec : 0.01;
  const bandWeights = [0.8, 0.95, 1, 1, 0.95, 0.85, 0.7];
  for (const [ch, out] of [[0, left], [1, right]]) {
    const chRng = mulberry32(seed + 7919 * (ch + 1));
    for (let bi = 0; bi < rt60Bands.length; bi++) {
      const { hz, rt60 } = rt60Bands[bi];
      const noise = new Float32Array(N);
      for (let n = 0; n < N; n++) noise[n] = chRng() * 2 - 1;
      const filtered = bandFilter(noise, hz, sampleRate);
      // Normalize band energy over its first 50 ms so bands start comparable.
      const refN = Math.min(N, Math.floor(0.05 * sampleRate));
      let e = 0;
      for (let n = 0; n < refN; n++) e += filtered[n] * filtered[n];
      const norm = Math.sqrt(e / Math.max(refN, 1)) || 1;
      const decay = 6.908 / rt60; // -60 dB at t = RT60
      for (let n = 0; n < N; n++) {
        const t = n / sampleRate - onset;
        if (t < 0) continue;
        const ramp = Math.min(1, t / 0.025);
        out[n] += (filtered[n] / norm) * bandWeights[bi] * lateGain * 0.16 *
          ramp * Math.exp(-decay * t);
      }
    }
  }
  void rng;
  return { left, right, sampleRate, durationSec: dur };
}

/* ---------------- FFT, convolution, sweep --------------------------------- */
export function fft(re, im, invert = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((2 * Math.PI) / len) * (invert ? 1 : -1);
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cwr = 1, cwi = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k], ui = im[i + k];
        const vr = re[i + k + len / 2] * cwr - im[i + k + len / 2] * cwi;
        const vi = re[i + k + len / 2] * cwi + im[i + k + len / 2] * cwr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
        const nwr = cwr * wr - cwi * wi;
        cwi = cwr * wi + cwi * wr; cwr = nwr;
      }
    }
  }
  if (invert) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

const nextPow2 = (n) => 1 << Math.ceil(Math.log2(Math.max(n, 2)));

export function convolve(a, b) {
  const n = nextPow2(a.length + b.length - 1);
  const ar = new Float64Array(n), ai = new Float64Array(n);
  const br = new Float64Array(n), bi = new Float64Array(n);
  ar.set(a); br.set(b);
  fft(ar, ai); fft(br, bi);
  for (let i = 0; i < n; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    ai[i] = ar[i] * bi[i] + ai[i] * br[i];
    ar[i] = r;
  }
  fft(ar, ai, true);
  return Float32Array.from(ar.subarray(0, a.length + b.length - 1));
}

export function exponentialSweep(sampleRate, durationSec = 2, f1 = 40, f2 = 16000) {
  const N = Math.floor(sampleRate * durationSec);
  const out = new Float32Array(N);
  const K = (durationSec * 2 * Math.PI * f1) / Math.log(f2 / f1);
  const L = durationSec / Math.log(f2 / f1);
  const fade = Math.floor(0.01 * sampleRate);
  for (let n = 0; n < N; n++) {
    const t = n / sampleRate;
    out[n] = Math.sin(K * (Math.exp(t / L) - 1));
    if (n < fade) out[n] *= n / fade;
    if (n > N - fade) out[n] *= (N - n) / fade;
  }
  return out;
}

/** Regularized spectral-division deconvolution: recording / sweep -> IR. */
export function deconvolveSweep(recording, sweep, maxIrSec = 3, sampleRate = 48000) {
  const n = nextPow2(recording.length + sweep.length);
  const yr = new Float64Array(n), yi = new Float64Array(n);
  const xr = new Float64Array(n), xi = new Float64Array(n);
  yr.set(recording); xr.set(sweep);
  fft(yr, yi); fft(xr, xi);
  let maxPow = 0;
  for (let i = 0; i < n; i++) maxPow = Math.max(maxPow, xr[i] * xr[i] + xi[i] * xi[i]);
  const reg = maxPow * 1e-5;
  for (let i = 0; i < n; i++) {
    const denom = xr[i] * xr[i] + xi[i] * xi[i] + reg;
    const r = (yr[i] * xr[i] + yi[i] * xi[i]) / denom;
    yi[i] = (yi[i] * xr[i] - yr[i] * xi[i]) / denom;
    yr[i] = r;
  }
  fft(yr, yi, true);
  // The direct arrival sits near t=0; keep from the peak's neighbourhood.
  let peak = 0, peakAt = 0;
  const search = Math.min(n, Math.floor(sampleRate * (maxIrSec + 1)));
  for (let i = 0; i < search; i++) if (Math.abs(yr[i]) > peak) { peak = Math.abs(yr[i]); peakAt = i; }
  const start = Math.max(0, peakAt - Math.floor(0.002 * sampleRate));
  const len = Math.min(Math.floor(maxIrSec * sampleRate), n - start);
  return Float32Array.from(yr.subarray(start, start + len));
}

/* ---------------- Decay estimation ---------------------------------------- */
/** Schroeder backward-integrated energy decay curve, in dB (0 at start). */
export function schroederDecayDb(signal) {
  const n = signal.length;
  const energy = new Float64Array(n + 1);
  for (let i = n - 1; i >= 0; i--) energy[i] = energy[i + 1] + signal[i] * signal[i];
  const total = energy[0] || 1e-20;
  const db = new Float32Array(n);
  for (let i = 0; i < n; i++) db[i] = 10 * Math.log10(Math.max(energy[i] / total, 1e-12));
  return db;
}

export function linearFit(xs, ys) {
  const n = xs.length;
  if (n < 2) return { slope: 0, intercept: 0, r2: 0 };
  let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; syy += ys[i] * ys[i];
  }
  const denom = n * sxx - sx * sx;
  if (Math.abs(denom) < 1e-18) return { slope: 0, intercept: sy / n, r2: 0 };
  const slope = (n * sxy - sx * sy) / denom;
  const intercept = (sy - slope * sx) / n;
  const ssTot = syy - (sy * sy) / n;
  let ssRes = 0;
  for (let i = 0; i < n; i++) { const r = ys[i] - (slope * xs[i] + intercept); ssRes += r * r; }
  return { slope, intercept, r2: ssTot > 0 ? clamp(1 - ssRes / ssTot, 0, 1) : 0 };
}

/**
 * Fit RT60 from a decay curve in dB: T30 (-5..-35 dB) when the curve reaches
 * it, else T20 (-5..-25), else the deepest available range >= 12 dB.
 * Returns null when there is not enough decay to fit honestly.
 */
export function fitRT60FromDecayDb(db, sampleRate) {
  const findAt = (level) => {
    for (let i = 0; i < db.length; i++) if (db[i] <= level) return i;
    return -1;
  };
  const i5 = findAt(-5);
  if (i5 < 0) return null;
  let lo = -35, method = "T30";
  let iLo = findAt(lo);
  if (iLo < 0) { lo = -25; method = "T20"; iLo = findAt(lo); }
  if (iLo < 0) {
    const deepest = db[db.length - 1];
    if (deepest > -17) return null; // < 12 dB of usable decay
    lo = Math.max(deepest + 2, -30); method = "partial";
    iLo = findAt(lo);
    if (iLo < 0) return null;
  }
  const step = Math.max(1, Math.floor((iLo - i5) / 400));
  const xs = [], ys = [];
  for (let i = i5; i <= iLo; i += step) { xs.push(i / sampleRate); ys.push(db[i]); }
  const fit = linearFit(xs, ys);
  if (fit.slope >= -2) return null; // would imply RT60 > 30 s: not a room decay
  return {
    rt60: clamp(-60 / fit.slope, 0.05, 15),
    r2: fit.r2, method, rangeDb: -5 - lo,
    slopeDbPerSec: fit.slope,
  };
}

function signalStats(signal) {
  let peak = 0, sumSq = 0;
  for (const v of signal) { peak = Math.max(peak, Math.abs(v)); sumSq += v * v; }
  const rms = Math.sqrt(sumSq / Math.max(signal.length, 1));
  // Noise floor estimate: RMS of the quietest 10% of 50 ms windows.
  const win = Math.max(64, Math.floor(signal.length / 40));
  const levels = [];
  for (let s = 0; s + win <= signal.length; s += win) {
    let e = 0;
    for (let i = s; i < s + win; i++) e += signal[i] * signal[i];
    levels.push(Math.sqrt(e / win));
  }
  levels.sort((a, b) => a - b);
  const floor = levels.length ? levels[Math.floor(levels.length * 0.1)] : 0;
  return { peak, rms, floor, crestDb: gainToDb(peak / Math.max(rms, 1e-12)) };
}

/**
 * Estimate band RT60s from an impulse response (measured, deconvolved, or
 * synthesized). Confidence from decay-fit R^2, dynamic range above the
 * estimated noise floor, and band coverage.
 */
export function estimateFromIR(signal, sampleRate) {
  const stats = signalStats(signal);
  const durationSec = signal.length / sampleRate;
  if (stats.peak < 1e-4 || durationSec < 0.15) {
    return { sufficient: false, confidence: 0, reason: "Signal is silent or too short to contain a decay.", bands: [], stats };
  }
  // Trim to the direct arrival so leading silence does not flatten the curve.
  let start = 0;
  while (start < signal.length && Math.abs(signal[start]) < stats.peak * 0.05) start++;
  const trimmed = signal.subarray(Math.max(0, start - Math.floor(0.001 * sampleRate)));

  const bands = [];
  for (const hz of BANDS_HZ) {
    const filtered = bandFilter(trimmed, hz, sampleRate);
    const fit = fitRT60FromDecayDb(schroederDecayDb(filtered), sampleRate);
    bands.push({ hz, rt60: fit ? fit.rt60 : null, r2: fit ? fit.r2 : 0, method: fit ? fit.method : null });
  }
  const ok = bands.filter((b) => b.rt60 !== null);
  const dynRangeDb = gainToDb(stats.peak / Math.max(stats.floor, 1e-9));
  if (ok.length < 4) {
    return {
      sufficient: false, confidence: clamp(ok.length / BANDS_HZ.length, 0, 0.4),
      reason: `Only ${ok.length} of ${BANDS_HZ.length} octave bands show a fittable decay.`,
      bands, stats, dynamicRangeDb: dynRangeDb,
    };
  }
  const meanR2 = ok.reduce((s, b) => s + b.r2, 0) / ok.length;
  const coverage = ok.length / BANDS_HZ.length;
  const rangeScore = clamp((dynRangeDb - 20) / 35, 0, 1);
  const confidence = clamp(0.5 * meanR2 + 0.3 * coverage + 0.2 * rangeScore, 0, 1);
  return {
    sufficient: confidence >= 0.45, confidence,
    reason: confidence >= 0.45 ? "Decay fits are consistent across bands." : "Decay fits are weak or inconsistent.",
    bands, rt60: broadbandRT60(ok.map((b) => ({ hz: b.hz, rt60: b.rt60 }))),
    meanR2, dynamicRangeDb: dynRangeDb, stats,
  };
}

/** Early-reflection peaks in an IR: local maxima after the direct arrival. */
export function detectEarlyReflections(signal, sampleRate, { maxCount = 12, windowSec = 0.12 } = {}) {
  const stats = signalStats(signal);
  if (stats.peak < 1e-4) return [];
  let directAt = 0;
  for (let i = 0; i < signal.length; i++) if (Math.abs(signal[i]) > Math.abs(signal[directAt])) directAt = i;
  const end = Math.min(signal.length, directAt + Math.floor(windowSec * sampleRate));
  const minSep = Math.floor(0.0008 * sampleRate);
  const peaks = [];
  // Envelope via short max-filter to avoid counting carrier zero-crossings.
  const envWin = Math.max(4, Math.floor(0.0004 * sampleRate));
  const env = new Float32Array(end);
  for (let i = 0; i < end; i++) {
    let m = 0;
    for (let k = Math.max(0, i - envWin); k <= Math.min(end - 1, i + envWin); k++) m = Math.max(m, Math.abs(signal[k]));
    env[i] = m;
  }
  for (let i = directAt + minSep; i < end - 1; i++) {
    if (env[i] >= env[i - 1] && env[i] > env[i + 1] && env[i] > stats.peak * 0.08) {
      if (peaks.length && i - peaks[peaks.length - 1].index < minSep) {
        if (env[i] > peaks[peaks.length - 1].amp) peaks[peaks.length - 1] = { index: i, amp: env[i] };
      } else peaks.push({ index: i, amp: env[i] });
    }
  }
  return peaks.slice(0, maxCount).map((p) => ({
    delayMs: ((p.index - directAt) / sampleRate) * 1000,
    gainDbRelDirect: gainToDb(p.amp / stats.peak),
    // Path-length difference implied by the delay; NOT a wall position.
    extraPathM: ((p.index - directAt) / sampleRate) * SPEED_OF_SOUND,
  }));
}

/* -------- Blind estimation from ordinary recordings ----------------------- */
/**
 * Find decay segments in a dB energy envelope: a local peak followed by a
 * sustained drop. Each segment gives a slope; RT60 = -60/slope. This is the
 * classic blind approach (offset decays in speech/music) and it only works
 * when the recording actually contains audible offsets into quiet.
 */
export function envelopeDb(signal, sampleRate, hopSec = 0.01, winSec = 0.02) {
  const hop = Math.max(1, Math.floor(hopSec * sampleRate));
  const win = Math.max(hop, Math.floor(winSec * sampleRate));
  const frames = Math.max(0, Math.floor((signal.length - win) / hop) + 1);
  const db = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let e = 0;
    const s = f * hop;
    for (let i = s; i < s + win; i++) e += signal[i] * signal[i];
    db[f] = 10 * Math.log10(e / win + 1e-14);
  }
  return { db, hopSec: hop / sampleRate };
}

export function decaySegments(db, hopSec) {
  const segments = [];
  const n = db.length;
  let peakDb = -Infinity;
  for (const v of db) peakDb = Math.max(peakDb, v);
  const floorDb = peakDb - 55;
  let i = 0;
  while (i < n) {
    // Local peak: highest in +-60 ms, at least 18 dB above the floor.
    const w = Math.max(2, Math.round(0.06 / hopSec));
    let isPeak = db[i] > floorDb + 18;
    for (let k = Math.max(0, i - w); k <= Math.min(n - 1, i + w) && isPeak; k++) {
      if (db[k] > db[i] + 0.5) isPeak = false;
    }
    if (!isPeak) { i++; continue; }
    // Walk the decay: allow small rises (<=1.5 dB) but stop on a real onset.
    let j = i, lowest = db[i];
    const maxFrames = Math.round(2.5 / hopSec);
    while (j + 1 < n && j - i < maxFrames) {
      if (db[j + 1] > lowest + 4) break; // new onset
      j++;
      lowest = Math.min(lowest, db[j]);
      if (db[i] - lowest > 32) break;
    }
    const drop = db[i] - lowest;
    const dur = (j - i) * hopSec;
    if (drop >= 13 && dur >= 0.09) {
      // Fit between -3 dB and the deepest point (capped at -24 dB).
      const xs = [], ys = [];
      for (let k = i; k <= j; k++) {
        const rel = db[k] - db[i];
        if (rel <= -2.5 && rel >= -26) { xs.push((k - i) * hopSec); ys.push(db[k]); }
      }
      if (xs.length >= 6) {
        const fit = linearFit(xs, ys);
        if (fit.slope < -8 && fit.slope > -400) {
          segments.push({
            startSec: i * hopSec, dropDb: drop, durationSec: dur,
            rt60: clamp(-60 / fit.slope, 0.05, 12), r2: fit.r2,
          });
        }
      }
      i = j + 1;
    } else {
      i++;
    }
  }
  return segments;
}

const median = (arr) => {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};

/**
 * Blind band RT60 from an ordinary recording. Honest failure mode: if the
 * recording has no clear decay offsets (continuous noise, dense music,
 * silence), this returns sufficient:false instead of inventing a number.
 * Early reflections are NOT identifiable from ordinary recordings and are
 * never fabricated here.
 */
export function estimateBlind(signal, sampleRate) {
  const stats = signalStats(signal);
  const durationSec = signal.length / sampleRate;
  if (stats.peak < 1e-3 || durationSec < 0.6) {
    return { sufficient: false, confidence: 0, reason: "Recording is silent or shorter than 0.6 s.", bands: [], segments: 0, stats };
  }
  const bands = [];
  let totalSegments = 0;
  for (const hz of BANDS_HZ) {
    const filtered = bandFilter(signal, hz, sampleRate);
    const { db, hopSec } = envelopeDb(filtered, sampleRate);
    const segs = decaySegments(db, hopSec).filter((s) => s.r2 > 0.55);
    totalSegments += segs.length;
    const rt = median(segs.map((s) => s.rt60));
    bands.push({
      hz, rt60: segs.length >= 2 ? rt : null,
      segments: segs.length,
      r2: segs.length ? segs.reduce((s, x) => s + x.r2, 0) / segs.length : 0,
      spread: segs.length >= 2
        ? median(segs.map((s) => Math.abs(s.rt60 - rt))) / Math.max(rt, 0.05)
        : null,
    });
  }
  const ok = bands.filter((b) => b.rt60 !== null);
  if (ok.length < 4 || totalSegments < 10) {
    return {
      sufficient: false,
      confidence: clamp(totalSegments / 40, 0, 0.35),
      reason: "Insufficient decay offsets: the recording does not expose the room tail clearly enough (needs pauses/offsets into quiet).",
      bands, segments: totalSegments, stats,
    };
  }
  const meanR2 = ok.reduce((s, b) => s + b.r2, 0) / ok.length;
  const meanSpread = ok.reduce((s, b) => s + (b.spread ?? 0.5), 0) / ok.length;
  const consistency = clamp(1 - meanSpread * 1.6, 0, 1);
  const countScore = clamp(totalSegments / 60, 0, 1);
  const confidence = clamp(0.4 * meanR2 + 0.35 * consistency + 0.25 * countScore, 0, 1);
  return {
    sufficient: confidence >= 0.45, confidence,
    reason: confidence >= 0.45
      ? `Estimated from ${totalSegments} decay offsets across ${ok.length} bands.`
      : "Decay offsets found but too inconsistent to trust.",
    bands, segments: totalSegments,
    rt60: broadbandRT60(ok.map((b) => ({ hz: b.hz, rt60: b.rt60 }))),
    meanR2, stats,
  };
}

/**
 * Unified analysis entry point.
 * kind: "impulse" (clap/IR recording), "sweep" (sweep response; pass the
 * sweep that was played), or "ordinary" (speech/music, blind).
 */
export function analyzeRecording(signal, sampleRate, { kind = "ordinary", sweep = null } = {}) {
  if (kind === "sweep") {
    if (!sweep) return { sufficient: false, confidence: 0, reason: "No reference sweep supplied.", bands: [], reflections: [] };
    const ir = deconvolveSweep(signal, sweep, 3, sampleRate);
    const est = estimateFromIR(ir, sampleRate);
    return { ...est, kind, ir, reflections: est.sufficient ? detectEarlyReflections(ir, sampleRate) : [] };
  }
  if (kind === "impulse") {
    const est = estimateFromIR(signal, sampleRate);
    return { ...est, kind, reflections: est.sufficient ? detectEarlyReflections(signal, sampleRate) : [] };
  }
  const est = estimateBlind(signal, sampleRate);
  return {
    ...est, kind, reflections: [],
    reflectionsNote: "Early reflections are not identifiable from an ordinary recording; none are claimed.",
  };
}

/* ---------------- STFT (for the Inspect spectrogram) ---------------------- */
export function stftMagnitude(signal, fftSize = 1024, hop = 256) {
  const frames = [];
  const window = new Float64Array(fftSize);
  for (let i = 0; i < fftSize; i++) window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (fftSize - 1));
  for (let s = 0; s + fftSize <= signal.length; s += hop) {
    const re = new Float64Array(fftSize), im = new Float64Array(fftSize);
    for (let i = 0; i < fftSize; i++) re[i] = signal[s + i] * window[i];
    fft(re, im);
    const mag = new Float32Array(fftSize / 2);
    for (let i = 0; i < fftSize / 2; i++) mag[i] = Math.hypot(re[i], im[i]) / fftSize;
    frames.push(mag);
  }
  return frames;
}

/* ---------------- WAV encode (16-bit PCM, stereo) ------------------------- */
export function encodeWAV(left, right, sampleRate) {
  const n = Math.min(left.length, right.length);
  const buffer = new ArrayBuffer(44 + n * 4);
  const v = new DataView(buffer);
  const wstr = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  wstr(0, "RIFF"); v.setUint32(4, 36 + n * 4, true); wstr(8, "WAVE");
  wstr(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 2, true); v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true);
  wstr(36, "data"); v.setUint32(40, n * 4, true);
  for (let i = 0; i < n; i++) {
    v.setInt16(44 + i * 4, Math.round(clamp(left[i], -1, 1) * 32767), true);
    v.setInt16(46 + i * 4, Math.round(clamp(right[i], -1, 1) * 32767), true);
  }
  return new Uint8Array(buffer);
}
