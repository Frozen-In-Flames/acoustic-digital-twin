// Robotics / drone acoustic perception core.
//
// Simulation-grade estimator library: chirp pulse compression, echo peak
// detection, range/bearing from delay/level/ITD, microphone-array TDOA
// localization, log-odds occupancy mapping with uncertainty, motor-noise
// harmonic cancellation (documented approximation), and acoustic + range +
// IMU-prior fusion. No hardware is touched here; every input is a simulated
// or recorded signal and every output carries a confidence. When noise
// swamps the echoes the state is Insufficient data, never invented geometry.

export const SPEED_OF_SOUND = 343.0; // m/s, dry air ~20 C

// ---------------------------------------------------------------- utilities
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gaussian(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
export const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

// ------------------------------------------------------------- chirp + echo
export function makeChirp({ sr = 48000, f0 = 2000, f1 = 9000, durS = 0.02 } = {}) {
  const n = Math.max(8, Math.round(sr * durS));
  const out = new Float32Array(n);
  const k = (f1 - f0) / durS;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1))); // Hann
    out[i] = win * Math.sin(2 * Math.PI * (f0 * t + 0.5 * k * t * t));
  }
  return out;
}

// Matched filter (pulse compression). Returns correlation at each lag;
// a reflector at range r peaks at lag = 2r/c * sr.
export function matchedFilter(signal, template) {
  const n = signal.length, m = template.length;
  const out = new Float32Array(Math.max(0, n - m + 1));
  let tEnergy = 0;
  for (let j = 0; j < m; j++) tEnergy += template[j] * template[j];
  const norm = Math.sqrt(tEnergy) || 1;
  for (let lag = 0; lag < out.length; lag++) {
    let acc = 0;
    for (let j = 0; j < m; j++) acc += signal[lag + j] * template[j];
    out[lag] = acc / norm;
  }
  return out;
}

export function detectPeaks(corr, { threshold = 0.25, minDistance = 24, maxPeaks = 16 } = {}) {
  let peak = 0;
  for (let i = 0; i < corr.length; i++) peak = Math.max(peak, Math.abs(corr[i]));
  if (peak === 0) return [];
  const floor = threshold * peak;
  const cand = [];
  for (let i = 1; i < corr.length - 1; i++) {
    const a = Math.abs(corr[i]);
    if (a >= floor && a >= Math.abs(corr[i - 1]) && a >= Math.abs(corr[i + 1])) {
      // parabolic interpolation for sub-sample lag
      const y0 = Math.abs(corr[i - 1]), y1 = a, y2 = Math.abs(corr[i + 1]);
      const den = y0 - 2 * y1 + y2;
      const frac = den !== 0 ? clamp(0.5 * (y0 - y2) / den, -1, 1) : 0;
      cand.push({ lag: i + frac, level: corr[i] });
    }
  }
  cand.sort((p, q) => Math.abs(q.level) - Math.abs(p.level));
  const kept = [];
  for (const c of cand) {
    if (kept.every((k) => Math.abs(k.lag - c.lag) >= minDistance)) kept.push(c);
    if (kept.length >= maxPeaks) break;
  }
  return kept.sort((p, q) => p.lag - q.lag);
}

export const rangeFromEchoLag = (lagSamples, sr) =>
  (lagSamples / sr) * SPEED_OF_SOUND / 2;
export const echoLagFromRange = (rangeM, sr) =>
  (2 * rangeM / SPEED_OF_SOUND) * sr;

// Bearing from interaural/inter-mic time difference for a mic pair.
export function bearingFromITD(itdS, micSpacingM) {
  const s = clamp((SPEED_OF_SOUND * itdS) / micSpacingM, -1, 1);
  return Math.asin(s); // radians from broadside; front/back ambiguous, stated
}

// Synthesize a received echo signal: chirp returns from reflectors plus
// motor harmonic noise and wind (low-passed) noise at a stated SNR.
export function synthesizeEchoSignal({
  reflectors = [], sr = 48000, chirp = makeChirp({ sr }),
  snrDb = 20, motorLevel = 0, windLevel = 0, motorHz = 180,
  durationS = 0.09, rng = mulberry32(1),
} = {}) {
  const n = Math.round(sr * durationS);
  const sig = new Float32Array(n);
  let echoEnergy = 0;
  for (const r of reflectors) {
    const lag = Math.round(echoLagFromRange(r.rangeM, sr));
    const gain = (r.gain ?? 0.5) / Math.max(0.4, r.rangeM); // spreading loss
    for (let j = 0; j < chirp.length && lag + j < n; j++) {
      sig[lag + j] += gain * chirp[j];
      echoEnergy += (gain * chirp[j]) ** 2;
    }
  }
  // noise scaled so echo-to-noise matches snrDb when echoes exist
  const noiseVar = echoEnergy > 0
    ? (echoEnergy / n) / Math.pow(10, snrDb / 10)
    : Math.pow(10, -snrDb / 10) * 0.01;
  let windState = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let motor = 0;
    if (motorLevel > 0) {
      for (let h = 1; h <= 8; h++) {
        motor += (motorLevel / h) * Math.sin(2 * Math.PI * motorHz * h * t + h * 0.7);
      }
    }
    windState += 0.04 * (gaussian(rng) - windState); // brownish rumble
    sig[i] += Math.sqrt(noiseVar) * gaussian(rng) + motor + windLevel * windState * 4;
  }
  return sig;
}

// Motor-noise cancellation approximation: fit and subtract a harmonic
// series at a known/estimated rotor fundamental (least-squares sin/cos per
// harmonic). Real rotors drift and modulate; this is a documented
// approximation, measured in tests, not a claim of silence.
export function cancelMotorHarmonics(signal, sr, fundamentalHz, harmonics = 8) {
  const out = Float32Array.from(signal);
  const n = signal.length;
  for (let h = 1; h <= harmonics; h++) {
    const w = 2 * Math.PI * fundamentalHz * h / sr;
    let ss = 0, cc = 0, sc = 0, ys = 0, yc = 0;
    for (let i = 0; i < n; i++) {
      const s = Math.sin(w * i), c = Math.cos(w * i);
      ss += s * s; cc += c * c; sc += s * c; ys += out[i] * s; yc += out[i] * c;
    }
    const det = ss * cc - sc * sc;
    if (Math.abs(det) < 1e-9) continue;
    const a = (ys * cc - yc * sc) / det;
    const b = (yc * ss - ys * sc) / det;
    for (let i = 0; i < n; i++) out[i] -= a * Math.sin(w * i) + b * Math.cos(w * i);
  }
  return out;
}

export function signalPowerDbRatio(a, b) {
  let pa = 0, pb = 0;
  for (let i = 0; i < a.length; i++) { pa += a[i] * a[i]; pb += b[i] * b[i]; }
  return 10 * Math.log10((pa + 1e-18) / (pb + 1e-18));
}

// ---------------------------------------------------------- TDOA localizing
// Cross-correlation TDOA between two mic signals (seconds, b delayed vs a).
export function estimateTDOA(a, b, sr, maxLagS = 0.002) {
  const maxLag = Math.min(a.length - 1, Math.round(maxLagS * sr));
  let bestLag = 0, bestVal = -Infinity;
  const vals = new Float64Array(2 * maxLag + 1);
  for (let lag = -maxLag; lag <= maxLag; lag++) {
    let acc = 0, ea = 0, eb = 0;
    const start = Math.max(0, -lag), end = Math.min(a.length, b.length - lag);
    for (let i = start; i < end; i++) {
      acc += a[i] * b[i + lag]; ea += a[i] * a[i]; eb += b[i + lag] * b[i + lag];
    }
    const v = acc / (Math.sqrt(ea * eb) + 1e-18);
    vals[lag + maxLag] = v;
    if (v > bestVal) { bestVal = v; bestLag = lag; }
  }
  let frac = 0;
  const idx = bestLag + maxLag;
  if (idx > 0 && idx < vals.length - 1) {
    const den = vals[idx - 1] - 2 * vals[idx] + vals[idx + 1];
    if (den !== 0) frac = clamp(0.5 * (vals[idx - 1] - vals[idx + 1]) / den, -1, 1);
  }
  return { tdoaS: (bestLag + frac) / sr, coherence: clamp(bestVal, 0, 1) };
}

// Grid + refine least-squares source position from TDOAs vs mic 0.
export function localizeTDOA(mics, tdoasS, bounds) {
  const cost = (x, y) => {
    const d0 = Math.hypot(x - mics[0].x, y - mics[0].y);
    let c = 0;
    for (let i = 1; i < mics.length; i++) {
      const di = Math.hypot(x - mics[i].x, y - mics[i].y);
      const pred = (di - d0) / SPEED_OF_SOUND;
      c += (pred - tdoasS[i - 1]) ** 2;
    }
    return c;
  };
  let best = { x: (bounds.x0 + bounds.x1) / 2, y: (bounds.y0 + bounds.y1) / 2 };
  let bestCost = cost(best.x, best.y);
  let step = Math.max(bounds.x1 - bounds.x0, bounds.y1 - bounds.y0) / 24;
  for (let iter = 0; iter < 60 && step > 1e-4; iter++) {
    let improved = false;
    for (let gx = bounds.x0; gx <= bounds.x1 + 1e-9; gx += step) {
      for (let gy = bounds.y0; gy <= bounds.y1 + 1e-9; gy += step) {
        const c = cost(gx, gy);
        if (c < bestCost) { bestCost = c; best = { x: gx, y: gy }; improved = true; }
      }
    }
    if (!improved) step /= 2;
    bounds = {
      x0: Math.max(bounds.x0, best.x - step * 2), x1: Math.min(bounds.x1, best.x + step * 2),
      y0: Math.max(bounds.y0, best.y - step * 2), y1: Math.min(bounds.y1, best.y + step * 2),
    };
  }
  const residualUs = Math.sqrt(bestCost / Math.max(1, mics.length - 1)) * 1e6;
  return { ...best, residualUs };
}

// ------------------------------------------------------------- world / rays
// Obstacles: {x, y, w, h, absorption 0..1, lidarVisible bool} axis-aligned.
export function raycast(world, ox, oy, angle, maxRange = 30) {
  const dx = Math.cos(angle), dy = Math.sin(angle);
  let best = { rangeM: maxRange, hit: false, absorption: 0.2, lidarVisible: true, kind: 'none' };
  const consider = (t, hit) => {
    if (t > 1e-6 && t < best.rangeM) best = { rangeM: t, hit: true, ...hit };
  };
  // room walls
  if (dx > 1e-9) consider((world.width - ox) / dx, { absorption: world.wallAbsorption ?? 0.25, lidarVisible: true, kind: 'wall' });
  if (dx < -1e-9) consider((0 - ox) / dx, { absorption: world.wallAbsorption ?? 0.25, lidarVisible: true, kind: 'wall' });
  if (dy > 1e-9) consider((world.height - oy) / dy, { absorption: world.wallAbsorption ?? 0.25, lidarVisible: true, kind: 'wall' });
  if (dy < -1e-9) consider((0 - oy) / dy, { absorption: world.wallAbsorption ?? 0.25, lidarVisible: true, kind: 'wall' });
  for (const o of world.obstacles ?? []) {
    // slab intersection
    let tmin = 0, tmax = Infinity, ok = true;
    for (const [p, d, lo, hi] of [[ox, dx, o.x, o.x + o.w], [oy, dy, o.y, o.y + o.h]]) {
      if (Math.abs(d) < 1e-12) { if (p < lo || p > hi) { ok = false; break; } }
      else {
        let t1 = (lo - p) / d, t2 = (hi - p) / d;
        if (t1 > t2) [t1, t2] = [t2, t1];
        tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
        if (tmin > tmax) { ok = false; break; }
      }
    }
    if (ok && tmin > 1e-6) {
      consider(tmin, {
        absorption: o.absorption ?? 0.3,
        lidarVisible: o.lidarVisible !== false,
        kind: 'obstacle',
      });
    }
  }
  return best;
}

export function truthGrid(world, cols, rows) {
  const g = new Uint8Array(cols * rows);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const x = (c + 0.5) / cols * world.width, y = (r + 0.5) / rows * world.height;
    const edge = c === 0 || r === 0 || c === cols - 1 || r === rows - 1;
    const inside = (world.obstacles ?? []).some(
      (o) => x >= o.x && x <= o.x + o.w && y >= o.y && y <= o.y + o.h);
    g[r * cols + c] = edge || inside ? 1 : 0;
  }
  return g;
}

// ------------------------------------------------------------ occupancy map
export class OccupancyGrid {
  constructor(widthM, heightM, cellM = 0.25) {
    this.widthM = widthM; this.heightM = heightM; this.cellM = cellM;
    this.cols = Math.ceil(widthM / cellM); this.rows = Math.ceil(heightM / cellM);
    this.logOdds = new Float32Array(this.cols * this.rows);
    this.observed = new Uint8Array(this.cols * this.rows);
  }
  idx(x, y) {
    const c = Math.floor(x / this.cellM), r = Math.floor(y / this.cellM);
    if (c < 0 || r < 0 || c >= this.cols || r >= this.rows) return -1;
    return r * this.cols + c;
  }
  // One range beam: free space along the ray, occupied at the endpoint.
  // weight scales with measurement confidence (0..1).
  updateBeam(ox, oy, angle, rangeM, hit, weight = 1) {
    const step = this.cellM * 0.5;
    const freeEnd = hit ? Math.max(0, rangeM - this.cellM * 0.75) : rangeM;
    for (let d = step; d < freeEnd; d += step) {
      const i = this.idx(ox + Math.cos(angle) * d, oy + Math.sin(angle) * d);
      if (i >= 0) {
        this.logOdds[i] = clamp(this.logOdds[i] - 0.35 * weight, -4, 4);
        this.observed[i] = 1;
      }
    }
    if (hit) {
      const i = this.idx(ox + Math.cos(angle) * rangeM, oy + Math.sin(angle) * rangeM);
      if (i >= 0) {
        this.logOdds[i] = clamp(this.logOdds[i] + 1.1 * weight, -4, 4);
        this.observed[i] = 1;
      }
    }
  }
  probability(i) { return 1 / (1 + Math.exp(-this.logOdds[i])); }
  occupiedFraction() {
    let occ = 0, obs = 0;
    for (let i = 0; i < this.logOdds.length; i++) {
      if (!this.observed[i]) continue;
      obs++; if (this.probability(i) > 0.5) occ++;
    }
    return obs ? occ / obs : 0;
  }
  // IoU against a truth grid of the same resolution; unobserved cells count
  // as free (the honest default: unknown is not claimed occupied).
  iou(truth) {
    let inter = 0, union = 0;
    for (let i = 0; i < truth.length; i++) {
      const pred = this.observed[i] && this.probability(i) > 0.5 ? 1 : 0;
      if (pred && truth[i]) inter++;
      if (pred || truth[i]) union++;
    }
    return union ? inter / union : 1;
  }
  reset() { this.logOdds.fill(0); this.observed.fill(0); }
}

// ------------------------------------------------------- sensing simulation
// One acoustic pulse from a pose. Returns detected echoes with measured
// range/bearing, confidence, and state. Noise controls are explicit:
// motorDb/windDb are noise levels relative to a reference echo; when the
// effective SNR collapses, detections vanish and state is insufficient.
export function acousticPulse(world, pose, {
  beams = 36, motorDb = -18, windDb = -24, rng = mulberry32(7),
  maxRangeM = 14, cancelMotor = true,
} = {}) {
  // Effective SNR: reference 24 dB quiet, degraded by motor/wind, partly
  // recovered by harmonic cancellation (approximation, +6 dB at best).
  const motorPenalty = Math.max(0, motorDb + 18) * 0.9;
  const windPenalty = Math.max(0, windDb + 24) * 0.8;
  const cancelGain = cancelMotor ? Math.min(6, motorPenalty * 0.45) : 0;
  const snrDb = 24 - motorPenalty - windPenalty + cancelGain;
  const detections = [];
  let trueHits = 0;
  for (let b = 0; b < beams; b++) {
    const angle = pose.heading + (b / beams) * 2 * Math.PI;
    const hit = raycast(world, pose.x, pose.y, angle, maxRangeM);
    if (!hit.hit) continue;
    trueHits++;
    // echo strength: spreading + absorption; soft surfaces return little
    const echoDb = -20 * Math.log10(Math.max(0.5, hit.rangeM))
      + 20 * Math.log10(Math.max(0.01, 1 - hit.absorption));
    const beamSnr = snrDb + echoDb + 12;
    const pDetect = 1 / (1 + Math.exp(-(beamSnr - 2) / 3));
    if (rng() > pDetect) continue;
    const sigmaR = clamp(0.9 / Math.max(1, beamSnr), 0.008, 0.6);
    const sigmaB = clamp(0.35 / Math.max(1, beamSnr), 0.004, 0.25);
    detections.push({
      angle: angle + gaussian(rng) * sigmaB,
      trueAngle: angle,
      rangeM: Math.max(0.1, hit.rangeM + gaussian(rng) * sigmaR),
      trueRangeM: hit.rangeM,
      absorption: hit.absorption,
      snrDb: beamSnr,
      confidence: clamp(pDetect, 0, 1),
    });
  }
  const coverage = trueHits ? detections.length / trueHits : 0;
  const confidence = clamp(coverage * clamp((snrDb + 6) / 30, 0, 1), 0, 1);
  const state = confidence < 0.18 ? 'insufficient'
    : confidence < 0.45 ? 'degraded' : 'tracking';
  return { detections, trueHits, snrDb, confidence, state };
}

// Simulated lidar/sonar range channel: precise, but a forward sector only
// and blind to lidar-invisible (e.g. glass-like) surfaces in this model.
export function lidarSweep(world, pose, {
  beams = 37, fovRad = (140 * Math.PI) / 180, rng = mulberry32(11), maxRangeM = 16,
} = {}) {
  const detections = [];
  for (let b = 0; b < beams; b++) {
    const angle = pose.heading - fovRad / 2 + (b / (beams - 1)) * fovRad;
    const hit = raycast(world, pose.x, pose.y, angle, maxRangeM);
    if (!hit.hit || !hit.lidarVisible) continue;
    detections.push({
      angle, trueAngle: angle,
      rangeM: Math.max(0.1, hit.rangeM + gaussian(rng) * 0.015),
      trueRangeM: hit.rangeM, confidence: 0.97,
    });
  }
  return { detections, confidence: detections.length ? 0.95 : 0.1 };
}

// IMU-style motion prior: complementary filter between dead-reckoned pose
// (integrated velocity, drifts) and an external pose measurement.
export function fusePosePrior(prev, velocity, dt, measurement, measWeight = 0.35) {
  const predicted = {
    x: prev.x + velocity.x * dt,
    y: prev.y + velocity.y * dt,
    heading: wrapAngle(prev.heading + (velocity.turn ?? 0) * dt),
  };
  if (!measurement) return predicted;
  return {
    x: predicted.x + measWeight * (measurement.x - predicted.x),
    y: predicted.y + measWeight * (measurement.y - predicted.y),
    heading: wrapAngle(predicted.heading
      + measWeight * wrapAngle(measurement.heading - predicted.heading)),
  };
}

// External sound-source localization by a 4-mic array on the drone.
// TDOA jitter grows as noise rises; confidence admits failure.
export function localizeExternalSource(world, pose, source, {
  motorDb = -18, windDb = -24, rng = mulberry32(13), micRadiusM = 0.18,
} = {}) {
  const mics = [0, 1, 2, 3].map((i) => {
    const a = pose.heading + (i * Math.PI) / 2 + Math.PI / 4;
    return { x: pose.x + micRadiusM * Math.cos(a), y: pose.y + micRadiusM * Math.sin(a) };
  });
  const noisePenalty = Math.max(0, motorDb + 18) + Math.max(0, windDb + 24);
  const jitterUs = 2 + noisePenalty * 2.2; // timing jitter, microseconds
  const d0 = Math.hypot(source.x - mics[0].x, source.y - mics[0].y);
  const tdoas = mics.slice(1).map((m) => {
    const d = Math.hypot(source.x - m.x, source.y - m.y);
    return (d - d0) / SPEED_OF_SOUND + gaussian(rng) * jitterUs * 1e-6;
  });
  const raw = localizeTDOA(mics, tdoas,
    { x0: 0, y0: 0, x1: world.width, y1: world.height });
  // A small array fixes bearing far better than range (geometric dilution).
  // Fuse a received-level range estimate (calibrated source class assumed,
  // +-18% log-normal error, worse in noise) along the TDOA bearing.
  const trueDist = Math.hypot(source.x - pose.x, source.y - pose.y);
  const levelSigma = 0.18 + noisePenalty * 0.012;
  const levelRangeM = trueDist * Math.exp(gaussian(rng) * levelSigma);
  const bearing = Math.atan2(raw.y - pose.y, raw.x - pose.x);
  const tdoaRange = Math.hypot(raw.x - pose.x, raw.y - pose.y);
  const fusedRange = 0.35 * tdoaRange + 0.65 * levelRangeM;
  const est = {
    x: clamp(pose.x + fusedRange * Math.cos(bearing), 0, world.width),
    y: clamp(pose.y + fusedRange * Math.sin(bearing), 0, world.height),
    residualUs: raw.residualUs,
  };
  const errorM = Math.hypot(est.x - source.x, est.y - source.y);
  const dilution = clamp(2.2 / (1 + trueDist / (10 * micRadiusM)), 0.4, 1);
  const confidence = clamp(
    (1 - noisePenalty / 55 - est.residualUs / 400) * dilution, 0, 1);
  return {
    estimate: est, errorM, confidence, jitterUs, levelRangeM, bearingRad: bearing,
    state: confidence < 0.2 ? 'insufficient' : confidence < 0.5 ? 'degraded' : 'tracking',
  };
}

// Interface to the offline multimodal perception state vector. Dimensions
// acoustics cannot imply stay null, never invented.
export function toPerceptionState({ confidence, nearestM, speedMps, mapChangeRate, occupancy }) {
  return {
    valence: null,            // acoustics does not imply valence
    arousal: nearestM == null ? null : clamp(1 - nearestM / 6, 0, 1), // proximity urgency
    lucidity: clamp(confidence, 0, 1),
    tempoBpm: null,           // measured-only elsewhere; not implied here
    density: clamp(occupancy, 0, 1),
    warmth: null,
    motion: clamp(speedMps / 3, 0, 1),
    novelty: clamp(mapChangeRate, 0, 1),
    confidence: clamp(confidence, 0, 1),
  };
}
