// Live microphone (array) input for robotics mode.
//
// Honesty contract: this module never claims an array the browser did not
// grant. It requests multi-channel capture with measurement processing
// (echo cancellation / noise suppression / auto gain) OFF, then reads back
// the settings the browser actually applied and reports them verbatim.
// Mono in means bearing/TDOA is unavailable, confidence is capped, and the
// UI says so plainly. Estimators run on real captured frames; the pure
// functions here are unit-tested on synthetic multi-channel fixtures with
// known delays. No network access anywhere in this module.

import {
  SPEED_OF_SOUND, clamp, makeChirp, matchedFilter, estimateTDOA, bearingFromITD,
  OccupancyGrid,
} from './robotics.js';

// ------------------------------------------------------- channel negotiation
// Constraints for measurement-grade capture: as many channels as the device
// offers (ideal, never exact, so a mono device still connects and is then
// reported as mono), processing off, 48 kHz preferred.
export function buildMicConstraints({ deviceId = null, maxChannels = 8 } = {}) {
  const audio = {
    channelCount: { ideal: maxChannels, min: 1 },
    echoCancellation: { ideal: false },
    noiseSuppression: { ideal: false },
    autoGainControl: { ideal: false },
    sampleRate: { ideal: 48000 },
  };
  if (deviceId) audio.deviceId = { exact: deviceId };
  return { audio, video: false };
}

// Interpret what the browser actually granted. `settings` is
// track.getSettings(); `label` is track.label. The result drives every
// claim the UI is allowed to make.
export function interpretGrantedSettings(settings = {}, label = '') {
  const channels = Math.max(1, Math.round(settings.channelCount ?? 1));
  const processing = {
    echoCancellation: settings.echoCancellation ?? null,
    noiseSuppression: settings.noiseSuppression ?? null,
    autoGainControl: settings.autoGainControl ?? null,
  };
  const processingOn = Object.entries(processing)
    .filter(([, v]) => v === true).map(([k]) => k);
  const isArray = channels >= 2;
  const warnings = [];
  if (!isArray) {
    warnings.push('Mono input granted: bearing/TDOA unavailable. '
      + 'Level, spectrum, and chirp echo ranging only; confidence capped.');
  }
  if (processingOn.length) {
    warnings.push(`Browser kept processing ON (${processingOn.join(', ')}) `
      + 'despite the request: levels and timing may be altered by the browser.');
  }
  return {
    channels,
    isArray,
    mono: !isArray,
    sampleRate: settings.sampleRate ?? null,
    deviceId: settings.deviceId ?? null,
    label: label || settings.label || '',
    processing,
    processingOn,
    // What the estimators may claim with this grant.
    capabilities: {
      levelSpectrum: true,
      echoRanging: true,
      bearingTdoa: isArray,
    },
    // Mono (or browser-processed) input can never be high-confidence
    // spatial evidence.
    confidenceCap: !isArray ? 0.35 : processingOn.length ? 0.6 : 1.0,
    warnings,
  };
}

// Enumerate audio inputs (labels are empty until permission is granted in
// most browsers; that is reported, not hidden) and open the stream.
// `mediaDevices` is injected so tests can mock it.
export async function negotiateMicArray(mediaDevices, {
  deviceId = null, maxChannels = 8,
} = {}) {
  if (!mediaDevices?.getUserMedia) {
    throw new Error('getUserMedia unavailable in this browser/context '
      + '(needs HTTPS or localhost and a microphone).');
  }
  let devices = [];
  if (mediaDevices.enumerateDevices) {
    try {
      const all = await mediaDevices.enumerateDevices();
      devices = all.filter((d) => d.kind === 'audioinput')
        .map((d) => ({ deviceId: d.deviceId, label: d.label ?? '', groupId: d.groupId ?? '' }));
    } catch { devices = []; }
  }
  const constraints = buildMicConstraints({ deviceId, maxChannels });
  const stream = await mediaDevices.getUserMedia(constraints);
  const track = stream.getAudioTracks?.()[0] ?? null;
  const settings = track?.getSettings ? track.getSettings() : {};
  const granted = interpretGrantedSettings(settings, track?.label ?? '');
  // Refresh device labels now that permission exists, when possible.
  if (mediaDevices.enumerateDevices) {
    try {
      const all = await mediaDevices.enumerateDevices();
      const inputs = all.filter((d) => d.kind === 'audioinput');
      if (inputs.length) {
        devices = inputs.map((d) => ({
          deviceId: d.deviceId, label: d.label ?? '', groupId: d.groupId ?? '',
        }));
      }
    } catch { /* keep pre-permission list */ }
  }
  return { stream, track, devices, granted, constraints };
}

// ------------------------------------------------------------- frame analysis
export const SPECTRUM_BANDS_HZ = [125, 250, 500, 1000, 2000, 4000, 8000];

// Per-channel level + band spectrum (Goertzel per band; dependency-free).
export function channelStats(channels, sr) {
  return channels.map((ch) => {
    const n = ch.length;
    let sumSq = 0, peak = 0;
    for (let i = 0; i < n; i++) {
      sumSq += ch[i] * ch[i];
      peak = Math.max(peak, Math.abs(ch[i]));
    }
    const rms = n ? Math.sqrt(sumSq / n) : 0;
    const bands = SPECTRUM_BANDS_HZ.map((hz) => {
      if (hz >= sr / 2 || n < 16) return { hz, db: -120 };
      const w = (2 * Math.PI * hz) / sr;
      const coeff = 2 * Math.cos(w);
      let s0 = 0, s1 = 0, s2 = 0;
      for (let i = 0; i < n; i++) {
        s0 = ch[i] + coeff * s1 - s2;
        s2 = s1; s1 = s0;
      }
      const power = Math.max(0, s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n * n / 4);
      return { hz, db: 10 * Math.log10(power + 1e-12) };
    });
    return {
      rms,
      rmsDbfs: 20 * Math.log10(rms + 1e-12),
      peak,
      bands,
    };
  });
}

// Bearing from the first mic pair. Geometry assumption, stated in the UI:
// microphones 0 and 1 are a left-right pair separated by `spacingM`;
// bearing is from broadside (0 = straight ahead) and front/back ambiguous.
// Mono input returns available:false — never an invented bearing.
export function estimateLiveBearing(channels, sr, {
  spacingM = 0.15, confidenceCap = 1,
} = {}) {
  if (!channels || channels.length < 2) {
    return {
      available: false,
      reason: 'Mono input: bearing/TDOA unavailable (needs >= 2 channels).',
      bearingRad: null, tdoaS: null, coherence: 0,
      confidence: 0, state: 'insufficient',
    };
  }
  const maxLagS = (spacingM / SPEED_OF_SOUND) * 1.25;
  const { tdoaS, coherence } = estimateTDOA(channels[0], channels[1], sr, maxLagS);
  const stats = channelStats(channels.slice(0, 2), sr);
  const level = Math.min(stats[0].rms, stats[1].rms);
  // Quiet rooms give coherent-looking noise; gate on absolute level too.
  const levelGate = clamp((level - 0.0008) / 0.01, 0, 1);
  const confidence = clamp(coherence * levelGate, 0, 1) * clamp(confidenceCap, 0, 1);
  return {
    available: true,
    // estimateTDOA(a,b): positive when b is delayed vs a. With mic 0 left
    // and mic 1 right, a source to the right reaches mic 1 first, so b is
    // advanced (negative tdoa) and bearing must be positive (right).
    bearingRad: bearingFromITD(-tdoaS, spacingM),
    tdoaS,
    coherence,
    levelRms: level,
    confidence,
    state: confidence < 0.2 ? 'insufficient'
      : confidence < 0.45 ? 'degraded' : 'tracking',
    frontBackAmbiguous: true,
  };
}

// Speaker-chirp echo ranging on a real capture. The direct speaker-to-mic
// blast is the strongest matched-filter peak; the nearest reflector is the
// strongest later peak that stands out from the correlation noise floor.
// Range assumes speaker and mic roughly co-located: r ~= c * dt / 2 where
// dt is echo delay relative to the direct peak, so unknown output latency
// cancels. When no echo stands out: Insufficient data, no invented range.
export function estimateEchoRange(capture, sr, {
  chirp = null, minRangeM = 0.35, maxRangeM = 12, confidenceCap = 1,
} = {}) {
  const template = chirp ?? makeChirp({ sr });
  const corr = matchedFilter(capture, template);
  if (corr.length < 8) {
    return { available: false, state: 'insufficient', confidence: 0,
      reason: 'Capture too short for echo ranging.', rangeM: null };
  }
  const abs = Array.from(corr, (v) => Math.abs(v));
  const sorted = [...abs].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)] || 0;
  let directLag = 0, directLevel = 0;
  for (let i = 0; i < abs.length; i++) {
    if (abs[i] > directLevel) { directLevel = abs[i]; directLag = i; }
  }
  if (directLevel <= 0 || directLevel < 6 * Math.max(median, 1e-9)) {
    return { available: false, state: 'insufficient', confidence: 0,
      reason: 'Chirp direct blast not found in capture (too quiet, '
        + 'speaker/mic mismatch, or processing ate it).',
      rangeM: null, directLevel, noiseFloor: median };
  }
  const minLagGap = Math.round((2 * minRangeM / SPEED_OF_SOUND) * sr);
  const maxLagGap = Math.round((2 * maxRangeM / SPEED_OF_SOUND) * sr);
  // Local peaks after the direct blast, outside its correlation skirt.
  let echo = null;
  for (let i = directLag + minLagGap;
    i < Math.min(abs.length - 1, directLag + maxLagGap); i++) {
    if (abs[i] >= abs[i - 1] && abs[i] >= abs[i + 1]) {
      if (!echo || abs[i] > echo.level) echo = { lag: i, level: abs[i] };
    }
  }
  const ratio = echo ? echo.level / directLevel : 0;
  const snr = echo ? echo.level / Math.max(median, 1e-9) : 0;
  // An echo must be a real fraction of the direct blast and clear of the
  // correlation floor; otherwise admit insufficient data.
  if (!echo || ratio < 0.04 || snr < 5) {
    return { available: false, state: 'insufficient',
      confidence: clamp(ratio * 2, 0, 0.3) * clamp(confidenceCap, 0, 1),
      reason: 'No echo stood out from the correlation floor. '
        + 'Nearest reflector not identifiable from this capture.',
      rangeM: null, directLag, directLevel,
      echoRatio: ratio, echoSnr: snr, noiseFloor: median };
  }
  const dtS = (echo.lag - directLag) / sr;
  const rangeM = (SPEED_OF_SOUND * dtS) / 2;
  // Capped below 1: a single echo is never certainty.
  const confidence = clamp(
    0.35 + 0.65 * clamp((ratio - 0.04) / 0.35, 0, 1), 0, 0.9)
    * clamp((snr - 5) / 15, 0.25, 1) * clamp(confidenceCap, 0, 1);
  return {
    available: true,
    state: confidence < 0.2 ? 'insufficient'
      : confidence < 0.45 ? 'degraded' : 'tracking',
    rangeM, dtS, directLag, echoLag: echo.lag,
    echoRatio: ratio, echoSnr: snr, confidence,
    assumption: 'speaker and mic roughly co-located; range = c*dt/2 '
      + 'relative to the direct blast',
  };
}

// Live results in the existing occupancy/perception-state export shape,
// source labeled so live-mic evidence is never confused with simulation.
export function livePerceptionExport({ granted, bearing, echo, stats, spacingM }) {
  const confidence = Math.max(
    bearing?.available ? bearing.confidence : 0,
    echo?.available ? echo.confidence : 0,
  );
  return {
    source: 'live-mic',
    simulation: false,
    granted: granted ? {
      channels: granted.channels,
      isArray: granted.isArray,
      sampleRate: granted.sampleRate,
      label: granted.label,
      processing: granted.processing,
      confidenceCap: granted.confidenceCap,
      warnings: granted.warnings,
    } : null,
    micSpacingM: spacingM ?? null,
    bearing: bearing?.available ? {
      bearingDeg: bearing.bearingRad * 180 / Math.PI,
      tdoaUs: bearing.tdoaS * 1e6,
      coherence: bearing.coherence,
      confidence: bearing.confidence,
      state: bearing.state,
      frontBackAmbiguous: true,
    } : { available: false, reason: bearing?.reason ?? 'not measured' },
    echo: echo?.available ? {
      rangeM: echo.rangeM, confidence: echo.confidence, state: echo.state,
      echoRatio: echo.echoRatio,
    } : { available: false, reason: echo?.reason ?? 'not measured' },
    channelLevelsDbfs: stats ? stats.map((s) => s.rmsDbfs) : null,
    state: {
      valence: null, warmth: null, tempoBpm: null,
      arousal: echo?.available ? clamp(1 - echo.rangeM / 6, 0, 1) : null,
      lucidity: clamp(confidence, 0, 1),
      density: null, motion: null, novelty: null,
      confidence: clamp(confidence, 0, 1),
    },
  };
}

// ------------------------------------------------- iPhone single-device mode
// One phone, mono mic, its own speaker: range yes, instant bearing no.
// Bearing and map emerge from movement: each ping places a reflector at
// the measured range along the phone's heading, the trail of phone poses
// plus repeated ranges trilaterates strong reflectors over time.
export class PhonePingMapper {
  constructor({ widthM = 14, heightM = 11, cellM = 0.25 } = {}) {
    this.grid = new OccupancyGrid(widthM, heightM, cellM);
    this.widthM = widthM; this.heightM = heightM;
    this.pose = { x: widthM / 2, y: heightM / 2, heading: 0 };
    this.trail = [{ ...this.pose }];
    this.pings = []; // {x, y, heading, rangeM, confidence, t}
    this.steps = 0;
  }
  setHeading(headingRad) { this.pose.heading = headingRad; }
  // Dead-reckoned step: phone carried slowly, step length is an estimate
  // and is labeled as such in the UI. Dragging the avatar also moves pose.
  step(stepLengthM = 0.6) {
    this.pose.x = clamp(this.pose.x + Math.cos(this.pose.heading) * stepLengthM,
      0.2, this.widthM - 0.2);
    this.pose.y = clamp(this.pose.y + Math.sin(this.pose.heading) * stepLengthM,
      0.2, this.heightM - 0.2);
    this.steps++;
    this.trail.push({ ...this.pose });
    return this.pose;
  }
  moveTo(x, y) {
    this.pose.x = clamp(x, 0.2, this.widthM - 0.2);
    this.pose.y = clamp(y, 0.2, this.heightM - 0.2);
    this.trail.push({ ...this.pose });
    return this.pose;
  }
  // One ping result. Insufficient pings record nothing on the map: the map
  // holds instead of inventing a wall.
  addPing(echo, t = Date.now()) {
    if (!echo?.available || echo.state === 'insufficient') {
      return { mapped: false, reason: echo?.reason ?? 'insufficient data' };
    }
    const rec = {
      x: this.pose.x, y: this.pose.y, heading: this.pose.heading,
      rangeM: echo.rangeM, confidence: echo.confidence, t,
    };
    this.pings.push(rec);
    this.grid.updateBeam(rec.x, rec.y, rec.heading, rec.rangeM, true,
      Math.max(0.15, echo.confidence));
    return { mapped: true, reflector: {
      x: rec.x + Math.cos(rec.heading) * rec.rangeM,
      y: rec.y + Math.sin(rec.heading) * rec.rangeM,
    } };
  }
  reset() {
    this.grid.reset(); this.pings = []; this.steps = 0;
    this.trail = [{ ...this.pose }];
  }
}

// Motion parallax: the same strong reflector ranged from several poses
// trilaterates to a position. Needs geometric spread; collinear poses or
// too few pings return low confidence instead of a fake fix.
export function trilaterateReflector(pings, bounds) {
  const usable = (pings ?? []).filter((p) => p.rangeM > 0);
  if (usable.length < 3) {
    return { available: false, confidence: 0,
      reason: `Need >= 3 pings from different positions (have ${usable.length}).` };
  }
  // Pose spread: max pairwise distance between ping positions.
  let spread = 0;
  for (let i = 0; i < usable.length; i++) {
    for (let j = i + 1; j < usable.length; j++) {
      spread = Math.max(spread,
        Math.hypot(usable[i].x - usable[j].x, usable[i].y - usable[j].y));
    }
  }
  const cost = (x, y) => usable.reduce((acc, p) => {
    const d = Math.hypot(x - p.x, y - p.y);
    return acc + (p.confidence ?? 0.5) * (d - p.rangeM) ** 2;
  }, 0);
  let best = { x: (bounds.x0 + bounds.x1) / 2, y: (bounds.y0 + bounds.y1) / 2 };
  let bestCost = cost(best.x, best.y);
  let step = Math.max(bounds.x1 - bounds.x0, bounds.y1 - bounds.y0) / 20;
  for (let iter = 0; iter < 80 && step > 0.005; iter++) {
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
  const residualM = Math.sqrt(bestCost
    / usable.reduce((a, p) => a + (p.confidence ?? 0.5), 0));
  const geometry = clamp(spread / 2.5, 0, 1); // ~2.5 m of movement = good parallax
  const confidence = clamp(geometry * clamp(1 - residualM / 0.8, 0, 1), 0, 1);
  return {
    available: confidence >= 0.15,
    x: best.x, y: best.y, residualM, poseSpreadM: spread,
    pingCount: usable.length, confidence,
    state: confidence < 0.15 ? 'insufficient'
      : confidence < 0.45 ? 'degraded' : 'tracking',
    reason: confidence < 0.15
      ? 'Pings do not agree on one reflector yet; keep moving slowly.'
      : null,
  };
}

// Step detection from devicemotion magnitude samples: threshold crossings
// with a refractory period. Pure and testable; the app feeds live samples.
export function detectSteps(magnitudes, {
  threshold = 11.5, refractorySamples = 18,
} = {}) {
  let steps = 0, lastStep = -Infinity;
  for (let i = 1; i < magnitudes.length - 1; i++) {
    if (magnitudes[i] > threshold
      && magnitudes[i] >= magnitudes[i - 1]
      && magnitudes[i] >= magnitudes[i + 1]
      && i - lastStep > refractorySamples) {
      steps++; lastStep = i;
    }
  }
  return steps;
}

// Compass heading from a DeviceOrientation event. iOS exposes
// webkitCompassHeading (degrees clockwise from north); elsewhere alpha is
// counter-clockwise from north. Returns radians in map convention
// (0 = east, counter-clockwise positive) or null when unavailable.
export function headingFromOrientation(event) {
  if (!event) return null;
  let compassDeg = null;
  if (typeof event.webkitCompassHeading === 'number'
    && Number.isFinite(event.webkitCompassHeading)) {
    compassDeg = event.webkitCompassHeading;
  } else if (typeof event.alpha === 'number' && Number.isFinite(event.alpha)) {
    compassDeg = (360 - event.alpha) % 360;
  }
  if (compassDeg == null) return null;
  // North (0 deg compass) -> map +y (pi/2); east (90) -> map +x (0).
  return Math.PI / 2 - compassDeg * Math.PI / 180;
}
