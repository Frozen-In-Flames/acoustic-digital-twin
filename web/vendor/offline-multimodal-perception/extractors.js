// extractors.js — local, deterministic feature extraction for each sense.
//
// Every extractor returns { features, confidence } with confidence in 0..1.
// Confidence is an honesty signal, not a quality score: silence, a black or
// flat frame, and empty text all report low/zero confidence so fusion can
// lower its own confidence instead of inventing features that were not sensed.
//
// Lineage: the radix-2 FFT, Hann windowing, spectral-flux onset detection and
// band-energy ideas are adapted from the estate beatbox-to-midi project
// (src/dsp.js, MIT License, Copyright (c) 2026 Aries Hilton). The pitch
// estimator here is normalized autocorrelation (the estate code uses YIN);
// the event-class labels are heuristics, labeled as such in the output.
//
// No facial recognition, no identity templates, no biometric identification.
// Vision features are aggregate scene statistics only.

export const clamp = (v, lo = 0, hi = 1) => (v < lo ? lo : v > hi ? hi : v);
const clampSigned = (v) => clamp(v, -1, 1);
const isFiniteNumber = (v) => typeof v === 'number' && Number.isFinite(v);

// ---------------------------------------------------------------------------
// DSP primitives
// ---------------------------------------------------------------------------

// Iterative radix-2 FFT, in place. re/im must have power-of-two length.
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1;
    for (; j & b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len;
    const wr = Math.cos(a);
    const wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const u = i + k;
        const v = u + len / 2;
        const xr = re[v] * cr - im[v] * ci;
        const xi = re[v] * ci + im[v] * cr;
        re[v] = re[u] - xr;
        im[v] = im[u] - xi;
        re[u] += xr;
        im[u] += xi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

const hannCache = new Map();
function hann(n) {
  let w = hannCache.get(n);
  if (!w) {
    w = Float32Array.from({ length: n }, (_, i) =>
      n === 1 ? 1 : 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
    hannCache.set(n, w);
  }
  return w;
}

// Magnitude spectrum of one Hann-windowed frame starting at `start`.
function magnitudeSpectrum(samples, start, size) {
  const win = hann(size);
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  for (let i = 0; i < size; i++) re[i] = (samples[start + i] || 0) * win[i];
  fft(re, im);
  const mag = new Float64Array(size / 2);
  for (let i = 0; i < size / 2; i++) mag[i] = Math.hypot(re[i], im[i]);
  return mag;
}

// Normalized autocorrelation pitch over the loudest window of the buffer.
// Returns { pitchHz, pitchConfidence } with pitchHz null when no periodic
// component is convincing. Search range 50..1000 Hz.
function autocorrelationPitch(samples, sampleRate) {
  const minLag = Math.max(2, Math.floor(sampleRate / 1000));
  const maxLag = Math.min(Math.floor(sampleRate / 50), samples.length - 2);
  if (maxLag <= minLag || samples.length < 256) {
    return { pitchHz: null, pitchConfidence: 0 };
  }
  const winLen = Math.min(2048, samples.length - maxLag);
  if (winLen < 256) return { pitchHz: null, pitchConfidence: 0 };

  // Pick the highest-energy window so a quiet lead-in does not hide the tone.
  let start = 0;
  let bestEnergy = -1;
  const hop = Math.max(256, Math.floor(winLen / 2));
  for (let s = 0; s + winLen <= samples.length - maxLag; s += hop) {
    let e = 0;
    for (let i = s; i < s + winLen; i += 4) e += samples[i] * samples[i];
    if (e > bestEnergy) { bestEnergy = e; start = s; }
  }

  // Mean-remove the window once.
  const x = new Float64Array(winLen + maxLag);
  let mean = 0;
  for (let i = 0; i < x.length; i++) { x[i] = samples[start + i] || 0; mean += x[i]; }
  mean /= x.length;
  for (let i = 0; i < x.length; i++) x[i] -= mean;

  let energy0 = 0;
  for (let i = 0; i < winLen; i++) energy0 += x[i] * x[i];
  if (energy0 <= 1e-12) return { pitchHz: null, pitchConfidence: 0 };

  const corr = new Float64Array(maxLag + 2);
  for (let lag = minLag; lag <= maxLag + 1; lag++) {
    let sum = 0;
    let energyLag = 0;
    for (let i = 0; i < winLen; i++) {
      sum += x[i] * x[i + lag];
      energyLag += x[i + lag] * x[i + lag];
    }
    corr[lag] = energyLag > 0 ? sum / Math.sqrt(energy0 * energyLag) : 0;
  }

  // First strong local peak, preferring shorter lags (avoids octave-down
  // errors on pure tones where every period multiple correlates ~1).
  let bestLag = -1;
  let bestVal = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    if (corr[lag] > bestVal) { bestVal = corr[lag]; bestLag = lag; }
  }
  if (bestLag < 0 || bestVal < 0.3) return { pitchHz: null, pitchConfidence: clamp(bestVal) };
  // Walk back to the earliest peak within 90% of the best value.
  for (let lag = minLag; lag < bestLag; lag++) {
    if (corr[lag] >= 0.9 * bestVal && corr[lag] >= corr[lag - 1] && corr[lag] >= corr[lag + 1]) {
      bestLag = lag;
      bestVal = corr[lag];
      break;
    }
  }
  // Parabolic interpolation for sub-sample lag.
  const a = corr[bestLag - 1] || corr[bestLag];
  const b = corr[bestLag];
  const c = corr[bestLag + 1] || corr[bestLag];
  const denom = a - 2 * b + c;
  const shift = denom !== 0 ? clamp((0.5 * (a - c)) / denom, -1, 1) : 0;
  return {
    pitchHz: sampleRate / (bestLag + shift),
    pitchConfidence: clamp(bestVal),
  };
}

// Spectral-flux onset detection with an adaptive threshold (estate lineage).
function findOnsets(samples, sampleRate) {
  const N = sampleRate > 16000 ? 1024 : 512;
  const H = N / 2; // ~10 ms flux resolution at 48 kHz; halves FFT count
  if (samples.length < N * 2) return [];
  const flux = [];
  let prev = null;
  for (let s = 0; s + N <= samples.length; s += H) {
    const mag = magnitudeSpectrum(samples, s, N);
    const logMag = new Float64Array(mag.length);
    for (let i = 0; i < mag.length; i++) logMag[i] = Math.log1p(100 * mag[i]);
    if (prev) {
      let f = 0;
      for (let i = 0; i < logMag.length; i++) f += Math.max(0, logMag[i] - prev[i]);
      flux.push(f);
    } else {
      flux.push(0);
    }
    prev = logMag;
  }
  const w = Math.max(2, Math.round((0.1 * sampleRate) / H));
  const gap = Math.max(2, Math.round((0.05 * sampleRate) / H));
  const out = [];
  let last = -gap;
  for (let i = 1; i < flux.length - 1; i++) {
    let mean = 0;
    let count = 0;
    for (let j = Math.max(0, i - w); j < Math.min(flux.length, i + w); j++) {
      mean += flux[j];
      count++;
    }
    mean /= Math.max(1, count);
    if (
      flux[i] > flux[i - 1] &&
      flux[i] >= flux[i + 1] &&
      flux[i] > 1.5 * mean + 1.2 &&
      i - last >= gap
    ) {
      out.push((i * H + N / 2) / sampleRate);
      last = i;
    }
  }
  return out;
}

// Tempo from onset intervals: median interval folded into 40..200 BPM, with
// confidence from interval regularity. Null when there is not enough evidence.
function tempoFromOnsets(onsetsSec) {
  if (!onsetsSec || onsetsSec.length < 3) return { tempoBpm: null, tempoConfidence: 0 };
  const intervals = [];
  for (let i = 1; i < onsetsSec.length; i++) {
    const d = onsetsSec[i] - onsetsSec[i - 1];
    if (d > 0.12 && d < 3) intervals.push(d);
  }
  if (intervals.length < 2) return { tempoBpm: null, tempoConfidence: 0 };
  const sorted = [...intervals].sort((a, b) => a - b);
  const median = sorted[sorted.length >> 1];
  let bpm = 60 / median;
  while (bpm < 40) bpm *= 2;
  while (bpm > 200) bpm /= 2;
  const mean = intervals.reduce((a, v) => a + v, 0) / intervals.length;
  const variance = intervals.reduce((a, v) => a + (v - mean) ** 2, 0) / intervals.length;
  const cv = mean > 0 ? Math.sqrt(variance) / mean : 1;
  return { tempoBpm: bpm, tempoConfidence: clamp(1 - cv * 1.6) };
}

// ---------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------

export function extractAudio(samples, sampleRate = 48000) {
  const sr = isFiniteNumber(sampleRate) && sampleRate > 0 ? sampleRate : 48000;
  const x = samples && samples.length ? samples : new Float32Array(0);
  const durationSec = x.length / sr;

  if (x.length === 0) {
    return {
      confidence: 0,
      features: {
        durationSec: 0, rms: 0, peak: 0, loudnessDbfs: null,
        zeroCrossingRate: 0, spectralCentroidHz: null, spectralCentroidNorm: 0,
        spectralFlatness: 0,
        bandEnergies: { sub: 0, low: 0, mid: 0, high: 0, air: 0 },
        pitchHz: null, pitchConfidence: 0,
        onsetCount: 0, onsetsSec: [], onsetRateHz: 0,
        tempoBpm: null, tempoConfidence: 0,
        eventClass: 'silence', eventClassIsHeuristic: true,
      },
    };
  }

  let sumSq = 0;
  let peak = 0;
  let crossings = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    sumSq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
    if (i > 0 && (v < 0) !== (x[i - 1] < 0)) crossings++;
  }
  const rms = Math.sqrt(sumSq / x.length);
  const zeroCrossingRate = crossings / x.length; // per sample, 0..1

  // Spectral shape from the loudest 2048-sample frame (or the whole buffer
  // zero-padded to the next power of two when shorter).
  let fftSize = 2048;
  while (fftSize > x.length && fftSize > 256) fftSize >>= 1;
  let frameStart = 0;
  if (x.length > fftSize) {
    let best = -1;
    for (let s = 0; s + fftSize <= x.length; s += fftSize >> 1) {
      let e = 0;
      for (let i = s; i < s + fftSize; i += 8) e += x[i] * x[i];
      if (e > best) { best = e; frameStart = s; }
    }
  }
  const mag = magnitudeSpectrum(x, frameStart, fftSize);
  const binHz = sr / fftSize;
  const bands = { sub: 0, low: 0, mid: 0, high: 0, air: 0 };
  let totalPower = 0;
  let centroidSum = 0;
  let logSum = 0;
  let magSum = 0;
  for (let i = 1; i < mag.length; i++) {
    const f = i * binHz;
    const p = mag[i] * mag[i];
    totalPower += p;
    centroidSum += p * f;
    logSum += Math.log(mag[i] + 1e-12);
    magSum += mag[i];
    if (f < 60) bands.sub += p;
    else if (f < 250) bands.low += p;
    else if (f < 2000) bands.mid += p;
    else if (f < 6000) bands.high += p;
    else bands.air += p;
  }
  const bandEnergies = {};
  for (const k of Object.keys(bands)) {
    bandEnergies[k] = totalPower > 0 ? bands[k] / totalPower : 0;
  }
  const spectralCentroidHz = totalPower > 0 ? centroidSum / totalPower : null;
  const spectralFlatness = magSum > 0
    ? clamp(Math.exp(logSum / (mag.length - 1)) / (magSum / (mag.length - 1)))
    : 0;

  const { pitchHz, pitchConfidence } = rms > 1e-4
    ? autocorrelationPitch(x, sr)
    : { pitchHz: null, pitchConfidence: 0 };
  const onsetsSec = rms > 1e-4 ? findOnsets(x, sr) : [];
  const { tempoBpm, tempoConfidence } = tempoFromOnsets(onsetsSec);

  // Beatbox-ish event class: a labeled heuristic over band balance, flatness,
  // zero-crossing rate and periodicity. Not a trained classifier.
  let eventClass = 'unknown';
  if (rms < 1e-4) eventClass = 'silence';
  else if (bandEnergies.sub + bandEnergies.low > 0.55 && (spectralCentroidHz ?? 0) < 500) eventClass = 'kick-like';
  else if (bandEnergies.high + bandEnergies.air > 0.45 && zeroCrossingRate > 0.08) eventClass = 'hat-like';
  else if (spectralFlatness > 0.35 && bandEnergies.mid > 0.25) eventClass = 'snare-like';
  else if (pitchHz !== null && pitchConfidence > 0.6) eventClass = 'tonal-like';

  // Confidence: level above a noise-floor proxy, boosted by periodicity.
  // Silence is near zero; a loud periodic tone approaches 1.
  const levelConfidence = clamp((Math.log10(rms + 1e-9) + 4) / 3.5); // rms 1e-4 -> 0, ~0.03 -> 1
  const confidence = clamp(0.75 * levelConfidence + 0.25 * pitchConfidence * levelConfidence);

  return {
    confidence,
    features: {
      durationSec,
      rms,
      peak,
      loudnessDbfs: rms > 0 ? 20 * Math.log10(rms) : null,
      zeroCrossingRate,
      spectralCentroidHz,
      spectralCentroidNorm: spectralCentroidHz ? clamp(spectralCentroidHz / 8000) : 0,
      spectralFlatness,
      bandEnergies,
      pitchHz,
      pitchConfidence,
      onsetCount: onsetsSec.length,
      onsetsSec,
      onsetRateHz: durationSec > 0 ? onsetsSec.length / durationSec : 0,
      tempoBpm,
      tempoConfidence,
      eventClass,
      eventClassIsHeuristic: true,
    },
  };
}

// ---------------------------------------------------------------------------
// Vision (aggregate scene statistics only; no faces, no identity)
// ---------------------------------------------------------------------------

export function extractVision(rgba, width, height, prev) {
  const w = Math.floor(width) || 0;
  const h = Math.floor(height) || 0;
  const px = rgba && rgba.length ? rgba : null;
  if (!px || w <= 0 || h <= 0 || px.length < w * h * 4) {
    return {
      confidence: 0,
      features: {
        brightness: 0, contrast: 0, saturation: 0, warmth: 0.5,
        redBlueRatio: null, dominantPalette: [], entropy: 0,
        motionEnergy: null, motionDirection: null, sceneChangeScore: null,
        hasPrevious: false,
      },
    };
  }

  const n = w * h;
  let sumL = 0;
  let sumL2 = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumSat = 0;
  const hist = new Float64Array(16);
  const paletteCounts = new Map();
  for (let i = 0; i < n; i++) {
    const r = px[i * 4];
    const g = px[i * 4 + 1];
    const b = px[i * 4 + 2];
    const l = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
    sumL += l;
    sumL2 += l * l;
    sumR += r;
    sumG += g;
    sumB += b;
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    sumSat += mx > 0 ? (mx - mn) / mx : 0;
    hist[Math.min(15, Math.floor(l * 16))]++;
    // Quantize to 3 bits/channel for a stable dominant palette.
    const key = ((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5);
    paletteCounts.set(key, (paletteCounts.get(key) || 0) + 1);
  }
  const brightness = sumL / n;
  const variance = Math.max(0, sumL2 / n - brightness * brightness);
  const contrast = Math.sqrt(variance); // luminance std-dev, 0..~0.5
  const saturation = sumSat / n;
  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const redBlueRatio = meanB > 0.5 ? meanR / meanB : null;
  // Color-temperature proxy: R/B ratio mapped through a saturating curve.
  // warmth 0.5 = neutral (R == B), -> 1 warm (red-dominant), -> 0 cool.
  const warmth = redBlueRatio === null
    ? (meanR > 0.5 ? 1 : 0.5)
    : clamp(redBlueRatio / (1 + redBlueRatio));

  let entropy = 0;
  for (let i = 0; i < 16; i++) {
    if (hist[i] > 0) {
      const p = hist[i] / n;
      entropy -= p * Math.log2(p);
    }
  }
  entropy /= 4; // normalize by max entropy of 16 bins

  const dominantPalette = [...paletteCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .map(([key, count]) => {
      const r = (((key >> 6) & 7) << 5) + 16;
      const g = (((key >> 3) & 7) << 5) + 16;
      const b = ((key & 7) << 5) + 16;
      return { r, g, b, fraction: count / n };
    });

  // Motion vs previous frame: mean absolute luminance difference, plus a
  // direction from the signed-difference centroids (brightening centroid
  // minus darkening centroid points along the motion).
  let prevPx = null;
  if (prev) {
    if (prev.length && prev.length >= n * 4) prevPx = prev;
    else if (prev.rgba && prev.rgba.length >= n * 4) prevPx = prev.rgba;
  }
  let motionEnergy = null;
  let motionDirection = null;
  let sceneChangeScore = null;
  if (prevPx) {
    let absSum = 0;
    let posW = 0; let posX = 0; let posY = 0;
    let negW = 0; let negX = 0; let negY = 0;
    let changed = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const cur = (0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]) / 255;
        const old = (0.2126 * prevPx[i] + 0.7152 * prevPx[i + 1] + 0.0722 * prevPx[i + 2]) / 255;
        const d = cur - old;
        absSum += Math.abs(d);
        if (Math.abs(d) > 0.15) changed++;
        if (d > 0.02) { posW += d; posX += d * x; posY += d * y; }
        else if (d < -0.02) { negW += -d; negX += -d * x; negY += -d * y; }
      }
    }
    motionEnergy = absSum / n;
    sceneChangeScore = clamp(changed / n + motionEnergy);
    if (posW > 0 && negW > 0) {
      const dx = posX / posW - negX / negW;
      const dy = posY / posW - negY / negW;
      const magnitude = Math.hypot(dx, dy);
      motionDirection = magnitude > 0.5
        ? { x: dx / magnitude, y: dy / magnitude, angleRad: Math.atan2(dy, dx), magnitudePx: magnitude }
        : { x: 0, y: 0, angleRad: null, magnitudePx: magnitude };
    } else {
      motionDirection = { x: 0, y: 0, angleRad: null, magnitudePx: 0 };
    }
  }

  // Confidence from information content: black/flat frames are degenerate.
  const degeneracy = brightness < 0.01 && contrast < 0.01;
  const confidence = degeneracy
    ? 0.03
    : clamp(0.15 + 0.55 * clamp(contrast * 4) + 0.3 * entropy);

  return {
    confidence,
    features: {
      brightness,
      contrast,
      saturation,
      warmth,
      redBlueRatio,
      meanColor: { r: meanR, g: meanG, b: meanB },
      dominantPalette,
      entropy,
      motionEnergy,
      motionDirection,
      sceneChangeScore,
      hasPrevious: Boolean(prevPx),
    },
  };
}

// ---------------------------------------------------------------------------
// Text (local lexicon; no model weights, no network)
// ---------------------------------------------------------------------------

const POSITIVE = new Set(('love loved loving happy joy joyful glad great amazing wonderful beautiful ' +
  'good best brilliant calm peaceful warm bright hope hopeful grateful thanks thank win winning ' +
  'free freedom alive strong proud excited fun smile smiling light dream dreams golden sweet ' +
  'perfect magic magical rise rising shine shining blessed blessing peace harmony').split(' '));
const NEGATIVE = new Set(('hate hated sad pain painful hurt hurting dark darkness fear afraid scared ' +
  'angry anger rage bad worst terrible awful horrible broken lost lonely alone cry crying tears ' +
  'death dead kill dying suffer suffering cold empty hopeless tired sick ill wrong fail failure ' +
  'trapped stuck numb bleed bleeding wound wounds grief sorry regret shame guilty anxious').split(' '));
const AROUSAL_WORDS = new Set(('fire burning explosive scream screaming shout shouting loud louder ' +
  'fast faster run running jump wild crazy insane intense urgent now hurry rush explode blast ' +
  'storm thunder lightning electric shock heartbeat racing pounding').split(' '));
const CALM_WORDS = new Set(('calm peaceful peace slow slowly gentle soft quiet breathe breathing rest ' +
  'sleep sleeping still serene tranquil ease easy relax relaxing drift floating').split(' '));
const INTENSIFIERS = new Set(['very', 'really', 'so', 'extremely', 'totally', 'absolutely', 'super', 'truly']);
const NEGATORS = new Set(['not', 'no', 'never', "don't", 'dont', "can't", 'cant', "won't", 'wont', 'without']);
const INTENT_KEYWORDS = {
  greeting: ['hello', 'hi', 'hey', 'yo', 'greetings', 'welcome'],
  music: ['song', 'music', 'beat', 'track', 'album', 'melody', 'rhythm', 'bass', 'sing', 'rap', 'verse', 'hook', 'tempo'],
  calm: [...CALM_WORDS],
  urgent: ['urgent', 'now', 'hurry', 'quick', 'quickly', 'immediately', 'emergency', 'asap', 'help'],
  command: ['play', 'stop', 'start', 'make', 'build', 'show', 'give', 'tell', 'open', 'close', 'turn', 'set', 'go'],
};

export function extractText(text) {
  const raw = typeof text === 'string' ? text : '';
  const trimmed = raw.trim();
  if (!trimmed) {
    return {
      confidence: 0,
      features: {
        valence: 0, arousal: 0, positiveCount: 0, negativeCount: 0,
        intents: { question: 0, command: 0, greeting: 0, music: 0, calm: 0, urgent: 0 },
        dominantIntent: null, wordCount: 0, charCount: 0, avgWordLength: 0,
        lexicalDensity: 0, punctuationDensity: 0, capsRatio: 0, exclamationCount: 0,
      },
    };
  }

  const words = trimmed.toLowerCase().match(/[a-z']+/g) || [];
  const wordCount = words.length;
  let pos = 0;
  let neg = 0;
  let arousalHits = 0;
  let calmHits = 0;
  let negateNext = false;
  let intensifyNext = 1;
  const intentHits = { question: 0, command: 0, greeting: 0, music: 0, calm: 0, urgent: 0 };
  const intentSets = {};
  for (const [k, list] of Object.entries(INTENT_KEYWORDS)) intentSets[k] = new Set(list);

  for (const word of words) {
    if (NEGATORS.has(word)) { negateNext = true; continue; }
    if (INTENSIFIERS.has(word)) { intensifyNext = 1.6; continue; }
    let p = POSITIVE.has(word) ? 1 : 0;
    let q = NEGATIVE.has(word) ? 1 : 0;
    if (negateNext) [p, q] = [q, p];
    pos += p * intensifyNext;
    neg += q * intensifyNext;
    if (AROUSAL_WORDS.has(word)) arousalHits++;
    if (CALM_WORDS.has(word)) calmHits++;
    for (const k of Object.keys(intentSets)) if (intentSets[k].has(word)) intentHits[k]++;
    negateNext = false;
    intensifyNext = 1;
  }

  const exclamationCount = (raw.match(/!/g) || []).length;
  const questionCount = (raw.match(/\?/g) || []).length;
  const punctuationCount = (raw.match(/[.!?,;:]/g) || []).length;
  const letters = raw.match(/[A-Za-z]/g) || [];
  const caps = raw.match(/[A-Z]/g) || [];
  const capsRatio = letters.length ? caps.length / letters.length : 0;

  if (questionCount > 0) intentHits.question += questionCount;
  const intents = {};
  for (const k of Object.keys(intentHits)) {
    intents[k] = clamp(intentHits[k] / Math.max(1, Math.sqrt(wordCount)));
  }
  let dominantIntent = null;
  let bestIntent = 0.15;
  for (const [k, v] of Object.entries(intents)) {
    if (v > bestIntent) { bestIntent = v; dominantIntent = k; }
  }

  const sentimentTotal = pos + neg;
  const valence = sentimentTotal > 0 ? clampSigned((pos - neg) / (sentimentTotal + 1)) : 0;
  const arousal = clamp(
    0.18 +
    0.34 * clamp(arousalHits / Math.max(1, Math.sqrt(wordCount))) +
    0.16 * clamp(exclamationCount / 3) +
    0.18 * clamp(capsRatio * 1.5) +
    0.14 * clamp(Math.abs(valence)) -
    0.3 * clamp(calmHits / Math.max(1, Math.sqrt(wordCount))),
  );

  const unique = new Set(words).size;
  // Confidence grows with evidence: lexicon hits and length. Text with no
  // lexicon signal still carries intent/length information, at lower trust.
  const confidence = clamp(
    0.25 * clamp(wordCount / 8) + 0.75 * clamp(sentimentTotal / 3 + Math.max(...Object.values(intents)) * 0.5),
  );

  return {
    confidence,
    features: {
      valence,
      arousal,
      positiveCount: pos,
      negativeCount: neg,
      intents,
      dominantIntent,
      wordCount,
      charCount: raw.length,
      avgWordLength: wordCount ? words.reduce((a, w) => a + w.length, 0) / wordCount : 0,
      lexicalDensity: wordCount ? unique / wordCount : 0,
      punctuationDensity: raw.length ? punctuationCount / raw.length : 0,
      capsRatio,
      exclamationCount,
      questionCount,
    },
  };
}

// ---------------------------------------------------------------------------
// Motion (pointer/touch events + optional device orientation)
// ---------------------------------------------------------------------------

export function extractMotion(events, orientation) {
  const list = Array.isArray(events)
    ? events.filter((e) => e && isFiniteNumber(e.t) && isFiniteNumber(e.x) && isFiniteNumber(e.y))
      .slice()
      .sort((a, b) => a.t - b.t)
    : [];

  const tilt = (() => {
    if (!orientation || typeof orientation !== 'object') return null;
    const beta = isFiniteNumber(orientation.beta) ? orientation.beta : null;
    const gamma = isFiniteNumber(orientation.gamma) ? orientation.gamma : null;
    const alpha = isFiniteNumber(orientation.alpha) ? orientation.alpha : null;
    if (beta === null && gamma === null && alpha === null) return null;
    const tiltMagnitude = clamp(Math.hypot(beta || 0, gamma || 0) / 90);
    return {
      alpha, beta, gamma,
      betaNorm: beta === null ? null : clampSigned(beta / 90),
      gammaNorm: gamma === null ? null : clampSigned(gamma / 90),
      tiltMagnitude,
    };
  })();

  if (list.length === 0) {
    return {
      confidence: tilt ? 0.25 : 0,
      features: {
        eventCount: 0, durationMs: 0, eventRateHz: 0, meanSpeed: 0, maxSpeed: 0,
        pathLength: 0, displacement: 0, direction: null, directionEntropy: 0,
        interactionTempoBpm: null, tempoRegularity: 0, orientation: tilt,
      },
    };
  }

  const durationMs = list[list.length - 1].t - list[0].t;
  let pathLength = 0;
  let speedSum = 0;
  let speedCount = 0;
  let maxSpeed = 0;
  const directionBins = new Float64Array(8);
  const intervals = [];
  for (let i = 1; i < list.length; i++) {
    const dx = list[i].x - list[i - 1].x;
    const dy = list[i].y - list[i - 1].y;
    const dt = list[i].t - list[i - 1].t;
    const dist = Math.hypot(dx, dy);
    pathLength += dist;
    if (dt > 0) {
      intervals.push(dt);
      const speed = dist / (dt / 1000); // coordinate-units per second
      speedSum += speed;
      speedCount++;
      if (speed > maxSpeed) maxSpeed = speed;
    }
    if (dist > 1e-9) {
      const bin = Math.floor(((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI)) * 8) % 8;
      directionBins[bin] += dist;
    }
  }
  const displacement = Math.hypot(
    list[list.length - 1].x - list[0].x,
    list[list.length - 1].y - list[0].y,
  );
  const direction = displacement > 1e-9
    ? {
        x: (list[list.length - 1].x - list[0].x) / displacement,
        y: (list[list.length - 1].y - list[0].y) / displacement,
        angleRad: Math.atan2(list[list.length - 1].y - list[0].y, list[list.length - 1].x - list[0].x),
      }
    : null;

  let directionEntropy = 0;
  if (pathLength > 0) {
    for (let i = 0; i < 8; i++) {
      if (directionBins[i] > 0) {
        const p = directionBins[i] / pathLength;
        directionEntropy -= p * Math.log2(p);
      }
    }
    directionEntropy /= 3; // max entropy of 8 bins
  }

  let interactionTempoBpm = null;
  let tempoRegularity = 0;
  if (intervals.length >= 2) {
    const sorted = [...intervals].sort((a, b) => a - b);
    const median = sorted[sorted.length >> 1];
    if (median > 0) {
      let bpm = 60000 / median;
      while (bpm < 40) bpm *= 2;
      while (bpm > 200) bpm /= 2;
      interactionTempoBpm = bpm;
    }
    const mean = intervals.reduce((a, v) => a + v, 0) / intervals.length;
    const variance = intervals.reduce((a, v) => a + (v - mean) ** 2, 0) / intervals.length;
    tempoRegularity = mean > 0 ? clamp(1 - (Math.sqrt(variance) / mean) * 1.4) : 0;
  }

  const eventRateHz = durationMs > 0 ? (list.length / durationMs) * 1000 : 0;
  const confidence = clamp(
    0.2 + 0.5 * clamp(list.length / 12) + 0.3 * clamp(durationMs / 1000),
  );

  return {
    confidence: list.length === 1 ? Math.min(confidence, 0.2) : confidence,
    features: {
      eventCount: list.length,
      durationMs,
      eventRateHz,
      meanSpeed: speedCount ? speedSum / speedCount : 0,
      maxSpeed,
      pathLength,
      displacement,
      direction,
      directionEntropy,
      interactionTempoBpm,
      tempoRegularity,
      orientation: tilt,
    },
  };
}

// ---------------------------------------------------------------------------
// Time (cyclical features only; circadian-neutral, no health claims)
// ---------------------------------------------------------------------------

export function extractTime(dateOrMs, sessionStartMs) {
  const ms = dateOrMs instanceof Date
    ? dateOrMs.getTime()
    : isFiniteNumber(dateOrMs) ? dateOrMs : null;
  if (ms === null) {
    return {
      confidence: 0,
      features: {
        sessionElapsedMs: null, sessionPhase: 0, sessionPhaseLabel: 'unknown',
        timeOfDayFraction: null, dayCycleSin: 0, dayCycleCos: 0,
        hourUtc: null, minuteUtc: null,
      },
    };
  }
  const start = isFiniteNumber(sessionStartMs) ? sessionStartMs : ms;
  const sessionElapsedMs = Math.max(0, ms - start);
  // Saturating phase: 0 at start, ~0.63 at 10 minutes, approaching 1.
  const sessionPhase = 1 - Math.exp(-sessionElapsedMs / 600000);
  const sessionPhaseLabel = sessionElapsedMs < 60000
    ? 'opening'
    : sessionElapsedMs < 600000 ? 'settling' : 'established';
  // UTC keeps replay deterministic across machines/timezones.
  const dayMs = ((ms % 86400000) + 86400000) % 86400000;
  const timeOfDayFraction = dayMs / 86400000;
  const angle = 2 * Math.PI * timeOfDayFraction;
  return {
    confidence: 1,
    features: {
      sessionElapsedMs,
      sessionPhase,
      sessionPhaseLabel,
      timeOfDayFraction,
      dayCycleSin: Math.sin(angle),
      dayCycleCos: Math.cos(angle),
      hourUtc: Math.floor(dayMs / 3600000),
      minuteUtc: Math.floor((dayMs % 3600000) / 60000),
    },
  };
}
