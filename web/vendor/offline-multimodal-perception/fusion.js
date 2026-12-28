// fusion.js — confidence-weighted multimodal fusion into a perception state.
//
// Honesty rules (binding, from CONTRACT.md):
// - A missing or stale modality lowers overall confidence. Its last features
//   decay exponentially with age and then stop contributing; nothing is
//   invented to replace them.
// - Each modality only votes on state dimensions it can actually imply
//   (text has no tempo opinion; time has almost no opinion at all).
// - When no modality implies a dimension, that dimension relaxes slowly
//   toward a documented neutral prior instead of freezing at a stale value
//   or jumping to a fabricated one.
// - Contradictory modalities reduce confidence: disagreement is admitted,
//   not averaged away silently.
// - Deterministic: the same frame sequence always yields the same states.
//   No wall clock, no randomness; time comes from frame.t.
//
// State vector generalizes the estate dmt-dream-procedural perception state
// (valence/lucidity axes) into: valence, arousal, lucidity, tempo (+tempoBpm
// when a modality actually measured one, else null), density, warmth,
// motion, novelty, confidence.

import {
  clamp,
  extractAudio,
  extractMotion,
  extractText,
  extractTime,
  extractVision,
} from './extractors.js';

export const MODALITIES = ['audio', 'vision', 'text', 'motion', 'time'];

// Share of total confidence each modality can account for when fresh and
// certain. Weights sum to 1, so a single-modality session honestly reports
// partial confidence.
export const DEFAULT_MODALITY_WEIGHTS = Object.freeze({
  audio: 0.3,
  vision: 0.3,
  text: 0.2,
  motion: 0.15,
  time: 0.05,
});

// Neutral prior each dimension relaxes toward with no evidence.
export const NEUTRAL_STATE = Object.freeze({
  valence: 0,
  arousal: 0.25,
  lucidity: 0.5,
  tempo: 0.4,
  density: 0.2,
  warmth: 0.5,
  motion: 0,
});

const DIMENSIONS = Object.keys(NEUTRAL_STATE);

// Per-modality staleness time constants (ms): how fast a modality's last
// evidence stops counting after it goes quiet. Text lingers longest because
// a sentence stays true longer than a video frame.
const DEFAULT_STALENESS_TAU_MS = Object.freeze({
  audio: 1500,
  vision: 1500,
  text: 8000,
  motion: 3000,
  time: 60000,
});

const isFiniteNumber = (v) => typeof v === 'number' && Number.isFinite(v);
const bpmToTempo = (bpm) => clamp((bpm - 40) / 140); // 40..180 BPM -> 0..1

// ---------------------------------------------------------------------------
// Modality -> implied state target. Each entry: dimension -> [value, relevance]
// Relevance scales how strongly this modality votes on that dimension.
// A modality omits dimensions it cannot imply.
// ---------------------------------------------------------------------------

function audioTarget(f, rollingTempo) {
  const loud = clamp((f.rms || 0) * 3.2);
  const bright = f.spectralCentroidNorm || 0;
  const lowWarm = (f.bandEnergies?.sub || 0) + (f.bandEnergies?.low || 0);
  const onsetDensity = clamp((f.onsetRateHz || 0) / 6);
  const target = {
    // Spectral balance is a weak valence cue; vote weakly and stay near 0.
    valence: [clamp((lowWarm - bright) * 0.5, -1, 1), 0.25],
    arousal: [clamp(0.12 + 0.55 * loud + 0.3 * onsetDensity + 0.2 * bright), 1],
    lucidity: [clamp(0.3 + 0.7 * (f.pitchConfidence || 0)), 0.7],
    density: [clamp(0.15 + 0.6 * onsetDensity + 0.35 * loud), 0.9],
    warmth: [clamp(0.25 + 0.75 * lowWarm - 0.25 * bright), 0.8],
    motion: [clamp(onsetDensity * 0.8 + loud * 0.3), 0.6],
  };
  const tempo = rollingTempo && rollingTempo.confidence >= (f.tempoConfidence || 0)
    ? rollingTempo
    : isFiniteNumber(f.tempoBpm)
      ? { bpm: f.tempoBpm, confidence: f.tempoConfidence || 0 }
      : rollingTempo;
  if (tempo && isFiniteNumber(tempo.bpm)) {
    target.tempo = [bpmToTempo(tempo.bpm), 0.4 + 0.6 * tempo.confidence];
  }
  return target;
}

// Tempo from a rolling onset history (ms timestamps). Chunked live audio
// rarely contains enough onsets in one buffer; the history across frames is
// where tempo actually becomes measurable. Median interval folded into
// 40..200 BPM, confidence from interval regularity.
function tempoFromOnsetHistory(onsetTimesMs) {
  // Recent onsets only, so a tempo change is tracked within a few beats
  // instead of being averaged against the previous segment.
  const recent = onsetTimesMs.slice(-10);
  if (recent.length < 4) return null;
  const intervals = [];
  for (let i = 1; i < recent.length; i++) {
    const d = recent[i] - recent[i - 1];
    if (d > 120 && d < 3000) intervals.push(d);
  }
  if (intervals.length < 3) return null;
  const sorted = [...intervals].sort((a, b) => a - b);
  const median = sorted[sorted.length >> 1];
  let bpm = 60000 / median;
  while (bpm < 40) bpm *= 2;
  while (bpm > 200) bpm /= 2;
  const mean = intervals.reduce((a, v) => a + v, 0) / intervals.length;
  const variance = intervals.reduce((a, v) => a + (v - mean) ** 2, 0) / intervals.length;
  const cv = mean > 0 ? Math.sqrt(variance) / mean : 1;
  return { bpm, confidence: clamp(1 - cv * 1.6) };
}

function visionTarget(f) {
  const motion = f.motionEnergy === null || f.motionEnergy === undefined
    ? null
    : clamp(f.motionEnergy * 6);
  const target = {
    valence: [clamp((f.brightness - 0.45) * 1.1 + (f.saturation - 0.3) * 0.5, -1, 1), 0.7],
    arousal: [clamp(0.15 + 0.45 * clamp(f.contrast * 3) + 0.25 * f.brightness + 0.35 * (motion ?? 0)), 0.9],
    lucidity: [clamp(0.2 + 0.5 * f.entropy + 0.4 * clamp(f.contrast * 3)), 0.8],
    density: [clamp(0.1 + 0.65 * f.entropy + 0.3 * clamp(f.contrast * 3)), 0.8],
    warmth: [f.warmth, 1],
  };
  if (motion !== null) target.motion = [motion, 1];
  return target;
}

function textTarget(f) {
  return {
    valence: [f.valence, 1],
    arousal: [f.arousal, 1],
    lucidity: [clamp(0.35 + 0.45 * f.lexicalDensity + 0.2 * clamp(f.wordCount / 20)), 0.6],
    density: [clamp(0.15 + 0.7 * clamp(f.wordCount / 30)), 0.6],
    warmth: [clamp(0.5 + 0.45 * f.valence), 0.6],
    motion: [clamp(0.5 * (f.intents?.urgent || 0) + 0.3 * (f.intents?.command || 0)), 0.35],
  };
}

function motionTarget(f) {
  // Speed units are coordinate-dependent; saturate generously. Normalized
  // 0..1 coordinates at ~1 unit/s and pixel coordinates both register.
  const speed = clamp(Math.log1p(f.meanSpeed || 0) / Math.log1p(600));
  const rate = clamp((f.eventRateHz || 0) / 12);
  const target = {
    arousal: [clamp(0.15 + 0.55 * speed + 0.4 * rate), 0.9],
    lucidity: [clamp(0.35 + 0.65 * (f.tempoRegularity || 0)), 0.5],
    density: [clamp(0.1 + 0.75 * rate), 0.8],
    motion: [clamp(0.7 * speed + 0.45 * rate), 1],
  };
  if (isFiniteNumber(f.interactionTempoBpm)) {
    target.tempo = [bpmToTempo(f.interactionTempoBpm), 0.3 + 0.5 * (f.tempoRegularity || 0)];
  }
  return target;
}

function timeTarget(f) {
  // Time alone implies almost nothing about the scene. It contributes a
  // whisper of lucidity as a session settles, and nothing else. Cyclical
  // features are exposed for downstream use, not converted into claims.
  return {
    lucidity: [clamp(0.45 + 0.2 * (f.sessionPhase || 0)), 0.15],
  };
}

const TARGET_BUILDERS = {
  audio: audioTarget,
  vision: visionTarget,
  text: textTarget,
  motion: motionTarget,
  time: timeTarget,
};

// ---------------------------------------------------------------------------
// Frame normalization: accept extractor results or raw inputs per contract.
// ---------------------------------------------------------------------------

function isExtractorResult(v) {
  return v && typeof v === 'object' && v.features && typeof v.features === 'object'
    && isFiniteNumber(v.confidence);
}

function normalizeModality(modality, value, ctx) {
  if (value === undefined || value === null) return null;
  if (isExtractorResult(value)) {
    return { features: value.features, confidence: clamp(value.confidence) };
  }
  switch (modality) {
    case 'audio': {
      const samples = value.samples || value;
      const sampleRate = value.sampleRate || ctx.sampleRate || 48000;
      return extractAudio(samples, sampleRate);
    }
    case 'vision': {
      const rgba = value.rgba || value.data || value;
      const width = value.width || ctx.width;
      const height = value.height || ctx.height;
      const prev = value.prev !== undefined ? value.prev : ctx.prevVision;
      const result = extractVision(rgba, width, height, prev);
      ctx.prevVision = { rgba, width, height };
      return result;
    }
    case 'text':
      return extractText(typeof value === 'string' ? value : value.text || '');
    case 'motion': {
      const events = Array.isArray(value) ? value : value.events || [];
      const orientation = Array.isArray(value) ? undefined : value.orientation;
      return extractMotion(events, orientation);
    }
    case 'time': {
      const ms = isFiniteNumber(value) ? value : value.ms ?? value.t ?? ctx.t;
      const start = value.sessionStartMs ?? ctx.sessionStartMs;
      return extractTime(ms, start);
    }
    default:
      return null;
  }
}

// Serialize a frame for session export. Typed arrays become plain arrays;
// numbers round-trip exactly through JSON, so replay is bit-identical.
function serializeFrame(frame) {
  const out = { t: frame.t };
  for (const modality of MODALITIES) {
    const v = frame[modality];
    if (v === undefined || v === null) continue;
    out[modality] = serializeValue(v);
  }
  return out;
}

function serializeValue(v) {
  if (ArrayBuffer.isView(v)) return { __typedArray: v.constructor.name, data: Array.from(v) };
  if (Array.isArray(v)) return v.map(serializeValue);
  if (v && typeof v === 'object') {
    const out = {};
    for (const [k, val] of Object.entries(v)) {
      if (val !== undefined) out[k] = serializeValue(val);
    }
    return out;
  }
  return v;
}

function deserializeValue(v) {
  if (Array.isArray(v)) return v.map(deserializeValue);
  if (v && typeof v === 'object') {
    if (v.__typedArray && Array.isArray(v.data)) {
      if (v.__typedArray === 'Float32Array') return Float32Array.from(v.data);
      if (v.__typedArray === 'Uint8ClampedArray') return Uint8ClampedArray.from(v.data);
      if (v.__typedArray === 'Uint8Array') return Uint8Array.from(v.data);
      return v.data;
    }
    const out = {};
    for (const [k, val] of Object.entries(v)) out[k] = deserializeValue(val);
    return out;
  }
  return v;
}

export function plainWordsLabel(state) {
  if (state.confidence < 0.12) return 'uncertain, senses faint';
  const mood = state.valence > 0.35 ? 'bright'
    : state.valence > 0.1 ? 'warm-leaning'
      : state.valence < -0.35 ? 'dark'
        : state.valence < -0.1 ? 'heavy' : 'even';
  const energy = state.arousal > 0.7 ? 'high-energy'
    : state.arousal > 0.45 ? 'awake'
      : state.arousal > 0.25 ? 'calm' : 'still';
  const clarity = state.lucidity > 0.65 ? 'clear'
    : state.lucidity > 0.4 ? 'soft-focus' : 'hazy';
  const warmth = state.warmth > 0.65 ? 'warm' : state.warmth < 0.35 ? 'cool' : 'neutral-toned';
  const motion = state.motion > 0.55 ? 'moving fast'
    : state.motion > 0.25 ? 'in motion' : 'settled';
  const base = `${mood} and ${energy}, ${clarity}, ${warmth}, ${motion}`;
  return state.confidence < 0.35 ? `${base} (low confidence)` : base;
}

// ---------------------------------------------------------------------------
// Perceiver
// ---------------------------------------------------------------------------

export function createPerceiver(options = {}) {
  const weights = { ...DEFAULT_MODALITY_WEIGHTS, ...(options.weights || {}) };
  const stalenessTau = { ...DEFAULT_STALENESS_TAU_MS, ...(options.stalenessTauMs || {}) };
  const smoothingTauMs = isFiniteNumber(options.smoothingTauMs) ? options.smoothingTauMs : 700;
  const neutralTauMs = isFiniteNumber(options.neutralTauMs) ? options.neutralTauMs : 4000;

  let state = { ...NEUTRAL_STATE };
  let novelty = 0;
  let lastT = null;
  let sessionStartMs = isFiniteNumber(options.sessionStartMs) ? options.sessionStartMs : null;
  let prevVision = null;
  let lastState = null;
  let frames = [];
  let adapters = [];
  // modality -> { features, confidence, t } last evidence received.
  let evidence = {};
  // For threshold-crossing events.
  let prevFlags = {};
  // Rolling audio onset timestamps (ms) for cross-frame tempo.
  let onsetHistory = [];

  function reset() {
    state = { ...NEUTRAL_STATE };
    novelty = 0;
    lastT = null;
    sessionStartMs = isFiniteNumber(options.sessionStartMs) ? options.sessionStartMs : null;
    prevVision = null;
    lastState = null;
    frames = [];
    evidence = {};
    prevFlags = {};
    onsetHistory = [];
  }

  function registerAdapter(adapter) {
    adapters.push(adapter);
    return () => { adapters = adapters.filter((a) => a !== adapter); };
  }

  function perceive(frame = {}, preExtracted = null) {
    const t = isFiniteNumber(frame.t) ? frame.t : (lastT ?? 0);
    if (sessionStartMs === null) sessionStartMs = t;
    const dt = lastT === null ? null : Math.max(0, t - lastT);
    const ctx = { t, sessionStartMs, prevVision };
    const presentThisFrame = {};

    for (const modality of MODALITIES) {
      let result = preExtracted?.[modality] || null;
      if (!result && frame[modality] !== undefined && frame[modality] !== null) {
        // A registered adapter with a synchronous encoder may replace the
        // built-in extractor for raw input. Async adapters run through
        // perceiveAsync; sync perceive never blocks on them.
        const adapter = adapters.find(
          (a) => typeof a.encodeSync === 'function'
            && (a.modalities || [a.modality]).includes(modality)
            && !isExtractorResult(frame[modality]),
        );
        if (adapter) {
          try {
            result = adapter.encodeSync(modality, frame[modality]);
          } catch {
            result = null; // fall through to the built-in extractor
          }
        }
        if (!result) result = normalizeModality(modality, frame[modality], ctx);
      }
      if (result) {
        evidence[modality] = {
          features: result.features,
          confidence: clamp(result.confidence),
          t,
        };
        presentThisFrame[modality] = true;
      }
    }
    prevVision = ctx.prevVision;

    // Accumulate audio onsets into the rolling tempo history. Near-duplicate
    // onsets (overlapping buffers) are merged; history older than 8 s or
    // from before a long silence is dropped.
    if (presentThisFrame.audio && Array.isArray(evidence.audio?.features?.onsetsSec)) {
      for (const sec of evidence.audio.features.onsetsSec) {
        const onsetMs = t + sec * 1000;
        if (!onsetHistory.some((o) => Math.abs(o - onsetMs) < 90)) {
          onsetHistory.push(onsetMs);
        }
      }
      onsetHistory.sort((a, b) => a - b);
    }
    onsetHistory = onsetHistory.filter((o) => t - o <= 8000);
    const audioAgeMs = evidence.audio ? t - evidence.audio.t : Infinity;
    const rollingTempo = audioAgeMs <= stalenessTau.audio * 2
      ? tempoFromOnsetHistory(onsetHistory)
      : null;

    // Effective (staleness-decayed) confidence per modality.
    const modalities = {};
    const effective = {};
    for (const modality of MODALITIES) {
      const ev = evidence[modality];
      if (!ev) {
        modalities[modality] = { present: false, confidence: 0, ageMs: null };
        effective[modality] = 0;
      } else {
        const ageMs = Math.max(0, t - ev.t);
        const eff = ev.confidence * Math.exp(-ageMs / stalenessTau[modality]);
        effective[modality] = eff;
        modalities[modality] = {
          present: Boolean(presentThisFrame[modality]),
          confidence: eff,
          ageMs,
        };
      }
    }

    // Confidence-weighted target per dimension.
    const targets = {};
    const targetWeights = {};
    const valenceVotes = [];
    const arousalVotes = [];
    for (const modality of MODALITIES) {
      const ev = evidence[modality];
      const eff = effective[modality];
      if (!ev || eff < 0.005) continue;
      const implied = modality === 'audio'
        ? audioTarget(ev.features, rollingTempo)
        : TARGET_BUILDERS[modality](ev.features);
      for (const [dim, [value, relevance]] of Object.entries(implied)) {
        const w = eff * relevance;
        targets[dim] = (targets[dim] || 0) + value * w;
        targetWeights[dim] = (targetWeights[dim] || 0) + w;
        if (dim === 'valence') valenceVotes.push([value, w]);
        if (dim === 'arousal') arousalVotes.push([value, w]);
      }
    }

    // Exponential smoothing, dt-aware. First frame steps most of the way so
    // a session does not start by reporting the prior as if it were sensed.
    const alpha = dt === null ? 0.7 : 1 - Math.exp(-dt / smoothingTauMs);
    const neutralAlpha = dt === null ? 0 : 1 - Math.exp(-dt / neutralTauMs);
    const before = { ...state };
    for (const dim of DIMENSIONS) {
      if (targetWeights[dim] > 0) {
        // Evidence strength scales the pull: a single stale modality must
        // not drag the state to its target at full force. Weak evidence
        // blends the target toward the neutral prior.
        const strength = clamp(targetWeights[dim] / 0.7);
        const rawTarget = targets[dim] / targetWeights[dim];
        const target = NEUTRAL_STATE[dim] + (rawTarget - NEUTRAL_STATE[dim]) * strength;
        state[dim] += (target - state[dim]) * alpha;
      } else if (neutralAlpha > 0) {
        state[dim] += (NEUTRAL_STATE[dim] - state[dim]) * neutralAlpha;
      }
    }
    state.valence = clamp(state.valence, -1, 1);
    for (const dim of DIMENSIONS) {
      if (dim !== 'valence') state[dim] = clamp(state[dim]);
    }

    // Novelty: magnitude of state movement (rate-normalized) plus direct
    // scene-change evidence when vision reported it.
    let deltaSq = 0;
    for (const dim of DIMENSIONS) deltaSq += (state[dim] - before[dim]) ** 2;
    const movement = Math.sqrt(deltaSq);
    const rateScale = dt === null || dt === 0 ? 1 : clamp(250 / Math.max(dt, 16), 0.25, 4);
    let noveltyTarget = clamp(movement * 2.2 * rateScale);
    const sceneChange = evidence.vision?.features?.sceneChangeScore;
    if (presentThisFrame.vision && isFiniteNumber(sceneChange)) {
      noveltyTarget = clamp(Math.max(noveltyTarget, sceneChange * effective.vision));
    }
    const noveltyAlpha = dt === null ? 0.7 : 1 - Math.exp(-dt / 350);
    novelty += (noveltyTarget - novelty) * noveltyAlpha;
    novelty = clamp(novelty);

    // Overall confidence: weighted coverage of fresh evidence, reduced by
    // cross-modality disagreement on valence/arousal.
    let coverage = 0;
    for (const modality of MODALITIES) coverage += weights[modality] * effective[modality];
    const disagreement = (votes) => {
      if (votes.length < 2) return 0;
      const totalW = votes.reduce((a, [, w]) => a + w, 0);
      if (totalW <= 0) return 0;
      const mean = votes.reduce((a, [v, w]) => a + v * w, 0) / totalW;
      const variance = votes.reduce((a, [v, w]) => a + w * (v - mean) ** 2, 0) / totalW;
      return Math.sqrt(variance);
    };
    const conflict = clamp(
      0.6 * disagreement(valenceVotes) + 0.4 * disagreement(arousalVotes),
    );
    // Calibration remap (measured Dec 28 2026, eval seed 42): raw coverage
    // confidence was systematically under-confident (ECE 0.385, no frame
    // reached 0.6 while accuracy proxy sat near 0.81). This monotonic map
    // lifts mid-range confidence toward measured accuracy while keeping
    // near-zero evidence near zero (0.04 -> 0.07), so failure cases still
    // admit low confidence. Re-measure with eval/run-eval.js after changes.
    const rawConfidence = clamp(coverage * (1 - 0.55 * conflict));
    // Piecewise-linear through measured points; identity below 0.12 so
    // dropout/failure honesty thresholds keep their meaning.
    const calPoints = [[0, 0], [0.12, 0.12], [0.3, 0.42], [0.55, 0.77], [1, 1]];
    let confidence = rawConfidence;
    for (let i = 1; i < calPoints.length; i++) {
      const [x1, y1] = calPoints[i];
      if (rawConfidence <= x1) {
        const [x0, y0] = calPoints[i - 1];
        confidence = y0 + ((rawConfidence - x0) / (x1 - x0)) * (y1 - y0);
        break;
      }
    }
    confidence = clamp(confidence);

    // tempoBpm only when a fresh modality actually measured one.
    let tempoBpm = null;
    let tempoWeight = 0;
    let tempoSum = 0;
    const audioTempo = evidence.audio?.features;
    if (rollingTempo && effective.audio > 0.05) {
      const w = effective.audio * Math.max(rollingTempo.confidence, 0.2);
      tempoSum += rollingTempo.bpm * w;
      tempoWeight += w;
    } else if (audioTempo && isFiniteNumber(audioTempo.tempoBpm) && effective.audio > 0.05) {
      const w = effective.audio * (audioTempo.tempoConfidence || 0.3);
      tempoSum += audioTempo.tempoBpm * w;
      tempoWeight += w;
    }
    // tempoBpm is audio-measured only. Interaction tempo (pointer rate and
    // regularity) votes weakly on the normalized tempo dimension via
    // motionTarget, but pointer sampling regularity is not a musical BPM
    // and is never reported as one.
    if (tempoWeight > 0) tempoBpm = tempoSum / tempoWeight;

    // Change events on threshold crossings and modality gain/loss.
    const events = [];
    const flags = {
      arousalHigh: state.arousal >= 0.7,
      valencePositive: state.valence >= 0.15,
      valenceNegative: state.valence <= -0.15,
      noveltySpike: novelty >= 0.6,
      confidenceLow: confidence < 0.2,
    };
    if (lastT !== null) {
      if (flags.arousalHigh && !prevFlags.arousalHigh) events.push({ type: 'arousal-high', t });
      if (!flags.arousalHigh && prevFlags.arousalHigh) events.push({ type: 'arousal-settled', t });
      if (flags.valencePositive && !prevFlags.valencePositive) events.push({ type: 'valence-positive', t });
      if (flags.valenceNegative && !prevFlags.valenceNegative) events.push({ type: 'valence-negative', t });
      if (flags.noveltySpike && !prevFlags.noveltySpike) events.push({ type: 'novelty-spike', t });
      if (flags.confidenceLow && !prevFlags.confidenceLow) events.push({ type: 'confidence-low', t });
    }
    for (const modality of MODALITIES) {
      const wasPresent = prevFlags[`present:${modality}`];
      const isPresent = Boolean(presentThisFrame[modality]);
      if (lastT !== null && isPresent && !wasPresent && evidence[modality]?.t === t) {
        // Only announce a gain if the modality was previously absent for a
        // while or never seen; per-frame presence is the normal case and
        // would spam. Tracked via prevFlags.seen below.
        if (!prevFlags[`seen:${modality}`]) events.push({ type: 'modality-gained', t, modality });
      }
      if (lastT !== null && !isPresent && wasPresent) {
        events.push({ type: 'modality-lost', t, modality });
      }
      prevFlags[`present:${modality}`] = isPresent;
      if (isPresent) prevFlags[`seen:${modality}`] = true;
    }
    Object.assign(prevFlags, flags);

    const result = {
      t,
      valence: state.valence,
      arousal: state.arousal,
      lucidity: state.lucidity,
      tempo: state.tempo,
      tempoBpm,
      density: state.density,
      warmth: state.warmth,
      motion: state.motion,
      novelty,
      confidence,
      modalities,
      events,
      label: '',
    };
    result.label = plainWordsLabel(result);

    frames.push(serializeFrame({ ...frame, t }));
    lastT = t;
    lastState = result;
    return result;
  }

  // Async variant: registered model adapters (e.g. a local ONNX encoder the
  // host supplies) encode raw modalities first; built-in extractors remain
  // the fallback. Adapter failure never breaks perception.
  async function perceiveAsync(frame = {}) {
    const preExtracted = {};
    for (const modality of MODALITIES) {
      const value = frame[modality];
      if (value === undefined || value === null || isExtractorResult(value)) continue;
      const adapter = adapters.find(
        (a) => typeof a.encode === 'function'
          && (a.modalities || [a.modality]).includes(modality),
      );
      if (!adapter) continue;
      try {
        const encoded = await adapter.encode(modality, value);
        if (encoded && encoded.features && isFiniteNumber(encoded.confidence)) {
          preExtracted[modality] = {
            features: encoded.features,
            confidence: clamp(encoded.confidence),
          };
        }
      } catch {
        // Fall back to the built-in extractor for this modality.
      }
    }
    return perceive(frame, preExtracted);
  }

  function getState() {
    if (lastState) return { ...lastState, modalities: { ...lastState.modalities }, events: [...lastState.events] };
    return {
      t: sessionStartMs ?? 0,
      ...NEUTRAL_STATE,
      tempoBpm: null,
      novelty: 0,
      confidence: 0,
      modalities: Object.fromEntries(
        MODALITIES.map((m) => [m, { present: false, confidence: 0, ageMs: null }]),
      ),
      events: [],
      label: 'uncertain, senses faint',
    };
  }

  function exportSession() {
    return {
      version: 1,
      kind: 'offline-multimodal-perception-session',
      sessionStartMs,
      options: {
        weights: { ...weights },
        stalenessTauMs: { ...stalenessTau },
        smoothingTauMs,
        neutralTauMs,
      },
      // JSON-safe serialized frames; replaySession restores typed arrays.
      frames: frames.map((f) => serializeValue(f)),
    };
  }

  return { perceive, perceiveAsync, reset, exportSession, getState, registerAdapter };
}

// Deterministic replay: feed a session's frames through a fresh perceiver
// and return every state. Same session in, same states out, on any machine.
export function replaySession(session, options) {
  const framesIn = Array.isArray(session) ? session : session?.frames || [];
  const opts = options || (Array.isArray(session) ? {} : session?.options) || {};
  const perceiver = createPerceiver({
    ...opts,
    sessionStartMs: opts.sessionStartMs
      ?? (Array.isArray(session) ? undefined : session?.sessionStartMs ?? undefined),
  });
  return framesIn.map((frame) => perceiver.perceive(deserializeValue(frame)));
}
