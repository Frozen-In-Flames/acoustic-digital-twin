// Shared measurement contract: acoustic-measurement/1
//
// One shape for every measurement this estate produces, whether it came
// from the room instrument, the robotics simulation, or a live phone mic:
// timestamped, modality-tagged, unit-carrying, confidence-bearing, and
// source-labeled so simulation evidence is never confused with live
// evidence. Documented in docs/MEASUREMENT-CONTRACT.md. Versioned: any
// breaking shape change bumps the version string.
//
// A contract frame:
// {
//   contract: 'acoustic-measurement/1',
//   t: <ms epoch or session ms>,
//   source: 'simulation' | 'live-mic' | 'room-instrument' | 'file',
//   measurements: [ Measurement, ... ],
//   state: { ...perception state vector, nulls where not implied } | null,
// }
// A Measurement:
// {
//   t, modality: 'acoustic'|'motion'|'time',
//   kind: 'range'|'bearing'|'rt60-band'|'level'|'spectrum-band'|
//         'occupancy'|'speed'|'heading'|'confidence',
//   value: number|null, unit: 'm'|'rad'|'s'|'dBFS'|'ratio'|'m/s',
//   confidence: 0..1, state: 'tracking'|'degraded'|'insufficient',
//   pose: {x,y,heading}|null, meta: {...}
// }
// value:null with state:'insufficient' is how "we measured and could not
// tell" is represented. It is never replaced by an invented number.

import { clamp } from './robotics.js';

export const CONTRACT_VERSION = 'acoustic-measurement/1';

export const MEASUREMENT_KINDS = Object.freeze({
  range: 'm',
  bearing: 'rad',
  'rt60-band': 's',
  level: 'dBFS',
  'spectrum-band': 'ratio',
  occupancy: 'ratio',
  speed: 'm/s',
  heading: 'rad',
  confidence: 'ratio',
});

const SOURCES = ['simulation', 'live-mic', 'room-instrument', 'file'];

export function stateFromConfidence(confidence) {
  return confidence < 0.2 ? 'insufficient'
    : confidence < 0.45 ? 'degraded' : 'tracking';
}

export function makeMeasurement({
  t, modality = 'acoustic', kind, value = null, unit = null,
  confidence = 0, pose = null, meta = {},
}) {
  if (!(kind in MEASUREMENT_KINDS)) {
    throw new Error(`unknown measurement kind: ${kind}`);
  }
  const conf = clamp(confidence, 0, 1);
  return {
    t, modality, kind,
    value: value == null || !Number.isFinite(value) ? null : value,
    unit: unit ?? MEASUREMENT_KINDS[kind],
    confidence: conf,
    state: value == null ? 'insufficient' : stateFromConfidence(conf),
    pose: pose ? { x: pose.x, y: pose.y, heading: pose.heading ?? null } : null,
    meta,
  };
}

export function makeContractFrame({ t, source, measurements = [], state = null }) {
  if (!SOURCES.includes(source)) throw new Error(`unknown source: ${source}`);
  return { contract: CONTRACT_VERSION, t, source, measurements, state };
}

export function validateContractFrame(frame) {
  const errors = [];
  if (!frame || typeof frame !== 'object') return ['frame is not an object'];
  if (frame.contract !== CONTRACT_VERSION) {
    errors.push(`contract must be ${CONTRACT_VERSION}, got ${frame.contract}`);
  }
  if (!Number.isFinite(frame.t)) errors.push('t must be a finite ms timestamp');
  if (!SOURCES.includes(frame.source)) errors.push(`unknown source ${frame.source}`);
  if (!Array.isArray(frame.measurements)) {
    errors.push('measurements must be an array');
    return errors;
  }
  frame.measurements.forEach((m, i) => {
    if (!(m.kind in MEASUREMENT_KINDS)) errors.push(`measurements[${i}] bad kind ${m.kind}`);
    if (m.unit !== MEASUREMENT_KINDS[m.kind]) {
      errors.push(`measurements[${i}] unit ${m.unit} != ${MEASUREMENT_KINDS[m.kind]}`);
    }
    if (!(m.confidence >= 0 && m.confidence <= 1)) {
      errors.push(`measurements[${i}] confidence out of 0..1`);
    }
    if (m.value !== null && !Number.isFinite(m.value)) {
      errors.push(`measurements[${i}] value must be finite or null`);
    }
    if (m.value === null && m.state !== 'insufficient') {
      errors.push(`measurements[${i}] null value must be state insufficient`);
    }
    if (!Number.isFinite(m.t)) errors.push(`measurements[${i}] t not finite`);
  });
  return errors;
}

// ------------------------------------------------------------ frame builders
// Robotics simulation pulse (+ optional localization) -> contract frame.
export function frameFromRoboticsPulse({ t, pulse, loc = null, pose, state = null }) {
  const measurements = [];
  for (const d of pulse?.detections ?? []) {
    measurements.push(makeMeasurement({
      t, kind: 'range', value: d.rangeM, confidence: d.confidence,
      pose, meta: { bearingRad: d.angle, snrDb: d.snrDb ?? null, sense: 'acoustic-echo' },
    }));
  }
  if (!pulse || pulse.state === 'insufficient') {
    measurements.push(makeMeasurement({
      t, kind: 'range', value: null, confidence: pulse?.confidence ?? 0,
      pose, meta: { sense: 'acoustic-echo', reason: 'echoes swamped or sense off' },
    }));
  }
  if (loc) {
    measurements.push(makeMeasurement({
      t, kind: 'bearing',
      value: loc.state === 'insufficient' ? null : loc.bearingRad,
      confidence: loc.confidence, pose,
      meta: { sense: 'tdoa-localization', errorM: loc.errorM ?? null },
    }));
  }
  measurements.push(makeMeasurement({
    t, kind: 'confidence', value: pulse?.confidence ?? 0,
    confidence: pulse?.confidence ?? 0, pose, meta: { sense: 'acoustic-echo' },
  }));
  return makeContractFrame({ t, source: 'simulation', measurements, state });
}

// Room instrument calibration analysis -> contract frame. `bands` is
// [{hz, rt60, confidence?}], `confidence` the analysis-level confidence.
export function frameFromRoomAnalysis({ t, bands = [], confidence = 0, source = 'room-instrument' }) {
  const measurements = bands.map((b) => makeMeasurement({
    t, kind: 'rt60-band',
    value: b.rt60 != null && Number.isFinite(b.rt60) ? b.rt60 : null,
    confidence: b.confidence ?? confidence,
    meta: { hz: b.hz, filled: Boolean(b.filled) },
  }));
  measurements.push(makeMeasurement({
    t, kind: 'confidence', value: confidence, confidence,
    meta: { sense: 'room-calibration' },
  }));
  return makeContractFrame({ t, source, measurements });
}

// Live mic estimators (live-mic.js results) -> contract frame.
export function frameFromLiveMic({ t, granted, bearing, echo, stats, pose = null, state = null }) {
  const measurements = [];
  if (echo) {
    measurements.push(makeMeasurement({
      t, kind: 'range',
      value: echo.available ? echo.rangeM : null,
      confidence: echo.confidence ?? 0, pose,
      meta: { sense: 'speaker-chirp-echo', reason: echo.reason ?? null,
        echoRatio: echo.echoRatio ?? null },
    }));
  }
  if (bearing) {
    measurements.push(makeMeasurement({
      t, kind: 'bearing',
      value: bearing.available ? bearing.bearingRad : null,
      confidence: bearing.confidence ?? 0, pose,
      meta: { sense: 'mic-pair-tdoa', reason: bearing.reason ?? null,
        frontBackAmbiguous: true, channels: granted?.channels ?? null },
    }));
  }
  (stats ?? []).forEach((s, ch) => {
    measurements.push(makeMeasurement({
      t, kind: 'level', value: s.rmsDbfs,
      confidence: granted?.confidenceCap ?? 0.5,
      meta: { channel: ch },
    }));
    for (const b of s.bands ?? []) {
      measurements.push(makeMeasurement({
        t, kind: 'spectrum-band',
        value: clamp(Math.pow(10, b.db / 10), 0, 1),
        confidence: granted?.confidenceCap ?? 0.5,
        meta: { channel: ch, hz: b.hz, db: b.db },
      }));
    }
  });
  return makeContractFrame({ t, source: 'live-mic', measurements, state });
}

// ------------------------------------------------- multimodal fusion adapter
// offline-multimodal-perception fusion accepts frames shaped:
//   { t, audio?: {features, confidence}, motion?: {features, confidence},
//     time?: {features, confidence}, ... }
// where audio features are the extractor fields (rms, spectralCentroidNorm,
// bandEnergies{sub,low,mid,high,air}, onsetRateHz, pitchConfidence,
// tempoBpm, tempoConfidence) and motion features are
// {meanSpeed, eventRateHz, tempoRegularity, interactionTempoBpm}.
// This adapter maps contract measurements onto that exact shape. Mapping
// semantics, stated plainly:
// - audio.confidence = strongest acoustic measurement confidence in frame
//   (range/bearing/level), so noise that kills echo confidence also drops
//   fusion confidence. No acoustic evidence -> no audio modality at all.
// - audio.features.rms from measured level when present, else from echo
//   strength proxy (range proximity), labeled in meta by the caller.
// - bandEnergies from measured spectrum-band ratios when present.
// - pitchConfidence carries echo/bearing estimator confidence (it is the
//   fusion's lucidity vote); it is NOT a pitch claim. tempoBpm stays null:
//   acoustics here does not measure musical tempo.
// - motion from speed/heading measurements when present.
export function toMultimodalFrame(frame) {
  const ms = frame.measurements ?? [];
  const byKind = (kind) => ms.filter((m) => m.kind === kind);
  const out = { t: frame.t };

  const acoustic = ms.filter((m) => m.modality === 'acoustic');
  const spatial = acoustic.filter((m) => m.kind === 'range' || m.kind === 'bearing');
  const levels = byKind('level');
  const spectrum = byKind('spectrum-band').filter((m) => (m.meta.channel ?? 0) === 0);
  if (spatial.length || levels.length) {
    const confidence = Math.max(
      0, ...spatial.map((m) => m.confidence),
      ...levels.map((m) => m.confidence * 0.6));
    const nearest = spatial
      .filter((m) => m.kind === 'range' && m.value != null)
      .sort((a, b) => a.value - b.value)[0];
    const rms = levels.length
      ? clamp(Math.pow(10, Math.max(...levels.map((m) => m.value)) / 20), 0, 1)
      : nearest ? clamp(0.35 / Math.max(0.4, nearest.value), 0.02, 0.6) : 0.02;
    const bandOf = (hzList) => {
      const vals = spectrum.filter((m) => hzList.includes(m.meta.hz))
        .map((m) => m.value ?? 0);
      return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
    };
    const rawBands = {
      sub: bandOf([125]), low: bandOf([250]), mid: bandOf([500, 1000]),
      high: bandOf([2000, 4000]), air: bandOf([8000]),
    };
    const bandTotal = Object.values(rawBands).reduce((a, b) => a + b, 0);
    const bandEnergies = bandTotal > 0
      ? Object.fromEntries(Object.entries(rawBands)
        .map(([k, v]) => [k, v / bandTotal]))
      : { sub: 0, low: 0, mid: 0, high: 0, air: 0 };
    const centroidHz = spectrum.length
      ? spectrum.reduce((a, m) => a + m.meta.hz * (m.value ?? 0), 0)
        / Math.max(1e-12, spectrum.reduce((a, m) => a + (m.value ?? 0), 0))
      : 0;
    out.audio = {
      features: {
        rms,
        spectralCentroidNorm: clamp(centroidHz / 8000, 0, 1),
        bandEnergies,
        onsetRateHz: 0,
        pitchConfidence: spatial.length
          ? Math.max(...spatial.map((m) => m.confidence)) : 0,
        tempoBpm: null,
        tempoConfidence: 0,
      },
      confidence: clamp(confidence, 0, 1),
    };
  }

  const speeds = byKind('speed');
  if (speeds.length) {
    const s = speeds[speeds.length - 1];
    out.motion = {
      features: {
        meanSpeed: s.value ?? 0,
        eventRateHz: 0,
        tempoRegularity: s.confidence,
        interactionTempoBpm: null,
      },
      confidence: s.confidence,
    };
  }
  return out;
}
