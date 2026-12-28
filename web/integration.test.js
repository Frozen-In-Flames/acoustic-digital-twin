// End-to-end integration: synthetic room -> twin estimators -> robotics
// occupancy map -> measurement contract -> offline-multimodal-perception
// fusion (vendored exact copy, see vendor/.../PROVENANCE.md) -> perception
// state vector. Asserts ranges/map/state move correctly and confidence
// propagates: noise in, confidence down at every layer.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  mulberry32, OccupancyGrid, truthGrid, acousticPulse,
  localizeExternalSource, toPerceptionState, makeChirp, gaussian,
  SPEED_OF_SOUND,
} from './robotics.js';
import {
  estimateEchoRange, estimateLiveBearing, interpretGrantedSettings,
  PhonePingMapper,
} from './live-mic.js';
import {
  CONTRACT_VERSION, makeMeasurement, makeContractFrame,
  validateContractFrame, frameFromRoboticsPulse, frameFromRoomAnalysis,
  frameFromLiveMic, toMultimodalFrame,
} from './measurement-contract.js';
import { createPerceiver } from './vendor/offline-multimodal-perception/fusion.js';

const world = {
  width: 12, height: 9, wallAbsorption: 0.25,
  obstacles: [
    { x: 3, y: 2, w: 1.6, h: 1.0, absorption: 0.3 },
    { x: 7.5, y: 5.5, w: 2.0, h: 1.2, absorption: 0.85 },
  ],
};

test('contract validation catches shape violations', () => {
  const good = makeContractFrame({
    t: 1000, source: 'live-mic',
    measurements: [makeMeasurement({ t: 1000, kind: 'range', value: 2.4, confidence: 0.8 })],
  });
  assert.equal(good.contract, CONTRACT_VERSION);
  assert.deepEqual(validateContractFrame(good), []);
  const bad = { contract: 'nope', t: 'x', source: 'mars',
    measurements: [{ kind: 'range', unit: 'ft', value: null,
      confidence: 2, state: 'tracking', t: 1 }] };
  assert.ok(validateContractFrame(bad).length >= 4);
  assert.throws(() => makeMeasurement({ t: 0, kind: 'vibes', value: 1 }),
    /unknown measurement kind/);
});

test('room instrument analysis emits valid contract frames', () => {
  const frame = frameFromRoomAnalysis({
    t: 5000, confidence: 0.72,
    bands: [
      { hz: 125, rt60: 0.81 }, { hz: 500, rt60: 0.6 },
      { hz: 4000, rt60: null, filled: true },
    ],
  });
  assert.deepEqual(validateContractFrame(frame), []);
  assert.equal(frame.source, 'room-instrument');
  const filled = frame.measurements.find((m) => m.meta.hz === 4000);
  assert.equal(filled.value, null);
  assert.equal(filled.state, 'insufficient');
});

function runPipeline({ motorDb, windDb, seed = 99 }) {
  const rng = mulberry32(seed);
  const grid = new OccupancyGrid(world.width, world.height, 0.25);
  const perceiver = createPerceiver();
  const contractFrames = [];
  let state = null;
  let lastPulse = null;
  for (let i = 0; i < 16; i++) {
    const t = i * 750;
    const angle = i / 16 * 2 * Math.PI;
    const pose = {
      x: 6 + 3.2 * Math.cos(angle), y: 4.5 + 2.4 * Math.sin(angle),
      heading: angle + Math.PI / 2,
    };
    const pulse = acousticPulse(world, pose, { motorDb, windDb, rng });
    lastPulse = pulse;
    if (pulse.state !== 'insufficient') {
      for (const d of pulse.detections) {
        grid.updateBeam(pose.x, pose.y, d.angle, d.rangeM, true, d.confidence);
      }
    }
    const loc = localizeExternalSource(world, pose, { x: 9.8, y: 7.8 },
      { motorDb, windDb, rng });
    const nearest = pulse.detections.length
      ? Math.min(...pulse.detections.map((d) => d.rangeM)) : null;
    const twinState = toPerceptionState({
      confidence: pulse.confidence, nearestM: nearest, speedMps: 1.1,
      mapChangeRate: 0.3, occupancy: grid.occupiedFraction(),
    });
    const frame = frameFromRoboticsPulse({
      t, pulse, loc, pose, state: twinState,
    });
    // Motion evidence rides the same contract.
    frame.measurements.push(makeMeasurement({
      t, modality: 'motion', kind: 'speed', value: 1.1,
      confidence: pulse.confidence, pose,
    }));
    assert.deepEqual(validateContractFrame(frame), []);
    contractFrames.push(frame);
    state = perceiver.perceive(toMultimodalFrame(frame));
  }
  return {
    grid, state, lastPulse, contractFrames,
    iou: grid.iou(truthGrid(world, grid.cols, grid.rows)),
  };
}

test('end to end: synthetic room -> map -> contract -> fusion state', () => {
  const quiet = runPipeline({ motorDb: -18, windDb: -24 });
  assert.ok(quiet.iou > 0.2, `map IoU ${quiet.iou}`);
  assert.ok(quiet.lastPulse.confidence > 0.45);
  // Fusion actually consumed the adapter frames.
  assert.equal(quiet.state.modalities.audio.present, true);
  assert.ok(quiet.state.confidence > 0.15,
    `fusion confidence ${quiet.state.confidence}`);
  assert.ok(quiet.state.lucidity > 0.4, `lucidity ${quiet.state.lucidity}`);
  assert.equal(quiet.state.tempoBpm, null); // never invented
  // Ranges in contract frames are real measured ranges, in metres.
  const ranges = quiet.contractFrames.flatMap((f) => f.measurements)
    .filter((m) => m.kind === 'range' && m.value != null);
  assert.ok(ranges.length > 50);
  assert.ok(ranges.every((m) => m.unit === 'm' && m.value > 0 && m.value < 20));
});

test('confidence propagates: noise in, confidence down at every layer', () => {
  const quiet = runPipeline({ motorDb: -18, windDb: -24 });
  const loud = runPipeline({ motorDb: 16, windDb: 14 });
  // Estimator layer
  assert.ok(loud.lastPulse.confidence < quiet.lastPulse.confidence);
  assert.equal(loud.lastPulse.state, 'insufficient');
  // Map layer: insufficient pulses never update the map
  assert.ok(loud.iou < quiet.iou, `loud IoU ${loud.iou} vs quiet ${quiet.iou}`);
  // Contract layer: null ranges, insufficient state, low confidence
  const loudRanges = loud.contractFrames.flatMap((f) => f.measurements)
    .filter((m) => m.kind === 'range');
  assert.ok(loudRanges.some((m) => m.value === null
    && m.state === 'insufficient'));
  // Fusion layer
  assert.ok(loud.state.confidence < quiet.state.confidence,
    `fusion loud ${loud.state.confidence} vs quiet ${quiet.state.confidence}`);
  assert.ok(loud.state.lucidity <= quiet.state.lucidity);
});

test('live phone ping path: chirp capture -> range -> map -> fusion', () => {
  const SR = 48000;
  const chirp = makeChirp({ sr: SR });
  const mapper = new PhonePingMapper({ widthM: 14, heightM: 11 });
  const perceiver = createPerceiver();
  const granted = interpretGrantedSettings(
    { channelCount: 1, sampleRate: SR }, 'iPhone mic');
  let state = null;
  let lastEcho = null;
  // Walk east toward a wall 6 m from start; range shrinks as pose advances.
  for (let i = 0; i < 6; i++) {
    const t = i * 1000;
    const trueRange = 6 - i * 0.6;
    const cap = new Float32Array(Math.round(0.4 * SR));
    const rng = mulberry32(1000 + i);
    const directLag = Math.round(0.03 * SR);
    for (let j = 0; j < chirp.length; j++) cap[directLag + j] += 0.9 * chirp[j];
    const echoLag = directLag + Math.round(2 * trueRange / SPEED_OF_SOUND * SR);
    for (let j = 0; j < chirp.length; j++) cap[echoLag + j] += 0.32 * chirp[j];
    for (let j = 0; j < cap.length; j++) cap[j] += gaussian(rng) * 0.002;
    const echo = estimateEchoRange(cap, SR,
      { confidenceCap: granted.confidenceCap });
    lastEcho = echo;
    assert.equal(echo.available, true, `ping ${i}: ${echo.reason}`);
    assert.ok(Math.abs(echo.rangeM - trueRange) < 0.15,
      `ping ${i} range ${echo.rangeM} vs ${trueRange}`);
    mapper.setHeading(0);
    const mapped = mapper.addPing(echo, t);
    assert.equal(mapped.mapped, true);
    const bearing = estimateLiveBearing([cap], SR, {}); // mono: unavailable
    const frame = frameFromLiveMic({
      t, granted, bearing, echo, stats: null, pose: mapper.pose,
    });
    frame.measurements.push(makeMeasurement({
      t, modality: 'motion', kind: 'speed', value: 0.6,
      confidence: echo.confidence, pose: mapper.pose,
    }));
    assert.deepEqual(validateContractFrame(frame), []);
    assert.equal(frame.source, 'live-mic');
    state = perceiver.perceive(toMultimodalFrame(frame));
    mapper.step(0.6);
  }
  assert.equal(mapper.pings.length, 6);
  assert.ok(mapper.grid.occupiedFraction() > 0);
  assert.ok(lastEcho.confidence <= granted.confidenceCap + 1e-9);
  assert.equal(state.modalities.audio.present, true);
  assert.ok(state.confidence > 0.05, `fusion confidence ${state.confidence}`);
  assert.equal(state.tempoBpm, null);
});
