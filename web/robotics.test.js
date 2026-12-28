import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  mulberry32, makeChirp, matchedFilter, detectPeaks, rangeFromEchoLag,
  synthesizeEchoSignal, cancelMotorHarmonics, signalPowerDbRatio,
  bearingFromITD, estimateTDOA, localizeTDOA, raycast, truthGrid,
  OccupancyGrid, acousticPulse, lidarSweep, fusePosePrior,
  localizeExternalSource, toPerceptionState, SPEED_OF_SOUND,
} from './robotics.js';

const world = {
  width: 12, height: 9, wallAbsorption: 0.25,
  obstacles: [
    { x: 3, y: 2, w: 1.6, h: 1.0, absorption: 0.3 },
    { x: 7.5, y: 5.5, w: 2.0, h: 1.2, absorption: 0.85 },        // soft: weak echo
    { x: 8.6, y: 1.2, w: 0.25, h: 2.4, absorption: 0.15, lidarVisible: false }, // glass-like
  ],
};

test('chirp pulse compression peaks at the reflector range', () => {
  const sr = 48000;
  const chirp = makeChirp({ sr });
  const sig = synthesizeEchoSignal({
    reflectors: [{ rangeM: 2.5, gain: 0.8 }, { rangeM: 4.2, gain: 0.6 }],
    sr, chirp, snrDb: 30, rng: mulberry32(3),
  });
  const peaks = detectPeaks(matchedFilter(sig, chirp), { threshold: 0.2 });
  assert.ok(peaks.length >= 2, `expected >=2 peaks, got ${peaks.length}`);
  const ranges = peaks.map((p) => rangeFromEchoLag(p.lag, sr));
  assert.ok(Math.abs(ranges[0] - 2.5) < 0.05, `first range ${ranges[0]}`);
  assert.ok(ranges.some((r) => Math.abs(r - 4.2) < 0.08), `ranges ${ranges}`);
});

test('motor harmonic cancellation reduces motor noise power', () => {
  const sr = 48000;
  const noisy = synthesizeEchoSignal({
    reflectors: [], sr, snrDb: 40, motorLevel: 0.25, motorHz: 180,
    rng: mulberry32(5),
  });
  const cleaned = cancelMotorHarmonics(noisy, sr, 180, 8);
  const reductionDb = signalPowerDbRatio(noisy, cleaned);
  assert.ok(reductionDb > 6, `only ${reductionDb.toFixed(1)} dB reduction`);
});

test('bearing from ITD and TDOA cross-correlation agree', () => {
  const spacing = 0.36;
  const trueBearing = 0.5; // rad from broadside
  const itd = spacing * Math.sin(trueBearing) / SPEED_OF_SOUND;
  assert.ok(Math.abs(bearingFromITD(itd, spacing) - trueBearing) < 1e-9);
  const sr = 48000, rng = mulberry32(9);
  const src = new Float32Array(4096).map(() => rng() * 2 - 1);
  const shift = Math.round(itd * sr);
  const delayed = new Float32Array(4096);
  for (let i = shift; i < 4096; i++) delayed[i] = src[i - shift];
  const est = estimateTDOA(src, delayed, sr);
  assert.ok(Math.abs(est.tdoaS - itd) < 2 / sr, `tdoa ${est.tdoaS} vs ${itd}`);
  assert.ok(est.coherence > 0.8);
});

test('TDOA grid localization recovers a synthetic source', () => {
  const mics = [
    { x: 5.8, y: 4.3 }, { x: 6.2, y: 4.3 }, { x: 6.2, y: 4.7 }, { x: 5.8, y: 4.7 },
  ];
  const source = { x: 9.5, y: 7.5 };
  const d0 = Math.hypot(source.x - mics[0].x, source.y - mics[0].y);
  const tdoas = mics.slice(1).map((m) =>
    (Math.hypot(source.x - m.x, source.y - m.y) - d0) / SPEED_OF_SOUND);
  const est = localizeTDOA(mics, tdoas, { x0: 0, y0: 0, x1: 12, y1: 9 });
  assert.ok(Math.hypot(est.x - source.x, est.y - source.y) < 0.35,
    `est ${est.x},${est.y}`);
});

test('raycast hits walls and obstacles with material data', () => {
  const east = raycast(world, 6, 4.5, 0);
  assert.equal(east.hit, true);
  assert.ok(east.rangeM <= 6);
  const glass = raycast(world, 6, 2.4, 0);
  assert.equal(glass.kind, 'obstacle');
  assert.equal(glass.lidarVisible, false);
});

test('occupancy grid: beams mark free and occupied, IoU sane', () => {
  const grid = new OccupancyGrid(world.width, world.height, 0.25);
  for (let i = 0; i < 6; i++) {
    const pose = { x: 2 + i * 1.6, y: 4.5, heading: i * 0.7 };
    const pulse = acousticPulse(world, pose, { rng: mulberry32(20 + i) });
    for (const d of pulse.detections) {
      grid.updateBeam(pose.x, pose.y, d.angle, d.rangeM, true, d.confidence);
    }
  }
  const truth = truthGrid(world, grid.cols, grid.rows);
  const iou = grid.iou(truth);
  assert.ok(iou > 0.15, `IoU ${iou}`);
  assert.ok(grid.occupiedFraction() > 0);
});

test('fusion beats single senses on map IoU over a trajectory', () => {
  const poses = [];
  for (let i = 0; i < 14; i++) {
    const t = i / 14 * 2 * Math.PI;
    poses.push({
      x: 6 + 3.4 * Math.cos(t), y: 4.5 + 2.6 * Math.sin(t),
      heading: t + Math.PI / 2,
    });
  }
  const build = (useAcoustic, useLidar) => {
    const grid = new OccupancyGrid(world.width, world.height, 0.25);
    poses.forEach((pose, i) => {
      if (useAcoustic) {
        const p = acousticPulse(world, pose, { rng: mulberry32(100 + i) });
        for (const d of p.detections) grid.updateBeam(pose.x, pose.y, d.angle, d.rangeM, true, d.confidence);
      }
      if (useLidar) {
        const l = lidarSweep(world, pose, { rng: mulberry32(200 + i) });
        for (const d of l.detections) grid.updateBeam(pose.x, pose.y, d.angle, d.rangeM, true, 1);
      }
    });
    return grid.iou(truthGrid(world, grid.cols, grid.rows));
  };
  const acoustic = build(true, false);
  const lidar = build(false, true);
  const fused = build(true, true);
  assert.ok(fused > acoustic, `fused ${fused} <= acoustic ${acoustic}`);
  assert.ok(fused > lidar, `fused ${fused} <= lidar ${lidar}`);
});

test('confidence collapses honestly under motor+wind noise', () => {
  const pose = { x: 6, y: 4.5, heading: 0 };
  const quiet = acousticPulse(world, pose, { rng: mulberry32(31) });
  const loud = acousticPulse(world, pose, {
    motorDb: 14, windDb: 12, rng: mulberry32(31),
  });
  assert.ok(quiet.confidence > 0.45, `quiet conf ${quiet.confidence}`);
  assert.ok(loud.confidence < quiet.confidence);
  assert.equal(loud.state, 'insufficient');
  assert.ok(loud.detections.length < quiet.detections.length);
});

test('external source localization degrades with noise, admits it', () => {
  const pose = { x: 4, y: 4.5, heading: 0.3 };
  const source = { x: 9.8, y: 7.8 };
  const quiet = localizeExternalSource(world, pose, source, { rng: mulberry32(41) });
  const loud = localizeExternalSource(world, pose, source, {
    motorDb: 16, windDb: 14, rng: mulberry32(41),
  });
  assert.ok(quiet.errorM < 1.2, `quiet error ${quiet.errorM}`);
  assert.ok(loud.confidence < quiet.confidence);
  assert.equal(loud.state, 'insufficient');
});

test('IMU pose prior beats raw noisy measurements', () => {
  const rng = mulberry32(51);
  let truth = { x: 1, y: 1, heading: 0 };
  let fused = { ...truth };
  let rawErr = 0, fusedErr = 0, n = 0;
  for (let i = 0; i < 200; i++) {
    const vel = { x: 0.8, y: 0.25, turn: 0.05 };
    truth = { x: truth.x + vel.x * 0.1, y: truth.y + vel.y * 0.1, heading: truth.heading + vel.turn * 0.1 };
    const meas = {
      x: truth.x + (rng() - 0.5) * 0.5, y: truth.y + (rng() - 0.5) * 0.5,
      heading: truth.heading + (rng() - 0.5) * 0.2,
    };
    fused = fusePosePrior(fused, vel, 0.1, meas, 0.3);
    rawErr += Math.hypot(meas.x - truth.x, meas.y - truth.y);
    fusedErr += Math.hypot(fused.x - truth.x, fused.y - truth.y);
    n++;
  }
  assert.ok(fusedErr / n < rawErr / n, `fused ${fusedErr / n} raw ${rawErr / n}`);
});

test('perception state never invents valence, tempo, or warmth', () => {
  const s = toPerceptionState({
    confidence: 0.8, nearestM: 1.5, speedMps: 1.2,
    mapChangeRate: 0.3, occupancy: 0.2,
  });
  assert.equal(s.valence, null);
  assert.equal(s.tempoBpm, null);
  assert.equal(s.warmth, null);
  assert.ok(s.lucidity > 0.7 && s.arousal > 0.5);
});
