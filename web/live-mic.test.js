import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  buildMicConstraints, interpretGrantedSettings, negotiateMicArray,
  channelStats, estimateLiveBearing, estimateEchoRange,
  livePerceptionExport, PhonePingMapper, trilaterateReflector,
  detectSteps, headingFromOrientation,
} from './live-mic.js';
import { makeChirp, mulberry32, gaussian, SPEED_OF_SOUND } from './robotics.js';

const SR = 48000;

function delayedNoise(n, delaySamples, seed = 5, gain = 0.4) {
  const rng = mulberry32(seed);
  const src = new Float32Array(n + Math.abs(delaySamples) + 8)
    .map(() => gaussian(rng) * gain);
  const a = src.slice(64, 64 + n);
  const b = src.slice(64 - delaySamples, 64 - delaySamples + n);
  return [a, b];
}

test('constraints request many channels, processing off, never exact channels', () => {
  const c = buildMicConstraints({ maxChannels: 8 });
  assert.equal(c.audio.channelCount.ideal, 8);
  assert.equal(c.audio.channelCount.min, 1);
  assert.equal(c.audio.channelCount.exact, undefined);
  assert.equal(c.audio.echoCancellation.ideal, false);
  assert.equal(c.audio.noiseSuppression.ideal, false);
  assert.equal(c.audio.autoGainControl.ideal, false);
  const withDevice = buildMicConstraints({ deviceId: 'usb-array-1' });
  assert.equal(withDevice.audio.deviceId.exact, 'usb-array-1');
});

test('granted settings interpreted honestly: mono, stereo array, processed', () => {
  const mono = interpretGrantedSettings(
    { channelCount: 1, sampleRate: 48000, echoCancellation: false }, 'iPhone mic');
  assert.equal(mono.mono, true);
  assert.equal(mono.isArray, false);
  assert.equal(mono.capabilities.bearingTdoa, false);
  assert.equal(mono.capabilities.echoRanging, true);
  assert.ok(mono.confidenceCap <= 0.35);
  assert.ok(mono.warnings.some((w) => w.includes('Mono')));

  const array = interpretGrantedSettings(
    { channelCount: 6, sampleRate: 48000, echoCancellation: false,
      noiseSuppression: false, autoGainControl: false }, 'USB array');
  assert.equal(array.isArray, true);
  assert.equal(array.capabilities.bearingTdoa, true);
  assert.equal(array.confidenceCap, 1);
  assert.equal(array.warnings.length, 0);

  const processed = interpretGrantedSettings(
    { channelCount: 2, echoCancellation: true, noiseSuppression: true });
  assert.ok(processed.confidenceCap < 1);
  assert.ok(processed.warnings.some((w) => w.includes('processing ON')));
});

test('negotiation with mocked devices: enumeration, grant readback, denial', async () => {
  const track = {
    label: 'Mock USB Array',
    getSettings: () => ({ channelCount: 4, sampleRate: 48000,
      echoCancellation: false, noiseSuppression: false,
      autoGainControl: false, deviceId: 'mock-1' }),
  };
  const ok = {
    enumerateDevices: async () => [
      { kind: 'audioinput', deviceId: 'mock-1', label: 'Mock USB Array' },
      { kind: 'videoinput', deviceId: 'cam', label: 'Cam' },
    ],
    getUserMedia: async (constraints) => {
      assert.equal(constraints.audio.channelCount.ideal, 8);
      return { getAudioTracks: () => [track] };
    },
  };
  const res = await negotiateMicArray(ok);
  assert.equal(res.devices.length, 1);
  assert.equal(res.granted.channels, 4);
  assert.equal(res.granted.isArray, true);
  assert.equal(res.granted.label, 'Mock USB Array');

  const denied = {
    enumerateDevices: async () => [],
    getUserMedia: async () => {
      const e = new Error('denied'); e.name = 'NotAllowedError'; throw e;
    },
  };
  await assert.rejects(() => negotiateMicArray(denied),
    (e) => e.name === 'NotAllowedError');
  await assert.rejects(() => negotiateMicArray(null), /unavailable/);
});

test('channel stats: level and band spectrum', () => {
  const tone = new Float32Array(8192);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.5 * Math.sin(2 * Math.PI * 1000 * i / SR);
  }
  const [s] = channelStats([tone], SR);
  assert.ok(Math.abs(s.rms - 0.5 / Math.SQRT2) < 0.02);
  const band1k = s.bands.find((b) => b.hz === 1000);
  const band125 = s.bands.find((b) => b.hz === 125);
  assert.ok(band1k.db > band125.db + 20, `${band1k.db} vs ${band125.db}`);
});

test('live bearing from synthetic stereo pair with known delay', () => {
  const spacingM = 0.15;
  const trueBearing = 0.6; // rad right of broadside
  // Source right: reaches right mic (ch1) first, so ch1 leads ch0 by
  // spacing*sin(bearing)/c. delayedNoise delay>0 makes b lag a; use negative.
  const leadSamples = Math.round(spacingM * Math.sin(trueBearing)
    / SPEED_OF_SOUND * SR);
  const [a, b] = delayedNoise(8192, -leadSamples);
  const est = estimateLiveBearing([a, b], SR, { spacingM });
  assert.equal(est.available, true);
  assert.ok(Math.abs(est.bearingRad - trueBearing) < 0.12,
    `bearing ${est.bearingRad} vs ${trueBearing}`);
  assert.ok(est.coherence > 0.7);
  assert.equal(est.frontBackAmbiguous, true);

  const left = delayedNoise(8192, leadSamples);
  const estL = estimateLiveBearing(left, SR, { spacingM });
  assert.ok(estL.bearingRad < -0.4, `left bearing ${estL.bearingRad}`);
});

test('mono fallback: bearing unavailable, never invented', () => {
  const [a] = delayedNoise(4096, 0);
  const est = estimateLiveBearing([a], SR, { spacingM: 0.15 });
  assert.equal(est.available, false);
  assert.equal(est.bearingRad, null);
  assert.equal(est.confidence, 0);
  assert.match(est.reason, /Mono/);
});

test('bearing confidence collapses on uncorrelated noise and silence', () => {
  const rngA = mulberry32(1), rngB = mulberry32(2);
  const a = new Float32Array(8192).map(() => gaussian(rngA) * 0.3);
  const b = new Float32Array(8192).map(() => gaussian(rngB) * 0.3);
  const est = estimateLiveBearing([a, b], SR, { spacingM: 0.15 });
  assert.ok(est.confidence < 0.35, `noise confidence ${est.confidence}`);
  const silent = estimateLiveBearing(
    [new Float32Array(8192), new Float32Array(8192)], SR, {});
  assert.equal(silent.confidence, 0);
  assert.equal(silent.state, 'insufficient');
});

function chirpCapture({ rangeM = null, echoGain = 0.3, noise = 0.002, seed = 7 } = {}) {
  const chirp = makeChirp({ sr: SR });
  const n = Math.round(0.4 * SR);
  const cap = new Float32Array(n);
  const rng = mulberry32(seed);
  const directLag = Math.round(0.03 * SR); // unknown output latency
  for (let j = 0; j < chirp.length; j++) cap[directLag + j] += 0.9 * chirp[j];
  if (rangeM != null) {
    const echoLag = directLag + Math.round(2 * rangeM / SPEED_OF_SOUND * SR);
    for (let j = 0; j < chirp.length && echoLag + j < n; j++) {
      cap[echoLag + j] += echoGain * chirp[j];
    }
  }
  for (let i = 0; i < n; i++) cap[i] += gaussian(rng) * noise;
  return cap;
}

test('chirp echo ranging recovers known reflector distance', () => {
  for (const rangeM of [1.2, 2.8, 5.0]) {
    const est = estimateEchoRange(chirpCapture({ rangeM }), SR);
    assert.equal(est.available, true, `range ${rangeM}: ${est.reason}`);
    assert.ok(Math.abs(est.rangeM - rangeM) < 0.12,
      `est ${est.rangeM} vs ${rangeM}`);
    assert.ok(est.confidence > 0.3);
  }
});

test('echo ranging admits insufficient data: no echo, silence, noise only', () => {
  const noEcho = estimateEchoRange(chirpCapture({ rangeM: null }), SR);
  assert.equal(noEcho.available, false);
  assert.equal(noEcho.state, 'insufficient');
  assert.equal(noEcho.rangeM, null);

  const rng = mulberry32(3);
  const noiseOnly = new Float32Array(SR / 2).map(() => gaussian(rng) * 0.05);
  const est = estimateEchoRange(noiseOnly, SR);
  assert.equal(est.available, false);
  assert.equal(est.state, 'insufficient');

  const silent = estimateEchoRange(new Float32Array(SR / 2), SR);
  assert.equal(silent.available, false);
});

test('phone ping mapper: movement trail, map only from sufficient pings', () => {
  const mapper = new PhonePingMapper({ widthM: 14, heightM: 11 });
  mapper.setHeading(0); // east
  const before = mapper.grid.occupiedFraction();
  const bad = mapper.addPing({ available: false, state: 'insufficient',
    reason: 'no echo' });
  assert.equal(bad.mapped, false);
  assert.equal(mapper.grid.occupiedFraction(), before);
  const good = mapper.addPing({ available: true, state: 'tracking',
    rangeM: 3, confidence: 0.8 });
  assert.equal(good.mapped, true);
  assert.ok(Math.abs(good.reflector.x - (mapper.pose.x + 3)) < 1e-9);
  mapper.step(0.6); mapper.step(0.6);
  assert.equal(mapper.steps, 2);
  assert.equal(mapper.trail.length, 3);
  assert.ok(mapper.grid.occupiedFraction() > 0);
});

test('motion parallax trilaterates a reflector from ranged pings', () => {
  const reflector = { x: 10, y: 8 };
  const poses = [
    { x: 4, y: 4 }, { x: 6.5, y: 3.5 }, { x: 5, y: 6.5 }, { x: 7.5, y: 6 },
  ];
  const pings = poses.map((p) => ({
    ...p, heading: 0, confidence: 0.85,
    rangeM: Math.hypot(reflector.x - p.x, reflector.y - p.y),
  }));
  const est = trilaterateReflector(pings, { x0: 0, y0: 0, x1: 14, y1: 11 });
  assert.equal(est.available, true);
  assert.ok(Math.hypot(est.x - reflector.x, est.y - reflector.y) < 0.25,
    `est ${est.x},${est.y}`);
  assert.ok(est.confidence > 0.45);
  const few = trilaterateReflector(pings.slice(0, 2),
    { x0: 0, y0: 0, x1: 14, y1: 11 });
  assert.equal(few.available, false);
  assert.equal(few.confidence, 0);
});

test('step detection and compass heading conversion', () => {
  const mags = new Array(400).fill(9.8);
  for (const at of [50, 130, 210, 290]) mags[at] = 13.5;
  assert.equal(detectSteps(mags), 4);
  assert.equal(detectSteps(new Array(200).fill(9.8)), 0);
  // iOS compass: north -> +y (pi/2), east -> +x (0)
  assert.ok(Math.abs(headingFromOrientation({ webkitCompassHeading: 0 })
    - Math.PI / 2) < 1e-9);
  assert.ok(Math.abs(headingFromOrientation({ webkitCompassHeading: 90 })) < 1e-9);
  assert.equal(headingFromOrientation({}), null);
  assert.equal(headingFromOrientation(null), null);
});

test('live export labels source and never invents dimensions', () => {
  const granted = interpretGrantedSettings({ channelCount: 1 }, 'iPhone mic');
  const out = livePerceptionExport({
    granted,
    bearing: estimateLiveBearing([new Float32Array(1024)], SR, {}),
    echo: estimateEchoRange(chirpCapture({ rangeM: 2 }), SR,
      { confidenceCap: granted.confidenceCap }),
    stats: channelStats([new Float32Array(1024)], SR),
    spacingM: 0.15,
  });
  assert.equal(out.source, 'live-mic');
  assert.equal(out.simulation, false);
  assert.equal(out.bearing.available, false);
  assert.equal(out.state.valence, null);
  assert.equal(out.state.tempoBpm, null);
  assert.ok(out.state.confidence <= granted.confidenceCap + 1e-9);
});

test('live-mic module makes no network calls', () => {
  const src = readFileSync(new URL('./live-mic.js', import.meta.url), 'utf8');
  assert.doesNotMatch(src, /fetch\(|XMLHttpRequest|WebSocket|EventSource/);
});
