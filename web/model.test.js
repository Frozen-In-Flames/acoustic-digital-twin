import { test } from "node:test";
import assert from "node:assert/strict";
import {
  BANDS_HZ, SPEED_OF_SOUND, directPath, imageSourceReflections,
  reflectionPointOnWall, sabineRT60Bands, broadbandRT60, synthesizeIR,
  exponentialSweep, convolve, deconvolveSweep, schroederDecayDb,
  fitRT60FromDecayDb, estimateFromIR, estimateBlind, analyzeRecording,
  detectEarlyReflections, encodeWAV, mulberry32, stftMagnitude,
} from "./model.js";

const SR = 48000;
const flatBands = (rt) => BANDS_HZ.map((hz) => ({ hz, rt60: rt }));
const room = { width: 5, depth: 7, height: 3.2 };
const src = { x: 1.6, y: 2.2, z: 1.6 };
const lis = { x: 3.4, y: 4.8, z: 1.4 };

test("direct path: delay = distance / c, gain = 1/d, pan sign", () => {
  const d = directPath(src, lis);
  assert.ok(Math.abs(d.delaySec - d.distance / SPEED_OF_SOUND) < 1e-9);
  assert.ok(Math.abs(d.gain - 1 / d.distance) < 1e-9);
  // Source west-north of listener -> ahead-left -> negative pan.
  assert.ok(d.pan < 0);
  const ahead = directPath({ x: 2.5, y: 1, z: 1.4 }, { x: 2.5, y: 4, z: 1.4 });
  assert.ok(Math.abs(ahead.pan) < 1e-9);
  assert.ok(Math.abs(ahead.azimuth) < 1e-9);
});

test("image-source reflections: 6 first-order + 12 second-order, sorted, attenuated", () => {
  const refs = imageSourceReflections(room, src, lis, 0.35, 2);
  assert.equal(refs.filter((r) => r.order === 1).length, 6);
  assert.equal(refs.length, 18);
  for (let i = 1; i < refs.length; i++) assert.ok(refs[i].delaySec >= refs[i - 1].delaySec);
  const d = directPath(src, lis);
  for (const r of refs) assert.ok(r.distance > d.distance, "reflected path longer than direct");
  // More absorption -> quieter reflections.
  const dead = imageSourceReflections(room, src, lis, 0.9, 1);
  const live = imageSourceReflections(room, src, lis, 0.1, 1);
  assert.ok(dead[0].gain < live[0].gain);
  // Reflection point lies on the wall segment.
  const pt = reflectionPointOnWall(room, src, lis, "west");
  assert.ok(pt && Math.abs(pt.x) < 1e-9 && pt.y >= 0 && pt.y <= room.depth);
});

test("Sabine RT60: bigger room rings longer, absorption shortens, HF decays faster", () => {
  const small = broadbandRT60(sabineRT60Bands({ width: 2.2, depth: 2.6, height: 2.4 }, 0.55));
  const big = broadbandRT60(sabineRT60Bands({ width: 20, depth: 38, height: 18 }, 0.18));
  assert.ok(big > small * 3, `${big} vs ${small}`);
  const bands = sabineRT60Bands(room, 0.35);
  assert.ok(bands[0].rt60 > bands[bands.length - 1].rt60);
  const deader = broadbandRT60(sabineRT60Bands(room, 0.8));
  assert.ok(deader < broadbandRT60(bands));
});

test("synthesized IR: stereo, decaying, deterministic per seed", () => {
  const a = synthesizeIR({ sampleRate: SR, rt60Bands: flatBands(1.0), seed: 5 });
  const b = synthesizeIR({ sampleRate: SR, rt60Bands: flatBands(1.0), seed: 5 });
  assert.deepEqual([...a.left.slice(0, 100)], [...b.left.slice(0, 100)]);
  assert.notDeepEqual([...a.left.slice(1000, 1100)], [...a.right.slice(1000, 1100)]);
  const rms = (x, s, e) => Math.sqrt(x.slice(s, e).reduce((acc, v) => acc + v * v, 0) / (e - s));
  assert.ok(rms(a.left, SR * 0.05, SR * 0.15) > rms(a.left, SR * 0.8, SR * 0.9) * 4);
});

test("Schroeder fit recovers RT60 from a pure exponential decay curve", () => {
  // -60 dB in 1.5 s => slope -40 dB/s.
  const db = new Float32Array(SR * 2);
  for (let i = 0; i < db.length; i++) db[i] = -40 * (i / SR);
  const fit = fitRT60FromDecayDb(db, SR);
  assert.ok(Math.abs(fit.rt60 - 1.5) < 0.02);
  assert.equal(fit.method, "T30");
  // A flat curve has no fittable decay.
  assert.equal(fitRT60FromDecayDb(new Float32Array(SR).fill(-3), SR), null);
  const sch = schroederDecayDb(new Float32Array(1000).fill(0.1));
  assert.ok(Math.abs(sch[0]) < 0.01 && sch[999] < -20);
});

test("impulse estimation: known RT60 recovered within 20% (broadband)", () => {
  for (const known of [0.5, 1.2, 2.4]) {
    const ir = synthesizeIR({ sampleRate: SR, rt60Bands: flatBands(known), lateGain: 0.9, seed: 11 });
    const est = estimateFromIR(ir.left, SR);
    assert.ok(est.sufficient, `RT ${known}: ${est.reason}`);
    assert.ok(Math.abs(est.rt60 - known) / known < 0.2, `known ${known}, got ${est.rt60}`);
    assert.ok(est.confidence > 0.5);
  }
});

test("blind estimation: noise bursts in a known room recovered within 35%", () => {
  const known = 1.2;
  const ir = synthesizeIR({ sampleRate: SR, rt60Bands: flatBands(known), lateGain: 0.9, seed: 7 });
  const rng = mulberry32(42);
  const dry = new Float32Array(SR * 6);
  for (let burst = 0; burst < 6; burst++) {
    const start = Math.floor(burst * SR * 1.0);
    const len = Math.floor(SR * 0.09);
    for (let i = 0; i < len; i++) {
      dry[start + i] = (rng() * 2 - 1) * 0.7 * Math.sin((Math.PI * i) / len);
    }
  }
  const wet = convolve(dry, ir.left);
  const est = estimateBlind(wet, SR);
  assert.ok(est.sufficient, est.reason);
  assert.ok(Math.abs(est.rt60 - known) / known < 0.35, `known ${known}, got ${est.rt60}`);
  // Ordinary recordings never claim early reflections.
  const unified = analyzeRecording(wet, SR, { kind: "ordinary" });
  assert.deepEqual(unified.reflections, []);
  assert.ok(unified.reflectionsNote.length > 0);
});

test("insufficient data: silence and continuous noise are not assigned an RT60", () => {
  const silence = estimateBlind(new Float32Array(SR * 2), SR);
  assert.equal(silence.sufficient, false);
  const rng = mulberry32(3);
  const noise = new Float32Array(SR * 3);
  for (let i = 0; i < noise.length; i++) noise[i] = rng() * 0.5 - 0.25;
  const estNoise = estimateBlind(noise, SR);
  assert.equal(estNoise.sufficient, false, estNoise.reason);
  assert.equal(estimateFromIR(new Float32Array(SR), SR).sufficient, false);
});

test("sweep deconvolution recovers the IR decay within 25%", () => {
  const known = 1.2;
  const ir = synthesizeIR({ sampleRate: SR, rt60Bands: flatBands(known), lateGain: 0.9, seed: 13 });
  const sweep = exponentialSweep(SR, 2, 40, 16000);
  const response = convolve(sweep, ir.left);
  const recovered = deconvolveSweep(response, sweep, 3, SR);
  assert.ok(recovered.length > SR);
  const est = analyzeRecording(response, SR, { kind: "sweep", sweep });
  assert.ok(est.sufficient, est.reason);
  assert.ok(Math.abs(est.rt60 - known) / known < 0.25, `known ${known}, got ${est.rt60}`);
});

test("early-reflection peak detection finds planted reflections", () => {
  const sig = new Float32Array(SR);
  sig[100] = 1.0;                       // direct
  sig[100 + Math.round(0.012 * SR)] = 0.4;  // +12 ms
  sig[100 + Math.round(0.03 * SR)] = -0.25; // +30 ms
  const peaks = detectEarlyReflections(sig, SR);
  assert.ok(peaks.length >= 2);
  assert.ok(Math.abs(peaks[0].delayMs - 12) < 1.5, `got ${peaks[0].delayMs}`);
  assert.ok(peaks[0].gainDbRelDirect < -5 && peaks[0].gainDbRelDirect > -12);
  assert.ok(Math.abs(peaks[0].extraPathM - 0.012 * SPEED_OF_SOUND) < 0.6);
});

test("WAV encode: RIFF header, stereo 16-bit, correct length", () => {
  const left = new Float32Array([0, 0.5, -0.5, 1]);
  const right = new Float32Array([0, -0.5, 0.5, -1]);
  const wav = encodeWAV(left, right, SR);
  assert.equal(wav.length, 44 + 4 * 4);
  const text = (o, n) => String.fromCharCode(...wav.slice(o, o + n));
  assert.equal(text(0, 4), "RIFF");
  assert.equal(text(8, 4), "WAVE");
  const v = new DataView(wav.buffer);
  assert.equal(v.getUint16(22, true), 2);
  assert.equal(v.getUint32(24, true), SR);
  assert.equal(v.getInt16(44 + 4, true), Math.round(0.5 * 32767));
});

test("STFT magnitude shape", () => {
  const frames = stftMagnitude(new Float32Array(SR / 2).fill(0.1), 1024, 256);
  assert.ok(frames.length > 80);
  assert.equal(frames[0].length, 512);
});
