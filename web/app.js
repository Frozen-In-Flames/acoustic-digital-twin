/* Acoustic Digital Twin — playable instrument shell.
 * Audio graph:
 *   synth voices -> input -> direct (delay/gain/pan) --------------> master
 *                         -> early pool x18 (delay/LP/gain/pan) ---> master
 *                         -> convolver A/B crossfade (late IR) ----> master
 *   master -> compressor -> destination
 * Direct + early parameters are smoothed (setTargetAtTime) on drag for
 * click-free motion. The late IR is regenerated debounced and crossfaded.
 */
import {
  BANDS_HZ, clamp, gainToDb, directPath, imageSourceReflections,
  reflectionPointOnWall, sabineRT60Bands, broadbandRT60, synthesizeIR,
  exponentialSweep, convolve, analyzeRecording, encodeWAV, stftMagnitude,
  mulberry32,
} from "./model.js";
import { frameFromRoomAnalysis } from "./measurement-contract.js";

const $ = (id) => document.getElementById(id);

const PRESETS = {
  booth:     { width: 2.2, depth: 2.6, height: 2.4, absorption: 0.55 },
  studio:    { width: 5.0, depth: 7.0, height: 3.2, absorption: 0.35 },
  hall:      { width: 12,  depth: 18,  height: 7.0, absorption: 0.25 },
  cathedral: { width: 20,  depth: 38,  height: 18,  absorption: 0.18 },
};

const state = {
  room: { width: 5, depth: 7, height: 3.2 },
  absorption: 0.35,
  source: { x: 1.6, y: 2.2, z: 1.6 },
  listener: { x: 3.4, y: 4.8, z: 1.4 },
  mix: 0.55,
  trim: 1.0,
  calibratedBands: null,   // [{hz, rt60, filled}] when calibration accepted
  confidence: null,
  lastAnalysis: null,
  lastSignal: null,        // {data, sampleRate, label} for spectrogram
  selected: "source",
};

const effectiveBands = () => {
  const base = state.calibratedBands ?? sabineRT60Bands(state.room, state.absorption);
  return base.map((b) => ({ hz: b.hz, rt60: clamp(b.rt60 * state.trim, 0.08, 12) }));
};
const currentDirect = () => directPath(state.source, state.listener);
const currentReflections = () =>
  imageSourceReflections(state.room, state.source, state.listener, state.absorption, 2);

/* ---------------- Audio engine -------------------------------------------- */
let ctx = null, input, master, directNodes, earlyPool = [], convA, convB, convGainA, convGainB, wetGain, earlyBus;
let activeConv = "A", irTimer = null;

function ensureAudio() {
  if (ctx) { if (ctx.state === "suspended") ctx.resume(); return ctx; }
  ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: "interactive" });
  master = ctx.createGain(); master.gain.value = 0.9;
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -14; comp.ratio.value = 4;
  master.connect(comp); comp.connect(ctx.destination);

  input = ctx.createGain(); input.gain.value = 0.9;

  const dDelay = ctx.createDelay(0.5), dGain = ctx.createGain(), dPan = ctx.createStereoPanner();
  input.connect(dDelay); dDelay.connect(dGain); dGain.connect(dPan); dPan.connect(master);
  directNodes = { delay: dDelay, gain: dGain, pan: dPan };

  earlyBus = ctx.createGain(); earlyBus.connect(master);
  for (let i = 0; i < 18; i++) {
    const delay = ctx.createDelay(0.5);
    const filter = ctx.createBiquadFilter(); filter.type = "lowpass";
    const gain = ctx.createGain(); gain.gain.value = 0;
    const pan = ctx.createStereoPanner();
    input.connect(delay); delay.connect(filter); filter.connect(gain);
    gain.connect(pan); pan.connect(earlyBus);
    earlyPool.push({ delay, filter, gain, pan });
  }

  wetGain = ctx.createGain(); wetGain.connect(master);
  convA = ctx.createConvolver(); convB = ctx.createConvolver();
  convGainA = ctx.createGain(); convGainB = ctx.createGain();
  convGainA.gain.value = 1; convGainB.gain.value = 0;
  input.connect(convA); input.connect(convB);
  convA.connect(convGainA); convB.connect(convGainB);
  convGainA.connect(wetGain); convGainB.connect(wetGain);

  updateAudioParams(true);
  regenerateLateIR(true);
  updateLatencyNote();
  return ctx;
}

function smooth(param, value, tc = 0.03) {
  param.setTargetAtTime(value, ctx.currentTime, tc);
}

function updateAudioParams(immediate = false) {
  if (!ctx) return;
  const d = currentDirect();
  const tc = immediate ? 0.005 : 0.03;
  smooth(directNodes.delay.delayTime, clamp(d.delaySec, 0, 0.49), tc);
  smooth(directNodes.gain.gain, clamp(d.gain * 0.55, 0, 1.2), tc);
  smooth(directNodes.pan.pan, d.pan, tc);
  const refs = currentReflections();
  const earlyScale = 0.55 * (0.25 + state.mix);
  earlyPool.forEach((slot, i) => {
    const r = refs[i];
    if (!r) { smooth(slot.gain.gain, 0, tc); return; }
    smooth(slot.delay.delayTime, clamp(r.delaySec, 0, 0.49), tc);
    smooth(slot.filter.frequency, r.lowpassHz, tc);
    smooth(slot.gain.gain, clamp(r.gain * earlyScale, 0, 0.8), tc);
    smooth(slot.pan.pan, r.pan, tc);
  });
  smooth(wetGain.gain, state.mix * 0.85, tc);
}

function lateIRBuffer() {
  const sr = ctx.sampleRate;
  const d = currentDirect();
  const ir = synthesizeIR({
    sampleRate: sr,
    // Late field only: direct/early are live paths, not baked into the IR.
    direct: { delaySec: d.delaySec, gain: 0, pan: 0 },
    reflections: [],
    rt60Bands: effectiveBands(),
    lateGain: 0.9,
    seed: 2024,
  });
  const buf = ctx.createBuffer(2, ir.left.length, sr);
  buf.copyToChannel(ir.left, 0);
  buf.copyToChannel(ir.right, 1);
  return buf;
}

function regenerateLateIR(immediate = false) {
  if (!ctx) return;
  const buf = lateIRBuffer();
  const t = ctx.currentTime;
  if (immediate) {
    convA.buffer = buf; convB.buffer = buf;
    convGainA.gain.setValueAtTime(1, t); convGainB.gain.setValueAtTime(0, t);
    activeConv = "A";
    return;
  }
  const fade = 0.18;
  if (activeConv === "A") {
    convB.buffer = buf;
    convGainB.gain.cancelScheduledValues(t);
    convGainA.gain.cancelScheduledValues(t);
    convGainB.gain.setValueAtTime(convGainB.gain.value, t);
    convGainA.gain.setValueAtTime(convGainA.gain.value, t);
    convGainB.gain.linearRampToValueAtTime(1, t + fade);
    convGainA.gain.linearRampToValueAtTime(0, t + fade);
    activeConv = "B";
  } else {
    convA.buffer = buf;
    convGainA.gain.cancelScheduledValues(t);
    convGainB.gain.cancelScheduledValues(t);
    convGainA.gain.setValueAtTime(convGainA.gain.value, t);
    convGainB.gain.setValueAtTime(convGainB.gain.value, t);
    convGainA.gain.linearRampToValueAtTime(1, t + fade);
    convGainB.gain.linearRampToValueAtTime(0, t + fade);
    activeConv = "A";
  }
}

function scheduleIRRegen() {
  if (!ctx) return;
  clearTimeout(irTimer);
  irTimer = setTimeout(() => regenerateLateIR(false), 300);
}

function updateLatencyNote() {
  if (!ctx) return;
  const base = ctx.baseLatency != null ? (ctx.baseLatency * 1000).toFixed(1) + " ms" : "not reported";
  const out = ctx.outputLatency != null ? (ctx.outputLatency * 1000).toFixed(1) + " ms" : "not reported";
  $("latencyNote").textContent =
    `Sample rate ${ctx.sampleRate} Hz · baseLatency ${base} · outputLatency ${out} ` +
    `(browser-reported; total path latency also includes device buffering the page cannot see). ` +
    `Graph: 1 direct + ${earlyPool.length} early-reflection paths + 2 convolvers (one crossfading). ` +
    `Late IR regenerates debounced 300 ms after a change and crossfades over 180 ms.`;
}

/* ---------------- Built-in musical source --------------------------------- */
let playing = false, schedTimer = null, nextStepTime = 0, step = 0;
const CHORDS = [ // A minor progression, semitone offsets from A
  { root: 0, tones: [0, 3, 7] },   // Am
  { root: -4, tones: [-4, 0, 3] }, // F
  { root: 3, tones: [3, 7, 10] },  // C
  { root: -2, tones: [-2, 2, 5] }, // G
];
const midiHz = (m) => 440 * Math.pow(2, (m - 69) / 12);

function voiceNoise(t, dur, gain, filterType, freq) {
  const len = Math.floor(ctx.sampleRate * dur);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  const rng = mulberry32(Math.floor(t * 1000) + len);
  for (let i = 0; i < len; i++) data[i] = (rng() * 2 - 1) * Math.exp(-i / (len / 3));
  const src = ctx.createBufferSource(); src.buffer = buf;
  const f = ctx.createBiquadFilter(); f.type = filterType; f.frequency.value = freq;
  const g = ctx.createGain(); g.gain.value = gain;
  src.connect(f); f.connect(g); g.connect(input);
  src.start(t);
}
function voiceTone(t, midi, dur, gain, type = "triangle") {
  const osc = ctx.createOscillator(); osc.type = type; osc.frequency.value = midiHz(midi);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(gain, t + 0.008);
  g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
  osc.connect(g); g.connect(input);
  osc.start(t); osc.stop(t + dur + 0.05);
}
function voiceKick(t) {
  const osc = ctx.createOscillator(); osc.type = "sine";
  osc.frequency.setValueAtTime(130, t);
  osc.frequency.exponentialRampToValueAtTime(42, t + 0.12);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.9, t);
  g.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
  osc.connect(g); g.connect(input);
  osc.start(t); osc.stop(t + 0.3);
}

function scheduleStep(s, t) {
  const bar = Math.floor(s / 16) % 4;
  const beat = s % 16;
  const keyShift = Number($("keySel").value);
  const chord = CHORDS[bar];
  if (beat === 0 || beat === 7 || beat === 10) voiceKick(t);
  if (beat === 4 || beat === 12) voiceNoise(t, 0.16, 0.5, "bandpass", 1800);
  if (beat % 2 === 0) voiceNoise(t, 0.04, beat % 4 === 2 ? 0.16 : 0.08, "highpass", 7500);
  const bassPattern = [0, -1, -1, 0, -1, -1, 12, -1, 0, -1, -1, 0, -1, 10, -1, -1];
  if (bassPattern[beat] >= 0) {
    voiceTone(t, 45 + keyShift + chord.root + (bassPattern[beat] === 12 ? 12 : bassPattern[beat] === 10 ? 10 : 0),
      0.26, 0.42, "sine");
  }
  const keyPattern = [0, -1, 1, -1, 2, -1, 1, -1, 0, -1, 1, 2, -1, 1, -1, -1];
  if (keyPattern[beat] >= 0) {
    voiceTone(t, 69 + keyShift + chord.tones[keyPattern[beat]], 0.5, 0.16, "triangle");
    voiceTone(t, 69 + keyShift + chord.tones[keyPattern[beat]] + 12, 0.32, 0.05, "sine");
  }
}

function schedulerTick() {
  const tempo = Number($("tempo").value);
  const stepDur = 60 / tempo / 4;
  while (nextStepTime < ctx.currentTime + 0.14) {
    scheduleStep(step, nextStepTime);
    nextStepTime += stepDur;
    step++;
  }
}

$("playBtn").addEventListener("click", () => {
  ensureAudio();
  playing = !playing;
  const btn = $("playBtn");
  btn.setAttribute("aria-pressed", String(playing));
  btn.textContent = playing ? "■ Stop" : "▶ Play source";
  if (playing) {
    step = 0;
    nextStepTime = ctx.currentTime + 0.06;
    schedTimer = setInterval(schedulerTick, 27);
    schedulerTick();
  } else {
    clearInterval(schedTimer);
  }
});

/* ---------------- Room canvas --------------------------------------------- */
const canvas = $("roomCanvas");
const cctx = canvas.getContext("2d");
let view = null; // {x0,y0,scale} room rect in CSS px

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(2, Math.round(rect.width * dpr));
  canvas.height = Math.max(2, Math.round(rect.height * dpr));
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawRoom();
}
new ResizeObserver(resizeCanvas).observe(canvas);

function roomTransform(w, h) {
  const pad = 46;
  const scale = Math.min((w - pad * 2) / state.room.width, (h - pad * 2) / state.room.depth);
  const rw = state.room.width * scale, rh = state.room.depth * scale;
  return { x0: (w - rw) / 2, y0: (h - rh) / 2, scale, rw, rh };
}
const toPx = (p) => ({ x: view.x0 + p.x * view.scale, y: view.y0 + p.y * view.scale });

function drawRoom() {
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  if (w < 10 || h < 10) return;
  view = roomTransform(w, h);
  cctx.clearRect(0, 0, w, h);

  // Floor + metre grid
  cctx.fillStyle = "#141b26";
  cctx.fillRect(view.x0, view.y0, view.rw, view.rh);
  cctx.strokeStyle = "rgba(120,140,165,.13)";
  cctx.lineWidth = 1;
  for (let gx = 1; gx < state.room.width; gx++) {
    cctx.beginPath();
    cctx.moveTo(view.x0 + gx * view.scale, view.y0);
    cctx.lineTo(view.x0 + gx * view.scale, view.y0 + view.rh);
    cctx.stroke();
  }
  for (let gy = 1; gy < state.room.depth; gy++) {
    cctx.beginPath();
    cctx.moveTo(view.x0, view.y0 + gy * view.scale);
    cctx.lineTo(view.x0 + view.rw, view.y0 + gy * view.scale);
    cctx.stroke();
  }

  const src = toPx(state.source), lis = toPx(state.listener);
  const refs = currentReflections();
  const maxGain = Math.max(...refs.map((r) => r.gain), 0.01);

  // First-order vertical-wall reflection paths
  for (const r of refs) {
    if (r.order !== 1 || r.wall === "floor" || r.wall === "ceiling") continue;
    const pt = reflectionPointOnWall(state.room, state.source, state.listener, r.wall);
    if (!pt) continue;
    const p = toPx(pt);
    cctx.strokeStyle = `rgba(150,170,195,${0.12 + 0.5 * (r.gain / maxGain)})`;
    cctx.lineWidth = 1 + 1.6 * (r.gain / maxGain);
    cctx.beginPath();
    cctx.moveTo(src.x, src.y); cctx.lineTo(p.x, p.y); cctx.lineTo(lis.x, lis.y);
    cctx.stroke();
    cctx.fillStyle = "rgba(190,205,225,.8)";
    cctx.beginPath(); cctx.arc(p.x, p.y, 2.4, 0, Math.PI * 2); cctx.fill();
  }

  // Direct path
  cctx.strokeStyle = "rgba(255,180,84,.85)";
  cctx.lineWidth = 1.6;
  cctx.setLineDash([5, 4]);
  cctx.beginPath(); cctx.moveTo(src.x, src.y); cctx.lineTo(lis.x, lis.y); cctx.stroke();
  cctx.setLineDash([]);

  // Walls
  cctx.strokeStyle = "#8fa5bd";
  cctx.lineWidth = 5;
  cctx.strokeRect(view.x0, view.y0, view.rw, view.rh);
  cctx.fillStyle = "#93a3b5";
  cctx.font = "12px system-ui";
  cctx.textAlign = "center";
  cctx.fillText(`${state.room.width.toFixed(1)} m`, view.x0 + view.rw / 2, view.y0 - 12);
  cctx.save();
  cctx.translate(view.x0 - 14, view.y0 + view.rh / 2);
  cctx.rotate(-Math.PI / 2);
  cctx.fillText(`${state.room.depth.toFixed(1)} m`, 0, 0);
  cctx.restore();

  // Handles
  const handle = (p, color, label, selected) => {
    if (selected) {
      cctx.strokeStyle = color; cctx.lineWidth = 1.5;
      cctx.beginPath(); cctx.arc(p.x, p.y, 24, 0, Math.PI * 2); cctx.stroke();
    }
    cctx.fillStyle = color;
    cctx.beginPath(); cctx.arc(p.x, p.y, 15, 0, Math.PI * 2); cctx.fill();
    cctx.fillStyle = "#0b0e12";
    cctx.font = "bold 13px system-ui";
    cctx.textAlign = "center"; cctx.textBaseline = "middle";
    cctx.fillText(label, p.x, p.y + 0.5);
    cctx.textBaseline = "alphabetic";
  };
  // Listener facing tick (north)
  cctx.strokeStyle = "#4fd8e8"; cctx.lineWidth = 2.5;
  cctx.beginPath(); cctx.moveTo(lis.x, lis.y - 15); cctx.lineTo(lis.x, lis.y - 26); cctx.stroke();
  handle(src, "#ffb454", "S", state.selected === "source");
  handle(lis, "#4fd8e8", "L", state.selected === "listener");
}

let dragging = null;
function pointerPos(e) {
  const rect = canvas.getBoundingClientRect();
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}
canvas.addEventListener("pointerdown", (e) => {
  const p = pointerPos(e);
  const src = toPx(state.source), lis = toPx(state.listener);
  const dS = Math.hypot(p.x - src.x, p.y - src.y);
  const dL = Math.hypot(p.x - lis.x, p.y - lis.y);
  dragging = dS <= dL ? "source" : "listener";
  if (Math.min(dS, dL) > 60 && e.pointerType === "mouse") dragging = null;
  if (dragging) {
    state.selected = dragging;
    canvas.setPointerCapture(e.pointerId);
    moveDragged(p);
  }
});
canvas.addEventListener("pointermove", (e) => { if (dragging) moveDragged(pointerPos(e)); });
canvas.addEventListener("pointerup", () => { dragging = null; scheduleIRRegen(); });
canvas.addEventListener("pointercancel", () => { dragging = null; });

function moveDragged(p) {
  const target = state[dragging];
  target.x = clamp((p.x - view.x0) / view.scale, 0.25, state.room.width - 0.25);
  target.y = clamp((p.y - view.y0) / view.scale, 0.25, state.room.depth - 0.25);
  onModelChanged(false);
}
canvas.addEventListener("keydown", (e) => {
  if (e.key === "s" || e.key === "S") state.selected = "source";
  else if (e.key === "l" || e.key === "L") state.selected = "listener";
  else if (e.key.startsWith("Arrow")) {
    const t = state[state.selected];
    const d = e.shiftKey ? 0.5 : 0.1;
    if (e.key === "ArrowLeft") t.x -= d;
    if (e.key === "ArrowRight") t.x += d;
    if (e.key === "ArrowUp") t.y -= d;
    if (e.key === "ArrowDown") t.y += d;
    t.x = clamp(t.x, 0.25, state.room.width - 0.25);
    t.y = clamp(t.y, 0.25, state.room.depth - 0.25);
    e.preventDefault();
    onModelChanged(true);
    return;
  } else return;
  drawRoom();
});

/* ---------------- UI wiring ----------------------------------------------- */
function fmtReadout() {
  const d = currentDirect();
  const rt = broadbandRT60(effectiveBands());
  $("readout").textContent =
    `${d.distance.toFixed(2)} m · direct ${(d.delaySec * 1000).toFixed(1)} ms · RT60 ${rt.toFixed(2)} s`;
}

let inspectDirty = true;
function onModelChanged(regenIR) {
  drawRoom();
  fmtReadout();
  updateAudioParams(false);
  if (regenIR) scheduleIRRegen();
  inspectDirty = true;
  if (!$("inspect").hidden) refreshInspect();
}

function syncRoomControls() {
  $("roomW").value = state.room.width;
  $("roomD").value = state.room.depth;
  $("roomH").value = state.room.height;
  $("roomA").value = Math.round(state.absorption * 100);
  $("wOut").textContent = `${state.room.width.toFixed(1)} m`;
  $("dOut").textContent = `${state.room.depth.toFixed(1)} m`;
  $("hOut").textContent = `${state.room.height.toFixed(1)} m`;
  $("aOut").textContent = state.absorption.toFixed(2);
}

function clampPositions() {
  for (const p of [state.source, state.listener]) {
    p.x = clamp(p.x, 0.25, state.room.width - 0.25);
    p.y = clamp(p.y, 0.25, state.room.depth - 0.25);
    p.z = clamp(p.z, 0.4, state.room.height - 0.3);
  }
}

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.preset];
    state.room = { width: p.width, depth: p.depth, height: p.height };
    state.absorption = p.absorption;
    // Keep relative positions inside the new room.
    state.source = { x: p.width * 0.32, y: p.depth * 0.3, z: Math.min(1.6, p.height - 0.5) };
    state.listener = { x: p.width * 0.68, y: p.depth * 0.66, z: Math.min(1.4, p.height - 0.5) };
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", b === btn));
    syncRoomControls();
    onModelChanged(true);
  });
});

for (const [id, apply] of [
  ["roomW", (v) => { state.room.width = v; }],
  ["roomD", (v) => { state.room.depth = v; }],
  ["roomH", (v) => { state.room.height = v; }],
  ["roomA", (v) => { state.absorption = v / 100; }],
]) {
  $(id).addEventListener("input", (e) => {
    apply(Number(e.target.value));
    clampPositions();
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
    syncRoomControls();
    onModelChanged(true);
  });
}
$("tempo").addEventListener("input", (e) => { $("tempoOut").textContent = `${e.target.value} BPM`; });
$("mix").addEventListener("input", (e) => {
  state.mix = Number(e.target.value) / 100;
  $("mixOut").textContent = `${e.target.value}%`;
  updateAudioParams(false);
});
$("trim").addEventListener("input", (e) => {
  state.trim = Number(e.target.value) / 100;
  $("trimOut").textContent = `${state.trim.toFixed(2)}×`;
  fmtReadout();
  scheduleIRRegen();
  inspectDirty = true;
  if (!$("inspect").hidden) refreshInspect();
});

/* ---------------- Calibration --------------------------------------------- */
function setConfidenceChip(text, cls = "") {
  const chip = $("confidenceChip");
  chip.textContent = text;
  chip.className = `chip ${cls}`;
}

function applyAnalysis(result, label) {
  state.lastAnalysis = { ...result, label };
  // Shared measurement contract (acoustic-measurement/1): every calibration
  // analysis emits a timestamped, confidence-bearing contract frame.
  state.lastContractFrame = frameFromRoomAnalysis({
    t: Date.now(),
    bands: (result.bands ?? []).map((b) => ({
      hz: b.hz, rt60: b.rt60 ?? null,
      confidence: b.rt60 != null ? result.confidence : 0,
      filled: b.rt60 == null,
    })),
    confidence: result.confidence ?? 0,
    source: /synthetic|generated/i.test(label) ? "simulation"
      : /microphone/i.test(label) ? "live-mic" : "file",
  });
  const box = $("calibResult");
  if (result.sufficient) {
    const sabine = sabineRT60Bands(state.room, state.absorption);
    state.calibratedBands = BANDS_HZ.map((hz, i) => {
      const band = result.bands.find((b) => b.hz === hz);
      return band && band.rt60 != null
        ? { hz, rt60: band.rt60, filled: false }
        : { hz, rt60: sabine[i].rt60, filled: true };
    });
    state.confidence = result.confidence;
    const filled = state.calibratedBands.filter((b) => b.filled).map((b) => b.hz);
    box.className = "result good";
    box.textContent =
      `${label}: RT60 ${result.rt60.toFixed(2)} s (mid-band), confidence ${result.confidence.toFixed(2)}. ` +
      `${result.reason}` +
      (filled.length ? ` Bands ${filled.join(", ")} Hz had no fittable decay and keep the preset estimate (labeled in Inspect).` : "");
    setConfidenceChip(`Calibrated · RT60 ${result.rt60.toFixed(2)} s · confidence ${result.confidence.toFixed(2)}`, "good");
    $("resetCalib").hidden = false;
    scheduleIRRegen();
  } else {
    box.className = "result warn";
    box.textContent =
      `Insufficient data — ${label}. ${result.reason} ` +
      `Confidence ${result.confidence.toFixed(2)}. Current model kept; no geometry or reflections were invented.`;
    setConfidenceChip("Insufficient data · previous model kept", "warn");
  }
  inspectDirty = true;
  if (!$("inspect").hidden) refreshInspect();
  fmtReadout();
}

function modelIRMono(sr = 48000) {
  const ir = synthesizeIR({
    sampleRate: sr,
    direct: currentDirect(),
    reflections: currentReflections(),
    rt60Bands: effectiveBands(),
    lateGain: 0.9,
    seed: 99,
  });
  const mono = new Float32Array(ir.left.length);
  for (let i = 0; i < mono.length; i++) mono[i] = (ir.left[i] + ir.right[i]) / 2;
  return { ir, mono };
}

$("clapBtn").addEventListener("click", () => {
  ensureAudio();
  // Audible clap through the live room model.
  voiceNoise(ctx.currentTime + 0.02, 0.03, 0.9, "bandpass", 2500);
  voiceNoise(ctx.currentTime + 0.02, 0.012, 0.7, "highpass", 5000);
  // Estimate back from the model's own IR (synthetic self-check).
  const { mono } = modelIRMono(48000);
  state.lastSignal = { data: mono, sampleRate: 48000, label: "Synthetic clap: model impulse response" };
  const result = analyzeRecording(mono, 48000, { kind: "impulse" });
  applyAnalysis(result, "Synthetic clap self-check (model IR, not a real room)");
});

$("sweepPlayBtn").addEventListener("click", () => {
  ensureAudio();
  const sr = ctx.sampleRate;
  const sweep = exponentialSweep(sr, 2.5, 40, Math.min(16000, sr * 0.45));
  const buf = ctx.createBuffer(1, sweep.length, sr);
  buf.copyToChannel(sweep, 0);
  const src = ctx.createBufferSource(); src.buffer = buf;
  const g = ctx.createGain(); g.gain.value = 0.25; // capped level
  src.connect(g); g.connect(master); // bypasses the model: excites the real room
  src.start();
  $("calibResult").className = "result";
  $("calibResult").textContent =
    "Playing exponential sweep (40 Hz–16 kHz, 2.5 s, capped level) into the room. " +
    "Record it with the microphone button set to “Sweep response recording”, or upload a recording of it.";
});

$("sweepGenBtn").addEventListener("click", () => {
  const sr = 48000;
  const sweep = exponentialSweep(sr, 2, 40, 16000);
  const { mono } = modelIRMono(sr);
  const response = convolve(sweep, mono);
  state.lastSignal = { data: response, sampleRate: sr, label: "Generated sweep response (sweep × model IR)" };
  const result = analyzeRecording(response, sr, { kind: "sweep", sweep });
  applyAnalysis(result, "Generated sweep response (synthetic, not a real room)");
});

async function decodeToMono(arrayBuffer) {
  ensureAudio();
  const audio = await ctx.decodeAudioData(arrayBuffer);
  const maxSamples = Math.floor(30 * audio.sampleRate);
  const n = Math.min(audio.length, maxSamples);
  const mono = new Float32Array(n);
  for (let ch = 0; ch < audio.numberOfChannels; ch++) {
    const data = audio.getChannelData(ch);
    for (let i = 0; i < n; i++) mono[i] += data[i] / audio.numberOfChannels;
  }
  return { mono, sampleRate: audio.sampleRate, truncated: audio.length > maxSamples };
}

function analyzeExternal(mono, sampleRate, label) {
  const kind = $("recKind").value;
  state.lastSignal = { data: mono, sampleRate, label };
  const opts = { kind };
  if (kind === "sweep") {
    opts.sweep = exponentialSweep(sampleRate, 2.5, 40, Math.min(16000, sampleRate * 0.45));
  }
  const result = analyzeRecording(mono, sampleRate, opts);
  applyAnalysis(result, label);
}

$("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const { mono, sampleRate, truncated } = await decodeToMono(await file.arrayBuffer());
    analyzeExternal(mono, sampleRate, `Upload “${file.name}”${truncated ? " (first 30 s)" : ""}`);
  } catch (err) {
    $("calibResult").className = "result warn";
    $("calibResult").textContent = `Could not decode that file (${err.message}). Try WAV, MP3, or M4A.`;
  }
  e.target.value = "";
});

let micRecorder = null, micStream = null, micTimer = null;
$("micBtn").addEventListener("click", async () => {
  const btn = $("micBtn");
  if (micRecorder && micRecorder.state === "recording") { micRecorder.stop(); return; }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    $("calibResult").className = "result warn";
    $("calibResult").textContent = `Microphone not available (${err.name}). Upload a recording instead.`;
    return;
  }
  const chunks = [];
  micRecorder = new MediaRecorder(micStream);
  micRecorder.ondataavailable = (e) => chunks.push(e.data);
  micRecorder.onstop = async () => {
    clearTimeout(micTimer);
    micStream.getTracks().forEach((t) => t.stop());
    btn.textContent = "● Record microphone";
    btn.setAttribute("aria-pressed", "false");
    try {
      const blob = new Blob(chunks, { type: micRecorder.mimeType });
      const { mono, sampleRate } = await decodeToMono(await blob.arrayBuffer());
      analyzeExternal(mono, sampleRate, "Microphone recording");
    } catch (err) {
      $("calibResult").className = "result warn";
      $("calibResult").textContent = `Could not decode microphone recording (${err.message}).`;
    }
  };
  micRecorder.start();
  btn.textContent = "■ Stop recording (max 15 s)";
  btn.setAttribute("aria-pressed", "true");
  micTimer = setTimeout(() => { if (micRecorder.state === "recording") micRecorder.stop(); }, 15000);
});

$("resetCalib").addEventListener("click", () => {
  state.calibratedBands = null;
  state.confidence = null;
  $("resetCalib").hidden = true;
  $("calibResult").className = "result";
  $("calibResult").textContent = "Calibration discarded. Preset (Sabine) model in use.";
  setConfidenceChip("Model: preset room · confidence — (not calibrated)");
  scheduleIRRegen();
  fmtReadout();
  inspectDirty = true;
  if (!$("inspect").hidden) refreshInspect();
});

/* ---------------- Export --------------------------------------------------- */
function download(bytes, name, type) {
  const blob = new Blob([bytes], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

$("exportIr").addEventListener("click", () => {
  const { ir } = modelIRMono(48000);
  download(encodeWAV(ir.left, ir.right, 48000), "acoustic-twin-ir.wav", "audio/wav");
});

$("exportJson").addEventListener("click", () => {
  const d = currentDirect();
  const model = {
    format: "acoustic-digital-twin/1",
    generatedAt: new Date().toISOString(),
    room: { ...state.room, absorption: state.absorption, geometry: "shoebox, specular only" },
    source: state.source, listener: state.listener,
    direct: { distanceM: d.distance, delayMs: d.delaySec * 1000, gain: d.gain, azimuthDeg: d.azimuth * 180 / Math.PI, pan: d.pan },
    earlyReflections: currentReflections().map((r) => ({
      path: r.wall, order: r.order, delayMs: r.delaySec * 1000, gain: r.gain,
      azimuthDeg: r.azimuth * 180 / Math.PI, pan: r.pan, lowpassHz: r.lowpassHz,
    })),
    rt60Bands: effectiveBands().map((b, i) => ({
      hz: b.hz, rt60Sec: b.rt60,
      source: state.calibratedBands
        ? (state.calibratedBands[i].filled ? "preset estimate (band not fittable)" : "calibrated")
        : "Sabine preset estimate",
    })),
    decayTrim: state.trim, roomMix: state.mix,
    confidence: state.confidence,
    measurementContractFrame: state.lastContractFrame ?? null,
    calibration: state.lastAnalysis
      ? { label: state.lastAnalysis.label, sufficient: state.lastAnalysis.sufficient, reason: state.lastAnalysis.reason }
      : null,
    limits: "Shoebox specular model; no diffraction/furniture; stereo pan is not HRTF; real-room calibration accuracy unproven.",
  };
  download(new TextEncoder().encode(JSON.stringify(model, null, 2)), "acoustic-twin-model.json", "application/json");
});

/* ---------------- Inspect -------------------------------------------------- */
$("inspectToggle").addEventListener("click", () => {
  const panel = $("inspect");
  const open = panel.hidden;
  panel.hidden = !open;
  $("inspectToggle").setAttribute("aria-expanded", String(open));
  if (open) refreshInspect();
});

function drawSpectrogram() {
  const cv = $("spectro");
  const g = cv.getContext("2d");
  let signal, sr, label;
  if (state.lastSignal) {
    ({ data: signal, sampleRate: sr, label } = state.lastSignal);
  } else {
    const { mono } = modelIRMono(48000);
    signal = mono; sr = 48000; label = "Model impulse response";
  }
  $("spectroNote").textContent = `${label}. Log frequency 60 Hz–16 kHz, time →.`;
  // Cap analysis length for responsiveness.
  const capped = signal.subarray(0, Math.min(signal.length, sr * 8));
  const frames = stftMagnitude(capped, 1024, 256);
  g.fillStyle = "#05070a"; g.fillRect(0, 0, cv.width, cv.height);
  if (!frames.length) return;
  let peak = 0;
  for (const f of frames) for (const v of f) peak = Math.max(peak, v);
  const fMin = 60, fMax = Math.min(16000, sr / 2);
  const colW = cv.width / frames.length;
  for (let x = 0; x < frames.length; x++) {
    for (let y = 0; y < cv.height; y += 2) {
      const frac = 1 - y / cv.height;
      const freq = fMin * Math.pow(fMax / fMin, frac);
      const bin = clamp(Math.round((freq / sr) * 1024), 0, frames[x].length - 1);
      const db = gainToDb(frames[x][bin] / Math.max(peak, 1e-9));
      const t = clamp((db + 70) / 70, 0, 1);
      if (t < 0.04) continue;
      const r = Math.round(20 + 235 * Math.pow(t, 2.2));
      const gr = Math.round(30 + 190 * t);
      const b = Math.round(60 + 170 * (1 - t) * t * 2);
      g.fillStyle = `rgb(${r},${gr},${b})`;
      g.fillRect(x * colW, y, Math.ceil(colW), 2);
    }
  }
  g.fillStyle = "#93a3b5"; g.font = "11px system-ui";
  for (const f of [125, 500, 2000, 8000]) {
    const frac = Math.log(f / fMin) / Math.log(fMax / fMin);
    g.fillText(`${f} Hz`, 6, cv.height - frac * cv.height - 3);
  }
}

function refreshInspect() {
  if (!inspectDirty && state.lastSignal) { /* still refresh tables cheaply */ }
  inspectDirty = false;
  const d = currentDirect();
  $("paramSummary").textContent =
    `Room ${state.room.width}×${state.room.depth}×${state.room.height} m, absorption ${state.absorption.toFixed(2)} · ` +
    `source (${state.source.x.toFixed(2)}, ${state.source.y.toFixed(2)}, ${state.source.z.toFixed(2)}) · ` +
    `listener (${state.listener.x.toFixed(2)}, ${state.listener.y.toFixed(2)}, ${state.listener.z.toFixed(2)}) · ` +
    `direct ${d.distance.toFixed(2)} m / ${(d.delaySec * 1000).toFixed(1)} ms / pan ${d.pan.toFixed(2)}. ` +
    (state.calibratedBands ? "RT60 bands: calibrated (filled bands labeled)." : "RT60 bands: Sabine preset estimate, not measured.");

  const bandBody = $("bandTable").querySelector("tbody");
  bandBody.innerHTML = effectiveBands().map((b, i) => {
    const src = state.calibratedBands
      ? (state.calibratedBands[i].filled ? "preset (not fittable)" : "calibrated")
      : "Sabine preset";
    return `<tr><td>${b.hz} Hz</td><td>${b.rt60.toFixed(2)}</td><td>${src}</td></tr>`;
  }).join("");

  const reflBody = $("reflTable").querySelector("tbody");
  reflBody.innerHTML = currentReflections().map((r) =>
    `<tr><td>${r.wall}</td><td>${(r.delaySec * 1000).toFixed(1)} ms</td>` +
    `<td>${gainToDb(r.gain).toFixed(1)} dB</td><td>${(r.azimuth * 180 / Math.PI).toFixed(0)}°</td></tr>`
  ).join("");

  const a = state.lastAnalysis;
  if (a) {
    $("measuredRefl").innerHTML = a.reflections && a.reflections.length
      ? a.reflections.map((r) =>
          `+${r.delayMs.toFixed(1)} ms · ${r.gainDbRelDirect.toFixed(1)} dB rel. direct · extra path ${r.extraPathM.toFixed(2)} m`
        ).join("<br>") + "<br><em>Delays only — not mapped to walls.</em>"
      : (a.reflectionsNote || "No reflection peaks above threshold in the measured IR.");
    const bandDetail = (a.bands || []).map((b) =>
      `${b.hz} Hz: ${b.rt60 != null ? b.rt60.toFixed(2) + " s" : "not fittable"}` +
      (b.method ? ` (${b.method}, R² ${b.r2.toFixed(2)})` : b.segments != null ? ` (${b.segments} segments)` : "")
    ).join(" · ");
    $("analysisDetails").textContent =
      `${a.label} — sufficient: ${a.sufficient}, confidence ${a.confidence.toFixed(2)}. ${a.reason} ${bandDetail}`;
  }
  drawSpectrogram();
  updateLatencyNote();
}

/* ---------------- Init ----------------------------------------------------- */
syncRoomControls();
fmtReadout();
resizeCanvas();
