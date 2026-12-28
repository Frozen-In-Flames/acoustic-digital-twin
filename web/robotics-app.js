import {
  mulberry32, OccupancyGrid, truthGrid, acousticPulse, lidarSweep,
  localizeExternalSource, fusePosePrior, toPerceptionState, clamp,
  makeChirp,
} from './robotics.js';
import {
  negotiateMicArray, channelStats, estimateLiveBearing, estimateEchoRange,
  livePerceptionExport, PhonePingMapper, trilaterateReflector,
  detectSteps, headingFromOrientation,
} from './live-mic.js';
import {
  frameFromRoboticsPulse, frameFromLiveMic, toMultimodalFrame,
  makeMeasurement,
} from './measurement-contract.js';
import { createPerceiver } from './vendor/offline-multimodal-perception/fusion.js';

const $ = (id) => document.getElementById(id);
const canvas = $('simCanvas');
const ctx = canvas.getContext('2d');

const LAYOUTS = {
  studio: {
    width: 12, height: 9, wallAbsorption: 0.25,
    obstacles: [
      { x: 3, y: 2, w: 1.6, h: 1.0, absorption: 0.3, label: 'desk' },
      { x: 7.5, y: 5.5, w: 2.0, h: 1.2, absorption: 0.85, label: 'soft sofa' },
      { x: 8.6, y: 1.2, w: 0.25, h: 2.4, absorption: 0.15, lidarVisible: false, label: 'glass' },
    ],
  },
  warehouse: {
    width: 20, height: 14, wallAbsorption: 0.15,
    obstacles: [
      { x: 4, y: 3, w: 4, h: 1.2, absorption: 0.35, label: 'shelf' },
      { x: 4, y: 8, w: 4, h: 1.2, absorption: 0.35, label: 'shelf' },
      { x: 12, y: 3, w: 4, h: 1.2, absorption: 0.5, label: 'crates' },
      { x: 12, y: 8, w: 4, h: 1.2, absorption: 0.5, label: 'crates' },
      { x: 9.4, y: 5.8, w: 1.2, h: 2.4, absorption: 0.2, label: 'pillar' },
    ],
  },
  anechoic: {
    width: 10, height: 8, wallAbsorption: 0.97,
    obstacles: [{ x: 4, y: 3, w: 2, h: 2, absorption: 0.97, label: 'absorber' }],
  },
  openField: { width: 40, height: 30, wallAbsorption: 0.4, obstacles: [] },
};

let world = LAYOUTS.studio;
let grid = new OccupancyGrid(world.width, world.height, 0.25);
let drone = { x: 6, y: 4.5, heading: -0.6 };
let poseEst = { ...drone };
let source = { x: 9.8, y: 7.6 };
let patrol = true;
let patrolT = 0;
let pulseCount = 0;
let lastPulse = null;
let lastLidar = null;
let lastLoc = null;
let ringT = 1; // chirp ring animation 0..1
let mapChangeRate = 0;
let lastIou = null;
const rng = mulberry32(20261228);
// Live mic / phone-ping state (defined early; engine functions below).
const live = {
  stream: null, ctx: null, granted: null, devices: [],
  buffers: [], writeIdx: 0, sr: 48000, stats: null, bearing: null,
  echo: null, pinging: false, pingTimer: null, capture: null,
  perceiver: createPerceiver(), perception: null,
  mapper: new PhonePingMapper({ widthM: 12, heightM: 9 }),
  spacingM: 0.15, headingRad: null, motionMags: [], lastContractFrame: null,
  analysisTimer: null,
};

function resetWorld(name) {
  world = LAYOUTS[name];
  grid = new OccupancyGrid(world.width, world.height, 0.25);
  patrolT = 0.8;
  drone = {
    x: world.width / 2 + world.width * 0.32 * Math.cos(patrolT),
    y: world.height / 2 + world.height * 0.32 * Math.sin(patrolT),
    heading: patrolT + Math.PI / 2,
  };
  poseEst = { ...drone };
  source = { x: world.width * 0.82, y: world.height * 0.84 };
  pulseCount = 0; lastPulse = null; lastLoc = null; lastIou = null;
  live.mapper = new PhonePingMapper({ widthM: world.width, heightM: world.height });
  live.mapper.moveTo(drone.x, drone.y);
  document.querySelectorAll('[data-layout]').forEach((b) =>
    b.classList.toggle('active', b.dataset.layout === name));
  runPulse();
}

function senses() {
  return {
    acoustic: $('senseAcoustic').checked,
    lidar: $('senseLidar').checked,
    imu: $('senseImu').checked,
    tdoa: $('senseTdoa').checked,
    truth: $('showTruth').checked,
  };
}
const motorDb = () => Number($('motorDb').value);
const windDb = () => Number($('windDb').value);

function runPulse() {
  pulseCount++;
  ringT = 0;
  const s = senses();
  const before = grid.occupiedFraction();
  // pose estimate: IMU prior fuses dead reckoning with a noisy measurement
  const meas = {
    x: drone.x + (rng() - 0.5) * 0.4,
    y: drone.y + (rng() - 0.5) * 0.4,
    heading: drone.heading + (rng() - 0.5) * 0.15,
  };
  poseEst = s.imu
    ? fusePosePrior(poseEst, { x: 0, y: 0, turn: 0 }, 0.7, meas, 0.45)
    : meas;
  const mapPose = s.imu ? poseEst : drone;

  lastPulse = s.acoustic
    ? acousticPulse(world, drone, {
      motorDb: motorDb(), windDb: windDb(),
      cancelMotor: $('cancelMotor').checked, rng,
    })
    : null;
  if (lastPulse && lastPulse.state !== 'insufficient') {
    for (const d of lastPulse.detections) {
      grid.updateBeam(mapPose.x, mapPose.y,
        d.angle + (mapPose.heading - drone.heading), d.rangeM, true, d.confidence);
    }
  }
  lastLidar = s.lidar ? lidarSweep(world, drone, { rng }) : null;
  if (lastLidar) {
    for (const d of lastLidar.detections) {
      grid.updateBeam(mapPose.x, mapPose.y,
        d.angle + (mapPose.heading - drone.heading), d.rangeM, true, 1);
    }
  }
  lastLoc = s.tdoa
    ? localizeExternalSource(world, drone, source, {
      motorDb: motorDb(), windDb: windDb(), rng,
    })
    : null;
  mapChangeRate = clamp(Math.abs(grid.occupiedFraction() - before) * 8, 0, 1);
  // Robotics mode emits shared contract frames too (source: simulation),
  // unless live-mic frames are flowing, which take precedence in export.
  if (!live.stream) {
    live.lastContractFrame = frameFromRoboticsPulse({
      t: Date.now(), pulse: lastPulse, loc: lastLoc, pose: drone,
    });
  }
  lastIou = grid.iou(truthGrid(world, grid.cols, grid.rows));
  updateHud();
}

function stateLabel() {
  if (live.pinging) {
    const e = live.echo;
    return [e?.available
      ? `📍 Pinging my room — reflector ${e.rangeM.toFixed(2)} m ahead · confidence ${(e.confidence * 100).toFixed(0)}% · move slowly`
      : '📍 Pinging my room — listening for an echo… move slowly', 'good'];
  }
  const s = senses();
  if (!s.acoustic && !s.lidar) return ['No mapping sense on', 'warn'];
  if (lastPulse && lastPulse.state === 'insufficient' && !s.lidar) {
    return [`Insufficient data — echoes swamped (SNR ${lastPulse.snrDb.toFixed(0)} dB), map held`, 'warn'];
  }
  if (lastPulse && lastPulse.state === 'insufficient') {
    return ['Acoustic insufficient data — range channel carrying the map', 'warn'];
  }
  if (lastPulse && lastPulse.state === 'degraded') {
    return [`Degraded — confidence ${(lastPulse.confidence * 100).toFixed(0)}%`, 'warn'];
  }
  const conf = lastPulse ? lastPulse.confidence : (lastLidar ? 0.95 : 0);
  return [`Tracking — confidence ${(conf * 100).toFixed(0)}% · map IoU vs sim truth ${lastIou?.toFixed(2) ?? '—'}`, 'good'];
}

function updateHud() {
  const [label, cls] = stateLabel();
  const chip = $('stateChip');
  chip.textContent = label;
  chip.className = `chip ${cls}`;
  const nearest = lastPulse?.detections.length
    ? Math.min(...lastPulse.detections.map((d) => d.rangeM)) : null;
  $('readout').textContent =
    `pulse ${pulseCount} · echoes ${lastPulse?.detections.length ?? 0}/${lastPulse?.trueHits ?? 0}`
    + ` · nearest ${nearest == null ? '—' : nearest.toFixed(1) + ' m'}`
    + (lastLoc ? ` · source err ${lastLoc.errorM.toFixed(2)} m` : '');
  $('motorOut').textContent = `${motorDb()} dB`;
  $('windOut').textContent = `${windDb()} dB`;
  const stats = [
    `Acoustic: ${lastPulse ? `${lastPulse.state}, confidence ${lastPulse.confidence.toFixed(2)}, SNR ${lastPulse.snrDb.toFixed(1)} dB, ${lastPulse.detections.length}/${lastPulse.trueHits} beams detected` : 'off'}`,
    `Range channel: ${lastLidar ? `${lastLidar.detections.length} sector returns` : 'off'}`,
    `Source localization: ${lastLoc ? `${lastLoc.state}, error ${lastLoc.errorM.toFixed(2)} m, confidence ${lastLoc.confidence.toFixed(2)}, jitter ${lastLoc.jitterUs.toFixed(0)} µs` : 'off'}`,
    `Map IoU vs simulation truth: ${lastIou?.toFixed(3) ?? '—'} · occupied fraction ${grid.occupiedFraction().toFixed(3)}`,
    `Pose estimate error: ${Math.hypot(poseEst.x - drone.x, poseEst.y - drone.y).toFixed(2)} m (${senses().imu ? 'IMU prior on' : 'raw measurement'})`,
  ];
  $('liveStats').innerHTML = stats.map((t) => `<p>${t}</p>`).join('');
  const rows = (lastPulse?.detections ?? []).slice(0, 10).map((d) =>
    `<tr><td>${(d.angle * 180 / Math.PI).toFixed(0)}°</td><td>${d.rangeM.toFixed(2)} m</td>`
    + `<td>${d.snrDb.toFixed(0)} dB</td><td>${d.confidence.toFixed(2)}</td></tr>`).join('');
  $('echoTable').querySelector('tbody').innerHTML =
    rows || '<tr><td colspan="4">No echoes detected.</td></tr>';
}

// ------------------------------------------------------------------ drawing
function view() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(rect.width * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  const pad = 26 * dpr;
  const scale = Math.min(
    (canvas.width - pad * 2) / world.width,
    (canvas.height - pad * 2) / world.height);
  const ox = (canvas.width - world.width * scale) / 2;
  const oy = (canvas.height - world.height * scale) / 2;
  return { dpr, scale, ox, oy };
}
const toPx = (v, x, y) => [v.ox + x * v.scale, v.oy + (world.height - y) * v.scale];
const toWorld = (v, px, py) => [
  (px - v.ox) / v.scale,
  world.height - (py - v.oy) / v.scale,
];

function draw() {
  const v = view();
  const { dpr, scale } = v;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // occupancy map
  for (let r = 0; r < grid.rows; r++) for (let c = 0; c < grid.cols; c++) {
    const i = r * grid.cols + c;
    if (!grid.observed[i]) continue;
    const p = grid.probability(i);
    const [x, y] = toPx(v, c * grid.cellM, (r + 1) * grid.cellM);
    ctx.fillStyle = p > 0.5
      ? `rgba(255,180,84,${0.25 + 0.65 * p})`
      : `rgba(79,216,232,${0.05 + 0.10 * (1 - p)})`;
    ctx.fillRect(x, y, grid.cellM * scale + 1, grid.cellM * scale + 1);
  }
  // room border + truth outlines
  const [rx, ry] = toPx(v, 0, world.height);
  ctx.strokeStyle = '#3a4658'; ctx.lineWidth = 2 * dpr;
  ctx.strokeRect(rx, ry, world.width * scale, world.height * scale);
  if (senses().truth) {
    ctx.font = `${11 * dpr}px system-ui`;
    for (const o of world.obstacles) {
      const [x, y] = toPx(v, o.x, o.y + o.h);
      ctx.strokeStyle = o.lidarVisible === false ? '#4fd8e8' : '#5a6a80';
      ctx.setLineDash([5 * dpr, 4 * dpr]);
      ctx.strokeRect(x, y, o.w * scale, o.h * scale);
      ctx.setLineDash([]);
      ctx.fillStyle = '#93a3b5';
      ctx.fillText(o.label ?? '', x + 3 * dpr, y + 13 * dpr);
    }
  }
  // chirp ring
  const [dx, dy] = toPx(v, drone.x, drone.y);
  if (ringT < 1) {
    ctx.beginPath();
    ctx.arc(dx, dy, Math.max(0, ringT * 7 * scale), 0, 2 * Math.PI);
    ctx.strokeStyle = `rgba(79,216,232,${0.55 * (1 - ringT)})`;
    ctx.lineWidth = 2 * dpr;
    ctx.stroke();
  }
  // echo detections
  if (lastPulse) {
    for (const d of lastPulse.detections) {
      const ex = drone.x + Math.cos(d.angle) * d.rangeM;
      const ey = drone.y + Math.sin(d.angle) * d.rangeM;
      const [px, py] = toPx(v, ex, ey);
      ctx.beginPath(); ctx.arc(px, py, 3 * dpr, 0, 2 * Math.PI);
      ctx.fillStyle = `rgba(255,180,84,${0.35 + 0.65 * d.confidence})`;
      ctx.fill();
    }
  }
  // lidar sector
  if (lastLidar) {
    ctx.beginPath();
    ctx.moveTo(dx, dy);
    const fov = 140 * Math.PI / 180;
    ctx.arc(dx, dy, Math.max(0, 3.2 * scale), -drone.heading - fov / 2, -drone.heading + fov / 2);
    ctx.closePath();
    ctx.fillStyle = 'rgba(95,214,138,0.07)';
    ctx.fill();
  }
  // external source + estimate
  const [sx, sy] = toPx(v, source.x, source.y);
  ctx.beginPath(); ctx.arc(sx, sy, 8 * dpr, 0, 2 * Math.PI);
  ctx.fillStyle = '#ffb454'; ctx.fill();
  ctx.fillStyle = '#0b0e12'; ctx.font = `bold ${10 * dpr}px system-ui`;
  ctx.fillText('♪', sx - 3.5 * dpr, sy + 3.5 * dpr);
  if (lastLoc && lastLoc.state !== 'insufficient') {
    const [ex, ey] = toPx(v, lastLoc.estimate.x, lastLoc.estimate.y);
    ctx.beginPath(); ctx.arc(ex, ey, 10 * dpr, 0, 2 * Math.PI);
    ctx.strokeStyle = '#ffb454'; ctx.lineWidth = 2 * dpr; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey);
    ctx.strokeStyle = 'rgba(255,180,84,0.4)'; ctx.stroke();
  }
  // pose estimate ghost
  const [gx, gy] = toPx(v, poseEst.x, poseEst.y);
  ctx.beginPath(); ctx.arc(gx, gy, 12 * dpr, 0, 2 * Math.PI);
  ctx.strokeStyle = 'rgba(147,163,181,0.7)'; ctx.setLineDash([3 * dpr, 3 * dpr]);
  ctx.stroke(); ctx.setLineDash([]);
  drawLiveOverlay(v, dpr, scale);
  // drone body + heading + rotors
  ctx.save();
  ctx.translate(dx, dy);
  ctx.rotate(-drone.heading);
  ctx.strokeStyle = '#4fd8e8'; ctx.lineWidth = 2.5 * dpr;
  for (const [ax, ay] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    ctx.beginPath();
    ctx.moveTo(0, 0); ctx.lineTo(ax * 13 * dpr, ay * 13 * dpr); ctx.stroke();
    ctx.beginPath();
    ctx.arc(ax * 15 * dpr, ay * 15 * dpr, 7 * dpr, 0, 2 * Math.PI);
    ctx.strokeStyle = 'rgba(79,216,232,0.55)'; ctx.stroke();
    ctx.strokeStyle = '#4fd8e8';
  }
  ctx.beginPath();
  ctx.moveTo(16 * dpr, 0); ctx.lineTo(-9 * dpr, 8 * dpr); ctx.lineTo(-9 * dpr, -8 * dpr);
  ctx.closePath();
  ctx.fillStyle = '#4fd8e8'; ctx.fill();
  ctx.restore();
}

// ------------------------------------------------------------------- motion
let lastTime = performance.now();
let pulseTimer = 0;
function frame(now) {
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;
  ringT = Math.min(1, ringT + dt * 1.6);
  if (patrol) {
    patrolT += dt * 0.22;
    const cx = world.width / 2, cy = world.height / 2;
    const nx = cx + world.width * 0.32 * Math.cos(patrolT);
    const ny = cy + world.height * 0.32 * Math.sin(patrolT);
    drone.heading = Math.atan2(ny - drone.y, nx - drone.x);
    drone.x = nx; drone.y = ny;
  }
  pulseTimer += dt;
  if (pulseTimer > 0.75) { pulseTimer = 0; runPulse(); }
  draw();
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------- input
let dragTarget = null;
function pointerPos(e) {
  const rect = canvas.getBoundingClientRect();
  const v = view();
  return toWorld(v, (e.clientX - rect.left) * v.dpr, (e.clientY - rect.top) * v.dpr);
}
canvas.addEventListener('pointerdown', (e) => {
  const [x, y] = pointerPos(e);
  dragTarget = Math.hypot(x - source.x, y - source.y) < Math.hypot(x - drone.x, y - drone.y)
    ? 'source' : 'drone';
  canvas.setPointerCapture(e.pointerId);
  moveDrag(e);
});
canvas.addEventListener('pointermove', (e) => { if (dragTarget) moveDrag(e); });
canvas.addEventListener('pointerup', () => { dragTarget = null; runPulse(); });
function moveDrag(e) {
  const [x, y] = pointerPos(e);
  const t = dragTarget === 'source' ? source : drone;
  t.x = clamp(x, 0.3, world.width - 0.3);
  t.y = clamp(y, 0.3, world.height - 0.3);
  if (dragTarget === 'drone') patrol = false, $('patrolBtn').setAttribute('aria-pressed', 'false'),
    $('patrolBtn').textContent = '▶ Patrol';
}
canvas.addEventListener('keydown', (e) => {
  const step = 0.3;
  if (e.key === 'ArrowLeft') drone.x -= step;
  else if (e.key === 'ArrowRight') drone.x += step;
  else if (e.key === 'ArrowUp') drone.y += step;
  else if (e.key === 'ArrowDown') drone.y -= step;
  else if (e.key === 'q' || e.key === 'Q') drone.heading += 0.2;
  else if (e.key === 'e' || e.key === 'E') drone.heading -= 0.2;
  else return;
  e.preventDefault();
  drone.x = clamp(drone.x, 0.3, world.width - 0.3);
  drone.y = clamp(drone.y, 0.3, world.height - 0.3);
  runPulse();
});

$('patrolBtn').addEventListener('click', () => {
  patrol = !patrol;
  $('patrolBtn').setAttribute('aria-pressed', String(patrol));
  $('patrolBtn').textContent = patrol ? '⏸ Patrol' : '▶ Patrol';
});
$('pulseBtn').addEventListener('click', runPulse);
$('resetMap').addEventListener('click', () => { grid.reset(); runPulse(); });
document.querySelectorAll('[data-layout]').forEach((b) =>
  b.addEventListener('click', () => resetWorld(b.dataset.layout)));
for (const id of ['senseAcoustic', 'senseLidar', 'senseImu', 'senseTdoa', 'showTruth', 'cancelMotor']) {
  $(id).addEventListener('change', runPulse);
}
for (const id of ['motorDb', 'windDb']) $(id).addEventListener('input', runPulse);
$('inspectToggle').addEventListener('click', () => {
  const el = $('inspect');
  el.hidden = !el.hidden;
  $('inspectToggle').setAttribute('aria-expanded', String(!el.hidden));
});
$('exportState').addEventListener('click', () => {
  const nearest = lastPulse?.detections.length
    ? Math.min(...lastPulse.detections.map((d) => d.rangeM)) : null;
  const state = toPerceptionState({
    confidence: lastPulse?.confidence ?? 0, nearestM: nearest,
    speedMps: patrol ? 1.2 : 0, mapChangeRate,
    occupancy: grid.occupiedFraction(),
  });
  const blob = new Blob([JSON.stringify({
    kind: 'robotics-acoustic-perception-state', simulation: true,
    drone, source, state, mapIouVsSimTruth: lastIou,
    acoustic: lastPulse && {
      state: lastPulse.state, confidence: lastPulse.confidence, snrDb: lastPulse.snrDb,
    },
    contractFrame: live.lastContractFrame ?? null,
    liveMic: live.granted ? livePerceptionExport({
      granted: live.granted, bearing: live.bearing, echo: live.echo,
      stats: live.stats, spacingM: live.spacingM,
    }) : null,
    phonePing: {
      pings: live.mapper.pings, trail: live.mapper.trail,
      steps: live.mapper.steps,
      reflector: trilaterateReflector(live.mapper.pings,
        { x0: 0, y0: 0, x1: world.width, y1: world.height }),
    },
  }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'perception-state.json';
  a.click();
  URL.revokeObjectURL(a.href);
});

fetch('robotics-results.json')
  .then((r) => r.json())
  .then((r) => {
    const s = r.layouts.studio;
    $('evalSummary').innerHTML =
      `<p>Studio map IoU — acoustic ${s.acousticOnly.iou.toFixed(2)}, lidar ${s.lidarOnly.iou.toFixed(2)}, fused ${s.fused.iou.toFixed(2)}. `
      + `Range MAE ${s.acousticOnly.rangeMaeM.toFixed(3)} m, bearing MAE ${s.acousticOnly.bearingMaeDeg.toFixed(1)}°. `
      + `Failure cases: ${Object.entries(r.failures).map(([k, v]) => `${k} ${v.state}`).join(', ')}. `
      + `IMU prior pose MAE ${r.imu.fusedPoseMaeM.toFixed(3)} m vs raw ${r.imu.rawPoseMaeM.toFixed(3)} m. Seed ${r.seed}.</p>`;
  })
  .catch(() => { $('evalSummary').textContent = 'Eval summary file not served here; see eval/ROBOTICS-RESULTS.md in the repo.'; });

resetWorld('studio');
requestAnimationFrame(frame);

// ---------------------------------------------------------- live mic engine
// Real input, honestly labeled. The mic is never routed to the speakers
// (no monitor path = no feedback howl), chirp gain is capped, and the
// estimator blanks the direct speaker-to-mic arrival window (minRange).
function liveStatus(html, cls = '') {
  const el = $('liveResult');
  el.className = `result ${cls}`;
  el.innerHTML = html;
}

function grantedSummary(g) {
  const proc = Object.entries(g.processing)
    .map(([k, v]) => `${k}=${v == null ? '?' : v ? 'ON' : 'off'}`).join(' · ');
  return `<strong>${g.channels} channel${g.channels > 1 ? 's' : ''}</strong>`
    + ` · ${g.sampleRate ?? live.sr} Hz · ${g.label || 'unlabeled device'}<br>${proc}`
    + (g.warnings.length ? `<br>⚠ ${g.warnings.join('<br>⚠ ')}` : '')
    + (g.isArray
      ? '<br>Array granted: instant bearing from mic-pair TDOA is live.'
      : '<br><strong>Mono granted: range yes, instant bearing no.</strong> '
        + 'Bearing/map emerge from movement (Ping my room).');
}

async function connectLiveMic() {
  if (live.stream) { disconnectLiveMic(); return false; }
  liveStatus('Requesting microphone… (camera stays off)');
  let res;
  try {
    res = await negotiateMicArray(navigator.mediaDevices, {
      deviceId: $('micDevice').value || null, maxChannels: 8,
    });
  } catch (err) {
    liveStatus(`Microphone not connected (${err.name || 'error'}: ${err.message}). `
      + 'Permission denied or no mic; simulation keeps running, nothing recorded.', 'warn');
    return false;
  }
  live.stream = res.stream;
  live.granted = res.granted;
  live.devices = res.devices;
  const sel = $('micDevice');
  sel.innerHTML = '<option value="">Default microphone</option>' + res.devices
    .map((d) => `<option value="${d.deviceId}">${d.label || 'Microphone (label hidden until permission)'}</option>`)
    .join('');
  if (res.granted.deviceId) sel.value = res.granted.deviceId;

  live.ctx = new (window.AudioContext || window.webkitAudioContext)();
  await live.ctx.resume();
  live.sr = live.ctx.sampleRate;
  const source = live.ctx.createMediaStreamSource(live.stream);
  source.channelCount = Math.max(1, res.granted.channels);
  source.channelInterpretation = 'discrete';
  const ringLen = Math.round(live.sr * 1.2);
  live.buffers = Array.from({ length: res.granted.channels },
    () => new Float32Array(ringLen));
  live.writeIdx = 0;
  const onFrames = (channelArrays) => {
    const n = channelArrays[0]?.length ?? 0;
    for (let c = 0; c < live.buffers.length; c++) {
      const data = channelArrays[Math.min(c, channelArrays.length - 1)];
      if (!data) continue;
      for (let i = 0; i < n; i++) {
        live.buffers[c][(live.writeIdx + i) % ringLen] = data[i];
      }
    }
    live.writeIdx = (live.writeIdx + n) % ringLen;
    if (live.capture) {
      live.capture.chunks.push(channelArrays.map((a) => Float32Array.from(a)));
    }
  };
  let workletOk = false;
  try {
    const code = `class LiveMicTap extends AudioWorkletProcessor {
      process(inputs) {
        const ch = inputs[0];
        if (ch && ch.length && ch[0].length) {
          this.port.postMessage(ch.map((c) => Float32Array.from(c)));
        }
        return true;
      }
    }
    registerProcessor('live-mic-tap', LiveMicTap);`;
    const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
    await live.ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const node = new AudioWorkletNode(live.ctx, 'live-mic-tap', {
      numberOfInputs: 1, numberOfOutputs: 0,
      channelCount: Math.max(1, res.granted.channels),
      channelInterpretation: 'discrete',
    });
    node.port.onmessage = (e) => onFrames(e.data);
    source.connect(node);
    workletOk = true;
  } catch { workletOk = false; }
  if (!workletOk) {
    // Fallback tap (older Safari): ScriptProcessor, mic still never monitored.
    const node = live.ctx.createScriptProcessor(2048,
      Math.max(1, res.granted.channels), 1);
    node.onaudioprocess = (e) => {
      const chans = [];
      for (let c = 0; c < e.inputBuffer.numberOfChannels; c++) {
        chans.push(Float32Array.from(e.inputBuffer.getChannelData(c)));
      }
      onFrames(chans);
    };
    const mute = live.ctx.createGain();
    mute.gain.value = 0;
    source.connect(node); node.connect(mute); mute.connect(live.ctx.destination);
  }
  $('liveConnectBtn').textContent = 'Disconnect microphone';
  $('liveConnectBtn').setAttribute('aria-pressed', 'true');
  $('chirpOnceBtn').disabled = false;
  liveStatus(`Live mic connected. ${grantedSummary(res.granted)}`,
    res.granted.isArray ? 'good' : 'warn');
  live.analysisTimer = setInterval(analyzeLiveFrame, 300);
  analyzeLiveFrame();
  return true;
}

function disconnectLiveMic() {
  stopPinging();
  clearInterval(live.analysisTimer);
  live.stream?.getTracks().forEach((t) => t.stop());
  live.ctx?.close().catch(() => {});
  live.stream = null; live.ctx = null; live.granted = null;
  live.stats = null; live.bearing = null;
  $('liveConnectBtn').textContent = 'Connect microphone';
  $('liveConnectBtn').setAttribute('aria-pressed', 'false');
  $('chirpOnceBtn').disabled = true;
  $('liveLevels').textContent = '';
  liveStatus('Live mic disconnected. Simulation running; nothing is being recorded.');
}

function snapshotChannels(samples = 8192) {
  return live.buffers.map((buf) => {
    const out = new Float32Array(samples);
    const start = (live.writeIdx - samples + buf.length * 2) % buf.length;
    for (let i = 0; i < samples; i++) out[i] = buf[(start + i) % buf.length];
    return out;
  });
}

function analyzeLiveFrame() {
  if (!live.stream) return;
  live.spacingM = clamp(Number($('micSpacingCm').value || 15) / 100, 0.02, 1);
  const chans = snapshotChannels(8192);
  live.stats = channelStats(chans, live.sr);
  live.bearing = estimateLiveBearing(chans, live.sr, {
    spacingM: live.spacingM, confidenceCap: live.granted.confidenceCap,
  });
  $('liveLevels').innerHTML = live.stats.map((s, i) => {
    const pct = clamp((s.rmsDbfs + 70) / 70, 0, 1) * 100;
    const topBand = s.bands.reduce((a, b) => (b.db > a.db ? b : a), s.bands[0]);
    return `ch${i} ${s.rmsDbfs.toFixed(0)} dBFS `
      + `<span style="display:inline-block;width:90px;height:8px;background:#26303f;vertical-align:middle">`
      + `<span style="display:block;height:8px;width:${pct.toFixed(0)}%;background:#4fd8e8"></span></span>`
      + ` peak band ${topBand.hz} Hz`;
  }).join('<br>')
    + (live.bearing.available && live.bearing.state !== 'insufficient'
      ? `<br>Bearing ${(live.bearing.bearingRad * 180 / Math.PI).toFixed(0)}° from ahead`
        + ` (front/back ambiguous) · coherence ${live.bearing.coherence.toFixed(2)}`
        + ` · confidence ${live.bearing.confidence.toFixed(2)} (${live.bearing.state})`
      : live.bearing.available
        ? `<br>Bearing insufficient data: coherence ${live.bearing.coherence.toFixed(2)}, `
          + 'no directional sound stands out. Make a sound off to one side.'
        : `<br>${live.bearing.reason}`);
  feedPerception();
}

function feedPerception() {
  const t = Date.now();
  const frame = frameFromLiveMic({
    t, granted: live.granted, bearing: live.bearing, echo: live.echo,
    stats: live.stats, pose: live.mapper.pose,
  });
  frame.measurements.push(makeMeasurement({
    t, modality: 'motion', kind: 'speed',
    value: live.pinging ? 0.6 : 0,
    confidence: live.echo?.confidence ?? 0.1, pose: live.mapper.pose,
  }));
  live.lastContractFrame = frame;
  live.perception = live.perceiver.perceive(toMultimodalFrame(frame));
  const p = live.perception;
  $('perceptionReadout').textContent =
    `Perception (live-mic through multimodal fusion): ${p.label} · `
    + `confidence ${p.confidence.toFixed(2)} · lucidity ${p.lucidity.toFixed(2)} · `
    + `arousal ${p.arousal.toFixed(2)} · audio ${p.modalities.audio.present ? 'present' : 'absent'}`
    + (live.echo?.available
      ? ` · nearest reflector ${live.echo.rangeM.toFixed(2)} m` : '');
  $('liveInspect').innerHTML =
    `Granted: ${live.granted ? `${live.granted.channels} ch, cap ${live.granted.confidenceCap}` : '—'}`
    + ` · contract <code>acoustic-measurement/1</code>, source <code>live-mic</code>`
    + ` · measurements this frame: ${frame.measurements.length}`
    + ` · pings mapped: ${live.mapper.pings.length}, steps: ${live.mapper.steps}`
    + `<br>Latest frame kinds: ${[...new Set(frame.measurements.map((m) => m.kind))].join(', ')}`;
}

// One speaker chirp + matched-filter echo range. Volume capped; the mic
// path has no monitor gain to mute because it is never routed to output;
// direct speaker-to-mic leakage is blanked by the estimator's min range.
async function chirpOnce() {
  if (!live.stream || !live.ctx) return null;
  await live.ctx.resume();
  const chirp = makeChirp({ sr: live.sr, f0: 1800, f1: 8500, durS: 0.025 });
  const buffer = live.ctx.createBuffer(1, chirp.length, live.sr);
  buffer.copyToChannel(chirp, 0);
  const src = live.ctx.createBufferSource();
  src.buffer = buffer;
  const gain = live.ctx.createGain();
  gain.gain.value = clamp(Number($('chirpVol').value || 0.12), 0, 0.25);
  src.connect(gain); gain.connect(live.ctx.destination);
  live.capture = { chunks: [] };
  const startedAt = performance.now();
  src.start();
  await new Promise((r) => setTimeout(r, 480));
  const chunks = live.capture.chunks;
  live.capture = null;
  const total = chunks.reduce((a, c) => a + (c[0]?.length ?? 0), 0);
  const capture = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { capture.set(c[0], off); off += c[0].length; }
  const echo = estimateEchoRange(capture, live.sr, {
    chirp, minRangeM: 0.35, confidenceCap: live.granted.confidenceCap,
  });
  live.echo = echo;
  const ms = Math.round(performance.now() - startedAt);
  if (echo.available) {
    liveStatus(`Echo range: <strong>${echo.rangeM.toFixed(2)} m</strong> to nearest `
      + `strong reflector · confidence ${echo.confidence.toFixed(2)} (${echo.state}) `
      + `· echo/direct ${(echo.echoRatio * 100).toFixed(0)}% · ${ms} ms. `
      + (live.granted.isArray
        ? 'Array bearing is separate, above.'
        : 'Range only — mono gives no instant bearing.'), 'good');
  } else {
    liveStatus(`<strong>Insufficient data.</strong> ${echo.reason} `
      + 'Try facing a wall within a few metres, quieter room, volume up a little.', 'warn');
  }
  feedPerception();
  updateHud();
  return echo;
}

// Ping my room: repeated chirps while the phone moves. Heading from compass
// where permission allows; steps from devicemotion; drag the avatar to
// correct pose. Map + perception readout update from the same measurements.
async function startPinging() {
  if (!live.stream) {
    const ok = await connectLiveMic();
    if (!ok) return;
  }
  for (const Ev of [window.DeviceOrientationEvent, window.DeviceMotionEvent]) {
    try { await Ev?.requestPermission?.(); } catch { /* denied: stated below */ }
  }
  live.pinging = true;
  patrol = false;
  $('patrolBtn').setAttribute('aria-pressed', 'false');
  $('patrolBtn').textContent = '▶ Patrol';
  $('pingRoomBtn').textContent = '■ Stop pinging';
  $('pingRoomBtn').setAttribute('aria-pressed', 'true');
  live.mapper.moveTo(drone.x, drone.y);
  liveStatus('<strong>Pinging my room.</strong> Hold the phone up and move slowly. '
    + 'Each chirp ranges the strongest reflector ahead; your trail builds the map. '
    + 'Range yes, instant bearing no (mono) — movement creates the bearing.', 'good');
  const loop = async () => {
    if (!live.pinging) return;
    if (live.headingRad != null) {
      drone.heading = live.headingRad;
      live.mapper.setHeading(live.headingRad);
    } else {
      live.mapper.setHeading(drone.heading);
    }
    live.mapper.moveTo(drone.x, drone.y);
    const echo = await chirpOnce();
    if (echo) {
      const mapped = live.mapper.addPing(echo);
      const refl = trilaterateReflector(live.mapper.pings,
        { x0: 0, y0: 0, x1: world.width, y1: world.height });
      if (mapped.mapped) {
        $('simResult').textContent =
          `Live ping mapped: reflector ${echo.rangeM.toFixed(2)} m ahead `
          + `(confidence ${echo.confidence.toFixed(2)}). Pings: ${live.mapper.pings.length}, `
          + `steps: ${live.mapper.steps}. `
          + (refl.available
            ? `Parallax fix: reflector at (${refl.x.toFixed(1)}, ${refl.y.toFixed(1)}) m, `
              + `confidence ${refl.confidence.toFixed(2)}.`
            : 'Keep moving: parallax fix needs pings from spread-out positions.');
      }
    }
    if (live.pinging) live.pingTimer = setTimeout(loop, 650);
  };
  loop();
}

function stopPinging() {
  live.pinging = false;
  clearTimeout(live.pingTimer);
  const btn = $('pingRoomBtn');
  if (btn) {
    btn.textContent = '📍 Ping my room';
    btn.setAttribute('aria-pressed', 'false');
  }
}

window.addEventListener('deviceorientation', (e) => {
  const h = headingFromOrientation(e);
  if (h != null) live.headingRad = h;
});
window.addEventListener('devicemotion', (e) => {
  const a = e.accelerationIncludingGravity;
  if (!a || !live.pinging) return;
  live.motionMags.push(Math.hypot(a.x ?? 0, a.y ?? 0, a.z ?? 0));
  if (live.motionMags.length > 600) live.motionMags.splice(0, 300);
  const steps = detectSteps(live.motionMags);
  while (live.mapper.steps < steps) {
    live.mapper.setHeading(live.headingRad ?? drone.heading);
    live.mapper.step(0.6);
    drone.x = live.mapper.pose.x;
    drone.y = live.mapper.pose.y;
  }
});

function drawLiveOverlay(v, dpr, scale) {
  const mapper = live.mapper;
  // phone-ping occupancy overlay (distinct from simulation map)
  for (let r = 0; r < mapper.grid.rows; r++) {
    for (let c = 0; c < mapper.grid.cols; c++) {
      const i = r * mapper.grid.cols + c;
      if (!mapper.grid.observed[i]) continue;
      const p = mapper.grid.probability(i);
      if (p <= 0.5) continue;
      const [x, y] = toPx(v, c * mapper.grid.cellM, (r + 1) * mapper.grid.cellM);
      ctx.fillStyle = `rgba(95,214,138,${0.2 + 0.6 * p})`;
      ctx.fillRect(x, y, mapper.grid.cellM * scale + 1, mapper.grid.cellM * scale + 1);
    }
  }
  // movement trail
  if (mapper.trail.length > 1) {
    ctx.beginPath();
    mapper.trail.forEach((pose, i) => {
      const [x, y] = toPx(v, pose.x, pose.y);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = 'rgba(95,214,138,0.8)';
    ctx.lineWidth = 2 * dpr;
    ctx.stroke();
  }
  const [dx, dy] = toPx(v, drone.x, drone.y);
  // live bearing ray (array only)
  if (live.bearing?.available && live.bearing.state !== 'insufficient') {
    const ang = drone.heading + live.bearing.bearingRad;
    const [ex, ey] = toPx(v,
      drone.x + Math.cos(ang) * 4, drone.y + Math.sin(ang) * 4);
    ctx.beginPath(); ctx.moveTo(dx, dy); ctx.lineTo(ex, ey);
    ctx.strokeStyle = 'rgba(95,214,138,0.9)';
    ctx.lineWidth = 2.5 * dpr;
    ctx.stroke();
  }
  // latest ping ray + reflector
  if (live.echo?.available) {
    const ang = live.headingRad ?? drone.heading;
    const rx = drone.x + Math.cos(ang) * live.echo.rangeM;
    const ry = drone.y + Math.sin(ang) * live.echo.rangeM;
    const [ex, ey] = toPx(v, rx, ry);
    ctx.beginPath(); ctx.moveTo(dx, dy); ctx.lineTo(ex, ey);
    ctx.strokeStyle = 'rgba(95,214,138,0.55)';
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(ex, ey, 6 * dpr, 0, 2 * Math.PI);
    ctx.fillStyle = '#5fd68a'; ctx.fill();
  }
}

$('liveConnectBtn').addEventListener('click', connectLiveMic);
$('chirpOnceBtn').addEventListener('click', chirpOnce);
$('pingRoomBtn').addEventListener('click', () => {
  if (live.pinging) stopPinging(); else startPinging();
});
$('chirpVol').addEventListener('input', () => {
  $('chirpVolOut').textContent = `${Math.round(Number($('chirpVol').value) * 100)}%`;
});
$('chirpVolOut').textContent = '12%';
