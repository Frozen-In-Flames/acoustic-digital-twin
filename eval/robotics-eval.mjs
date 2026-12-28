// Synthetic evaluation for the robotics acoustic-perception mode.
// Seeded and reproducible: node eval/robotics-eval.mjs --seed 20261228
// Writes eval/robotics-results.json and eval/ROBOTICS-RESULTS.md.
// Simulation only: no drone, no flight hardware, no real microphone array.
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  mulberry32, OccupancyGrid, truthGrid, acousticPulse, lidarSweep,
  localizeExternalSource, fusePosePrior,
} from '../web/robotics.js';

const seedArg = process.argv.indexOf('--seed');
const SEED = seedArg >= 0 ? Number(process.argv[seedArg + 1]) : 20261228;
const here = dirname(fileURLToPath(import.meta.url));

const layouts = {
  studio: {
    width: 12, height: 9, wallAbsorption: 0.25,
    obstacles: [
      { x: 3, y: 2, w: 1.6, h: 1.0, absorption: 0.3 },
      { x: 7.5, y: 5.5, w: 2.0, h: 1.2, absorption: 0.85 },
      { x: 8.6, y: 1.2, w: 0.25, h: 2.4, absorption: 0.15, lidarVisible: false },
    ],
  },
  warehouse: {
    width: 20, height: 14, wallAbsorption: 0.15,
    obstacles: [
      { x: 4, y: 3, w: 4, h: 1.2, absorption: 0.35 },
      { x: 4, y: 8, w: 4, h: 1.2, absorption: 0.35 },
      { x: 12, y: 3, w: 4, h: 1.2, absorption: 0.5 },
      { x: 12, y: 8, w: 4, h: 1.2, absorption: 0.5 },
      { x: 9.4, y: 5.8, w: 1.2, h: 2.4, absorption: 0.2 },
    ],
  },
  anechoic: { // near-total absorption: echoes should vanish, confidence drop
    width: 10, height: 8, wallAbsorption: 0.97,
    obstacles: [{ x: 4, y: 3, w: 2, h: 2, absorption: 0.97 }],
  },
  openField: { // no near reflectors inside max range from center poses
    width: 80, height: 80, wallAbsorption: 0.4, obstacles: [],
  },
};

function trajectory(world, n = 16) {
  const poses = [];
  for (let i = 0; i < n; i++) {
    const t = (i / n) * 2 * Math.PI;
    poses.push({
      x: world.width / 2 + world.width * 0.3 * Math.cos(t),
      y: world.height / 2 + world.height * 0.3 * Math.sin(t),
      heading: t + Math.PI / 2,
    });
  }
  return poses;
}

function mapRun(world, poses, { acoustic, lidar, motorDb, windDb, seed }) {
  const grid = new OccupancyGrid(world.width, world.height, 0.25);
  let rangeErr = 0, bearingErr = 0, det = 0, conf = 0;
  poses.forEach((pose, i) => {
    if (acoustic) {
      const p = acousticPulse(world, pose, {
        motorDb, windDb, rng: mulberry32(seed + i * 17),
      });
      conf += p.confidence;
      for (const d of p.detections) {
        grid.updateBeam(pose.x, pose.y, d.angle, d.rangeM, true, d.confidence);
        rangeErr += Math.abs(d.rangeM - d.trueRangeM);
        bearingErr += Math.abs(Math.atan2(
          Math.sin(d.angle - d.trueAngle), Math.cos(d.angle - d.trueAngle)));
        det++;
      }
    }
    if (lidar) {
      const l = lidarSweep(world, pose, { rng: mulberry32(seed + 5000 + i * 13) });
      for (const d of l.detections) {
        grid.updateBeam(pose.x, pose.y, d.angle, d.rangeM, true, 1);
      }
    }
  });
  return {
    iou: grid.iou(truthGrid(world, grid.cols, grid.rows)),
    rangeMaeM: det ? rangeErr / det : null,
    bearingMaeDeg: det ? (bearingErr / det) * 180 / Math.PI : null,
    detections: det,
    meanConfidence: acoustic ? conf / poses.length : null,
  };
}

const results = { seed: SEED, generatedBy: 'node eval/robotics-eval.mjs', layouts: {}, snrSweep: [], failures: {}, localization: {}, imu: {} };

for (const [name, world] of Object.entries(layouts)) {
  const poses = trajectory(world);
  const base = { motorDb: -18, windDb: -24, seed: SEED };
  results.layouts[name] = {
    acousticOnly: mapRun(world, poses, { ...base, acoustic: true, lidar: false }),
    lidarOnly: mapRun(world, poses, { ...base, acoustic: false, lidar: true }),
    fused: mapRun(world, poses, { ...base, acoustic: true, lidar: true }),
  };
}

// SNR sweep on studio: motor+wind noise rising together
for (const level of [-18, -8, 0, 6, 12, 18]) {
  const world = layouts.studio;
  const r = mapRun(world, trajectory(world), {
    acoustic: true, lidar: false,
    motorDb: level, windDb: level - 6, seed: SEED + 900,
  });
  results.snrSweep.push({ motorDb: level, windDb: level - 6, ...r });
}

// Failure cases: confidence must drop / state insufficient
const pose = { x: 6, y: 4.5, heading: 0 };
const failCases = {
  motorNoise: [layouts.studio, pose, { motorDb: 16, windDb: -24 }],
  windNoise: [layouts.studio, pose, { motorDb: -18, windDb: 16 }],
  anechoic: [layouts.anechoic, { x: 2, y: 4, heading: 0 }, { motorDb: -18, windDb: -24 }],
  openField: [layouts.openField, { x: 40, y: 40, heading: 0 }, { motorDb: -18, windDb: -24 }],
};
for (const [name, [world, p, noise]] of Object.entries(failCases)) {
  const pulse = acousticPulse(world, p, { ...noise, rng: mulberry32(SEED + 77) });
  results.failures[name] = {
    confidence: pulse.confidence, state: pulse.state,
    detections: pulse.detections.length, trueHits: pulse.trueHits, snrDb: pulse.snrDb,
  };
}

// External source localization vs noise
for (const level of [-18, -4, 6, 16]) {
  let err = 0, conf = 0; const trials = 24;
  for (let i = 0; i < trials; i++) {
    const rng = mulberry32(SEED + 3000 + i);
    const src = { x: 1 + rng() * 10, y: 1 + rng() * 7 };
    const p = { x: 6, y: 4.5, heading: rng() * Math.PI * 2 };
    const r = localizeExternalSource(layouts.studio, p, src, {
      motorDb: level, windDb: level - 6, rng: mulberry32(SEED + 4000 + i),
    });
    err += r.errorM; conf += r.confidence;
  }
  results.localization[`motorDb_${level}`] = {
    meanErrorM: err / trials, meanConfidence: conf / trials, trials,
  };
}

// IMU prior vs raw measurement
{
  const rng = mulberry32(SEED + 6000);
  let truth = { x: 1, y: 1, heading: 0 }, fused = { ...truth };
  let raw = 0, fus = 0; const n = 300;
  for (let i = 0; i < n; i++) {
    const vel = { x: 0.8, y: 0.25, turn: 0.05 };
    truth = { x: truth.x + vel.x * 0.1, y: truth.y + vel.y * 0.1, heading: truth.heading + vel.turn * 0.1 };
    const meas = {
      x: truth.x + (rng() - 0.5) * 0.5, y: truth.y + (rng() - 0.5) * 0.5,
      heading: truth.heading + (rng() - 0.5) * 0.2,
    };
    fused = fusePosePrior(fused, vel, 0.1, meas, 0.3);
    raw += Math.hypot(meas.x - truth.x, meas.y - truth.y);
    fus += Math.hypot(fused.x - truth.x, fused.y - truth.y);
  }
  results.imu = { rawPoseMaeM: raw / n, fusedPoseMaeM: fus / n, steps: n };
}

const f = (x, d = 3) => (x == null ? 'n/a' : x.toFixed(d));
let md = `# Robotics acoustic-perception evaluation\n\nSimulation only: no real drone, no flight hardware, no real microphone array verified. Seed ${SEED}. Reproduce: \`node eval/robotics-eval.mjs --seed ${SEED}\`\n\n## Map IoU by layout and sense (16-pose trajectory, quiet)\n\n| layout | acoustic IoU | lidar IoU | fused IoU | range MAE (m) | bearing MAE (deg) | acoustic conf |\n|---|---|---|---|---|---|---|\n`;
for (const [name, r] of Object.entries(results.layouts)) {
  md += `| ${name} | ${f(r.acousticOnly.iou)} | ${f(r.lidarOnly.iou)} | ${f(r.fused.iou)} | ${f(r.acousticOnly.rangeMaeM)} | ${f(r.acousticOnly.bearingMaeDeg, 2)} | ${f(r.acousticOnly.meanConfidence)} |\n`;
}
md += `\n## Noise sweep (studio, acoustic only)\n\n| motor dB | wind dB | IoU | range MAE (m) | detections | confidence |\n|---|---|---|---|---|---|\n`;
for (const r of results.snrSweep) {
  md += `| ${r.motorDb} | ${r.windDb} | ${f(r.iou)} | ${f(r.rangeMaeM)} | ${r.detections} | ${f(r.meanConfidence)} |\n`;
}
md += `\n## Failure cases (confidence must drop)\n\n| case | state | confidence | detections / true hits | SNR dB |\n|---|---|---|---|---|\n`;
for (const [name, r] of Object.entries(results.failures)) {
  md += `| ${name} | ${r.state} | ${f(r.confidence)} | ${r.detections} / ${r.trueHits} | ${f(r.snrDb, 1)} |\n`;
}
md += `\n## External source localization (TDOA + level range, 24 trials each)\n\n| motor dB | mean error (m) | mean confidence |\n|---|---|---|\n`;
for (const [k, r] of Object.entries(results.localization)) {
  md += `| ${k.replace('motorDb_', '')} | ${f(r.meanErrorM)} | ${f(r.meanConfidence)} |\n`;
}
md += `\n## IMU motion prior\n\nRaw pose MAE ${f(results.imu.rawPoseMaeM)} m, fused with IMU prior ${f(results.imu.fusedPoseMaeM)} m over ${results.imu.steps} steps.\n\n## Reading the numbers\n\nAcoustic mapping is 360-degree but noisy and material-dependent (soft surfaces return weak echoes); the simulated lidar channel is precise inside a 140-degree forward sector and blind to the glass-like obstacle. Fusion wins where each sense covers the other's blind spot. In anechoic and open-field layouts there is little or nothing to hear, and confidence falls instead of geometry being invented. These are synthetic-world numbers, not real-room or real-drone validation.\n`;

writeFileSync(join(here, 'robotics-results.json'), JSON.stringify(results, null, 2));
writeFileSync(join(here, '..', 'web', 'robotics-results.json'), JSON.stringify(results, null, 2));
writeFileSync(join(here, 'ROBOTICS-RESULTS.md'), md);
console.log(md);
