# Robotics acoustic perception — is the twin good for drones?

Short answer: the same physics that makes the room twin work — echo delay,
level, decay, and inter-microphone timing — is a real perception sense for
robots, with hard limits this page states plainly. The robotics mode in the
web app is a **simulation**: no real drone, no flight hardware, and no real
microphone array has been verified. It exists so the claim can be played
with and measured, not just asserted.

Play it: https://frozen-in-flames.github.io/acoustic-digital-twin/robotics.html

## What is demonstrated

- **Chirp pulse compression.** A linear chirp is emitted, returns are
  matched-filtered, peaks are detected with sub-sample lag interpolation,
  and range follows from `r = c·t/2`. Bearing comes from beam direction and
  inter-mic time difference (front/back ambiguous for a single pair, stated).
- **Occupancy mapping.** Log-odds grid updated per beam, weighted by
  detection confidence. Free space is cleared along each ray; unknown cells
  are never claimed occupied.
- **Material dependence.** Echo strength falls with spreading loss and
  surface absorption. A soft sofa is genuinely harder to hear than a wall;
  an anechoic layout returns almost nothing and the estimator says so.
- **External source localization.** A 4-microphone array localizes a voice /
  leak / machinery source by TDOA least squares, fused with a received-level
  range estimate because a small array fixes bearing far better than range
  (geometric dilution). Timing jitter grows with motor and wind noise.
- **Fusion.** Acoustic 360° mapping + a precise forward lidar/sonar range
  sector + an IMU complementary-filter pose prior. In the seeded evaluation
  the fused map beats either sense alone in every layout with reflectors,
  because each sense covers another's blind spot: acoustics hears behind the
  robot and hears the glass-like panel the range channel misses; the range
  channel is precise where it looks; the IMU prior cuts pose error roughly
  2.5× against raw noisy measurements.
- **Honest failure.** Motor self-noise and wind sliders drive detections
  down, confidence down, and the state to **Insufficient data**, at which
  point the map stops updating instead of inventing walls. Anechoic and
  open-field layouts fail the same honest way.

Measured numbers: [eval/ROBOTICS-RESULTS.md](../eval/ROBOTICS-RESULTS.md),
seeded and reproducible with `node eval/robotics-eval.mjs --seed 20261228`.
These are synthetic-world numbers, not real-room or real-drone validation.

## Where acoustic perception helps robotics

- **GPS-denied indoor mapping and obstacle proximity**, especially where
  cameras fail: darkness, dust, smoke, glare, textureless walls.
- **Material and absorption estimation** from echo level and decay — soft
  vs hard surfaces, open vs closed doors, liquid level and leak listening.
- **Sound-source localization** for voices (search and rescue), leaks,
  bearing and machinery anomaly listening, and robot-to-robot acoustic
  beacons that work around corners via reflections.
- **Underwater sonar kinship.** For a multi-environment drone that flies,
  drives, and swims, acoustics is the only long-range sense underwater;
  the chirp, pulse-compression, TDOA, and occupancy machinery here is the
  same family, at sound speed 343 m/s in air vs ~1500 m/s in water.
- **Cheap, light, low power.** A speaker and microphones weigh grams and
  sip power next to spinning lidar, which matters at drone scale.

## Hard limits

- **Motor self-noise is the dominant problem** on real multirotors. Rotors
  sit centimeters from the microphones. Harmonic cancellation (fit and
  subtract the rotor harmonic series, implemented here as a documented
  approximation) buys limited dB; real rotors drift and modulate under load.
- **Doppler** from drone motion shifts echo frequency and biases matched
  filters designed for stationary returns.
- **Wind** is broadband, nonstationary, and generates its own turbulence
  noise at the microphone ports.
- **Single-microphone ambiguity:** one mic gives range, not bearing.
  Arrays fix bearing but small apertures give poor range at distance.
- **Multipath ghosts:** reflections of reflections look like farther
  reflectors. Occupancy fusion across poses suppresses some, not all.
- **Absorption confounds:** echo level mixes material, incidence angle,
  surface roughness, and distance. Material estimates are relative, not
  absolute, without calibration.
- **Speed of sound varies** with temperature and humidity; uncompensated,
  range carries a percent-level bias.

## Integration interface

`web/robotics.js` is the estimator library (unit-tested, dependency-free):
`makeChirp`, `matchedFilter`, `detectPeaks`, `synthesizeEchoSignal`,
`cancelMotorHarmonics`, `estimateTDOA`, `localizeTDOA`, `raycast`,
`OccupancyGrid`, `acousticPulse`, `lidarSweep`, `fusePosePrior`,
`localizeExternalSource`, and `toPerceptionState`.

`toPerceptionState` exports the offline multimodal perception state-vector
shape: `arousal` from proximity urgency, `lucidity` from confidence,
`density` from occupancy, `motion` from speed, `novelty` from map change
rate. `valence`, `tempoBpm`, and `warmth` stay `null` — acoustics does not
imply them, and a missing sense is never invented. The web mode exports
this state as JSON from the control rail.

A C++ port of the estimator is future work; the C++ core in `cpp/` already
carries the STFT, ring buffer, and confidence discipline the port would
reuse. No flight-controller integration (MAVLink/ROS) is claimed.
