# Robotics acoustic-perception evaluation

Simulation only: no real drone, no flight hardware, no real microphone array verified. Seed 20261228. Reproduce: `node eval/robotics-eval.mjs --seed 20261228`

## Map IoU by layout and sense (16-pose trajectory, quiet)

| layout | acoustic IoU | lidar IoU | fused IoU | range MAE (m) | bearing MAE (deg) | acoustic conf |
|---|---|---|---|---|---|---|
| studio | 0.469 | 0.439 | 0.514 | 0.037 | 0.84 | 0.990 |
| warehouse | 0.268 | 0.313 | 0.365 | 0.036 | 0.87 | 0.989 |
| anechoic | 0.088 | 0.500 | 0.556 | 0.456 | 9.61 | 0.156 |
| openField | 0.000 | 0.000 | 0.000 | n/a | n/a | 0.000 |

## Noise sweep (studio, acoustic only)

| motor dB | wind dB | IoU | range MAE (m) | detections | confidence |
|---|---|---|---|---|---|
| -18 | -24 | 0.434 | 0.034 | 565 | 0.981 |
| -8 | -14 | 0.409 | 0.110 | 452 | 0.446 |
| 0 | -6 | 0.056 | 0.297 | 147 | 0.046 |
| 6 | 0 | 0.020 | 0.162 | 32 | 0.000 |
| 12 | 6 | 0.013 | 0.347 | 5 | 0.000 |
| 18 | 12 | 0.000 | n/a | 0 | 0.000 |

## Failure cases (confidence must drop)

| case | state | confidence | detections / true hits | SNR dB |
|---|---|---|---|---|
| motorNoise | insufficient | 0.015 | 3 / 36 | -0.6 |
| windNoise | insufficient | 0.000 | 1 / 36 | -8.0 |
| anechoic | insufficient | 0.083 | 3 / 36 | 24.0 |
| openField | insufficient | 0.000 | 0 / 0 | 24.0 |

## External source localization (TDOA + level range, 24 trials each)

| motor dB | mean error (m) | mean confidence |
|---|---|---|
| -18 | 0.611 | 0.803 |
| -4 | 1.104 | 0.320 |
| 6 | 1.651 | 0.017 |
| 16 | 1.981 | 0.000 |

## IMU motion prior

Raw pose MAE 0.192 m, fused with IMU prior 0.078 m over 300 steps.

## Reading the numbers

Acoustic mapping is 360-degree but noisy and material-dependent (soft surfaces return weak echoes); the simulated lidar channel is precise inside a 140-degree forward sector and blind to the glass-like obstacle. Fusion wins where each sense covers the other's blind spot. In anechoic and open-field layouts there is little or nothing to hear, and confidence falls instead of geometry being invented. These are synthetic-world numbers, not real-room or real-drone validation.
