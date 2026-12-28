# Shared measurement contract — `acoustic-measurement/1`

One shape for every measurement in this estate, defined in
`web/measurement-contract.js` and versioned by the `contract` string.
Any breaking shape change bumps the version. The room instrument, the
robotics simulation, and the live phone mic all emit these frames; the
offline multimodal perception fusion consumes them through the adapter
below. Integration is proven by `web/integration.test.js` in CI, not
asserted on paper.

## Frame

```json
{
  "contract": "acoustic-measurement/1",
  "t": 1767000000000,
  "source": "simulation | live-mic | room-instrument | file",
  "measurements": [ /* Measurement[] */ ],
  "state": { /* perception state vector, nulls where not implied */ }
}
```

`source` is mandatory and honest: simulation evidence is never labeled
live, and live-mic evidence is never labeled simulation.

## Measurement

```json
{
  "t": 1767000000000,
  "modality": "acoustic | motion | time",
  "kind": "range | bearing | rt60-band | level | spectrum-band | occupancy | speed | heading | confidence",
  "value": 2.4,
  "unit": "m",
  "confidence": 0.8,
  "state": "tracking | degraded | insufficient",
  "pose": { "x": 7.0, "y": 5.5, "heading": 0.0 },
  "meta": { "sense": "speaker-chirp-echo" }
}
```

Rules:

- Units are fixed per kind: range `m`, bearing/heading `rad`,
  rt60-band `s`, level `dBFS`, spectrum-band/occupancy/confidence
  `ratio`, speed `m/s`. Validation rejects mismatches.
- `value: null` means "measured and could not tell" and must carry
  `state: "insufficient"`. It is never replaced by an invented number.
- `confidence` is 0..1 and propagates: estimator confidence caps
  (mono mic 0.35, browser-processed input 0.6) ride through the frame
  into fusion.
- `pose` is the measuring device's pose in metres/radians when known,
  else `null`.

## Emitters

| Emitter | Builder | Source label |
|---|---|---|
| Robotics simulation pulse + TDOA localization | `frameFromRoboticsPulse` | `simulation` |
| Room instrument calibration analysis | `frameFromRoomAnalysis` | `room-instrument` / `file` / `live-mic` / `simulation` by input |
| Live mic estimators (echo range, bearing, levels, spectrum) | `frameFromLiveMic` | `live-mic` |

The room instrument includes its latest contract frame in the model JSON
export (`measurementContractFrame`). Robotics export includes
`contractFrame`, `liveMic`, and `phonePing` sections.

## Adapter to offline multimodal perception

`toMultimodalFrame(frame)` maps a contract frame onto the exact frame
shape `offline-multimodal-perception` fusion accepts:

```js
{ t,
  audio?:  { features: { rms, spectralCentroidNorm,
             bandEnergies: {sub, low, mid, high, air},
             onsetRateHz, pitchConfidence, tempoBpm, tempoConfidence },
             confidence },
  motion?: { features: { meanSpeed, eventRateHz, tempoRegularity,
             interactionTempoBpm }, confidence } }
```

Mapping semantics, stated plainly:

- `audio.confidence` is the strongest spatial measurement confidence in
  the frame, so noise that kills echo confidence drops fusion
  confidence too. No acoustic evidence means no audio modality at all.
- `rms` comes from measured level when present, else a labeled
  proximity proxy from nearest range.
- `bandEnergies` and `spectralCentroidNorm` come from measured
  spectrum-band ratios when present, else zeros.
- `pitchConfidence` carries echo/bearing estimator confidence (the
  fusion's lucidity vote). It is **not** a pitch claim.
- `tempoBpm` stays `null`. This system does not measure musical tempo.
- `motion` comes from speed measurements when present.

No change to the multimodal repo was needed: its frame contract already
accepts pre-extracted `{features, confidence}` modality results. The
fusion code used by the integration test and the combined live page is
an exact vendored copy (MIT, same owner) under
`web/vendor/offline-multimodal-perception/`, with source commit and
SHA-256 hashes in its `PROVENANCE.md`, so CI runs the real fusion code
where the sibling repo is absent. The adapter was additionally verified
against the sibling repo's live `src/fusion.js` during development.

## End-to-end proof

`web/integration.test.js` (runs in CI via `node --test` in `web/`):

1. Synthetic room → robotics estimator → occupancy map → contract
   frames → adapter → vendored fusion → perception state; asserts map
   IoU, state movement, real ranges in metres, `tempoBpm: null`.
2. Confidence propagation: motor+wind noise in, confidence down at the
   estimator, map, contract (null ranges, insufficient), and fusion
   layers.
3. Live phone ping path: synthetic chirp capture with known reflector
   distance → echo ranging → phone ping mapper → contract frame →
   fusion, mono bearing unavailable, confidence capped at 0.35.
