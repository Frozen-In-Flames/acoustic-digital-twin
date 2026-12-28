# Vendored: offline-multimodal-perception fusion

Exact, unmodified copies so the twin's integration test and combined live
page run the real fusion code in CI, where the sibling repo is absent.

- Source repo: https://github.com/Frozen-In-Flames/offline-multimodal-perception
- Source commit: `7f558cdf6487394a2e0e92f47fff795f063a4cc6`
- License: MIT (see `LICENSE`, Copyright (c) 2026 Aries Drake Hilton)
- `fusion.js` SHA-256: `495dc2d0d1e351197877a696f8a857c917fdf1f0d09b2f482f77163f16617f10`
- `extractors.js` SHA-256: `53a12b7d1adff9e4dc5b632705bf2fb970a3ef1f398e11acfcf2969b415fbcdc`

Sync rule: when the multimodal repo changes fusion or extractors, re-copy
both files, update the commit and hashes above, and re-run
`node --test web/integration.test.js`. The adapter that feeds this code
lives in `web/measurement-contract.js` (`toMultimodalFrame`); no change to
the multimodal repo was needed because its frame contract already accepts
pre-extracted `{features, confidence}` modality results.
