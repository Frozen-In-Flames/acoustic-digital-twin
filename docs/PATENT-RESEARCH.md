# Patent Research — Acoustic Digital Twin

Research notes, 2026-12-28. Scope: hybrid early reflections + frequency-dependent
late reverb, blind RT60 estimation from ordinary recordings, sweep
deconvolution, feedback delay networks (FDN), binaural/spatial rendering,
source/listener movement, DAW plugin. Direction from Aries: learn from Sonar
patents — read both ways: Cakewalk/BandLab **SONAR** (the DAW) and acoustic
**sonar** (chirp / pulse-compression sensing).

> **Disclaimer.** This is research notes, not legal advice, and makes no claim
> of patent coverage, freedom to operate, or non-infringement. Status labels
> come from Google Patents / Justia / EPO snippets retrieved 2026-12-28 and
> from a 20-years-from-filing computation; actual expiry can move with patent
> term adjustment (PTA), terminal disclaimers, maintenance-fee lapse/revival,
> continuations/divisionals claiming the same priority, and foreign family
> members. Every patent number below was seen in a retrieved search result;
> fields not retrieved are marked "unverified" rather than filled in. A
> rumored Cakewalk convolution-reverb patent and a Cakewalk latency-compensation
> patent were **not verified** in search and are treated as unverified/omitted
> as patents (the corresponding product features are documented below).

Design-implication tags used per entry:

- **learned freely (expired)** — expired/ceased/withdrawn; technique can be studied and reused, subject to other family members.
- **public disclosure technique, generic** — the disclosed idea is textbook/generic; specific claimed combinations may still be active.
- **active: design around by X** — presumed active/pending; concrete architectural difference for this build is stated.

Assumed architecture for the design-around statements: sparse image-source
early-reflection taps (rectangular room, per-wall frequency-dependent gain)
feeding a modulated comb/allpass or small FDN late tail with per-band decay
set from RT60(f); blind RT60 by Schroeder backward integration / linear
regression on decay segments of ordinary recordings (and sweep deconvolution
when a sweep is available); binaural output by constant-power pan + ITD/ILD
proxy (fractional delay + head-shadow lowpass), not measured-HRTF convolution;
source/listener movement by recomputing tap delays/gains with smoothing, not
by object-metadata warping to a loudspeaker layout; DAW plugin reporting its
latency to the host.

---

## 1. Cakewalk / BandLab SONAR (DAW)

SONAR is a DAW product name, not an acoustic-sonar product. BandLab acquired
Cakewalk's complete intellectual property, patents, and trademarks (not the
operating company) from Gibson, announced 23 Feb 2018, and relaunched SONAR
as Cakewalk by BandLab.
Source: https://blog.bandlab.com/cakewalk-announcement-faq/
and https://legacy.cakewalk.com/Documentation?product=CakewalkSonar&language=3&help=Recording.22.html

Search found only one clearly Cakewalk-assigned patent. That is itself a
finding: SONAR's headline audio features (convolution reverb, plugin delay
compensation) appear in product documentation, with key DSP licensed from
third parties, rather than in a large Cakewalk patent portfolio.

### 1.1 US6357039B1 — Automatic code generation
- **Assignee:** Cakewalk Inc (current, per Google Patents); original assignee Twelve Tone Systems Inc. Inventor Ron I. Kuper.
- **Filing/priority:** 1998-03-03. Published 2002-03-12.
- **Status:** Expired - Fee Related; anticipated expiration 2018-03-03.
- **Technique learned:** Graphical signal-processing design system that automatically generates native processor code for real-time audio processing inside a music application — i.e. compile a DSP graph to native code instead of interpreting nodes per sample.
- **Design implication:** learned freely (expired). For this build the generic lesson is graph-to-native compilation / codegen for the plugin DSP chain; no Cakewalk claim needs designing around.
- **Source:** https://patents.google.com/patent/US6357039B1/en

### 1.2 SONAR product features (not verified as Cakewalk patents)
- **Perfect Space convolution reverb:** SONAR 5 (2005) shipped "Perfect Space™ Convolution Reverb", 64-bit double-precision impulse-response processing at latency as low as 64 samples; SONAR 6 documentation states Perfect Space was "powered by Voxengo", i.e. licensed third-party DSP, not evidence of a Cakewalk convolution patent.
  Sources: http://taylor.cakewalk.com/Press/Release/1060/10-07-05-SONAR5_shipping_US
  and http://gaga.cakewalk.com/Press/Release/1079/10-05-06-SONAR6
- **Automatic Plugin Delay Compensation (PDC):** SONAR delays other tracks to synchronize with look-ahead plugins, detects when a plugin changes its internal delay and re-syncs, and provides a PDC Override that disables compensation on live/input-monitored tracks to remove monitoring latency.
  Source: https://legacy.cakewalk.com/Documentation?product=CakewalkSonar&language=3&help=Recording.22.html
- **Design implication:** public disclosure technique, generic. Our plugin should (a) report exact latency to the host, (b) keep reported latency stable across parameter changes where possible (avoid forcing host re-sync), and (c) offer a low-latency/live mode that trades tail quality for latency, mirroring the PDC-override pattern. Convolution at ~64-sample latency is a product benchmark, not a claim to design around.

---

## 2. Reverberation: Schroeder, FDN, convolution

### 2.1 US5491754A — Method and system for artificial spatialisation of digital audio signals (Jot & Chaigne)
- **Assignee:** France Telecom SA (original); Orange SA (current, per Google Patents).
- **Filing/priority:** priority 1992-03-03 (FR); filed 1993-02-19; granted 1996-02-13.
- **Status:** Expired - Lifetime.
- **Technique learned:** The canonical FDN reverberator: parallel delay lines of different lengths with a unitary (energy-preserving) feedback mixing matrix, per-delay frequency-dependent attenuation hi(ω) set from the target reverberation time Tr(ω) and proportional to delay length, plus a separate FIR early-reflection stage. This is the Jot reverberator structure.
- **Design implication:** learned freely (expired). Directly supports our split: sparse FIR/image-source early taps + FDN late tail with per-band loop gains derived from RT60(f): g_i(f) = 10^(−3·m_i / (f_s·RT60(f))) for delay m_i.
- **Source:** https://patents.google.com/patent/US5491754A/en

### 2.2 US5729613 — Reverberators for use in wide band assisted reverberation systems (Poletti)
- **Assignee:** Industrial Research Limited (New Zealand).
- **Filing/priority:** PCT filed 1994-10-17; granted 1998-03-17.
- **Status:** Expired by 20-year computation (~2014); status label unverified in retrieved snippet.
- **Technique learned:** Multichannel reverberator with substantially constant multichannel power gain: comb-filter networks per input channel, feedforward stage for constant power, orthogonal cross-coupling matrix between single-channel allpass comb filters to raise echo density while keeping a unitary transfer matrix.
- **Design implication:** learned freely (expired, computed). Lesson: use orthogonal/Hadamard-style mixing in the FDN so total tail energy is preserved while echo density grows; normalize output power per channel count.
- **Source:** http://patentimages.storage.googleapis.com/pdfs/US5729613.pdf

### 2.3 US5109419A — Electroacoustic system (Griesinger)
- **Assignee:** Lexicon Inc (original); Harman International Industries Inc also listed.
- **Filing/priority:** 1990-05-18; granted 1992-04-28.
- **Status:** Expired - Lifetime.
- **Technique learned:** Time-variant synthetic reverberation for room enhancement: reverberation units whose reflection amplitudes and delays vary randomly with time so the impulse response decorrelates from itself after ~1 s, avoiding ringing/coloration and raising gain-before-feedback.
- **Design implication:** learned freely (expired). Supports slow random modulation of allpass/comb delay lengths in our late tail (modulated comb/allpass tail) to break metallic periodicity, with modulation depth kept small enough to avoid audible pitch wobble on sustained tones.
- **Source:** https://patents.google.com/patent/US5109419A/en
- Note: Griesinger's core Lexicon reverb algorithms were kept as trade secret and later published via Dattorro with permission, per his letter — a reminder that absence of a patent does not mean absence of prior art.
  Source: https://ccrma.stanford.edu/~dattorro/Griesinger.pdf

### 2.4 AU751900B2 (WO 99/49574) — Audio signal processing method and apparatus
- **Assignee:** unverified in retrieved snippet; a same-titled US patent, US6741706, is listed under Lake Technology Limited on Justia's assignee page (Lake's low-latency convolution was licensed for Dolby Headphone).
- **Filing/priority:** PCT/AU99/00002; published as WO 99/49574 (1999). Exact priority date unverified.
- **Status:** Expired by 20-year computation (~2019); label unverified.
- **Technique learned:** Efficient convolution for virtual sources: convolve each source separately only with the initial head/early-reflection portion of its impulse response, then sum sources into a combined mix and convolve once with a single shared reverberant tail. Low-latency (partitioned) convolution throughout.
- **Design implication:** learned freely (expired, computed) and architecturally central: per-source early taps are cheap and position-dependent; the late tail is shared and position-independent. That is exactly our hybrid split, and it is prior art from 1999, which also limits what later filings can claim on the generic split.
- **Sources:** https://patents.google.com/patent/AU751900B2/en
  and https://patents.justia.com/assignee/lake-technology-limited

### 2.5 US8363843B2 — Methods, modules, and computer-readable recording media for providing a multi-channel convolution reverb
- **Assignee:** Apple Inc.
- **Filing/priority:** 2007-03-01; granted 2013-01-29.
- **Status:** Expired - Fee Related (Google Patents), despite adjusted expiration 2031-01-28 — maintenance lapse, with revival uncertainty.
- **Technique learned:** Surround convolution reverb cost grows as inputs × outputs; cross-channel impulse responses are truncated to an initial part (definition parameter) so only early cross-talk is fully convolved and the tail is cheaper.
- **Design implication:** learned freely (expired - fee related; verify no revival/family member before relying). Generic lesson retained: truncate cross-channel/early convolution, share the tail.
- **Source:** https://patents.google.com/patent/US8363843B2/en

### 2.6 US8958567B2 — Method and system for split client-server reverberation processing
- **Assignee:** Dolby Laboratories Licensing Corp.
- **Filing/priority:** priority 2011-07-07; filed 2012-06-05; granted 2015-02-17.
- **Status:** Expired - Fee Related, despite adjusted expiration 2033-07-30.
- **Technique learned:** Split early/late reverb across server/client: environment partitioned into zones with sampled acoustical responses for source/listener pairs; early part computed remotely, late part (last M blocks of an N-block frequency-domain convolution filter) applied on the client to a reconstructed dry signal.
- **Design implication:** learned freely (expired - fee related). Generic lesson: early reflections are position-specific, late tail is comparatively position-invariant — again supporting sparse early taps + shared tail, computed locally in our case (no client-server split, no dry-signal reconstruction).
- **Source:** https://patents.google.com/patent/US8958567B2/en

---

## 3. Blind RT60 / room impulse response estimation

### 3.1 US8284947B2 — Reverberation estimation and suppression system
- **Assignee:** BlackBerry Ltd / 8758271 Canada Inc (current); original Harman Becker Automotive Systems Wavemakers Inc, later QNX. Inventors Giesbrecht & Hetherington.
- **Filing/priority:** 2004-12-01; granted 2012-10-09.
- **Status:** Active, expires 2031-05-22 per Google Patents (large PTA — do not rely on 2004+20).
- **Technique learned:** Blind per-frequency-band decay-rate estimation from a non-stationary signal (speech/music in a room or car): analyze sub-bands, adaptively estimate decay rate in dB vs time over ~100 ms intervals, use it for reverberation suppression.
- **Design implication:** active: design around by estimating RT60(f) offline from decay segments of ordinary recordings via Schroeder backward integration and linear regression on the energy decay curve (textbook method, §7), for the purpose of *synthesizing* a matching room, not adaptively suppressing reverberation in a live communications signal; no sub-band decay-rate tracker driving a suppressor.
- **Source:** https://patents.google.com/patent/US8284947B2/en

### 3.2 US10313809B2 — Method and device for estimating acoustic reverberation
- **Assignee:** Invoxia (Issy-les-Moulineaux, FR).
- **Filing/priority:** priority 2015-11-26 (FR); PCT filed 2016-11-21; granted 2019-06-04.
- **Status:** Active by computation (~2036 from PCT filing, plus any PTA).
- **Technique learned:** Blind estimation while speakers talk: build a distribution of acoustic energy decay rates from successive frames, take its characteristic function, and regress (kernel / Nadaraya-Watson estimator) to get characteristic reverberation time and reverberation level simultaneously.
- **Design implication:** active: design around by not using decay-rate-distribution / characteristic-function / kernel regression. Use direct decay-curve regression on identified decay segments (and sweep deconvolution when available), reporting RT60(f) with fit quality (e.g. R², decay range used) instead of a joint time+level estimate from a decay-rate distribution.
- **Source:** https://patents.justia.com/patent/10313809

### 3.3 WO2004097350A2 — Room volume and room dimension estimation
- **Assignee:** University of Illinois at Urbana Champaign.
- **Filing/priority:** PCT/US2004/013040 (2004); US family member US8396226B2 is cited in later search results with priority 2008-06-30 for a related characterization patent — family details partially unverified.
- **Status:** Ceased (PCT publication, per Google Patents).
- **Technique learned:** Estimate room volume/dimensions/absorption from detected reflections in response to an impulsive sound, using reflection count vs reverberation time under a mirror-image model.
- **Design implication:** learned freely (ceased PCT; check US family before relying) / public disclosure technique, generic. Lesson: early-reflection arrival times constrain room dimensions; our twin can cross-check user-entered dimensions against detected early taps, without claiming dimension estimation from reflection counts.
- **Source:** https://patents.google.com/patent/WO2004097350A2/en

---

## 4. Image-source early reflections and room modeling

### 4.1 EP4132012A1 — Determining virtual audio source positions
- **Assignee:** Koninklijke Philips N.V.
- **Filing/priority:** filed 2021-08-05; published 2023-02-08.
- **Status:** Application, presumed active/pending; nominal expiry ~2041 if granted and maintained.
- **Technique learned:** Efficient image-source model by iteratively mirroring rooms around boundaries; mirror positions of a source are found via matching reference positions and relative-offset mapping between original and mirrored rooms, aimed at AR/VR early reflections. Late reverb is parametric (e.g. Jot FDN); early reflections carry direction/delay cues.
- **Design implication:** active: design around by using the textbook Allen & Berkley rectangular-room image lattice directly (closed-form image positions per axis, §7), computed per source/listener position with order/distance culling — not iterative room-mirroring with reference-position mapping.
- **Source:** https://data.epo.org/publication-server/rest/v1.2/patents/EP4132012NWA1/document.pdf

### 4.2 WO2024217908A1 — Determining early reflection parameters
- **Assignee:** unverified in retrieved snippet.
- **Filing/priority:** published 2024 (WO2024/217908); exact filing date unverified.
- **Status:** Application, presumed active/pending.
- **Technique learned:** Derive per-surface absorption coefficients from a measured spatial room impulse response plus room geometry: RT60 → room absorption area; image-source-associated early reflections extracted from the SRIR → reflection coefficients → absorption assignment; then render early reflections, late tail via FDN.
- **Design implication:** active: design around by taking wall absorption as user/material parameters (or fitting a single broadband/per-band absorption scalar to match measured RT60 via Sabine/Eyring), not extracting per-surface coefficients from a spatial RIR and geometry. If SRIR-based surface fitting is ever added, this filing needs claim-level review first.
- **Source:** https://eureka.patsnap.com/patent/WO2024217908A1

### 4.3 US11112389B1 — Room acoustic characterization using sensors
- **Assignee:** Facebook Technologies, LLC.
- **Filing/priority:** continuation-in-part of application filed 2019-01-30; this application filed 2019-02-19; granted 2021-09-07.
- **Status:** Active by computation (~2039, plus any PTA).
- **Technique learned:** Headset depth + color camera data → room model (surfaces + acoustic absorptions) → simulated sound propagation (ray tracing: direct, early, late) → room impulse response / RT60 / direct-to-reverberant ratio used to adjust headset audio.
- **Design implication:** active: design around by using user-specified rectangular geometry and material parameters (and audio-only estimation), with no depth/color image capture, no sensor-derived room model, and no headset pipeline. The generic idea "geometry + absorption → RIR" is textbook (§7); the sensor-fusion combination is the claimed territory to avoid.
- **Source:** https://patents.justia.com/patent/11112389

---

## 5. Binaural / HRTF, ambisonics, wave field synthesis, object rendering

### 5.1 DK0912077T3 — Binaural synthesis, head-related transfer functions and their applications
- **Assignee:** inventors Sørensen, Møller, Hammershøi, Larsen (original assignees as listed).
- **Filing/priority:** priority 1994-02-25; filed 1995-02-27; granted 2002-02-18.
- **Status:** Expired by 20-year computation (~2015).
- **Technique learned:** Measurement/construction of short time-domain HRTFs with low inter-individual differences, and processing to place/maintain perceived source directions in binaural synthesis.
- **Design implication:** learned freely (expired, computed). Historical support that compact/generic HRTF representations are old; our build goes further from the claims by using an ITD/ILD proxy rather than measured HRTFs at all.
- **Source:** https://patents.google.com/patent/DK0912077T3/en

### 5.2 US9973871B2 — Binaural audio processing (Philips)
- **Assignee:** Koninklijke Philips NV. Inventor Jeroen Koppens.
- **Filing/priority:** priority 2013-01-17; US publication US20150350801A1; granted 2018-05-15.
- **Status:** Active, adjusted expiration 2034-03-27 per Google Patents.
- **Technique learned:** Communication/processing of head-related binaural transfer function data (HRIR/HRTF/BRIR representations) for binaural rendering, including early-reflection/reverberation aspects of the transfer functions.
- **Design implication:** active: design around by not storing, transmitting, or convolving measured HRIR/HRTF/BRIR datasets. Binaural cueing is analytic: constant-power pan + fractional-delay ITD + frequency-dependent ILD (head-shadow lowpass), parameterized by azimuth/distance.
- **Source:** https://patents.google.com/patent/US20150350801A1/en

### 5.3 US11682402B2 — Binaural rendering method and apparatus for decoding multi channel audio
- **Assignee:** Electronics and Telecommunications Research Institute (ETRI).
- **Filing/priority:** prior-art/filing date 2013-07-25 in snippet; granted 2023-06-20.
- **Status:** Active, expires 2035-01-05 per Google Patents.
- **Technique learned:** QMF-domain binaural rendering: bandwise partitioned fast convolution of direct + early sound with BRIRs, frequency-dependent filter order, and a separate late-reverberation generator driven by frequency-dependent RT60 and energy from BRIR metadata.
- **Design implication:** active: design around by time-domain sparse early taps + FDN/comb-allpass tail, no QMF domain, no BRIR convolution, no BRIR-metadata-driven late generator. Note the early/late split itself is generic prior art (§2.4, §2.6); the QMF/BRIR combination is what to avoid.
- **Source:** https://patents.google.com/patent/US11682402B2/en

### 5.4 EP2205007B1 — Method and apparatus for three-dimensional acoustic field encoding and optimal reconstruction
- **Assignee:** Dolby International AB.
- **Filing/priority:** filed 2008-12-30; granted publication 2019-01-09.
- **Status:** Active, anticipated expiration 2028-12-30 per Google Patents.
- **Technique learned:** Exhibition-independent spatial encoding split into two groups — highly directional/localizable audio vs diffuse/reverberant audio — with optimal decoding for loudspeaker setups or headphones; discusses ambisonics (Gerzon, 1970s) and wave field synthesis limitations for reverberant fields.
- **Design implication:** active: design around by not encoding into a directional/diffuse grouped format and not decoding ambisonics/WFS to a loudspeaker array. Output is stereo/binaural from a parametric room model. Expires end of 2028 in any case.
- **Source:** https://patents.google.com/patent/EP2205007B1/en

### 5.5 US9460726 — Method and device for decoding an audio soundfield representation for audio playback
- **Assignee:** unverified in retrieved snippet (related later EP family member EP3468074B1 lists Dolby International AB; do not assume same assignee for this US patent without checking).
- **Filing/priority:** priority 2010-03-26 (EP); PCT filed 2011-03-25; granted 2016-10-04. A long continuation chain was visible in search results.
- **Status:** Active by computation (~2030-2031 plus PTA; continuations may extend claim scope in time).
- **Technique learned:** Ambisonics decoding for non-regular loudspeaker layouts: derive decoding matrix from VBAP panning functions via weighting matrix and pseudo-inverse of the mode matrix, improving localization/coloration.
- **Design implication:** active: design around by having no ambisonics input, no spherical-harmonic decoding matrix, and no loudspeaker-layout solver. Stereo constant-power panning only.
- **Source:** https://patents.justia.com/patent/9460726

### 5.6 EP2450880A1 — Data structure for Higher Order Ambisonics audio data
- **Assignee:** Thomson Licensing SAS.
- **Filing/priority:** filed 2010-11-05; published 2012-05-09.
- **Status:** Withdrawn per Google Patents.
- **Technique learned:** HOA data structure (order > 3) with distance/direction metadata, plane-wave encoding vectors, distance-coding filtering.
- **Design implication:** learned freely (withdrawn) as disclosure; no HOA format is used in this build regardless.
- **Source:** https://patents.google.com/patent/EP2450880A1

### 5.7 WO2017126895A1 — Device and method for processing audio signal
- **Assignee:** Gaudio Lab Inc.
- **Filing/priority:** priority 2016-01-19; PCT filed 2017-01-19; published 2017-07-27.
- **Status:** Ceased per Google Patents.
- **Technique learned:** Higher-order ambisonics decomposition (SVD of HOA coefficients) into object-like components rendered binaurally with HRTFs, remainder rendered parametrically.
- **Design implication:** learned freely (ceased PCT; check national phases before relying). No HOA/SVD object extraction in this build.
- **Source:** https://patents.google.com/patent/WO2017126895A1/en

### 5.8 US11277707 — Spatial audio signal manipulation (Dolby)
- **Assignee:** Dolby (Dolby International AB in related family listings; this patent's assignee field unverified in snippet, Atmos context explicit in text).
- **Filing/priority:** provisional 2015-06-23; PCT filed 2016-04-20; divisional chain; granted 2022-03-15.
- **Status:** Active by computation (~2036).
- **Technique learned:** Object-based rendering (Atmos-style beds + dynamic objects with position metadata): renderer converts object metadata + loudspeaker layout to panning gains, with clamping/warping of object positions toward walls/corners via rendering-modification metadata.
- **Design implication:** active: design around by rendering a parametric room to stereo/binaural directly from source/listener coordinates — no object metadata format, no bed/object hybrid, no loudspeaker-layout panning-gain solver, no position clamping/warping metadata. Movement is physical recomputation of tap delays/gains with smoothing (zipper-noise control), not metadata warping.
- **Source:** https://patents.justia.com/patent/11277707

---

## 6. Room correction, source localization, acoustic sonar

### 6.1 US8005228B2 — System and method for automatic multiple listener room acoustic correction with low filter orders (Audyssey)
- **Assignee:** Audyssey Laboratories Inc (original); Sound United LLC also listed.
- **Filing/priority:** prior-art/priority date 2002-06-21; this continuation filed 2009-04-10; granted 2011-08-23.
- **Status:** Expired - Lifetime, adjusted expiration 2023-08-24 per Google Patents. (A sibling publication, US20050094821A1 / US7567675B2, showed "Active" with adjusted expiration 2026-02-21 in search results — family status is mixed; verify before relying on any single member.)
- **Technique learned:** Multiple-listener room correction: measure responses at several positions, weighted-average (pattern-recognition/clustering) into a general response, build a low-order warped inverse filter (allpass frequency warping + LPC pole-zero model) instead of a long exact inverse.
- **Design implication:** learned freely (expired - lifetime, this member). Generic lesson if a correction mode is ever added: average over positions and invert only a low-order model; never exact-invert a single-position RIR. Our twin primarily *synthesizes* a room rather than correcting a loudspeaker-room system, which is a different operation.
- **Source:** https://patents.google.com/patent/US8005228B2/en

### 6.2 US8194885 — Spatially robust audio precompensation (Dirac)
- **Assignee:** Dirac Research AB.
- **Filing/priority:** filed 2008-03-20; granted 2012-06-05.
- **Status:** Active by computation (~2028-03-20 plus any PTA).
- **Technique learned:** Dirac Live-style precompensation: from responses at p>1 positions, separate magnitude inversion (power-gain average) from phase inversion; approximately invert only non-minimum-phase zeros that are safely invertible / common across positions, with a causal FIR of user-specified degree, limiting pre-ringing.
- **Design implication:** active: design around by not performing loudspeaker-room precompensation/inverse filtering at all in the core build. If an optional "match/correct" feature is added, restrict it to magnitude-only, minimum-phase EQ derived from RT60(f)/spectral balance, with no non-minimum-phase zero inversion across multiple measured positions, pending claim review. Near expiry (2028) either way.
- **Source:** https://patents.justia.com/patent/8194885

### 6.3 US8159902B2 — Apparatus and method for localizing sound source in robot
- **Assignee:** Samsung Electronics Co., Ltd (and co-assignee, truncated in snippet).
- **Filing/priority:** filed 2009-05-06; granted 2012-04-17.
- **Status:** Presumed active by computation (~2029); status label unverified.
- **Technique learned:** Two-stage localization with minimal microphones: GCC-PHAT for source direction, then SRP-PHAT for 3D position, using TDOA + highest power, minimizing dead space in a robot.
- **Design implication:** active: design around by not localizing sources from microphone arrays in the core build (source position is a user parameter). GCC-PHAT itself is textbook (Knapp & Carter 1976, §7); avoid the specific GCC-PHAT-direction → SRP-PHAT-position robot pipeline if mic-array input is added.
- **Source:** https://patentimages.storage.googleapis.com/a5/f2/58/7dd4da8cb20e7a/US8159902.pdf

### 6.4 US10222447 — Method for locating a sound source, and humanoid robot using such a method
- **Assignee:** unverified in retrieved snippet.
- **Filing/priority:** priority 2013-10-01 (FR); PCT filed 2014-09-29; granted 2019-03-05.
- **Status:** Active by computation (~2034).
- **Technique learned:** SRP-PHAT localization over TDOA vectors, partitioned into vectors compatible with a single far-field source (Chasles condition τ_ij + τ_jk = τ_ik) and incompatible vectors mapped to the nearest compatible direction under a metric.
- **Design implication:** active: design around as in §6.3 — no microphone-array SRP-PHAT localization; textbook GCC-PHAT for delay estimation between two channels (e.g. sweep alignment) is generic.
- **Source:** https://patents.justia.com/patent/10222447

### 6.5 US9030914 — Discrete volumetric sonar method and apparatus for sub-seabed surveying
- **Assignee / filing date:** unverified in retrieved snippet; issued 2015-05-12.
- **Status:** Presumed active by computation if filed ~2012-2014; unverified.
- **Technique learned:** Acoustic sonar chirp practice: linear-FM chirp divided into overlapping "chirplets" with partition-of-unity tapering to control spectral notches from strong reverberation, reconstruction by stitching, then matched (cross-correlation) or mismatched pulse compression trading main-lobe width against sidelobes.
- **Design implication:** active: design around by using a single exponential sine sweep with Farina inverse-filter deconvolution (§7) for room measurement — no chirplet segmentation/stitching, no sub-seabed imaging. Generic sonar lessons that transfer freely: time-bandwidth product buys SNR at low peak level; window the sweep ends; sidelobe control in deconvolution is a windowing/regularization choice.
- **Source:** https://patents.justia.com/patent/9030914

### 6.6 EP3477336A1 — Improvements in and relating to sonar
- **Assignee:** BAE Systems plc.
- **Filing/priority:** filed 2017-10-31; published 2019-05-01.
- **Status:** Application, presumed active/pending; nominal expiry ~2037 if granted.
- **Technique learned:** Transmit an up-chirp and a time-reversed down-chirp pair (linear or logarithmic FM, possibly overlapping) with a matched-filter pair (time-reversed replicas) to separate linear from nonlinear scatterers (bubble/wake context; TWIPS/BiPSS lineage).
- **Design implication:** active: design around by using one exponential sweep and its analytic inverse filter; no up/down chirp pair, no nonlinear-scatterer classification. Transferable generic point: time-reversed replica = matched filter = the same mathematics as sweep deconvolution.
- **Source:** https://data.epo.org/publication-server/rest/v1.2/patents/EP3477336NWA1/document.pdf

---

## 7. Textbook / public-domain methods (not patented implementations)

These are published methods, decades old, that later patents cite as prior
art. Using the method as published is different from using a patented
implementation of it; the entries above show where implementations were
claimed.

- **Sabine (1900) / Eyring (1930):** RT60 ≈ 0.161·V/(S·α) (Sabine, diffuse-field assumption); Eyring corrects for high absorption. Use to sanity-check measured RT60(f) against room volume and to fit a mean absorption coefficient. Cited in search results with formulas.
  Source: https://vault1.magland.org/tutorials/wave-acoustics/blob/main/src/chapters/ch08/text.md
- **Schroeder (1962), "Natural sounding artificial reverberation":** parallel comb filters summed, then series allpass filters, to raise echo density and reduce coloration vs a single comb. Also Schroeder backward integration of the squared impulse response for decay curves. Cited as prior art inside US5491754A.
  Sources: https://patents.justia.com/patent/5491754
  and http://users.umiacs.umd.edu/~ramani/pubs/Duraiswami_Zotkin_Gumerov_IEEE_SAP_2007.pdf
- **Allen & Berkley (1979), "Image method for efficiently simulating small-room acoustics":** rectangular room, lattice of image sources, each contributing a delayed impulse with strength β^n/(4πd) at delay d/c; convolve with input to simulate reverberation. This is the direct basis for our sparse early taps (extended with per-wall, per-band gains).
  Source: http://jontallen.ece.illinois.edu/uploads/537.F18/Papers/Public/Allen-pdf/AllenBerkley97.pdf
- **Stautner & Puckette (1982), "Designing multi-channel reverberators":** FDN as multichannel generalization of Schroeder, lossless prototype with unitary feedback matrix. Published paper, cited as prior art in later FDN patents (e.g. the digital-waveguide reverberator application US20130202125 in search results).
  Source: https://www.patentsencyclopedia.com/app/20130202125
- **Farina (2000), exponential sine sweep:** exponentially swept sine + inverse filter (time-reversed sweep with 6 dB/octave amplitude correction) deconvolves to the impulse response, with harmonic distortion products separated in time before the linear response. Published AES paper; later patents cite it as known method.
  Sources: https://patents.google.com/scholar/9095286753790487053
  and https://eureka.patsnap.com/patent/CN112489605B
- **Knapp & Carter (1976), generalized cross-correlation (GCC-PHAT):** phase-transform whitening for time-delay estimation. Cited as the underlying method inside US10222447.
  Source: https://patents.justia.com/patent/10222447
- **Gerzon ambisonics (1970s) / wave field synthesis:** spherical-harmonic sound-field encoding and loudspeaker-array wavefront synthesis as concepts; specific encoders/decoders/data structures were patented (§5.4-§5.7). Not used in this build.
  Source: https://patents.google.com/patent/EP2205007B1/en
- **Moorer (1979), "About this reverberation business":** early-reflection tapped delay line + comb/allpass tail refinements; cited in Jot/Poletti-era patents.
  Source: http://patentimages.storage.googleapis.com/pdfs/US5729613.pdf

---

## 8. Design-around summary for the build

1. **Early/late split is prior art, keep it clean.** Sparse image-source early taps (Allen & Berkley lattice, textbook) + shared late tail (Jot FDN / Schroeder comb-allpass, expired patents §2.1-§2.3; head/tail convolution split §2.4). Avoid Philips' iterative room-mirroring reference mapping (§4.1) and SRIR-derived per-surface absorption extraction (§4.2).
2. **Late tail:** modulated comb/allpass or small FDN, orthogonal mixing, per-band loop gains from RT60(f). Time-variation per Griesinger (expired, §2.3). No QMF/BRIR late generator (§5.3).
3. **Blind RT60:** Schroeder integration + regression on decay segments of ordinary recordings; sweep deconvolution (Farina) when a sweep exists. Avoid decay-rate-distribution/characteristic-function/kernel regression (§3.2) and adaptive sub-band suppression (§3.1). Report fit range and quality; RT60 from a short decay range is an extrapolation and should be labeled as such in the UI.
4. **Binaural:** constant-power pan + ITD/ILD proxy only. No measured HRIR/HRTF/BRIR storage, transmission, or convolution (§5.2, §5.3).
5. **Spatial format:** none. No ambisonics/HOA encode/decode, no WFS array rendering, no Atmos-style object metadata or loudspeaker-layout solver (§5.4-§5.8). Stereo/binaural out, coordinates in.
6. **Room model input:** user geometry + materials, audio-only estimation. No camera/depth-sensor room reconstruction (§4.3).
7. **Correction:** core build synthesizes, does not precompensate. Any future correction stays magnitude-only/minimum-phase until Dirac (§6.2, expires ~2028) and Audyssey family status (§6.1) are claim-checked.
8. **Localization:** source/listener positions are parameters, not mic-array estimates. No GCC-PHAT→SRP-PHAT pipeline (§6.3, §6.4); plain two-channel delay estimation is textbook.
9. **Sweep measurement:** single exponential sweep + analytic inverse filter. No sonar chirplet stitching or up/down chirp pairs (§6.5, §6.6).
10. **DAW plugin:** report stable latency, provide low-latency live mode (SONAR PDC-override pattern, §1.2); DSP graph compiled to native code (expired Cakewalk codegen patent is prior art for the generic idea, §1.1). Do not use SONAR/Cakewalk/BandLab names or trade dress in the product.

### Active-claim risk areas, ranked for this architecture
- **Highest (closest to planned features):** blind RT60 estimation (§3.1 active to 2031, §3.2 active ~2036) — mitigated by textbook decay-curve regression and synthesis (not suppression) purpose; early-reflection parameter extraction from measured SRIRs (§4.2) if that feature is ever added.
- **Medium:** image-source efficiency tricks (§4.1), sensor-derived room models (§4.3), binaural transfer-function data handling (§5.2) — all avoided by current architecture choices above.
- **Low (not in architecture):** ambisonics/WFS/object-metadata rendering (§5.4-§5.8), room precompensation (§6.2), mic-array localization (§6.3-§6.4), sonar chirp-pair/chirplet methods (§6.5-§6.6). Risk appears only if those features are added.
- **Watch:** continuation families (ambisonics decoding §5.5, Dolby spatial §5.8, Audyssey §6.1) can carry later claims with old priority; fee-related expirations (§2.5, §2.6) can in principle be revived. Re-check status before any commercial release.

### Counts
27 patents/applications verified from retrieved results: 11 expired/ceased,
1 withdrawn, 15 active/pending/presumed-active. Plus 2 documented SONAR
product features with no verified Cakewalk patent (§1.2) and 8 textbook
methods (§7).
