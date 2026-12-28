"""Evaluation harness: synthetic rooms x signals -> estimator -> metrics.

Reproduce exactly:
    cd eval && python3 evaluate.py --seed 20261228

Writes RESULTS.md and results.json next to this file (or --out-dir).
No cherry-picking: every cell is in results.json; RESULTS.md aggregates
with counts and lists the worst cells.

Anti-cheat: the estimator is called with only the rendered recording
plus, for known-excitation cells, the excitation waveform.  Ground
truth is used here, after estimation, for scoring only.  RT60 is scored
against RT60 measured from the generated IR (Schroeder), with the
Sabine prediction reported alongside.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import coherence as sp_coherence

import estimator
import rooms
import signals

# (label, signal kind, snr_db or None, known_excitation, label_insufficient,
#  truncate_recording_s or None, noise_only_level or None)
CELLS = [
    ("sweep_snr30",   "sweep",       30,   True,  False, None, None),
    ("sweep_snr10",   "sweep",       10,   True,  False, None, None),
    ("impulse_clean", "impulse",     None, True,  False, None, None),
    ("clap_snr30",    "clap",        30,   True,  False, None, None),
    ("pink_known_snr20", "pink_noise", 20, True,  False, None, None),
    ("speech_snr30",  "speech",      30,   False, False, None, None),
    ("speech_snr10",  "speech",      10,   False, False, None, None),
    ("speech_snr0",   "speech",      0,    False, False, None, None),
    ("speech_snr-5",  "speech",      -5,   False, False, None, None),
    ("music_snr20",   "music",       20,   False, False, None, None),
    ("music_snr0",    "music",       0,    False, False, None, None),
    # failure cases: insufficient by construction
    ("silence_noise", "silence",     None, False, True,  None, 0.02),
    ("white_blind",   "white_noise", None, False, True,  3.0,  None),
    ("short_sparse",  "short_sparse", 20,  False, True,  0.5,  None),
]


def coherence_gt(ir_stereo, sr=rooms.SR):
    freqs, coh = sp_coherence(ir_stereo[:, 0], ir_stereo[:, 1], fs=sr, nperseg=4096)
    out = []
    for fc in rooms.BANDS:
        mask = (freqs >= fc / np.sqrt(2)) & (freqs < fc * np.sqrt(2))
        out.append(float(np.mean(coh[mask])) if mask.any() else None)
    return out


def merge_gt_early(early, tol_ms=0.7, min_gain_db=-25.0):
    """Merge GT reflections closer than tol (peak picker cannot resolve
    them); combined gain by energy sum.  Stated scoring convention."""
    merged = []
    for e in sorted(early, key=lambda x: x["delay_ms"]):
        if merged and e["delay_ms"] - merged[-1]["delay_ms"] <= tol_ms:
            m = merged[-1]
            e_lin = 10 ** (m["gain_db_rel_direct"] / 10) + 10 ** (e["gain_db_rel_direct"] / 10)
            m["gain_db_rel_direct"] = float(10 * np.log10(e_lin))
            m["count"] += 1
        else:
            merged.append({**e, "count": 1})
    return [m for m in merged if m["gain_db_rel_direct"] >= min_gain_db
            and m["delay_ms"] <= 50.0]


def match_early(gt_early, est_early, tol_ms=2.0):
    gt = merge_gt_early(gt_early)
    used = set()
    errors = []
    for e in est_early:
        best, best_d = None, tol_ms
        for i, g in enumerate(gt):
            if i in used:
                continue
            d = abs(e["delay_ms"] - g["delay_ms"])
            if d <= best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            errors.append(best_d)
    return {
        "gt_count": len(gt), "est_count": len(est_early),
        "matched": len(errors),
        "delay_mae_ms": float(np.mean(errors)) if errors else None,
        "precision": len(errors) / len(est_early) if est_early else None,
        "recall": len(errors) / len(gt) if gt else None,
    }


def early_ir_error(est, room_ir):
    """Normalised L2 error of estimated vs true IR, -1..80 ms around
    direct, left channel, direct-aligned.  Known-excitation cells only."""
    if est.get("estimated_ir") is None or est.get("direct_idx") is None:
        return None
    sr = rooms.SR
    true = room_ir.ir_stereo[:, 0]
    true_direct = int(round(room_ir.ground_truth["direct_delay_ms"] / 1000 * sr))
    # integer-lag alignment by max correlation within +-1 ms: sub-sample
    # direct-delay differences (left mic vs centre GT, fractional-delay
    # kernel) would otherwise dominate a sample-wise L2 of an impulsive IR.
    # Delay accuracy itself is scored separately via early peak delays.
    length = int(0.081 * sr)
    b0 = true_direct - int(0.001 * sr)
    true_seg = true[max(b0, 0):b0 + length]
    best = None
    for shift in range(-int(0.001 * sr), int(0.001 * sr) + 1):
        a0 = est["direct_idx"] - int(0.001 * sr) + shift
        est_seg = est["estimated_ir"][max(a0, 0):a0 + length, 0]
        m = min(len(est_seg), len(true_seg))
        if m < 100:
            continue
        denom = float(np.linalg.norm(true_seg[:m]))
        if denom == 0:
            continue
        err = float(np.linalg.norm(est_seg[:m] - true_seg[:m]) / denom)
        if best is None or err < best:
            best = err
    return best


def run(seed=20261228, room_subset=None):
    room_list = rooms.default_rooms()
    if room_subset:
        room_list = room_list[:room_subset]
    # same excitation waveform per kind across rooms (isolates room effect)
    excitations = {kind: signals.GENERATORS[kind](seed + 777)
                   for kind in {c[1] for c in CELLS}}
    cells = []
    room_summaries = []
    t_start = time.time()
    for ri, room in enumerate(room_list):
        room_ir = rooms.generate_room_ir(room, seed=seed + ri)
        gt = room_ir.ground_truth
        coh_gt = coherence_gt(room_ir.ir_stereo)
        room_summaries.append({
            "room": room.name, "split": room.split, "shape": room.shape,
            "dims_m": list(room.dims), "volume_m3": room.volume,
            "rt60_sabine_s": gt["rt60_sabine_s"],
            "rt60_measured_s": gt["rt60_measured_s"],
            "direct_azimuth_deg": gt["direct_azimuth_deg"],
            "n_early_gt_merged": len(merge_gt_early(gt["early_reflections"])),
        })
        for ci, (label, kind, snr, known, insuff, trunc, noise_only) in enumerate(CELLS):
            exc = excitations[kind]
            rec = signals.render(exc, room_ir.ir_stereo, snr_db=snr,
                                 seed=seed + ri * 1000 + ci)
            if noise_only is not None:
                rec = signals.add_noise_only(rec, noise_only,
                                             seed=seed + ri * 1000 + ci)
            if trunc is not None:
                rec = rec[:int(trunc * rooms.SR)]
            t0 = time.time()
            est = estimator.estimate(rec, rooms.SR,
                                     excitation=exc if known else None,
                                     kind=kind,
                                     mic_spacing=rooms.MIC_SPACING)
            runtime = time.time() - t0
            rt_est = est["rt60_bands_s"]
            rt_err = [abs(a - b) if (a is not None and b is not None
                                     and np.isfinite(b)) else None
                      for a, b in zip(rt_est, gt["rt60_measured_s"])]
            coh_err = [abs(a - b) if (a is not None and b is not None) else None
                       for a, b in zip(est["coherence_bands"], coh_gt)]
            cells.append({
                "room": room.name, "split": room.split, "shape": room.shape,
                "cell": label, "kind": kind, "snr_db": snr, "known": known,
                "label_insufficient": insuff,
                "status": est["status"], "reason": est["reason"],
                "confidence": est["confidence"],
                "rt60_est_s": rt_est,
                "rt60_gt_measured_s": gt["rt60_measured_s"],
                "rt60_abs_err_s": rt_err,
                "azimuth_est_deg": est["direct_azimuth_deg"],
                "azimuth_gt_deg": gt["direct_azimuth_deg"],
                "azimuth_abs_err_deg": (abs(est["direct_azimuth_deg"]
                                            - gt["direct_azimuth_deg"])
                                        if est["direct_azimuth_deg"] is not None
                                        else None),
                "coherence_est": est["coherence_bands"],
                "coherence_gt": coh_gt,
                "coherence_abs_err": coh_err,
                "early": match_early(gt["early_reflections"],
                                     est["early_reflections"]),
                "early_ir_norm_err": early_ir_error(est, room_ir),
                "runtime_s": runtime,
                "audio_s": len(rec) / rooms.SR,
                "snr_est_db": est["snr_est_db"],
            })
    return {"seed": seed, "rooms": room_summaries, "cells": cells,
            "wall_time_s": time.time() - t_start}


def _mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def aggregate(cells):
    """Headline aggregates with counts.  RT60 MAE is over returned band
    estimates only; coverage (returned / possible) is reported beside it
    so missing estimates cannot hide."""
    def group_stats(sub):
        rt_errs = [e for c in sub for e in c["rt60_abs_err_s"] if e is not None]
        rt_possible = sum(1 for c in sub for b in c["rt60_gt_measured_s"]
                          if b is not None and np.isfinite(b))
        return {
            "n_cells": len(sub),
            "n_ok": sum(1 for c in sub if c["status"] == "ok"),
            "rt60_band_mae_s": _mean(rt_errs),
            "rt60_coverage": len(rt_errs) / rt_possible if rt_possible else None,
            "rt60_band_mae_per_band_s": [
                _mean([c["rt60_abs_err_s"][b] for c in sub]) for b in range(7)],
            "azimuth_mae_deg": _mean([c["azimuth_abs_err_deg"] for c in sub]),
            "coherence_mae": _mean([e for c in sub
                                    for e in c["coherence_abs_err"]]),
            "early_delay_mae_ms": _mean([c["early"]["delay_mae_ms"] for c in sub]),
            "early_precision": _mean([c["early"]["precision"] for c in sub]),
            "early_recall": _mean([c["early"]["recall"] for c in sub]),
            "early_ir_norm_err": _mean([c["early_ir_norm_err"] for c in sub]),
            "runtime_per_audio_s": _mean([c["runtime_s"] / c["audio_s"]
                                          for c in sub]),
        }
    estimable = [c for c in cells if not c["label_insufficient"]]
    agg = {
        "overall_estimable": group_stats(estimable),
        "known_excitation": group_stats([c for c in estimable if c["known"]]),
        "blind": group_stats([c for c in estimable if not c["known"]]),
        "train": group_stats([c for c in estimable if c["split"] == "train"]),
        "heldout": group_stats([c for c in estimable if c["split"] == "heldout"]),
        "by_cell": {label: group_stats([c for c in cells if c["cell"] == label])
                    for label in dict.fromkeys(c["cell"] for c in cells)},
    }
    tp = sum(1 for c in cells if c["label_insufficient"]
             and c["status"] == "insufficient_data")
    fp = sum(1 for c in cells if not c["label_insufficient"]
             and c["status"] == "insufficient_data")
    fn = sum(1 for c in cells if c["label_insufficient"]
             and c["status"] == "ok")
    agg["failure_detection"] = {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "n_labelled_insufficient": tp + fn,
        "n_estimable": len(estimable),
    }
    return agg


def _fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def write_results(result, out_dir: Path):
    cells, agg = result["cells"], aggregate(result["cells"])
    bands = [int(b) for b in rooms.BANDS]
    lines = []
    A = lines.append
    A("# Acoustic digital twin — synthetic evaluation results")
    A("")
    A(f"Generated by `python3 evaluate.py --seed {result['seed']}` "
      f"(wall time {result['wall_time_s']:.1f} s, "
      f"{len(result['rooms'])} rooms x {len(CELLS)} cells = {len(cells)} cells). "
      "Exact reproduction command in README-eval.md. "
      "All numbers below are computed from this run; per-cell data in results.json.")
    A("")
    A("## Method in one paragraph")
    A("")
    A("Rooms: shoebox image-source method to total reflection order 4, "
      "per-octave-band (125 Hz–8 kHz) frequency-dependent absorption via a "
      "partition-of-unity octave filter bank, plus a diffuse late tail whose "
      "per-band decay rate is the Sabine RT60 and whose energy targets the "
      "diffuse-field reverberant energy. L-shaped and coupled rooms are "
      "stated approximations (scaled second-volume ISM). Signals are fully "
      "synthesised (speech-like formant harmonic bursts with pauses, "
      "music-like arpeggio+beat, impulse, clap, exponential sweep, "
      "pink/white noise, silence, short/sparse); no external data. "
      "The estimator receives only the rendered stereo recording plus, for "
      "known-excitation cells, the excitation waveform — never room "
      "dimensions, absorption, positions, or the true IR (estimator.py "
      "imports nothing from the generator). Known excitation: regularised "
      "spectral deconvolution, early peak picking, Schroeder band RT60, "
      "GCC-PHAT ITD azimuth. Blind: decay-segment RT60 with confidence "
      "(noise-floor power-subtracted envelope first, raw envelope as "
      "fallback; segments gated >= 8 dB above the raw floor), "
      "onset-window ITD azimuth, no blind early reflections (labelled). "
      "RT60 scored against RT60 measured from the generated IR; Sabine "
      "reported alongside. No estimator threshold was numerically fitted "
      "on these rooms (all hand-set; the compensated blind variant was "
      "added after the first seeded run exposed low-SNR abstention, "
      "before/after in the repo README), so train/held-out is reported "
      "for transparency, not as a fitted-generalisation claim.")
    A("")
    A("## Rooms (ground truth)")
    A("")
    A("| room | split | shape | dims m | vol m3 | RT60 Sabine 125/500/2k s | RT60 measured 125/500/2k s | direct az deg |")
    A("|---|---|---|---|---|---|---|---|")
    for r in result["rooms"]:
        sab, meas = r["rt60_sabine_s"], r["rt60_measured_s"]
        A(f"| {r['room']} | {r['split']} | {r['shape']} | "
          f"{'x'.join(str(d) for d in r['dims_m'])} | {r['volume_m3']:.0f} | "
          f"{sab[0]:.2f}/{sab[2]:.2f}/{sab[4]:.2f} | "
          f"{meas[0]:.2f}/{meas[2]:.2f}/{meas[4]:.2f} | "
          f"{r['direct_azimuth_deg']:.1f} |")
    A("")
    A("Sabine-vs-measured agreement is a construction check, not validation "
      "against real rooms: the diffuse tail decay rate is set from Sabine "
      "by design, so close agreement is expected; deviations come from the "
      "image-source early part, band-filter leakage, and IR truncation "
      "(2.5 s). UNPROVEN against any real measured room.")
    A("")
    A("## Headline metrics")
    A("")
    A("| group | cells | ok | RT60 band MAE s | RT60 coverage | azimuth MAE deg | coherence MAE | early delay MAE ms | early P/R | early IR norm err | runtime s/audio-s |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ["overall_estimable", "known_excitation", "blind", "train", "heldout"]:
        g = agg[name]
        A(f"| {name} | {g['n_cells']} | {g['n_ok']} | {_fmt(g['rt60_band_mae_s'])} | "
          f"{_fmt(g['rt60_coverage'], 2)} | {_fmt(g['azimuth_mae_deg'], 1)} | "
          f"{_fmt(g['coherence_mae'])} | {_fmt(g['early_delay_mae_ms'], 2)} | "
          f"{_fmt(g['early_precision'], 2)}/{_fmt(g['early_recall'], 2)} | "
          f"{_fmt(g['early_ir_norm_err'])} | {_fmt(g['runtime_per_audio_s'])} |")
    A("")
    A("RT60 MAE is over returned band estimates; coverage = returned / "
      "possible band values, so abstentions are visible, not hidden. "
      "Early P/R for blind groups is n/a by design (no blind early "
      "reflections claimed).")
    A("")
    A("RT60 band MAE per band (s), estimable cells:")
    A("")
    A("| " + " | ".join(f"{b} Hz" for b in bands) + " |")
    A("|" + "---|" * len(bands))
    A("| " + " | ".join(_fmt(v) for v in
                        agg["overall_estimable"]["rt60_band_mae_per_band_s"]) + " |")
    A("")
    fd = agg["failure_detection"]
    A("## Failure detection (insufficient_data)")
    A("")
    A(f"Labelled-insufficient cells: {fd['n_labelled_insufficient']} "
      f"(silence+noise, continuous white noise blind truncated before any "
      f"offset decay, 0.5 s short/sparse). Estimable cells: {fd['n_estimable']}. "
      f"TP={fd['tp']} FP={fd['fp']} FN={fd['fn']} — "
      f"precision {_fmt(fd['precision'], 2)}, recall {_fmt(fd['recall'], 2)}. "
      "False positives are estimable cells where the estimator abstained "
      "(mostly low-SNR speech/music); they are listed in the per-cell table "
      "via the ok count, not removed.")
    A("")
    A("## Per-cell-type results (all rooms, no cherry-picking)")
    A("")
    A("| cell | cells | ok | RT60 MAE s | coverage | azimuth MAE deg | coherence MAE | early delay MAE ms | early P/R | early IR err |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for label, g in agg["by_cell"].items():
        A(f"| {label} | {g['n_cells']} | {g['n_ok']} | {_fmt(g['rt60_band_mae_s'])} | "
          f"{_fmt(g['rt60_coverage'], 2)} | {_fmt(g['azimuth_mae_deg'], 1)} | "
          f"{_fmt(g['coherence_mae'])} | {_fmt(g['early_delay_mae_ms'], 2)} | "
          f"{_fmt(g['early_precision'], 2)}/{_fmt(g['early_recall'], 2)} | "
          f"{_fmt(g['early_ir_norm_err'])} |")
    A("")
    A("## Worst cells (honest failure analysis)")
    A("")
    scored = []
    for c in cells:
        errs = [e for e in c["rt60_abs_err_s"] if e is not None]
        if errs:
            scored.append((float(np.mean(errs)), c))
    scored.sort(key=lambda x: -x[0])
    A("Largest mean band RT60 error:")
    A("")
    for err, c in scored[:10]:
        A(f"- {c['room']} / {c['cell']}: mean |RT60 err| {err:.2f} s, "
          f"status {c['status']}, confidence {c['confidence']:.2f}")
    A("")
    abstained = [c for c in cells if not c["label_insufficient"]
                 and c["status"] == "insufficient_data"]
    A(f"Estimable cells where the estimator abstained: {len(abstained)}"
      + (": " + ", ".join(f"{c['room']}/{c['cell']} ({c['reason']})"
                          for c in abstained[:20]) if abstained else "."))
    A("")
    A("Known breakage modes (mechanisms, not excuses):")
    A("")
    A("- Low SNR (speech SNR -5 dB, music SNR 0; speech SNR 0 partially "
      "recovered by noise-floor power subtraction): additive pink noise "
      "fills the pauses, decay segments vanish or flatten; the estimator "
      "abstains. Blind azimuth on the recovered SNR 0 speech cells is "
      "poor (see per-cell table) even where RT60 is usable. This remains "
      "the dominant failure mode.")
    A("- Speech/music blind RT60 fits the source envelope decay as well as "
      "the room decay (note/burst decay adds slope), biasing RT60, "
      "typically upward for sustained music and in bands where the source "
      "has sparse harmonics (8 kHz speech often returns no estimate).")
    A("- Small, heavily damped rooms (foam booth/studio): true RT60 "
      "0.06–0.35 s decays finish inside one syllable; blind segments are "
      "too short/deep to fit reliably and band-filter ringing dominates "
      "the measured decay.")
    A("- Blind azimuth from a single onset GCC-PHAT window is weak for "
      "harmonic speech/music (periodicity + early reflections + diffuse "
      "tail correlation at lag 0); known-excitation azimuth from the IR "
      "direct peak is far stronger. Compare the two rows above.")
    A("- Clap / known-noise deconvolution: a short or noise excitation "
      "against continuous additive noise gives a noisy IR; band RT60 "
      "outliers are rejected by a plausibility bound (0.04–6 s) rather "
      "than reported, which shows up as reduced coverage.")
    A("- Long-RT60 hall: 2.5 s IR truncation and the estimator's 2.5 s "
      "analysis window cap the observable decay; Schroeder regression "
      "uses a reduced fit range (labelled in diagnostics).")
    A("- Coherence error compares recording coherence against IR "
      "coherence under the same Welch definition; excitation spectrum "
      "and additive noise move recording coherence away from the IR "
      "value, especially at low frequencies where the diffuse tail is "
      "modelled as partially common noise (approximation).")
    A("")
    A("## Limits / UNPROVEN")
    A("")
    A("- Synthetic only. No real room, real speech, real microphone, or "
      "loudspeaker was measured; speech/music are synthesised probes. "
      "UNPROVEN on real recordings.")
    A("- Shoebox ISM + statistical tail; irregular rooms are scaled "
      "second-volume approximations, not geometric acoustics. No "
      "diffraction, no source directivity, no air absorption, "
      "opposite-wall-pair averaged reflection coefficients.")
    A("- Material absorption curves are representative model inputs, "
      "not measurements of specific products.")
    A("- One source position and one stereo pair (0.17 m spacing) per "
      "room; sources in the front hemisphere only (ITD front/back "
      "ambiguity not evaluated).")
    A("")
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    payload = {"seed": result["seed"], "wall_time_s": result["wall_time_s"],
               "rooms": result["rooms"], "cells": cells, "aggregate": agg}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=1, default=float))
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    ap.add_argument("--quick", action="store_true",
                    help="first 4 rooms only (smoke run, not the reported eval)")
    args = ap.parse_args()
    result = run(seed=args.seed, room_subset=4 if args.quick else None)
    agg = write_results(result, args.out_dir)
    g = agg["overall_estimable"]
    print(f"cells={len(result['cells'])} wall={result['wall_time_s']:.1f}s "
          f"RT60_MAE={_fmt(g['rt60_band_mae_s'])}s coverage={_fmt(g['rt60_coverage'],2)} "
          f"az_MAE={_fmt(g['azimuth_mae_deg'],1)}deg "
          f"failure P/R={_fmt(agg['failure_detection']['precision'],2)}/"
          f"{_fmt(agg['failure_detection']['recall'],2)}")
    print(f"wrote {args.out_dir / 'RESULTS.md'} and {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
