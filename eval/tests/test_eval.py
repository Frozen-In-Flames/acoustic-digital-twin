"""Unit tests (unittest; pytest not installed in this environment).

Run:  cd eval && python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import estimator
import rooms
import signals


def get_room(name):
    return [r for r in rooms.default_rooms() if r.name == name][0]


class TestGenerator(unittest.TestCase):
    def test_determinism_same_seed_same_ir(self):
        room = get_room("living_room")
        a = rooms.generate_room_ir(room, seed=42)
        b = rooms.generate_room_ir(room, seed=42)
        np.testing.assert_array_equal(a.ir_stereo, b.ir_stereo)
        c = rooms.generate_room_ir(room, seed=43)
        self.assertFalse(np.array_equal(a.ir_stereo, c.ir_stereo))

    def test_sabine_sanity(self):
        # hand-computed Sabine value for a simple room
        room = rooms.Room("t", (5.0, 4.0, 3.0),
                          ("concrete",) * 6, (1, 2, 1.5), (4, 2, 1.5))
        v = 60.0
        areas = room.surface_areas()
        a_500 = float(np.sum(areas * rooms.MATERIALS["concrete"][2]))
        self.assertAlmostEqual(room.sabine_rt60()[2], 0.161 * v / a_500, places=9)
        # more absorption -> shorter RT60 in every band
        damped = rooms.Room("t2", (5.0, 4.0, 3.0),
                            ("foam",) * 6, (1, 2, 1.5), (4, 2, 1.5))
        self.assertTrue(np.all(damped.sabine_rt60() < room.sabine_rt60()))

    def test_materials_valid(self):
        for name, alpha in rooms.MATERIALS.items():
            self.assertEqual(len(alpha), len(rooms.BANDS), name)
            self.assertTrue(all(0.0 <= a <= 1.0 for a in alpha), name)

    def test_measured_rt60_close_to_sabine_midband(self):
        # construction check (tail decay set from Sabine): mid bands of a
        # regular room should measure within 25% of Sabine
        r = rooms.generate_room_ir(get_room("living_room"), seed=1)
        sab = np.array(r.ground_truth["rt60_sabine_s"])
        meas = np.array(r.ground_truth["rt60_measured_s"])
        for b in (2, 3, 4):
            self.assertLess(abs(meas[b] - sab[b]) / sab[b], 0.25)

    def test_early_reflection_geometry(self):
        # first-order floor reflection delay from mirror geometry, by hand
        room = get_room("living_room")
        r = rooms.generate_room_ir(room, seed=1)
        src = np.array(room.source); mic = np.array(room.mic)
        direct = np.linalg.norm(src - mic)
        floor_image = src * np.array([1, 1, -1])
        expected_ms = (np.linalg.norm(floor_image - mic) - direct) / rooms.C_SOUND * 1000
        delays = [e["delay_ms"] for e in r.ground_truth["early_reflections"]
                  if e["order"] == 1]
        self.assertTrue(any(abs(d - expected_ms) < 0.05 for d in delays),
                        f"floor reflection {expected_ms:.2f} ms not in {delays}")

    def test_split_disjoint_and_complete(self):
        room_list = rooms.default_rooms()
        train = {r.name for r in room_list if r.split == "train"}
        held = {r.name for r in room_list if r.split == "heldout"}
        self.assertTrue(train.isdisjoint(held))
        self.assertEqual(len(train) + len(held), len(room_list))
        self.assertGreaterEqual(len(room_list), 12)
        self.assertTrue(any(r.shape != "shoebox" for r in room_list))


class TestEstimator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.room_ir = rooms.generate_room_ir(get_room("living_room"), seed=1)
        cls.gt = cls.room_ir.ground_truth

    def test_estimator_does_not_import_generator(self):
        import re
        src = Path(estimator.__file__).read_text()
        imports = re.findall(r"^\s*(?:import|from)\s+([\w.]+)", src, re.M)
        self.assertNotIn("rooms", imports)
        self.assertNotIn("signals", imports)

    def test_sweep_deconvolution_recovers_ir(self):
        exc = signals.exp_sweep(3.0)
        rec = signals.render(exc, self.room_ir.ir_stereo)  # clean
        ir_est = estimator.deconvolve(rec[:, 0], exc, rooms.SR, "sweep")
        true = self.room_ir.ir_stereo[:, 0]
        m = min(len(ir_est), len(true))
        corr = np.corrcoef(ir_est[:m], true[:m])[0, 1]
        self.assertGreater(corr, 0.90, f"sweep deconv correlation {corr:.3f}")

    def test_impulse_estimator_within_tolerance(self):
        exc = signals.impulse(0.5)
        rec = signals.render(exc, self.room_ir.ir_stereo)
        est = estimator.estimate(rec, rooms.SR, excitation=exc, kind="impulse")
        self.assertEqual(est["status"], "ok")
        gt = np.array(self.gt["rt60_measured_s"])
        errs = [abs(a - b) for a, b in zip(est["rt60_bands_s"], gt)
                if a is not None]
        self.assertGreaterEqual(len(errs), 6)
        self.assertLess(float(np.mean(errs)), 0.15,
                        f"impulse RT60 band MAE {np.mean(errs):.3f} s")
        self.assertLess(abs(est["direct_azimuth_deg"]
                            - self.gt["direct_azimuth_deg"]), 5.0)
        self.assertGreater(len(est["early_reflections"]), 0)

    def test_speech_blind_estimates_rt60(self):
        exc = signals.speech_like(4.0, seed=7)
        rec = signals.render(exc, self.room_ir.ir_stereo, snr_db=30, seed=3)
        est = estimator.estimate(rec, rooms.SR, kind="speech")
        self.assertEqual(est["status"], "ok")
        gt_mid = float(np.mean(self.gt["rt60_measured_s"][2:5]))
        est_mid = float(np.nanmean([v if v is not None else np.nan
                                    for v in est["rt60_bands_s"][2:5]]))
        self.assertLess(abs(est_mid - gt_mid), 0.45)

    def test_blind_variant_reported(self):
        # noise-floor-compensated envelope is tried first and labelled
        exc = signals.speech_like(4.0, seed=7)
        rec = signals.render(exc, self.room_ir.ir_stereo, snr_db=10, seed=3)
        est = estimator.estimate(rec, rooms.SR, kind="speech")
        self.assertEqual(est["status"], "ok")
        self.assertIn(est["diagnostics"]["blind_variant"],
                      ("noise_floor_compensated", "raw"))

    def test_silence_and_noise_insufficient(self):
        rec = signals.render(signals.silence(3.0), self.room_ir.ir_stereo)
        est = estimator.estimate(rec, rooms.SR, kind="silence")
        self.assertEqual(est["status"], "insufficient_data")
        noisy = signals.add_noise_only(rec, 0.02, seed=5)
        est = estimator.estimate(noisy, rooms.SR, kind="silence")
        self.assertEqual(est["status"], "insufficient_data")
        # continuous white noise, blind, truncated before any offset decay
        exc = signals.white_noise(3.0, seed=7)
        rec = signals.render(exc, self.room_ir.ir_stereo)[:3 * rooms.SR]
        est = estimator.estimate(rec, rooms.SR, kind="white_noise")
        self.assertEqual(est["status"], "insufficient_data")
        # too-short recording
        est = estimator.estimate(rec[:rooms.SR // 2], rooms.SR, kind="speech")
        self.assertEqual(est["status"], "insufficient_data")


class TestSignals(unittest.TestCase):
    def test_signal_shapes_and_levels(self):
        for kind, gen in signals.GENERATORS.items():
            x = gen(11)
            self.assertGreater(len(x), 1000, kind)
            self.assertLessEqual(float(np.max(np.abs(x))), 0.95, kind)
        self.assertTrue(np.all(signals.silence(1.0) == 0))

    def test_render_snr(self):
        room_ir = rooms.generate_room_ir(get_room("bedroom"), seed=2)
        exc = signals.speech_like(2.0, seed=1)
        clean = signals.render(exc, room_ir.ir_stereo)
        noisy = signals.render(exc, room_ir.ir_stereo, snr_db=10, seed=1)
        noise = noisy - clean
        snr = 20 * np.log10(np.sqrt(np.mean(clean[:, 0] ** 2))
                            / np.sqrt(np.mean(noise[:, 0] ** 2)))
        self.assertAlmostEqual(float(snr), 10.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
