import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turmeric_grader import (FEATURE_NAMES, GRADES, MLP, classification_report,
                             colour_rule_baseline, detection_report, extract,
                             make_split, match_to_truth, render_tray)
from turmeric_grader.features import component_features
from turmeric_grader.metrics import confusion_matrix
from turmeric_grader.renderer import IMG, TRAY_BG
from turmeric_grader.segmentation import (closing, connected_components,
                                          dilate, erode, foreground_mask,
                                          opening, segment, white_balance)


class TestRenderer(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_image_shape_dtype(self):
        t = render_tray(self.rng, [0, 1, 2, 3] * 2)
        self.assertEqual(t.image.shape, (IMG, IMG, 3))
        self.assertEqual(t.image.dtype, np.uint8)

    def test_finger_count(self):
        t = render_tray(self.rng, [0, 1, 2, 3] * 2)
        self.assertEqual(len(t.fingers), 8)

    def test_grades_preserved(self):
        t = render_tray(self.rng, [3, 3, 0, 0, 1, 1, 2, 2])
        self.assertEqual(sorted(f.grade for f in t.fingers), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_deterministic_same_seed(self):
        a = render_tray(np.random.default_rng(5), [0, 1, 2, 3] * 2)
        b = render_tray(np.random.default_rng(5), [0, 1, 2, 3] * 2)
        self.assertTrue(np.array_equal(a.image, b.image))

    def test_different_seed_differs(self):
        a = render_tray(np.random.default_rng(5), [0] * 8)
        b = render_tray(np.random.default_rng(6), [0] * 8)
        self.assertFalse(np.array_equal(a.image, b.image))

    def test_centroids_inside_image(self):
        t = render_tray(self.rng, [0, 1, 2, 3] * 2)
        for f in t.fingers:
            self.assertTrue(0 <= f.centroid[0] < IMG and 0 <= f.centroid[1] < IMG)

    def test_reject_more_mould_than_export(self):
        trays = make_split(25, seed=3)
        mould = {g: [] for g in range(4)}
        for t in trays:
            for f in t.fingers:
                mould[f.grade].append(f.mould_frac)
        self.assertGreater(np.mean(mould[3]), np.mean(mould[0]) + 0.03)

    def test_reject_more_broken(self):
        trays = make_split(40, seed=4)
        broken = {g: [] for g in range(4)}
        for t in trays:
            for f in t.fingers:
                broken[f.grade].append(f.broken)
        self.assertGreater(np.mean(broken[3]), np.mean(broken[0]))

    def test_lighting_shift_gains_extreme(self):
        t = render_tray(np.random.default_rng(1), [0] * 8, lighting_shift=True)
        gains = t.lighting["gains"]
        self.assertTrue(max(gains) > 1.1 or min(gains) < 0.9)

    def test_make_split_balanced(self):
        trays = make_split(6, seed=2)
        counts = np.bincount([f.grade for t in trays for f in t.fingers], minlength=4)
        self.assertTrue(np.all(counts == counts[0]))

    def test_grades_named(self):
        self.assertEqual(len(GRADES), 4)
        self.assertIn("reject", GRADES[3])


class TestSegmentation(unittest.TestCase):
    def test_white_balance_restores_tray(self):
        img = np.tile(TRAY_BG * np.array([1.3, 1.0, 0.7]), (40, 40, 1))
        wb = white_balance(np.clip(img, 0, 255).astype(np.uint8))
        self.assertTrue(np.allclose(np.median(wb.reshape(-1, 3), axis=0), TRAY_BG, atol=3))

    def test_erode_shrinks(self):
        m = np.zeros((9, 9), bool); m[2:7, 2:7] = True
        self.assertEqual(erode(m).sum(), 9)

    def test_dilate_grows(self):
        m = np.zeros((9, 9), bool); m[4, 4] = True
        self.assertEqual(dilate(m).sum(), 5)

    def test_opening_removes_speck(self):
        m = np.zeros((9, 9), bool); m[4, 4] = True; m[1:4, 1:4] = True
        self.assertFalse(opening(m)[4, 4])

    def test_closing_fills_hole(self):
        m = np.ones((7, 7), bool); m[3, 3] = False
        self.assertTrue(closing(m)[3, 3])

    def test_connected_components_two_blobs(self):
        m = np.zeros((10, 10), bool); m[1:3, 1:3] = True; m[7:9, 7:9] = True
        labels, n = connected_components(m)
        self.assertEqual(n, 2)
        self.assertEqual(labels[0, 0], -1)

    def test_connected_components_diagonal_joined(self):
        m = np.zeros((5, 5), bool); m[1, 1] = m[2, 2] = True
        _, n = connected_components(m)
        self.assertEqual(n, 1)

    def test_connected_components_empty(self):
        labels, n = connected_components(np.zeros((6, 6), bool))
        self.assertEqual(n, 0)
        self.assertTrue((labels == -1).all())

    def test_foreground_finds_fingers(self):
        t = render_tray(np.random.default_rng(0), [0, 1, 2, 3] * 2)
        mask = foreground_mask(t.image)
        self.assertGreater(mask.mean(), 0.05)
        self.assertLess(mask.mean(), 0.6)

    def test_segment_eight_fingers(self):
        t = render_tray(np.random.default_rng(0), [0, 1, 2, 3] * 2)
        _, kept = segment(t.image)
        self.assertEqual(len(kept), 8)

    def test_segment_under_lighting_shift(self):
        t = render_tray(np.random.default_rng(2), [0, 1, 2, 3] * 2, lighting_shift=True)
        _, kept = segment(t.image)
        self.assertEqual(len(kept), 8)


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.tray = render_tray(np.random.default_rng(0), [0, 1, 2, 3] * 2)
        self.feats, self.cents = extract(self.tray.image)

    def test_feature_shape(self):
        self.assertEqual(self.feats.shape, (8, len(FEATURE_NAMES)))

    def test_features_finite(self):
        self.assertTrue(np.isfinite(self.feats).all())

    def test_centroids_shape(self):
        self.assertEqual(self.cents.shape, (8, 2))

    def test_match_all(self):
        pairs = match_to_truth(self.cents, self.tray.fingers)
        self.assertEqual(len(pairs), 8)

    def test_match_empty(self):
        self.assertEqual(match_to_truth(np.zeros((0, 2)), self.tray.fingers), [])

    def test_export_brighter_than_reject(self):
        trays = make_split(20, seed=8)
        bright = {g: [] for g in range(4)}
        bi = FEATURE_NAMES.index("brightness")
        for t in trays:
            feats, cents = extract(t.image)
            for d, ti in match_to_truth(cents, t.fingers):
                bright[t.fingers[ti].grade].append(feats[d, bi])
        self.assertGreater(np.mean(bright[0]), np.mean(bright[3]) + 0.08)

    def test_vivid_frac_in_unit_range(self):
        vi = FEATURE_NAMES.index("vivid_frac")
        self.assertTrue(np.all((self.feats[:, vi] >= 0) & (self.feats[:, vi] <= 1)))

    def test_elongation_above_one(self):
        ei = FEATURE_NAMES.index("elongation")
        self.assertTrue(np.all(self.feats[:, ei] > 1.5))

    def test_component_features_direct(self):
        comp = np.zeros((40, 80), bool); comp[15:25, 10:70] = True
        wb = np.tile(np.array([200.0, 130.0, 40.0]), (40, 80, 1))
        f = component_features(wb, comp)
        self.assertEqual(len(f), len(FEATURE_NAMES))
        self.assertGreater(f[FEATURE_NAMES.index("elongation")], 3)


class TestModelAndMetrics(unittest.TestCase):
    def test_mlp_learns_separable(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(c, 0.4, (60, 5)) for c in (-3, -1, 1, 3)])
        y = np.repeat(range(4), 60)
        m = MLP(5, hidden=32, seed=0)
        hist = m.fit(X, y, epochs=120)
        self.assertLess(hist[-1], hist[0])
        self.assertGreater((m.predict(X) == y).mean(), 0.9)

    def test_mlp_proba_sums_to_one(self):
        m = MLP(6, seed=1)
        p = m.predict_proba(np.random.default_rng(0).normal(size=(7, 6)))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertEqual(p.shape, (7, 4))

    def test_mlp_predict_range(self):
        m = MLP(6, seed=1)
        pred = m.predict(np.zeros((5, 6)))
        self.assertTrue(np.all((pred >= 0) & (pred < 4)))

    def test_baseline_output_range(self):
        rng = np.random.default_rng(0)
        X = rng.uniform(0, 1, (50, len(FEATURE_NAMES)))
        pred = colour_rule_baseline(X, FEATURE_NAMES)
        self.assertEqual(pred.shape, (50,))
        self.assertTrue(np.all((pred >= 0) & (pred < 4)))

    def test_baseline_vivid_is_export(self):
        X = np.zeros((1, len(FEATURE_NAMES)))
        X[0, FEATURE_NAMES.index("vivid_frac")] = 0.9
        X[0, FEATURE_NAMES.index("brightness")] = 0.5
        self.assertEqual(colour_rule_baseline(X, FEATURE_NAMES)[0], 0)

    def test_baseline_dark_is_reject(self):
        X = np.zeros((1, len(FEATURE_NAMES)))
        X[0, FEATURE_NAMES.index("brightness")] = 0.1
        self.assertEqual(colour_rule_baseline(X, FEATURE_NAMES)[0], 3)

    def test_confusion_matrix(self):
        cm = confusion_matrix([0, 0, 1, 3], [0, 1, 1, 3])
        self.assertEqual(cm[0].tolist(), [1, 1, 0, 0])
        self.assertEqual(cm.sum(), 4)

    def test_classification_report_perfect(self):
        r = classification_report([0, 1, 2, 3], [0, 1, 2, 3])
        self.assertEqual(r["accuracy"], 1.0)
        self.assertEqual(r["macro_f1"], 1.0)

    def test_classification_report_counts(self):
        r = classification_report([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(r["n"], 4)
        self.assertAlmostEqual(r["accuracy"], 0.75)

    def test_detection_report(self):
        r = detection_report(80, 78, 76, [0, -1, 0, 1])
        self.assertAlmostEqual(r["recall"], 76 / 80)
        self.assertAlmostEqual(r["count_mae"], 0.5)
        self.assertAlmostEqual(r["exact_count_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
