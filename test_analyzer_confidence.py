import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


_ANALYZER_PATH = Path(__file__).resolve().parent / "analyzer.py"
_SPEC = importlib.util.spec_from_file_location("analyzer", _ANALYZER_PATH)
analyzer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyzer)


class TestMovementConfidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp_dir = tempfile.TemporaryDirectory()
        cls._video_paths = cls._build_videos(Path(cls._temp_dir.name))

    @classmethod
    def tearDownClass(cls):
        cls._temp_dir.cleanup()

    @staticmethod
    def _build_videos(output_dir):
        rng = np.random.default_rng(0)
        texture = rng.integers(0, 256, size=(960, 1280), dtype=np.uint8)
        texture_bgr = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        texture_bgr = cv2.GaussianBlur(texture_bgr, (0, 0), 3.0)

        cases = ("zoom_in", "zoom_out", "pan_right", "tilt_down", "static")
        paths = {}

        for case in cases:
            path = output_dir / f"{case}.mp4"
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (320, 240),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {path}")

            try:
                for frame_index in range(90):
                    if case in ("zoom_in", "zoom_out"):
                        fraction = frame_index / 89.0
                        if case == "zoom_in":
                            scale = 1.0 - 0.5 * fraction
                        else:
                            scale = 0.5 + 0.5 * fraction
                        crop_width = int(round(1280 * scale))
                        crop_height = int(round(960 * scale))
                        x0 = (1280 - crop_width) // 2
                        y0 = (960 - crop_height) // 2
                    elif case == "pan_right":
                        crop_width, crop_height = 320, 240
                        x0, y0 = min(frame_index, 1280 - crop_width), 0
                    elif case == "tilt_down":
                        crop_width, crop_height = 320, 240
                        x0, y0 = 0, min(frame_index, 960 - crop_height)
                    else:
                        crop_width, crop_height = 1280, 960
                        x0, y0 = 0, 0

                    crop = texture_bgr[
                        y0 : y0 + crop_height,
                        x0 : x0 + crop_width,
                    ]
                    frame = cv2.resize(crop, (320, 240), interpolation=cv2.INTER_LINEAR)
                    writer.write(frame)
            finally:
                writer.release()

            paths[case] = path

        return paths

    def _assert_analysis(self, case, expected_label):
        cap = cv2.VideoCapture(str(self._video_paths[case]))
        try:
            self.assertTrue(cap.isOpened(), f"Could not open {case} video")
            movement, confidence, magnitude = analyzer.analyze_flow(
                cap, 0.0, 3.0, 30.0, 320, 240
            )
        finally:
            cap.release()

        self.assertEqual(movement, expected_label)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)
        self.assertGreaterEqual(magnitude, 0.0)

    def test_zoom_in_confidence(self):
        self._assert_analysis("zoom_in", "推近")

    def test_zoom_out_confidence(self):
        self._assert_analysis("zoom_out", "拉远")

    def test_pan_right_confidence(self):
        self._assert_analysis("pan_right", "横移")

    def test_tilt_down_confidence(self):
        self._assert_analysis("tilt_down", "俯仰")

    def test_static_confidence(self):
        self._assert_analysis("static", "静止")



class TestMarginConfidence(unittest.TestCase):
    def test_zero_margin(self):
        self.assertEqual(analyzer._margin_confidence(0.0), 0.0)

    def test_unit_margin(self):
        self.assertEqual(analyzer._margin_confidence(1.0), 0.5)

    def test_large_margin_stays_below_one(self):
        result = analyzer._margin_confidence(1000000.0)
        self.assertGreater(result, 0.999)
        self.assertLess(result, 1.0)

    def test_defect_values_now_in_range(self):
        for margin in (1.1504, 1.1967):
            result = analyzer._margin_confidence(margin)
            self.assertAlmostEqual(result, margin / (margin + 1.0), delta=1e-12)
            self.assertLess(result, 1.0)

    def test_nan_margin(self):
        result = analyzer._margin_confidence(float('nan'))
        self.assertEqual(result, 0.0)
        self.assertFalse(math.isnan(result))

    def test_inf_margin(self):
        self.assertEqual(analyzer._margin_confidence(float('inf')), 1.0)


if __name__ == "__main__":
    unittest.main()
