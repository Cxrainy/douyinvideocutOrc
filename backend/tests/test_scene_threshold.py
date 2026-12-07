"""Tests for the configurable scene detection threshold.

Contract (shared with the D2/D3 work lines):
- Environment variable SCENE_DETECTION_THRESHOLD, stored in the project-root
  .env through the existing atomic writer; only that line may change.
- config.py reads and exposes it: Settings.scene_detection_threshold plus the
  tolerant helpers parse_scene_detection_threshold / read_scene_detection_threshold.
- Default 20, valid range 1..100. Invalid stored values fall back to 20.
- POST /api/v1/settings/scene-threshold validates and saves with Chinese
  errors, takes effect immediately (hot reload), and does NOT require a
  prior test-connection pass (it is not a secret).
- GET /api/v1/settings/status returns the current value.

The real .env is backed up byte-for-byte in setUp and restored in tearDown.
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException  # noqa: E402

from app import admin, config  # noqa: E402

KEY = "SCENE_DETECTION_THRESHOLD"


def _env_text_without_key(text):
    lines = [
        line
        for line in text.splitlines(keepends=True)
        if not line.strip().startswith(KEY + "=")
    ]
    return "".join(lines)


class SceneThresholdTests(unittest.TestCase):
    def setUp(self):
        self.env_path = admin._env_path()
        self.env_bytes = (
            self.env_path.read_bytes() if self.env_path.is_file() else None
        )
        self.had_environ = KEY in os.environ
        self.environ_value = os.environ.get(KEY)
        self._clear_threshold_everywhere()

    def tearDown(self):
        if self.env_bytes is not None:
            self.env_path.write_bytes(self.env_bytes)
        if self.had_environ:
            os.environ[KEY] = self.environ_value
        else:
            os.environ.pop(KEY, None)
        try:
            config.get_settings.cache_clear()
        except Exception:
            pass

    def _clear_threshold_everywhere(self):
        os.environ.pop(KEY, None)
        if self.env_bytes is not None:
            text = self.env_bytes.decode("utf-8")
            self.env_path.write_text(
                _env_text_without_key(text), encoding="utf-8"
            )
        try:
            config.get_settings.cache_clear()
        except Exception:
            pass

    def _env_text(self):
        return self.env_path.read_text(encoding="utf-8")

    # -- parsing / config exposure -------------------------------------

    def test_parse_threshold_tolerant(self):
        parse = config.parse_scene_detection_threshold
        self.assertEqual(parse(None), 20)
        self.assertEqual(parse(""), 20)
        self.assertEqual(parse("abc"), 20)
        self.assertEqual(parse("20.5"), 20)
        self.assertEqual(parse("0"), 20)
        self.assertEqual(parse("101"), 20)
        self.assertEqual(parse("-3"), 20)
        self.assertEqual(parse("1"), 1)
        self.assertEqual(parse("100"), 100)
        self.assertEqual(parse(" 42 "), 42)
        self.assertEqual(parse(25), 25)

    def test_read_threshold_from_environ(self):
        os.environ[KEY] = "44"
        self.assertEqual(config.read_scene_detection_threshold(), 44)
        os.environ[KEY] = "junk"
        self.assertEqual(config.read_scene_detection_threshold(), 20)

    def test_settings_dataclass_exposes_field(self):
        settings = config.Settings(
            postgres_url="postgresql://u:p@h:5432/db",
            redis_url="redis://localhost:6379/0",
            analysis_model_base_url="https://example.invalid",
            analysis_model_api_key="sk-fake",
            analysis_model_name="m",
            max_upload_size_mb=2048,
            allowed_video_extensions=("mp4",),
            cors_allow_origins=(),
            scene_detection_threshold=37,
        )
        self.assertEqual(settings.scene_detection_threshold, 37)

    # -- status endpoint ------------------------------------------------

    def test_status_defaults_to_20(self):
        status = admin.get_service_status()
        self.assertEqual(status["scene_detection_threshold"], 20)

    def test_status_reflects_env_file_value(self):
        text = self._env_text()
        self.env_path.write_text(
            text + "SCENE_DETECTION_THRESHOLD=33\n", encoding="utf-8"
        )
        status = admin.get_service_status()
        self.assertEqual(status["scene_detection_threshold"], 33)

    # -- save endpoint --------------------------------------------------

    def test_save_threshold_persists_and_takes_effect_immediately(self):
        # Even with no recorded test-connection pass, the threshold save
        # must succeed: it is not a secret and has no fingerprint gate.
        admin._LAST_TEST_PASS.clear()
        resp = admin.save_scene_threshold(admin.SceneThresholdPayload(value=25))
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["scene_detection_threshold"], 25)
        self.assertIn("SCENE_DETECTION_THRESHOLD=25", self._env_text())
        self.assertEqual(
            admin._effective_config()["SCENE_DETECTION_THRESHOLD"], "25"
        )
        self.assertEqual(
            admin.get_service_status()["scene_detection_threshold"], 25
        )

    def test_save_threshold_accepts_numeric_string(self):
        resp = admin.save_scene_threshold(
            admin.SceneThresholdPayload(value="30")
        )
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["scene_detection_threshold"], 30)
        self.assertIn("SCENE_DETECTION_THRESHOLD=30", self._env_text())

    def test_save_threshold_rejects_invalid_values(self):
        before = self._env_text()
        for bad in (0, 101, -5, "abc", "20.5", "+20", 20.5, None, True, ""):
            with self.assertRaises(HTTPException) as ctx:
                admin.save_scene_threshold(
                    admin.SceneThresholdPayload(value=bad)
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("切点检测阈值", str(ctx.exception.detail))
            self.assertEqual(
                self._env_text(),
                before,
                f".env must be unchanged after rejecting {bad!r}",
            )

    def test_save_threshold_preserves_other_env_lines(self):
        before_lines = self._env_text().splitlines()
        admin.save_scene_threshold(admin.SceneThresholdPayload(value=40))
        after_lines = self._env_text().splitlines()
        strip = lambda lines: [  # noqa: E731
            line for line in lines if not line.startswith(KEY + "=")
        ]
        self.assertEqual(strip(after_lines), strip(before_lines))
        self.assertTrue(
            any("replace_me" in line for line in after_lines),
            "placeholder keys must remain untouched",
        )
        self.assertTrue(
            any(
                line.startswith("MAX_UPLOAD_SIZE_MB=2048")
                for line in after_lines
            )
        )


if __name__ == "__main__":
    unittest.main()
