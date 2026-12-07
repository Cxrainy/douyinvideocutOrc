"""Cross-component regression tests for the model_analysis status vocabulary.

Defect F3: model_client.fill_model_analysis writes status "done" while
recipe.py and validate_recipe.py gate completeness on "complete" (the word
the 2026-12-06 VM enrichment script used). Canonical word is "complete":
the producer must write it, and consumers must also accept the legacy
native "done" so already-generated native reports stay valid.

Run from the project root: python3 -m unittest test_model_analysis_status
"""

import copy
import glob
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model_client = _load_module("model_client")
recipe_mod = _load_module("recipe")
validate_mod = _load_module("validate_recipe")

EXPECTED_PAIRS = [[1, 2], [4, 5], [7, 8], [11, 12], [14, 15], [17, 18]]


def _historical_report():
    paths = glob.glob(str(ROOT / "data" / "export" / "7646609995819207976_*report.json"))
    assert paths, "historical report fixture missing"
    with open(paths[0], encoding="utf-8") as fh:
        return json.load(fh), paths[0]


def _with_status(report, status):
    mutated = copy.deepcopy(report)
    mutated["model_analysis"]["status"] = status
    return mutated


class TestProducerVocabulary(unittest.TestCase):
    """fill_model_analysis must write the canonical status word."""

    def _run_fill(self, fail_indices=(), config="fake"):
        report = {
            "shots": [{"index": 1}, {"index": 2}],
            "replication_recipe": {"steps": []},
        }
        originals = (
            model_client._read_settings,
            model_client.load_model_config,
            model_client.analyze_shot,
        )

        def fake_analyze_shot(base_url, api_key, model, frame_path, shot_meta,
                               api_kind="responses", timeout=120):
            if shot_meta["index"] in fail_indices:
                raise RuntimeError("stub failure")
            return (
                {"technique": "动作衔接", "camera_angle": "俯视", "content": "stub"},
                {"input_tokens": 3, "output_tokens": 2},
            )

        try:
            model_client._read_settings = lambda base_dir: {"OPENAI_MODEL": "stub-model"}
            model_client.load_model_config = (
                lambda base_dir: None if config is None else {
                    "base_url": "http://127.0.0.1:9/v1",
                    "api_key": "stub-key-not-real",
                    "model": "stub-model",
                }
            )
            model_client.analyze_shot = fake_analyze_shot
            summary = model_client.fill_model_analysis(report, str(ROOT), str(ROOT))
        finally:
            (model_client._read_settings,
             model_client.load_model_config,
             model_client.analyze_shot) = originals
        return report, summary

    def test_all_shots_ok_writes_complete(self):
        report, summary = self._run_fill()
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(report["model_analysis"]["status"], "complete")

    def test_partial_failure_writes_partial(self):
        report, summary = self._run_fill(fail_indices=(2,))
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(report["model_analysis"]["status"], "partial")

    def test_no_config_writes_skipped(self):
        report, summary = self._run_fill(config=None)
        self.assertEqual(summary["status"], "skipped")
        self.assertEqual(report["model_analysis"]["status"], "skipped")


class TestRecipeConsumer(unittest.TestCase):
    """recipe.py must treat both 'complete' and legacy 'done' as complete."""

    @classmethod
    def setUpClass(cls):
        cls.historical, cls.source_path = _historical_report()

    def _assert_complete_recipe(self, report):
        recipe = recipe_mod.build_recipe(report, self.source_path)
        focused_ids = [item.get("id") for item in recipe["focused_recipes"]]
        self.assertIn("action_match_transition", focused_ids)
        match = next(
            item for item in recipe["focused_recipes"]
            if item.get("id") == "action_match_transition"
        )
        self.assertEqual(match["anchor_pairs"], EXPECTED_PAIRS)
        match_cuts = [
            t for t in recipe["transitions"] if t.get("type") == "匹配转场（动作匹配）"
        ]
        self.assertEqual(len(match_cuts), 6)
        self.assertTrue(
            recipe["meta"]["generated_from"].startswith(
                "M1 report (model_analysis complete,"
            ),
            recipe["meta"]["generated_from"],
        )
        self.assertFalse(
            any("模型分析未运行" in note for note in recipe["notes"]),
            recipe["notes"],
        )
        return recipe

    def test_historical_complete_status(self):
        self.assertEqual(self.historical["model_analysis"]["status"], "complete")
        self._assert_complete_recipe(self.historical)

    def test_native_done_status(self):
        self._assert_complete_recipe(_with_status(self.historical, "done"))

    def test_skipped_status_unchanged(self):
        report = _with_status(self.historical, "skipped")
        report["model_analysis"]["shots"] = {}
        recipe = recipe_mod.build_recipe(report, self.source_path)
        focused_ids = [item.get("id") for item in recipe["focused_recipes"]]
        self.assertNotIn("action_match_transition", focused_ids)
        self.assertIn("skipped", recipe["meta"]["generated_from"])
        self.assertTrue(any("模型分析未运行" in note for note in recipe["notes"]))


class TestValidateConsumer(unittest.TestCase):
    """validate_recipe.py must judge 'done' reports as model-complete."""

    @classmethod
    def setUpClass(cls):
        cls.historical, cls.source_path = _historical_report()

    def _results_by_name(self, report):
        recipe = recipe_mod.build_recipe(report, self.source_path)
        results = validate_mod.check_recipe(recipe, report, [])
        return {name: (ok, detail) for ok, name, detail in results}, results

    def test_done_status_full_pass(self):
        by_name, results = self._results_by_name(_with_status(self.historical, "done"))
        self.assertEqual(len(results), 14)
        failed = [name for name, (ok, _d) in by_name.items() if not ok]
        self.assertEqual(failed, [])
        ok12, detail12 = by_name["无空值冒充实测"]
        self.assertTrue(ok12)
        self.assertNotIn("疑似虚构", detail12)
        ok9, detail9 = by_name["聚焦配方2：动作匹配转场"]
        self.assertTrue(ok9)
        self.assertNotIn("模型分析未运行", detail9)

    def test_done_status_without_match_shots_passes_on_correct_basis(self):
        report = _with_status(self.historical, "done")
        for annotation in report["model_analysis"]["shots"].values():
            if annotation.get("technique") == "动作衔接":
                annotation["technique"] = "节奏踩点剪辑"
        by_name, results = self._results_by_name(report)
        failed = [name for name, (ok, _d) in by_name.items() if not ok]
        self.assertEqual(failed, [])
        ok9, detail9 = by_name["聚焦配方2：动作匹配转场"]
        self.assertTrue(ok9)
        self.assertIn("报告无动作衔接镜头", detail9)
        self.assertNotIn("模型分析未运行", detail9)


if __name__ == "__main__":
    unittest.main()
