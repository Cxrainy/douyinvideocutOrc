import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

# The app settings require these variables; tests use placeholders only and
# never touch the real .env (same fake-key policy as the existing suite).
for _key in ("POSTGRES_URL", "REDIS_URL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
    os.environ.setdefault(_key, "test-only-placeholder")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import frontend
from app.main import create_app
from fastapi.testclient import TestClient


VIDEO_ID = "9988776655"
VIDEO_BYTES = b"tiny synthetic video bytes"


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def package_bytes(
    *,
    manifest=None,
    report=None,
    recipe=None,
    review=None,
    extra_entries=None,
    duplicate_manifest=False,
):
    if manifest is None:
        manifest = {
            "format": "vfa-package",
            "version": 1,
            "title": "Imported title",
            "duration_s": 12.5,
            "video_id": VIDEO_ID,
            "files": {
                "video": "video.mp4",
                "report": "report.json",
                "recipe": "recipe.json" if recipe is not None else None,
                "review": "review.json" if review is not None else None,
            },
        }
    if report is None:
        report = {
            "video": {"file": "video.mp4", "duration_s": 12.5},
            "shots": [{"start_s": 0.0, "end_s": 12.5}],
        }

    entries = [
        ("manifest.json", json_bytes(manifest)),
        ("video.mp4", VIDEO_BYTES),
        ("report.json", json_bytes(report)),
    ]
    if recipe is not None:
        entries.append(("recipe.json", json_bytes(recipe)))
    if review is not None:
        entries.append(("review.json", json_bytes(review)))
    if duplicate_manifest:
        entries.append(("manifest.json", json_bytes(manifest)))
    if extra_entries:
        entries.extend(extra_entries)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, contents in entries:
            archive.writestr(name, contents)
    return buffer.getvalue()


class VideoPackagesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.raw_dir = self.root / "raw"
        self.export_dir = self.root / "export"
        self.tasks_dir = self.root / "tasks"
        for directory in (self.raw_dir, self.export_dir, self.tasks_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.patches = [
            patch.object(frontend, "_raw_dir", return_value=self.raw_dir),
            patch.object(frontend, "_export_dir", return_value=self.export_dir),
            patch.object(frontend, "_tasks_dir", return_value=self.tasks_dir),
        ]
        for mocked in self.patches:
            mocked.start()

        self.client = TestClient(create_app())

    def tearDown(self):
        self.client.close()
        for mocked in reversed(self.patches):
            mocked.stop()
        self.temp_dir.cleanup()

    def seed_video(self, video_id=VIDEO_ID, title="RoundTrip", extension=".mp4"):
        filename = f"{video_id}_{title}{extension}"
        stem = Path(filename).stem
        (self.raw_dir / filename).write_bytes(VIDEO_BYTES)
        report = {
            "video": {"file": filename, "duration_s": 12.5},
            "shots": [{"start_s": 0.0, "end_s": 12.5}],
        }
        (self.export_dir / f"{stem}_report.json").write_bytes(json_bytes(report))
        return filename, report

    def post_package(self, contents, filename="test.vfapack"):
        return self.client.post(
            "/api/v1/import",
            files={"file": (filename, contents, "application/octet-stream")},
        )

    def test_delete_removes_video_exports_and_task_files(self):
        filename, _ = self.seed_video()
        sibling = f"{VIDEO_ID}_alternate.mov"
        (self.raw_dir / sibling).write_bytes(b"another synthetic video")
        (self.export_dir / f"{Path(sibling).stem}_report.json").write_text(
            "{}", encoding="utf-8"
        )
        for name in (
            f"{VIDEO_ID}_recipe.json",
            f"{VIDEO_ID}_review.json",
            f"{VIDEO_ID}_review_checklist.md",
            f"{VIDEO_ID}_extra_report.json",
        ):
            (self.export_dir / name).write_text("{}", encoding="utf-8")

        task_id = "task_123"
        (self.tasks_dir / f"{task_id}.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "video_id": VIDEO_ID,
                    "video_stem": Path(filename).stem,
                    "status": "成功",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (self.tasks_dir / f"{task_id}.log").write_text("done", encoding="utf-8")

        response = self.client.delete(f"/api/v1/videos/{VIDEO_ID}")

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["video_id"], VIDEO_ID)
        self.assertGreaterEqual(body["deleted_count"], 9)
        self.assertFalse(body.get("errors"))
        self.assertFalse((self.raw_dir / filename).exists())
        self.assertFalse((self.raw_dir / sibling).exists())
        self.assertFalse((self.export_dir / f"{Path(filename).stem}_report.json").exists())
        self.assertFalse((self.export_dir / f"{Path(sibling).stem}_report.json").exists())
        self.assertFalse((self.export_dir / f"{VIDEO_ID}_recipe.json").exists())
        self.assertFalse((self.export_dir / f"{VIDEO_ID}_review.json").exists())
        self.assertFalse((self.export_dir / f"{VIDEO_ID}_review_checklist.md").exists())
        # A prefix-matched report whose stem is not established as this
        # video's (no raw file, no task record) is left in place rather
        # than risk deleting another video's report.
        self.assertTrue((self.export_dir / f"{VIDEO_ID}_extra_report.json").exists())
        self.assertFalse((self.tasks_dir / f"{task_id}.json").exists())
        self.assertFalse((self.tasks_dir / f"{task_id}.log").exists())

        listing = self.client.get("/api/v1/videos")
        self.assertEqual(listing.status_code, 200, listing.text)
        self.assertNotIn(VIDEO_ID, listing.text)

    def test_delete_nonexistent_video_returns_404(self):
        response = self.client.delete("/api/v1/videos/1234567890")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "未找到该视频")

    def test_delete_rejects_invalid_video_ids(self):
        for video_id in ("..%2F..%2Fetc", "%2E%2E%2Fx"):
            with self.subTest(video_id=video_id):
                response = self.client.delete(f"/api/v1/videos/{video_id}")
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()["detail"], "视频编号格式不正确")

    def test_delete_active_task_returns_conflict_without_deleting_files(self):
        filename, _ = self.seed_video()
        task_id = "active_task"
        (self.tasks_dir / f"{task_id}.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "video_id": VIDEO_ID,
                    "video_stem": Path(filename).stem,
                    "status": "处理中",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        response = self.client.delete(f"/api/v1/videos/{VIDEO_ID}")

        self.assertEqual(response.status_code, 409, response.text)
        self.assertTrue((self.raw_dir / filename).exists())
        self.assertTrue((self.export_dir / f"{Path(filename).stem}_report.json").exists())
        self.assertTrue((self.tasks_dir / f"{task_id}.json").exists())

    def test_delete_collects_per_file_unlink_errors(self):
        filename, _ = self.seed_video()
        target = self.raw_dir / filename
        original_unlink = Path.unlink

        def unlink_with_one_failure(path, *args, **kwargs):
            if path == target:
                raise OSError("simulated unlink failure")
            return original_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", new=unlink_with_one_failure):
            response = self.client.delete(f"/api/v1/videos/{VIDEO_ID}")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json().get("errors"))
        self.assertTrue(target.exists())

    def test_delete_keeps_bare_stem_sibling_video(self):
        self.seed_video(video_id="abc", title="T")
        (self.raw_dir / "abc_extra.mp4").write_bytes(VIDEO_BYTES)
        (self.export_dir / "abc_extra_report.json").write_text("{}", encoding="utf-8")
        (self.export_dir / "abc_extra_recipe.json").write_text("{}", encoding="utf-8")

        response = self.client.delete("/api/v1/videos/abc")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse((self.raw_dir / "abc_T.mp4").exists())
        self.assertFalse((self.export_dir / "abc_T_report.json").exists())
        self.assertTrue((self.raw_dir / "abc_extra.mp4").exists())
        self.assertTrue((self.export_dir / "abc_extra_report.json").exists())
        self.assertTrue((self.export_dir / "abc_extra_recipe.json").exists())

    def test_delete_keeps_unestablished_prefix_report(self):
        self.seed_video(video_id="abc", title="T")
        (self.export_dir / "abc_extra_report.json").write_text("{}", encoding="utf-8")

        response = self.client.delete("/api/v1/videos/abc")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse((self.raw_dir / "abc_T.mp4").exists())
        self.assertTrue((self.export_dir / "abc_extra_report.json").exists())

    def test_import_rejects_when_orphan_recipe_exists(self):
        (self.export_dir / f"{VIDEO_ID}_recipe.json").write_text("{}", encoding="utf-8")
        response = self.post_package(package_bytes(recipe={"steps": ["new"]}))
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"], "该视频已存在，未重复导入")
        self.assertEqual(
            (self.export_dir / f"{VIDEO_ID}_recipe.json").read_text(encoding="utf-8"),
            "{}",
        )

    def test_delete_rejects_whitespace_padded_id(self):
        response = self.client.delete("/api/v1/videos/%20abc%20")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], "视频编号格式不正确")

    def test_import_rejects_unknown_extra_entry(self):
        response = self.post_package(
            package_bytes(extra_entries=[("notes.txt", b"note")])
        )
        self.assertEqual(response.status_code, 400, response.text)

    def test_import_rejects_duplicate_video_entries(self):
        response = self.post_package(
            package_bytes(extra_entries=[("video.mov", VIDEO_BYTES)])
        )
        self.assertEqual(response.status_code, 400, response.text)

    def test_import_rejects_manifest_files_mismatch(self):
        manifest = {
            "format": "vfa-package",
            "version": 1,
            "title": "Imported title",
            "duration_s": 12.5,
            "video_id": VIDEO_ID,
            "files": {
                "video": "video.mp4",
                "report": "report.json",
                "recipe": "recipe.json",
                "review": None,
            },
        }
        response = self.post_package(package_bytes(manifest=manifest))
        self.assertEqual(response.status_code, 400, response.text)

    def test_package_download_contains_manifest_and_expected_files(self):
        filename, _ = self.seed_video()
        recipe = {"steps": ["step one"]}
        review = {
            "shots": {"0": {"note": "checked"}},
            "checklist_checked": ["audio"],
            "confirmed": True,
            "confirmed_at": "2024-01-01T00:00:00Z",
        }
        (self.export_dir / f"{VIDEO_ID}_recipe.json").write_bytes(json_bytes(recipe))
        (self.export_dir / f"{VIDEO_ID}_review.json").write_bytes(json_bytes(review))

        response = self.client.get(f"/api/v1/videos/{VIDEO_ID}/package")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("attachment", response.headers.get("content-disposition", ""))
        self.assertIn(f"{VIDEO_ID}.vfapack", response.headers.get("content-disposition", ""))
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = set(archive.namelist())
            self.assertTrue(
                {"manifest.json", f"video{Path(filename).suffix}", "report.json",
                 "recipe.json", "review.json"}.issubset(names)
            )
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["format"], "vfa-package")
            self.assertEqual(manifest["version"], 1)
            self.assertEqual(manifest["video_id"], VIDEO_ID)
            self.assertTrue(manifest["title"])
            self.assertEqual(manifest["duration_s"], 12.5)
            self.assertTrue(manifest["exported_at"])
            self.assertEqual(manifest["files"]["video"], f"video{Path(filename).suffix}")
            self.assertEqual(manifest["files"]["report"], "report.json")
            self.assertEqual(manifest["files"]["recipe"], "recipe.json")
            self.assertEqual(manifest["files"]["review"], "review.json")
            self.assertEqual(archive.read(f"video{Path(filename).suffix}"), VIDEO_BYTES)

    def test_package_without_report_returns_409(self):
        filename = f"{VIDEO_ID}_NoReport.mp4"
        (self.raw_dir / filename).write_bytes(VIDEO_BYTES)
        response = self.client.get(f"/api/v1/videos/{VIDEO_ID}/package")
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(
            response.json()["detail"], "该视频尚无分析报告，无法导出导入包"
        )

    def test_package_without_video_returns_404(self):
        response = self.client.get("/api/v1/videos/1234567890/package")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(response.json()["detail"], "未找到该视频")

    def test_import_round_trip_and_review_confirmation_is_reset(self):
        self.seed_video()
        recipe = {"steps": ["mix", "serve"]}
        review = {
            "shots": {"0": {"note": "preserve this"}},
            "checklist_checked": ["lighting"],
            "confirmed": True,
            "confirmed_at": "2024-01-01T00:00:00Z",
        }
        (self.export_dir / f"{VIDEO_ID}_recipe.json").write_bytes(json_bytes(recipe))
        (self.export_dir / f"{VIDEO_ID}_review.json").write_bytes(json_bytes(review))

        package_response = self.client.get(f"/api/v1/videos/{VIDEO_ID}/package")
        self.assertEqual(package_response.status_code, 200, package_response.text)
        with zipfile.ZipFile(io.BytesIO(package_response.content)) as archive:
            expected_report = json.loads(archive.read("report.json"))

        for directory in (self.raw_dir, self.export_dir, self.tasks_dir):
            for path in directory.iterdir():
                if path.is_file():
                    path.unlink()

        response = self.post_package(package_response.content)

        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["video_id"], VIDEO_ID)
        self.assertEqual(body["title"], "RoundTrip")
        self.assertTrue(body["has_recipe"])
        self.assertTrue(body["review_imported"])
        imported_video = self.raw_dir / body["filename"]
        self.assertTrue(imported_video.exists())
        self.assertEqual(imported_video.read_bytes(), VIDEO_BYTES)

        imported_report_path = self.export_dir / f"{Path(body['filename']).stem}_report.json"
        imported_report = json.loads(imported_report_path.read_text(encoding="utf-8"))
        expected_report["video"]["file"] = body["filename"]
        self.assertEqual(imported_report, expected_report)

        imported_recipe = json.loads(
            (self.export_dir / f"{VIDEO_ID}_recipe.json").read_text(encoding="utf-8")
        )
        self.assertEqual(imported_recipe, recipe)
        imported_review = json.loads(
            (self.export_dir / f"{VIDEO_ID}_review.json").read_text(encoding="utf-8")
        )
        self.assertEqual(imported_review["shots"], review["shots"])
        self.assertEqual(imported_review["checklist_checked"], review["checklist_checked"])
        self.assertFalse(imported_review["confirmed"])
        self.assertIsNone(imported_review["confirmed_at"])

        listing = self.client.get("/api/v1/videos")
        self.assertEqual(listing.status_code, 200, listing.text)
        self.assertIn(VIDEO_ID, listing.text)
        self.assertIn("已分析", listing.text)

    def test_import_duplicate_video_id_returns_409(self):
        (self.raw_dir / f"{VIDEO_ID}_Existing.mp4").write_bytes(b"existing")
        response = self.post_package(package_bytes())
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"], "该视频已存在，未重复导入")

    def test_import_corrupt_zip_returns_400(self):
        response = self.post_package(b"this is not a zip archive")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(
            response.json()["detail"], "导入包损坏或不是有效的 .vfapack 文件"
        )

    def test_import_rejects_unsafe_zip_entry_paths(self):
        for unsafe_name in ("../evil.mp4", "..\\evil", "C:/evil"):
            with self.subTest(unsafe_name=unsafe_name):
                response = self.post_package(
                    package_bytes(extra_entries=[(unsafe_name, b"unsafe")])
                )
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(
                    response.json()["detail"], "导入包包含不安全的文件路径"
                )

    def test_import_rejects_duplicate_manifest_entries(self):
        response = self.post_package(package_bytes(duplicate_manifest=True))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], "导入包包含重复条目")

    def test_import_rejects_excessive_uncompressed_size(self):
        contents = package_bytes()
        with patch.object(
            frontend, "_MAX_PACKAGE_UNCOMPRESSED_BYTES", 1, create=True
        ):
            response = self.post_package(contents)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], "导入包解压后体积过大")

    def test_import_rejects_wrong_filename_extension(self):
        response = self.post_package(package_bytes(), filename="x.zip")
        self.assertEqual(response.status_code, 415, response.text)

    def test_import_rejects_upload_over_configured_limit(self):
        with patch.object(frontend, "_max_upload_mb", return_value=0):
            response = self.post_package(package_bytes())
        self.assertEqual(response.status_code, 413, response.text)

    def test_import_rejects_unsupported_manifest_version(self):
        manifest = {
            "format": "vfa-package",
            "version": 2,
            "title": "Imported title",
            "video_id": VIDEO_ID,
        }
        response = self.post_package(package_bytes(manifest=manifest))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], "导入包版本不受支持")

    def test_import_rejects_missing_report(self):
        contents = package_bytes()
        source = io.BytesIO(contents)
        rebuilt = io.BytesIO()
        with zipfile.ZipFile(source, "r") as original:
            with zipfile.ZipFile(rebuilt, "w") as archive:
                for info in original.infolist():
                    if info.filename != "report.json":
                        archive.writestr(info.filename, original.read(info.filename))

        response = self.post_package(rebuilt.getvalue())
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], "导入包缺少有效的分析报告")

    def test_import_rejects_invalid_review_structure(self):
        invalid_review = {
            "shots": [],
            "checklist_checked": ["audio"],
            "confirmed": True,
            "confirmed_at": "2024-01-01T00:00:00Z",
        }
        response = self.post_package(package_bytes(review=invalid_review))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(response.json()["detail"], "导入包中的复核文件格式不正确")

    def test_import_rolls_back_files_if_a_move_fails(self):
        contents = package_bytes(
            recipe={"steps": ["one"]},
            review={
                "shots": {},
                "checklist_checked": [],
                "confirmed": False,
                "confirmed_at": None,
            },
        )
        import os

        original_replace = os.replace
        calls = {"count": 0}

        def fail_on_second_replace(source, destination):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("simulated move failure")
            return original_replace(source, destination)

        with patch.object(frontend.os, "replace", new=fail_on_second_replace):
            response = self.post_package(contents)

        self.assertNotEqual(response.status_code, 200, response.text)
        self.assertEqual(calls["count"], 2)
        self.assertEqual(list(self.raw_dir.iterdir()), [])
        self.assertEqual(list(self.export_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
