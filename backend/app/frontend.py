from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .admin import analyzer_env
from .config import get_settings

router = APIRouter()

_TASK_LOCK = threading.Lock()
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_STEM_RE = re.compile(r"[^\w\u4e00-\u9fff-]+")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _raw_dir() -> Path:
    p = _project_root() / "data" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _export_dir() -> Path:
    p = _project_root() / "data" / "export"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _tasks_dir() -> Path:
    p = _project_root() / "data" / "tasks"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _static_dir() -> Path:
    return Path(__file__).resolve().parent / "static"


def _video_id_of(stem: str) -> str:
    return stem.split("_", 1)[0]


def _title_of(stem: str) -> str:
    parts = stem.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit() and parts[1].strip():
        return parts[1].strip()
    return stem


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _allowed_extensions() -> tuple[str, ...]:
    s = get_settings()
    exts = getattr(s, "allowed_video_extensions", (".mp4", ".mov", ".mkv", ".webm"))
    return tuple(str(e).lower() if str(e).startswith(".") else f".{str(e).lower()}" for e in exts)


def _max_upload_mb() -> int:
    s = get_settings()
    return int(getattr(s, "max_upload_size_mb", 2048))


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    content = json.dumps(data, ensure_ascii=False, indent=2)
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _task_json_path(task_id: str) -> Path:
    return _tasks_dir() / f"{task_id}.json"


def _task_log_path(task_id: str) -> Path:
    return _tasks_dir() / f"{task_id}.log"


def _read_task(task_id: str) -> dict[str, Any] | None:
    if not _TASK_ID_RE.match(task_id):
        return None
    p = _task_json_path(task_id)
    if not p.exists():
        return None
    with _TASK_LOCK:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None


def _update_task(task_id: str, **updates: Any) -> dict[str, Any] | None:
    p = _task_json_path(task_id)
    with _TASK_LOCK:
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        data.update(updates)
        _atomic_write_json(p, data)
        return data


def _list_all_tasks() -> list[dict[str, Any]]:
    tasks_dir = _tasks_dir()
    items: list[dict[str, Any]] = []
    with _TASK_LOCK:
        files = sorted(tasks_dir.glob("*.json"))
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "task_id" in data:
                    items.append(data)
            except Exception:
                continue
    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return items


def _active_task_for_stem(stem: str) -> dict[str, Any] | None:
    vid = _video_id_of(stem)
    for t in _list_all_tasks():
        if t.get("status") in ("排队中", "处理中"):
            if t.get("video_stem") == stem or t.get("video_id") == vid:
                return t
    return None


_STAGE_MARKERS = {
    "FFmpeg预处理": ("FFmpeg预处理", 10),
    "镜头切分": ("镜头切分", 25),
    "音频节拍提取": ("音频节拍提取", 45),
    "光流运镜分析": ("光流运镜分析", 60),
    "OCR字幕识别": ("OCR字幕识别", 75),
    "AI语义分析": ("AI语义分析", 85),
    "生成报告": ("生成报告", 95),
}


def _parse_stage_from_line(line: str) -> tuple[str, int] | None:
    # Primary source: explicit [STAGE] milestones printed by analyzer.py at
    # real pipeline milestones (never a timer). Percentages follow the actual
    # pipeline order: beats feed the per-shot loop, so 音频节拍提取 (45)
    # precedes 光流运镜分析 (60).
    if line.startswith("[STAGE]"):
        name = line[len("[STAGE]"):].strip()
        return _STAGE_MARKERS.get(name)
    # Legacy fallback: keyword matching on older analyzer output.
    low = line.lower()
    if "report.json" in low or "报告" in line:
        return ("生成报告", 95)
    if "模型分析" in line:
        return ("AI语义分析", 85)
    if "ocr" in low or "字幕" in line:
        return ("OCR字幕识别", 75)
    if "光流" in line or "flow" in low:
        return ("光流运镜分析", 60)
    if "librosa" in low or "节拍" in line or "beat" in low:
        return ("音频节拍提取", 45)
    if "scene" in low or "镜头切分" in line:
        return ("镜头切分", 25)
    if "ffmpeg" in low or "归一化" in line:
        return ("FFmpeg预处理", 10)
    return None


def _read_log_lines(log_file: Path) -> list[str]:
    if not log_file.exists():
        return []
    try:
        text = log_file.read_text(encoding="utf-8", errors="replace")
        return text.splitlines()
    except Exception:
        return []



def _analyzer_python() -> str:
    """Pick a Python that can actually run analyzer.py (needs cv2/librosa).

    The uvicorn venv (.venv) only has FastAPI deps; the analysis stack
    (opencv/librosa) lives in the system python3. Probe candidates in order.
    """
    candidates = []
    env_py = os.environ.get("ANALYZER_PYTHON")
    if env_py:
        candidates.append(env_py)
    candidates.append(sys.executable)
    candidates.append("/usr/bin/python3")
    which_py = shutil.which("python3")
    if which_py:
        candidates.append(which_py)
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            probe = subprocess.run(
                [candidate, "-c", "import cv2, librosa, numpy"],
                capture_output=True,
                timeout=30,
            )
            if probe.returncode == 0:
                return candidate
        except Exception:
            continue
    return sys.executable


def _run_analysis_task(task_id: str) -> None:
    task = _read_task(task_id)
    if not task:
        return

    root = _project_root()
    video_stem = str(task.get("video_stem", ""))
    video_rel = str(task.get("video_path", ""))
    video_abs = (root / video_rel).resolve() if video_rel else (_raw_dir() / str(task.get("video_filename", ""))).resolve()
    report_path = _export_dir() / f"{video_stem}_report.json"
    log_file = _task_log_path(task_id)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    _update_task(
        task_id,
        status="处理中",
        current_stage="准备分析",
        progress_pct=5,
        started_at=_now_iso(),
    )

    analyzer_script = root / "analyzer.py"
    if not analyzer_script.exists():
        _update_task(
            task_id,
            status="失败",
            current_stage="分析失败",
            error_msg="未找到分析脚本 analyzer.py",
            finished_at=_now_iso(),
        )
        return

    if not video_abs.exists():
        _update_task(
            task_id,
            status="失败",
            current_stage="分析失败",
            error_msg="视频文件不存在或已被移除",
            finished_at=_now_iso(),
        )
        return

    env = analyzer_env()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    current_pct = 5
    current_stage = "准备分析"

    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            lf.write(f"[{_now_iso()}] 开始分析视频: {video_abs.name}\n")
            lf.flush()
            proc = subprocess.Popen(
                [_analyzer_python(), "-u", str(analyzer_script), str(video_abs)],
                cwd=str(root),
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
            )

            while proc.poll() is None:
                # 0.2 s poll so short real stages (e.g. skipped model step)
                # are still observable in the task record; progress itself
                # only ever comes from analyzer [STAGE] lines, never a timer.
                time.sleep(0.2)
                lines = _read_log_lines(log_file)
                new_stage = current_stage
                new_pct = current_pct
                for ln in lines:
                    parsed = _parse_stage_from_line(ln)
                    if parsed:
                        st, pct = parsed
                        if pct >= new_pct:
                            new_pct = pct
                            new_stage = st
                if new_pct != current_pct or new_stage != current_stage:
                    current_pct = new_pct
                    current_stage = new_stage
                    _update_task(
                        task_id,
                        current_stage=current_stage,
                        progress_pct=current_pct,
                    )

            return_code = proc.returncode
    except Exception as exc:
        _update_task(
            task_id,
            status="失败",
            current_stage="分析失败",
            error_msg=f"启动分析进程异常: {str(exc)[:180]}",
            finished_at=_now_iso(),
        )
        return

    lines = _read_log_lines(log_file)
    full_log = "\n".join(lines)

    # Exact match: only the over-long-video signal counts. A model-analysis
    # error also contains "已跳过" ("模型分析发生异常，已跳过。") and must
    # never be mislabeled as a duration failure.
    if "视频超过 180 秒" in full_log and not report_path.exists():
        _update_task(
            task_id,
            status="失败",
            current_stage="已跳过",
            error_msg="视频超过 180 秒，暂不支持分析",
            finished_at=_now_iso(),
        )
        return

    if return_code == 0 and report_path.exists():
        warnings: list[str] = []
        model_status = "complete"
        if "模型分析：skipped" in full_log or "模型分析: skipped" in full_log:
            model_status = "skipped"
            warnings.append("未配置模型密钥，模型分析已跳过，报告仅含算法分析结果")
        elif "模型分析" in full_log and ("error" in full_log.lower() or "失败" in full_log):
            model_status = "error"
            warnings.append("模型语义分析阶段出现异常，报告主要包含算法分析结果")

        _update_task(
            task_id,
            status="成功",
            current_stage="分析完成",
            progress_pct=100,
            warnings=warnings,
            error_msg=None,
            output_report_path=f"data/export/{report_path.name}",
            model_analysis_status=model_status,
            finished_at=_now_iso(),
        )
    else:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        last_line = non_empty[-1][:200] if non_empty else f"分析进程异常退出 (代码 {return_code})"
        _update_task(
            task_id,
            status="失败",
            current_stage="分析失败",
            error_msg=last_line,
            finished_at=_now_iso(),
        )


def _create_and_start_task(video_file: Path) -> dict[str, Any]:
    task_id = f"tsk_{uuid.uuid4().hex[:8]}"
    stem = video_file.stem
    vid = _video_id_of(stem)
    task_data: dict[str, Any] = {
        "task_id": task_id,
        "video_id": vid,
        "video_stem": stem,
        "video_filename": video_file.name,
        "video_path": f"data/raw/{video_file.name}",
        "status": "排队中",
        "current_stage": "等待开始",
        "progress_pct": 0,
        "warnings": [],
        "error_msg": None,
        "created_at": _now_iso(),
        "started_at": None,
        "finished_at": None,
        "log_path": f"data/tasks/{task_id}.log",
        "output_report_path": None,
        "model_analysis_status": None,
    }
    with _TASK_LOCK:
        _atomic_write_json(_task_json_path(task_id), task_data)

    t = threading.Thread(target=_run_analysis_task, args=(task_id,), daemon=True)
    t.start()
    return task_data


def _sanitize_and_prepare_filename(original_name: str) -> tuple[str, str]:
    p = Path(original_name or "video.mp4")
    ext = p.suffix.lower()
    raw_stem = p.stem.strip()
    clean_stem = _SAFE_STEM_RE.sub("_", raw_stem).strip("_")
    if not clean_stem:
        clean_stem = "video"

    first_part = clean_stem.split("_", 1)[0]
    if not first_part.isdigit():
        ts_ms = int(time.time() * 1000)
        clean_stem = f"{ts_ms}_{clean_stem}"

    candidate = f"{clean_stem}{ext}"
    raw_dir = _raw_dir()
    if (raw_dir / candidate).exists():
        ts_ms = int(time.time() * 1000)
        sub_title = _title_of(clean_stem)
        clean_stem = f"{ts_ms}_{sub_title}"
        candidate = f"{clean_stem}{ext}"

    return candidate, ext


def _find_video_by_id(video_id: str) -> Path | None:
    vid = str(video_id).strip()
    if not vid:
        return None
    allowed = _allowed_extensions()
    raw_dir = _raw_dir()
    for f in sorted(raw_dir.iterdir()):
        if not f.is_file() or f.suffix.lower() not in allowed:
            continue
        if f.stem == vid or f.stem.startswith(f"{vid}_"):
            return f
    return None


@router.get("/", include_in_schema=False)
@router.get("/videos", include_in_schema=False)
def serve_home_page() -> FileResponse:
    index_path = _static_dir() / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="前端首页文件不存在")
    return FileResponse(path=index_path, media_type="text/html; charset=utf-8")


@router.get("/tasks/{task_id}", include_in_schema=False)
def serve_task_page(task_id: str) -> FileResponse:
    if not _TASK_ID_RE.match(task_id):
        raise HTTPException(status_code=400, detail="无效的任务编号格式")
    tasks_html = _static_dir() / "tasks.html"
    if not tasks_html.exists():
        raise HTTPException(status_code=404, detail="任务详情页面文件不存在")
    return FileResponse(path=tasks_html, media_type="text/html; charset=utf-8")


@router.get("/api/v1/config")
def get_frontend_config() -> dict[str, Any]:
    return {
        "max_upload_size_mb": _max_upload_mb(),
        "allowed_video_extensions": list(_allowed_extensions()),
    }


@router.get("/api/v1/videos")
def list_videos() -> dict[str, Any]:
    raw_dir = _raw_dir()
    export_dir = _export_dir()
    allowed = _allowed_extensions()
    all_tasks = _list_all_tasks()

    tasks_by_stem: dict[str, list[dict[str, Any]]] = {}
    tasks_by_vid: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        st = str(t.get("video_stem") or "")
        vd = str(t.get("video_id") or "")
        if st:
            tasks_by_stem.setdefault(st, []).append(t)
        if vd:
            tasks_by_vid.setdefault(vd, []).append(t)

    videos: list[dict[str, Any]] = []
    files = [f for f in raw_dir.iterdir() if f.is_file() and f.suffix.lower() in allowed]
    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    for f in files:
        stem = f.stem
        vid = _video_id_of(stem)
        title = _title_of(stem)
        size_bytes = f.stat().st_size

        report_path = export_dir / f"{stem}_report.json"
        if not report_path.exists():
            alt_matches = sorted(export_dir.glob(f"{vid}*_report.json"))
            if alt_matches:
                report_path = alt_matches[0]

        has_report = report_path.exists()
        duration_s: float | None = None
        if has_report:
            try:
                rep_data = json.loads(report_path.read_text(encoding="utf-8"))
                v_info = rep_data.get("video") or {}
                if v_info.get("duration_s") is not None:
                    duration_s = round(float(v_info["duration_s"]), 2)
            except Exception:
                duration_s = None

        recipe_path = export_dir / f"{vid}_recipe.json"
        has_recipe = recipe_path.exists()

        related_tasks = tasks_by_stem.get(stem) or tasks_by_vid.get(vid) or []
        latest_task = related_tasks[0] if related_tasks else None
        latest_task_id = latest_task.get("task_id") if latest_task else None

        active_task = next(
            (t for t in related_tasks if t.get("status") in ("排队中", "处理中")),
            None,
        )

        if active_task:
            status = "分析中"
            latest_task_id = active_task.get("task_id")
        elif has_report:
            status = "已分析"
        elif latest_task and latest_task.get("status") == "失败":
            status = "失败"
        else:
            status = "未分析"

        videos.append(
            {
                "video_id": vid,
                "title": title,
                "filename": f.name,
                "stem": stem,
                "size_bytes": size_bytes,
                "duration_s": duration_s,
                "status": status,
                "has_report": has_report,
                "has_recipe": has_recipe,
                "latest_task_id": latest_task_id,
                "review_url": f"/review/{vid}",
                "recipe_download_url": f"/api/v1/review/{vid}/recipe/download" if has_recipe else None,
            }
        )

    return {"videos": videos, "total": len(videos)}


@router.get("/api/v1/tasks")
def list_tasks() -> dict[str, Any]:
    tasks = _list_all_tasks()
    return {"tasks": tasks, "total": len(tasks)}


@router.get("/api/v1/tasks/{task_id}")
def get_task_detail(task_id: str) -> dict[str, Any]:
    task = _read_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="未找到对应的分析任务")
    log_file = _task_log_path(task_id)
    lines = _read_log_lines(log_file)
    result = dict(task)
    result["log_tail"] = lines[-50:]
    return result


@router.post("/api/v1/analyze")
async def create_analyze_task(request: Request) -> JSONResponse:
    content_type = (request.headers.get("content-type") or "").lower()
    upload_file: UploadFile | None = None
    video_id: str | None = None

    if "application/json" in content_type:
        try:
            body = await request.json()
            if isinstance(body, dict):
                video_id = str(body.get("video_id") or "").strip() or None
        except Exception:
            raise HTTPException(status_code=400, detail="无效的 JSON 请求格式")
    elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        f_obj = form.get("file")
        if hasattr(f_obj, "filename") and hasattr(f_obj, "read"):
            upload_file = f_obj  # type: ignore[assignment]
        vid_val = form.get("video_id")
        if isinstance(vid_val, str) and vid_val.strip():
            video_id = vid_val.strip()
    else:
        try:
            body = await request.json()
            if isinstance(body, dict) and body.get("video_id"):
                video_id = str(body.get("video_id")).strip()
        except Exception:
            pass

    if upload_file is not None and getattr(upload_file, "filename", None):
        allowed = _allowed_extensions()
        max_mb = _max_upload_mb()
        max_bytes = max_mb * 1024 * 1024

        orig_name = upload_file.filename or ""
        ext = Path(orig_name).suffix.lower()
        if not ext or ext not in allowed:
            raise HTTPException(
                status_code=415,
                detail=f"不支持的视频格式 '{ext or '未知'}'，仅支持: {', '.join(allowed)}",
            )

        safe_name, _ = _sanitize_and_prepare_filename(orig_name)
        dest_path = _raw_dir() / safe_name

        total_bytes = 0
        chunk_size = 1024 * 1024
        try:
            with open(dest_path, "wb") as out_f:
                while True:
                    chunk = await upload_file.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        out_f.close()
                        dest_path.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=413,
                            detail=f"上传文件超过最大限制 ({max_mb} MB)",
                        )
                    out_f.write(chunk)
        except HTTPException:
            dest_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"保存上传文件失败: {exc}")
        finally:
            await upload_file.close()

        if total_bytes == 0:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="上传的视频文件为空")

        existing = _active_task_for_stem(dest_path.stem)
        if existing:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "该视频已有正在进行的分析任务",
                    "task_id": existing["task_id"],
                    "status": existing["status"],
                    "video_id": existing["video_id"],
                },
            )

        task = _create_and_start_task(dest_path)
        return JSONResponse(
            status_code=200,
            content={
                "task_id": task["task_id"],
                "status": task["status"],
                "filename": dest_path.name,
                "size_bytes": total_bytes,
                "video_id": task["video_id"],
            },
        )

    if video_id:
        target_video = _find_video_by_id(video_id)
        if not target_video:
            raise HTTPException(status_code=404, detail=f"未找到编号为 {video_id} 的视频文件")

        existing = _active_task_for_stem(target_video.stem)
        if existing:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "该视频已有正在进行的分析任务",
                    "task_id": existing["task_id"],
                    "status": existing["status"],
                    "video_id": existing["video_id"],
                },
            )

        task = _create_and_start_task(target_video)
        return JSONResponse(
            status_code=200,
            content={
                "task_id": task["task_id"],
                "status": task["status"],
                "filename": target_video.name,
                "size_bytes": target_video.stat().st_size,
                "video_id": task["video_id"],
            },
        )

    raise HTTPException(status_code=400, detail="请上传视频文件或提供有效的 video_id")


@router.get("/api/v1/review/{video_id}/recipe/download")
@router.get("/api/v1/videos/{video_id}/recipe/download")
def download_recipe(video_id: str) -> FileResponse:
    clean_id = _video_id_of(str(video_id).strip())
    if not clean_id or not _TASK_ID_RE.match(clean_id):
        raise HTTPException(status_code=400, detail="无效的视频编号")

    recipe_path = _export_dir() / f"{clean_id}_recipe.json"
    if not recipe_path.exists():
        raise HTTPException(status_code=404, detail="该视频暂无配方可导出")

    filename = f"{clean_id}_recipe.json"
    return FileResponse(
        path=recipe_path,
        media_type="application/json; charset=utf-8",
        filename=filename,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
