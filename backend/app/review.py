"""Video review API endpoints and supporting file helpers."""

import html
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

TECHNIQUES = ["首三秒钩子", "动作衔接", "节奏踩点剪辑", "快切蒙太奇", "常规剪辑", "情绪递进剪辑"]
CAMERA_ANGLES = ["平视", "俯视", "仰视", "特写", "全景"]
CAMERA_MOVEMENTS = ["静止", "推近", "拉远", "横移", "横摇", "俯仰", "竖摇", "跟拍", "甩镜", "环绕"]

_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")


class ShotEdit(BaseModel):
    """允许修改的镜头复核字段。"""

    technique: str | None = None
    camera_angle: str | None = None
    camera_movement: str | None = None
    content: str | None = None
    sound_effect: str | None = None
    sticker: str | None = None
    filter: str | None = None


class ChecklistUpdate(BaseModel):
    """发布前检查清单的勾选状态（勾选项下标列表）。"""

    checked: list[int] = []


SCHEMA_VERSION = 1


def derive_human_review_required(
    report: dict[str, Any], review_overlay: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """从报告真实信号派生 human_review_required 清单（需求 §3.3/§6）。

    只使用报告已有数据与复核记录，不编造任何项。旧版报告文件本身没有该
    字段时，由复核 API 在读取时派生（报告原文件不动）。
    与 analyzer.py 中的同名函数逻辑一致，两处修改时须同步。
    """
    items: list[dict[str, Any]] = []
    shots = report.get("shots") or []
    overlay_shots = (review_overlay or {}).get("shots") or {}
    if not isinstance(overlay_shots, dict):
        overlay_shots = {}

    model_status = (report.get("model_analysis") or {}).get("status")
    if model_status in ("skipped", "error", "failed") or not model_status:
        items.append({
            "type": "model_analysis_incomplete",
            "shot_index": None,
            "reason": (
                f"模型分析未完成（状态：{model_status or '未知'}），"
                "镜头语义（分镜手法、视角、内容描述）需人工复核"
            ),
            "severity": "high",
        })

    sfx_missing = 0
    sticker_missing = 0
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        idx = shot.get("index")
        dur = shot.get("duration_s") or 0
        conf = shot.get("movement_confidence")
        beat_aligned = shot.get("beat_aligned")
        beat_err = shot.get("nearest_beat_error_ms")
        ocr = (shot.get("ocr_text") or "").strip()

        if isinstance(conf, (int, float)) and conf < 0.1:
            items.append({
                "type": "low_movement_confidence",
                "shot_index": idx,
                "reason": (
                    f"镜头{idx}运镜置信度过低（{conf:.4f} < 0.1），"
                    f"需人工确认运镜类型（当前：{shot.get('camera_movement')}）"
                ),
                "severity": "medium",
            })

        if (
            beat_aligned is False
            and isinstance(beat_err, (int, float))
            and beat_err > 150
        ):
            if idx == 1:
                items.append({
                    "type": "opening_shot_no_preceding_beat",
                    "shot_index": idx,
                    "reason": (
                        f"首镜头无前置节拍参考（最近节拍偏差 {beat_err} 毫秒），"
                        "需人工确认开场卡点"
                    ),
                    "severity": "low",
                })
            elif isinstance(dur, (int, float)) and dur < 0.1:
                items.append({
                    "type": "tail_sliver_shot",
                    "shot_index": idx,
                    "reason": (
                        f"镜头{idx}为极短碎片（{dur:.3f} 秒 < 0.1 秒），"
                        "疑似片尾残帧，需确认是否合并处理"
                    ),
                    "severity": "low",
                })
            else:
                items.append({
                    "type": "beat_misalignment",
                    "shot_index": idx,
                    "reason": (
                        f"镜头{idx}切点未对齐节拍（偏差 {beat_err} 毫秒 > 150 毫秒），"
                        "需确认是否为叙事性非卡点切镜"
                    ),
                    "severity": "medium",
                })

        if ocr and not re.search(r"[一-鿿A-Za-z0-9]", ocr):
            items.append({
                "type": "junk_ocr",
                "shot_index": idx,
                "reason": (
                    f"镜头{idx} OCR 识别结果仅含符号（{ocr}），"
                    "疑似噪点误检，需人工校验画面文字"
                ),
                "severity": "low",
            })

        shot_overlay = overlay_shots.get(str(idx)) or {}
        if not isinstance(shot_overlay, dict):
            shot_overlay = {}
        if not (shot_overlay.get("sound_effect") or "").strip():
            sfx_missing += 1
        if not (shot_overlay.get("sticker") or "").strip() or not (
            shot_overlay.get("filter") or ""
        ).strip():
            sticker_missing += 1

    if shots and sfx_missing > 0:
        items.append({
            "type": "missing_sound_effect_annotation",
            "shot_index": None,
            "reason": f"共 {sfx_missing}/{len(shots)} 个镜头缺少音效人工标注",
            "severity": "medium",
        })
    if shots and sticker_missing > 0:
        items.append({
            "type": "missing_sticker_filter_annotation",
            "shot_index": None,
            "reason": f"共 {sticker_missing}/{len(shots)} 个镜头缺少贴纸或滤镜人工标注",
            "severity": "low",
        })
    if not (review_overlay or {}).get("conversion_nodes"):
        items.append({
            "type": "missing_conversion_nodes",
            "shot_index": None,
            "reason": (
                "缺少转化节点标注（行动号召时间点、信任元素、转化节点清单），"
                "自动分析无法提取，需人工补充"
            ),
            "severity": "high",
        })
    return items


def build_viral_conversion_section(
    report: dict[str, Any], review_overlay: dict[str, Any] | None = None
) -> dict[str, Any]:
    """构建流量与转化分析节（需求 §3.3/§6），仅使用报告已有数据。

    hook_score 计算方法（权重固定，见 breakdown）：
    0.35×前3秒镜头密度 + 0.20×切镜节奏 + 0.20×前3秒踩点率
    + 0.15×首镜运镜 + 0.10×首镜文字。
    转化节点数据报告中不存在且自动分析无法提取时，状态为
    pending_human_review，不编造 CTA 时间点、信任元素或转化节点。
    与 analyzer.py 中的同名函数逻辑一致，两处修改时须同步。
    """
    shots = [s for s in (report.get("shots") or []) if isinstance(s, dict)]
    beats_s = report.get("beats_s") or []
    hook = report.get("hook") or {}
    traffic = report.get("traffic_analysis") or {}

    first_3s_count = hook.get("first_3s_shot_count") or 0
    s_density = min(first_3s_count / 4.0, 1.0)
    cpm = traffic.get("cuts_per_minute") or 0.0
    s_pace = min(cpm / 60.0, 1.0)
    early = [
        s for s in shots
        if (s.get("start_s") or 0) < 3.0 and s.get("index") != 1
    ]
    s_beat = (
        sum(1 for s in early if s.get("beat_aligned")) / len(early)
        if early else 0.0
    )
    shot1 = shots[0] if shots else {}
    move1 = hook.get("first_shot_movement") or shot1.get("camera_movement") or ""
    conf1 = shot1.get("movement_confidence")
    if move1 and move1 != "静止":
        s_move = 1.0 if isinstance(conf1, (int, float)) and conf1 >= 0.1 else 0.5
    else:
        s_move = 0.0
    ocr1 = (hook.get("first_shot_ocr") or shot1.get("ocr_text") or "").strip()
    s_ocr = 1.0 if re.search(r"[一-鿿A-Za-z0-9]", ocr1) else 0.0
    hook_score = round(
        0.35 * s_density + 0.20 * s_pace + 0.20 * s_beat
        + 0.15 * s_move + 0.10 * s_ocr,
        4,
    )

    shot_points = []
    for shot in shots:
        start = shot.get("start_s") or 0
        end = shot.get("end_s") or start
        dur = max(shot.get("duration_s") or 0.001, 0.001)
        shot_points.append({
            "shot_index": shot.get("index"),
            "start_s": start,
            "end_s": end,
            "duration_s": shot.get("duration_s"),
            "instant_cuts_per_min": round(60.0 / dur, 2),
            "mean_flow_magnitude": shot.get("mean_flow_magnitude"),
            "beat_aligned": shot.get("beat_aligned"),
            "nearest_beat_error_ms": shot.get("nearest_beat_error_ms"),
            "beats_in_shot": sum(1 for b in beats_s if start <= b < end),
        })

    selling_points = [
        {
            "shot_index": sp.get("shot_index"),
            "start_s": sp.get("start_s"),
            "reason": sp.get("reason"),
        }
        for sp in (report.get("selling_points") or [])
        if isinstance(sp, dict)
    ]

    manual_nodes = (review_overlay or {}).get("conversion_nodes")
    if manual_nodes:
        conversion_nodes = {
            "status": "confirmed",
            "reason": None,
            "items": manual_nodes,
        }
    else:
        conversion_nodes = {
            "status": "pending_human_review",
            "reason": (
                "报告未包含转化节点数据：行动号召时间点、信任元素、"
                "转化节点清单需人工标注；自动分析不提取语音话术，不编造数据"
            ),
            "items": [],
        }

    return {
        "hook_score": hook_score,
        "hook_score_breakdown": {
            "density_score": round(s_density, 4),
            "pace_score": round(s_pace, 4),
            "early_beat_alignment_score": round(s_beat, 4),
            "first_shot_movement_score": round(s_move, 4),
            "first_shot_ocr_score": round(s_ocr, 4),
        },
        "hook_score_formula": (
            "0.35×前3秒镜头密度 + 0.20×切镜节奏 + 0.20×前3秒踩点率 "
            "+ 0.15×首镜运镜 + 0.10×首镜文字；仅使用报告已有数据"
        ),
        "traffic_analysis": {
            "mean_shot_duration_s": traffic.get("mean_shot_duration_s"),
            "cuts_per_minute": traffic.get("cuts_per_minute"),
            "hook_assessment": traffic.get("hook_assessment"),
        },
        "rhythm_curve": {
            "tempo_bpm": report.get("tempo_bpm"),
            "beat_count": report.get("beat_count"),
            "beats_s": beats_s,
            "mean_shot_duration_s": traffic.get("mean_shot_duration_s"),
            "cuts_per_minute": cpm,
            "shot_points": shot_points,
        },
        "selling_points": selling_points,
        "conversion_nodes": conversion_nodes,
    }


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _export_dir() -> Path:
    return _project_root() / "data" / "export"


def _valid_video_id(video_id: str) -> bool:
    return bool(_VIDEO_ID_PATTERN.fullmatch(video_id))


def _find_report(video_id: str) -> Path | None:
    if not _valid_video_id(video_id):
        return None
    matches = sorted(
        path
        for path in _export_dir().glob(f"{video_id}_*_report.json")
        if path.name.startswith(f"{video_id}_")
    )
    return matches[0] if matches else None


def _find_recipe(video_id: str) -> Path | None:
    if not _valid_video_id(video_id):
        return None
    path = _export_dir() / f"{video_id}_recipe.json"
    return path if path.is_file() else None


def _find_video(video_id: str) -> Path | None:
    if not _valid_video_id(video_id):
        return None
    raw_dir = _project_root() / "data" / "raw"
    matches = sorted(
        path
        for path in raw_dir.glob(f"{video_id}_*.mp4")
        if path.name.startswith(f"{video_id}_")
    )
    return matches[0] if matches else None


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        logger.exception("Failed to read JSON data")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试") from None


def _review_path(video_id: str) -> Path:
    return _export_dir() / f"{video_id}_review.json"


def _load_review(video_id: str) -> dict[str, Any]:
    path = _review_path(video_id)
    if not path.exists():
        return {
            "shots": {},
            "checklist_checked": [],
            "confirmed": False,
            "confirmed_at": None,
        }

    data = _load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("shots", {}), dict):
        logger.error("Review overlay has an invalid structure")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试")

    data.setdefault("shots", {})
    data.setdefault("checklist_checked", [])
    if not isinstance(data.get("checklist_checked"), list):
        data["checklist_checked"] = []
    data.setdefault("confirmed", False)
    data.setdefault("confirmed_at", None)
    return data


def _save_review(video_id: str, data: dict[str, Any]) -> None:
    path = _review_path(video_id)
    temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError):
        logger.exception("Failed to save review overlay")
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Failed to remove temporary review overlay")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试") from None


def _video_title(report: dict[str, Any]) -> str:
    video = report.get("video") or {}
    filename = video.get("file") or ""
    return os.path.splitext(str(filename))[0]


def _merge_shots(
    report: dict[str, Any],
    recipe: dict[str, Any],
    review: dict[str, Any],
    video_id: str,
) -> list[dict[str, Any]]:
    model_analysis = report.get("model_analysis") or {}
    model_shots = model_analysis.get("shots") or {}
    recipe_shots = recipe.get("shots") or []
    transitions = recipe.get("transitions") or []
    recipe_by_index = {
        shot.get("shot_index"): shot
        for shot in recipe_shots
        if isinstance(shot, dict)
    }
    transitions_by_index = {
        transition.get("from_shot"): transition
        for transition in transitions
        if isinstance(transition, dict)
    }
    reviewed_shots = review.get("shots") or []
    if not isinstance(reviewed_shots, dict):
        reviewed_shots = {}

    merged: list[dict[str, Any]] = []
    report_shots = report.get("shots") or []
    for shot in report_shots:
        if not isinstance(shot, dict):
            continue

        index = shot.get("index")
        model_shot = model_shots.get(str(index), {})
        if not isinstance(model_shot, dict):
            model_shot = {}
        recipe_shot = recipe_by_index.get(index, {})
        if not isinstance(recipe_shot, dict):
            recipe_shot = {}

        overlay = reviewed_shots.get(str(index), {})
        if not isinstance(overlay, dict):
            overlay = {}

        transition_data = transitions_by_index.get(index)
        transition = (
            {
                "type": transition_data.get("type"),
                "note": transition_data.get("note"),
            }
            if transition_data is not None
            else None
        )

        merged_shot = {
            "index": index,
            "start_s": shot.get("start_s"),
            "end_s": shot.get("end_s"),
            "duration_s": shot.get("duration_s"),
            "camera_movement": shot.get("camera_movement"),
            "movement_confidence": shot.get("movement_confidence"),
            "camera_angle": model_shot.get(
                "camera_angle", recipe_shot.get("camera_angle")
            ),
            "technique": model_shot.get("technique", recipe_shot.get("technique")),
            "content": model_shot.get("content"),
            "confidence": model_shot.get("confidence"),
            "beat_aligned": shot.get("beat_aligned"),
            "nearest_beat_error_ms": shot.get("nearest_beat_error_ms"),
            "transition": transition,
            "ocr_text": shot.get("ocr_text"),
            "objects": shot.get("objects"),
            "notes": shot.get("notes"),
            "frame_url": f"/api/v1/review/{video_id}/frame/{index}",
            "edited": str(index) in reviewed_shots,
        }
        merged_shot.update(
            {
                key: overlay[key]
                for key in ("technique", "camera_angle", "camera_movement", "content", "sound_effect", "sticker", "filter")
                if key in overlay
            }
        )
        merged.append(merged_shot)

    return merged


def _require_report(video_id: str) -> tuple[Path, dict[str, Any]]:
    report_path = _find_report(video_id)
    if report_path is None:
        raise HTTPException(status_code=404, detail="未找到该视频的分析报告")
    report = _load_json(report_path)
    if not isinstance(report, dict):
        logger.error("Analysis report has an invalid structure")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试")
    return report_path, report


def _load_recipe(video_id: str) -> dict[str, Any]:
    recipe_path = _find_recipe(video_id)
    if recipe_path is None:
        return {}
    recipe = _load_json(recipe_path)
    if not isinstance(recipe, dict):
        logger.error("Recipe has an invalid structure")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试")
    return recipe


def _video_list() -> list[dict[str, Any]]:
    reports = sorted(_export_dir().glob("*_report.json"))
    videos: list[dict[str, Any]] = []
    for report_path in reports:
        filename = report_path.name
        video_id = filename.split("_", 1)[0]
        if not video_id:
            continue
        report = _load_json(report_path)
        if not isinstance(report, dict):
            logger.error("Analysis report has an invalid structure")
            raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试")

        video = report.get("video") or {}
        review = _load_review(video_id)
        videos.append(
            {
                "video_id": video_id,
                "title": _video_title(report),
                "duration_s": video.get("duration_s"),
                "has_recipe": _find_recipe(video_id) is not None,
                "confirmed": bool(review.get("confirmed", False)),
            }
        )
    return sorted(videos, key=lambda item: item["video_id"])


@router.get("/")
def review_index() -> HTMLResponse:
    videos = _video_list()
    if not videos:
        body = "<p>暂无可复核的视频</p>"
    else:
        items = []
        for video in videos:
            video_id = quote(str(video["video_id"]), safe="")
            title = html.escape(str(video.get("title") or video["video_id"]))
            duration = video.get("duration_s")
            duration_text = (
                f"{duration} 秒" if duration is not None else "时长未知"
            )
            items.append(
                f'<li><a href="/review/{video_id}">{title}</a> '
                f"<span>{html.escape(duration_text)}</span></li>"
            )
        body = "<ul>" + "".join(items) + "</ul>"

    return HTMLResponse(
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<title>视频复核</title></head><body><h1>视频复核</h1>"
        f"{body}</body></html>"
    )


@router.get("/api/v1/review")
def list_reviews() -> list[dict[str, Any]]:
    return _video_list()


@router.get("/api/v1/review/{video_id}")
def get_review(video_id: str) -> dict[str, Any]:
    _, report = _require_report(video_id)
    recipe = _load_recipe(video_id)
    review = _load_review(video_id)
    video = report.get("video") or {}
    music = recipe.get("music") or {}

    return {
        # 派生视图按 schema v1（§6）呈现；report_schema_version 为报告文件
        # 自身所带版本，旧版报告为 null（不改写历史，见 human_review_required 说明）。
        "schema_version": SCHEMA_VERSION,
        "report_schema_version": report.get("schema_version"),
        # 旧版报告文件没有 human_review_required / viral_conversion 字段时，
        # 在读取时从报告已有数据派生；新版报告由 analyzer.py 直接写入，
        # 此处派生结果与之保持一致（且能反映复核标注的最新状态）。
        "human_review_required": derive_human_review_required(report, review),
        "viral_conversion": build_viral_conversion_section(report, review),
        "video": {
            "video_id": video_id,
            "title": _video_title(report),
            "duration_s": video.get("duration_s"),
            "fps": video.get("fps"),
            "width": video.get("width"),
            "height": video.get("height"),
            "tempo_bpm": report.get("tempo_bpm"),
            "beat_count": report.get("beat_count"),
        },
        "beats_s": report.get("beats_s") or [],
        "strong_beats_s": music.get("strong_beats_s") or [],
        "shots": _merge_shots(report, recipe, review, video_id),
        "recipe": {
            "focused_recipes": recipe.get("focused_recipes", []),
            "export_spec": recipe.get("export_spec", {}),
            "checklist": recipe.get("checklist", []),
            "shots": recipe.get("shots", []),
        },
        "review": {
            "confirmed": bool(review.get("confirmed", False)),
            "confirmed_at": review.get("confirmed_at"),
            "edited_shot_count": len(review.get("shots", {})),
            "checklist_checked": sorted(
                {
                    index
                    for index in (review.get("checklist_checked") or [])
                    if isinstance(index, int)
                }
            ),
            "checklist_total": len(recipe.get("checklist", [])),
        },
    }


@router.get("/api/v1/review/{video_id}/video")
def stream_video(video_id: str, request: Request) -> StreamingResponse:
    video_path = _find_video(video_id)
    if video_path is None:
        raise HTTPException(status_code=404, detail="未找到该视频文件")

    try:
        file_size = video_path.stat().st_size
    except OSError:
        logger.exception("Failed to inspect video file")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试") from None

    range_header = request.headers.get("range")
    headers = {"Accept-Ranges": "bytes"}
    status_code = 200
    start = 0
    end = max(file_size - 1, 0)

    if range_header is not None:
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
        if not match or (not match.group(1) and not match.group(2)):
            raise HTTPException(
                status_code=416,
                detail="请求的范围无效",
                headers={"Content-Range": f"bytes */{file_size}"},
            )

        start_text, end_text = match.groups()
        if start_text:
            start = int(start_text)
            end = int(end_text) if end_text else file_size - 1
        else:
            suffix_length = int(end_text)
            if suffix_length <= 0:
                raise HTTPException(
                    status_code=416,
                    detail="请求的范围无效",
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
            start = max(file_size - suffix_length, 0)
            end = file_size - 1

        if file_size == 0 or start >= file_size or end < start:
            raise HTTPException(
                status_code=416,
                detail="请求的范围无效",
                headers={"Content-Range": f"bytes */{file_size}"},
            )

        end = min(end, file_size - 1)
        status_code = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

    content_length = max(end - start + 1, 0)
    headers["Content-Length"] = str(content_length)

    try:
        file_handle = video_path.open("rb")
        file_handle.seek(start)
    except OSError:
        logger.exception("Failed to open video file")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试") from None

    def file_chunks():
        remaining = content_length
        try:
            while remaining > 0:
                chunk = file_handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk
        except OSError:
            logger.exception("Failed while streaming video file")
        finally:
            file_handle.close()

    return StreamingResponse(
        file_chunks(),
        status_code=status_code,
        media_type="video/mp4",
        headers=headers,
    )


@router.get("/api/v1/review/{video_id}/frame/{shot_index}")
def get_frame(video_id: str, shot_index: int) -> FileResponse:
    _, report = _require_report(video_id)
    report_shots = report.get("shots") or []
    shot = next(
        (
            item
            for item in report_shots
            if isinstance(item, dict) and item.get("index") == shot_index
        ),
        None,
    )
    if shot is None:
        raise HTTPException(status_code=404, detail="未找到该镜头的关键帧")

    frame_value = shot.get("frame")
    if not frame_value:
        raise HTTPException(status_code=404, detail="未找到该镜头的关键帧")

    root = _project_root().resolve()
    frame_path = (root / str(frame_value)).resolve()
    try:
        frame_path.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=404, detail="未找到该镜头的关键帧") from None

    try:
        if not frame_path.is_file():
            raise HTTPException(status_code=404, detail="未找到该镜头的关键帧")
    except OSError:
        logger.exception("Failed to inspect keyframe")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试") from None

    return FileResponse(frame_path, media_type="image/jpeg")


@router.post("/api/v1/review/{video_id}/shots/{shot_index}")
def edit_shot(video_id: str, shot_index: int, body: ShotEdit) -> dict[str, Any]:
    _, report = _require_report(video_id)
    recipe = _load_recipe(video_id)
    review = _load_review(video_id)
    merged_shots = _merge_shots(report, recipe, review, video_id)
    current_shot = next(
        (shot for shot in merged_shots if shot.get("index") == shot_index),
        None,
    )
    if current_shot is None:
        raise HTTPException(status_code=404, detail="未找到该镜头")

    provided_fields = body.model_fields_set
    if not provided_fields:
        raise HTTPException(
            status_code=400,
            detail="请至少提供一个要修改的字段",
        )

    vocabularies = {
        "technique": (TECHNIQUES, "剪辑技法"),
        "camera_angle": (CAMERA_ANGLES, "镜头角度"),
        "camera_movement": (CAMERA_MOVEMENTS, "镜头运动"),
    }
    changes: dict[str, str] = {}
    for field in ("technique", "camera_angle", "camera_movement"):
        if field not in provided_fields:
            continue
        value = getattr(body, field)
        allowed_values, field_label = vocabularies[field]
        if value is None or value == "":
            raise HTTPException(
                status_code=400,
                detail=f"{field_label}无效，请选择有效值",
            )
        if value not in allowed_values and value != current_shot.get(field):
            allowed_text = "、".join(allowed_values)
            raise HTTPException(
                status_code=400,
                detail=f"{field_label}无效，可选值：{allowed_text}",
            )
        changes[field] = value

    if "content" in provided_fields:
        content = body.content
        if content is None:
            raise HTTPException(status_code=400, detail="内容描述无效")
        if len(content) > 2000:
            raise HTTPException(status_code=400, detail="内容描述过长，请控制在 2000 字以内")
        changes["content"] = content

    if "sound_effect" in provided_fields:
        sound_effect = body.sound_effect
        if sound_effect is None:
            raise HTTPException(status_code=400, detail="音效标注无效")
        if len(sound_effect) > 500:
            raise HTTPException(status_code=400, detail="音效标注过长，请控制在 500 字以内")
        changes["sound_effect"] = sound_effect

    if "sticker" in provided_fields:
        sticker = body.sticker
        if sticker is None:
            raise HTTPException(status_code=400, detail="贴纸标注无效")
        if len(sticker) > 500:
            raise HTTPException(status_code=400, detail="贴纸标注过长，请控制在 500 字以内")
        changes["sticker"] = sticker

    if "filter" in provided_fields:
        filter_value = body.filter
        if filter_value is None:
            raise HTTPException(status_code=400, detail="滤镜标注无效")
        if len(filter_value) > 500:
            raise HTTPException(status_code=400, detail="滤镜标注过长，请控制在 500 字以内")
        changes["filter"] = filter_value

    overlays = review.setdefault("shots", {})
    shot_overlay = overlays.setdefault(str(shot_index), {})
    shot_overlay.update(changes)
    shot_overlay["updated_at"] = datetime.now(timezone.utc).isoformat()

    if review.get("confirmed"):
        review["confirmed"] = False
        review["confirmed_at"] = None

    _save_review(video_id, review)
    updated_shots = _merge_shots(report, recipe, review, video_id)
    return next(shot for shot in updated_shots if shot.get("index") == shot_index)


@router.post("/api/v1/review/{video_id}/checklist")
def update_checklist(video_id: str, body: ChecklistUpdate) -> dict[str, Any]:
    """保存发布前检查清单的勾选状态。"""
    _require_report(video_id)
    recipe = _load_recipe(video_id)
    checklist = recipe.get("checklist") or []
    total = len(checklist)
    checked = sorted({index for index in body.checked if isinstance(index, int)})
    if any(index < 0 or index >= total for index in checked):
        raise HTTPException(status_code=400, detail="检查清单勾选无效")
    review = _load_review(video_id)
    review["checklist_checked"] = checked
    if review.get("confirmed"):
        review["confirmed"] = False
        review["confirmed_at"] = None
    _save_review(video_id, review)
    return {"checked": checked, "total": total}


def _file_info(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {"exists": False}
    return {
        "exists": True,
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def _latest_analysis_log() -> dict[str, Any]:
    """Return the tail of the newest analyzer log (task status / error log view)."""
    candidates = sorted(
        _project_root().glob("analyzer*.log"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return {"name": None, "lines": []}
    latest = candidates[0]
    try:
        lines = latest.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        logger.exception("Failed to read analysis log")
        return {"name": latest.name, "lines": []}
    return {"name": latest.name, "lines": lines[-30:]}


@router.get("/api/v1/review/{video_id}/task-status")
def get_task_status(video_id: str) -> dict[str, Any]:
    """任务状态与错误日志：报告/配方文件状态、复核进度、最近分析日志。"""
    report_path, _ = _require_report(video_id)
    recipe_path = _find_recipe(video_id)
    recipe = _load_recipe(video_id)
    review = _load_review(video_id)
    checklist = recipe.get("checklist") or []
    focused = recipe.get("focused_recipes") or []
    return {
        "report": _file_info(report_path),
        "recipe": {
            **_file_info(recipe_path),
            "focused_verified": bool(focused)
            and all(item.get("verified") is True for item in focused if isinstance(item, dict)),
        }
        if recipe_path is not None
        else {"exists": False},
        "review": {
            "edited_shot_count": len(review.get("shots", {})),
            "checklist_checked": len(
                {index for index in (review.get("checklist_checked") or []) if isinstance(index, int)}
            ),
            "checklist_total": len(checklist),
            "confirmed": bool(review.get("confirmed", False)),
            "confirmed_at": review.get("confirmed_at"),
        },
        "log": _latest_analysis_log(),
    }


@router.post("/api/v1/review/{video_id}/confirm")
def confirm_review(video_id: str) -> dict[str, Any]:
    _require_report(video_id)
    recipe = _load_recipe(video_id)
    review = _load_review(video_id)
    checklist = recipe.get("checklist") or []
    checked = {
        index for index in (review.get("checklist_checked") or []) if isinstance(index, int)
    }
    if checklist and len(checked) < len(checklist):
        raise HTTPException(
            status_code=400,
            detail=f"请先完成发布前检查清单（已完成 {len(checked)}/{len(checklist)} 项）",
        )
    confirmed_at = datetime.now(timezone.utc).isoformat()
    review["confirmed"] = True
    review["confirmed_at"] = confirmed_at
    _save_review(video_id, review)
    return {"confirmed": True, "confirmed_at": confirmed_at}


@router.get("/review/{video_id}")
def review_page(video_id: str) -> FileResponse:
    page_path = Path(__file__).resolve().parent / "static" / "review.html"
    try:
        if not page_path.is_file():
            raise HTTPException(status_code=404, detail="未找到复核页面")
    except OSError:
        logger.exception("Failed to inspect review page")
        raise HTTPException(status_code=500, detail="读取数据失败，请稍后重试") from None
    return FileResponse(page_path, media_type="text/html; charset=utf-8")
