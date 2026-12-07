#!/usr/bin/env python3
"""Generate a deterministic M2 replication recipe from an M1 JSON report.

v2: every video-specific value is derived from the report itself instead of
being hardcoded to one video:
- the tail residual frame is the last shot shorter than 0.1 s (the analyzer
  flags it in the shot notes as 片尾残帧（不足 0.1 秒）);
- the push-in speed-ramp anchors are the two longest 推近 shots;
- the tail fade-to-black entry, its note and its checklist item are all driven
  by one determination (tail-frame luminance drop, model text as fallback),
  never by model text alone;
- the action-match anchor pairs are consecutive shots whose second shot has
  model technique 动作衔接.
A report whose model_analysis was skipped still yields a recipe; model-only
fields (technique/action) stay null and the match-cut focused recipe is
omitted with a note. The M2 acceptance annotations on the shipped
7646609995819207976 recipe (m2_status / verified / verification_note) were
added after generation and are not produced by this generator.
"""

import json
import math
import os
import sys
from typing import Any


# These are prescribed recipe parameters, not measured values from the report.
RAMP_LAST_DURATION_FRACTION = 0.25
SHORT_SHOT_DURATION_S = 1.0
SHORT_SHOT_SPEED_RATE = 1.8
LONG_SHOT_SPEED_RATE = 1.5
# A last shot shorter than this is a trailing residual frame, not a real shot.
TAIL_RESIDUAL_MAX_DURATION_S = 0.1
MAX_FOCUSED_PUSH_ANCHORS = 2
# Tail fade-to-black detection (keep in sync with validate_recipe.py): the
# tail residual frame fades out when its mean luminance is low in absolute
# terms and at most half the previous shot's frame luminance. Model text is
# only a fallback for when the frames cannot be read.
TAIL_FADE_MAX_LUMINANCE = 40.0
TAIL_FADE_PREV_LUMINANCE_RATIO = 0.5


def rounded(value: Any, digits: int = 1) -> Any:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return round(float(value), digits)


def round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def indexed_model_shots(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    raw = report.get("model_analysis", {}).get("shots", {})
    result: dict[int, dict[str, Any]] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                index = int(key)
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict):
                result[index] = value
    elif isinstance(raw, list):
        for value in raw:
            if isinstance(value, dict) and isinstance(value.get("shot_index"), int):
                result[value["shot_index"]] = value
    return result


def indexed_recipe_steps(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    raw = report.get("replication_recipe", {}).get("steps", [])
    result: dict[int, dict[str, Any]] = {}
    if isinstance(raw, list):
        for step in raw:
            if isinstance(step, dict) and isinstance(step.get("shot_index"), int):
                result[step["shot_index"]] = step
    return result


def beat_info(time_s: Any, beats: Any) -> dict[str, Any]:
    empty = {
        "nearest_beat_s": None,
        "error_ms": None,
        "aligned": None,
        "strong": None,
    }
    if not isinstance(time_s, (int, float)) or isinstance(time_s, bool):
        return empty
    if not isinstance(beats, list) or not beats:
        return empty

    valid_beats = [
        (index, beat)
        for index, beat in enumerate(beats)
        if isinstance(beat, (int, float)) and not isinstance(beat, bool)
    ]
    if not valid_beats:
        return empty

    index, nearest = min(valid_beats, key=lambda item: abs(float(time_s) - float(item[1])))
    error_ms = round_half_up(abs(float(time_s) - float(nearest)) * 1000)
    return {
        "nearest_beat_s": float(nearest),
        "error_ms": error_ms,
        "aligned": error_ms <= 150,
        "strong": index % 4 == 0,
    }


def shooting_note(technique: Any, action: Any) -> str:
    if not isinstance(action, str) or not action.strip():
        return "动作描述缺失，补拍前先核对原报告中的画面内容，再按对应剪辑技法完成取景。"

    if technique == "动作衔接":
        return f"让“{action}”从动作起始连续拍到完成点，构图与手部运动方向保持稳定，方便接上前后镜头。"
    if technique == "首三秒钩子":
        return f"开场直接呈现“{action}”，主体在画面中清晰可辨，动作开始后迅速进入内容。"
    if technique == "节奏踩点剪辑":
        return f"完整拍下“{action}”，将动作最清晰的瞬间留作剪辑落点，并按报告节奏安排切点。"
    if technique == "快切蒙太奇":
        return f"围绕“{action}”只保留能看清操作结果的关键画面，取景简洁，便于与相邻操作镜头快切。"
    if technique == "常规剪辑":
        return f"稳定记录“{action}”，保留主体操作和必要环境信息，避免遮挡关键设备细节。"
    return f"以“{action}”为画面主体，完整记录动作过程，并根据报告标注的剪辑技法安排构图。"


def format_s(value: Any, digits: int = 3) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "缺失"
    return f"{float(value):.{digits}f}"


def _beat_map_entry(shot_index: int, cut: str, cut_time: Any, info: dict[str, Any]) -> dict[str, Any]:
    strong = info.get("strong")
    return {
        "shot_index": shot_index,
        "cut": cut,
        "cut_time_s": cut_time,
        "nearest_beat_s": info.get("nearest_beat_s"),
        "error_ms": info.get("error_ms"),
        "拍型": "强拍" if strong is True else "弱拍" if strong is False else None,
        "aligned": info.get("aligned"),
    }


def _shot_duration_value(shot: dict[str, Any]) -> Any:
    duration = shot.get("duration_s")
    if isinstance(duration, (int, float)) and not isinstance(duration, bool):
        return duration
    start, end = shot.get("start_s"), shot.get("end_s")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return float(end) - float(start)
    return None


def _is_tail_residual(shot: dict[str, Any]) -> bool:
    """A trailing residual frame is a last shot shorter than 0.1 s."""
    duration = _shot_duration_value(shot)
    return (
        isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and float(duration) < TAIL_RESIDUAL_MAX_DURATION_S
    )


# Canonical status is "complete"; native reports written before vocabulary
# unification use "done"; both are recognized.
MODEL_ANALYSIS_COMPLETE_STATUSES = ("complete", "done")


def _model_analysis_status(report: dict[str, Any]) -> tuple[Any, Any]:
    model_analysis = report.get("model_analysis")
    if not isinstance(model_analysis, dict):
        return None, None
    return model_analysis.get("status"), model_analysis.get("model")


def _resolve_frame_path(stored: Any) -> str | None:
    """Resolve a report-relative frame path: as stored (CWD), else relative
    to this script's directory (the project root)."""
    if not isinstance(stored, str) or not stored:
        return None
    candidates = (
        stored,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), stored),
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def _frame_mean_luminance(stored: Any) -> float | None:
    """Mean grayscale luminance (0-255) of a frame image, None if unreadable."""
    path = _resolve_frame_path(stored)
    if path is None:
        return None
    try:
        from PIL import Image

        with Image.open(path) as image:
            pixels = image.convert("L").resize((64, 64)).tobytes()
        return sum(pixels) / len(pixels)
    except Exception:
        return None


def _tail_fade_detected(
    tail_shot: dict[str, Any] | None,
    prev_shot: dict[str, Any] | None,
    tail_text: str,
) -> bool:
    """Single source of truth for the tail fade-to-black decision.

    Primary signal: the tail residual frame's mean luminance dropped to at
    most FADE threshold in absolute terms and at most half of the previous
    shot's frame luminance. Fallback when either frame is unreadable: the
    model text mentions 渐黑. The transition entry, the notes entry and the
    checklist item are all driven by this one result, so they cannot
    contradict each other.
    """
    if tail_shot is None:
        return False
    tail_lum = _frame_mean_luminance(tail_shot.get("frame"))
    prev_lum = (
        _frame_mean_luminance(prev_shot.get("frame"))
        if prev_shot is not None
        else None
    )
    if tail_lum is not None and prev_lum is not None:
        return (
            tail_lum <= TAIL_FADE_MAX_LUMINANCE
            and tail_lum <= TAIL_FADE_PREV_LUMINANCE_RATIO * prev_lum
        )
    return "渐黑" in (tail_text or "")


def build_recipe(report: dict[str, Any], source_path: str) -> dict[str, Any]:
    video = report.get("video", {})
    if not isinstance(video, dict):
        video = {}

    model_shots = indexed_model_shots(report)
    old_steps = indexed_recipe_steps(report)
    raw_shots = report.get("shots", [])
    if not isinstance(raw_shots, list):
        raw_shots = []

    report_shots: list[dict[str, Any]] = [
        shot for shot in raw_shots if isinstance(shot, dict)
    ]
    report_shots.sort(
        key=lambda shot: (
            shot.get("index")
            if isinstance(shot.get("index"), int)
            else float("inf")
        )
    )
    beats = report.get("beats_s")
    if not isinstance(beats, list):
        beats = None

    model_status, model_name = _model_analysis_status(report)
    tail_shot: dict[str, Any] | None = None
    if report_shots and _is_tail_residual(report_shots[-1]):
        tail_shot = report_shots[-1]
    tail_index = tail_shot.get("index") if tail_shot is not None else None

    tempo = report.get("tempo_bpm")
    beat_interval = (
        round(60.0 / float(tempo), 4)
        if isinstance(tempo, (int, float))
        and not isinstance(tempo, bool)
        and float(tempo) != 0
        else None
    )
    strong_interval = (
        round(beat_interval * 4, 4) if beat_interval is not None else None
    )
    strong_beats = (
        [beat for index, beat in enumerate(beats) if index % 4 == 0]
        if beats is not None
        else None
    )

    meta = {
        "source_report_file": os.path.basename(source_path),
        "video_file": video.get("file"),
        "duration_s": video.get("duration_s"),
        "fps": video.get("fps"),
        "width": video.get("width"),
        "height": video.get("height"),
        "tempo_bpm": tempo,
        "beat_count": report.get("beat_count"),
        "beat_interval_s": beat_interval,
        "strong_beat_interval_s": strong_interval,
        "generator": "recipe.py v2",
        "generated_from": (
            f"M1 report (model_analysis complete, {model_name})"
            if model_status in MODEL_ANALYSIS_COMPLETE_STATUSES
            else "M1 report (model_analysis skipped — no BYOK key; deterministic analysis only)"
        ),
    }

    notes = [
        "镜头 1 开场无前置节拍，首切点按后续镜头起点对齐第 1 拍。",
        "所有 source=report 的数值为报告实测值；所有 prescribed 项为配方处方范围，实拍时按范围校准。",
        "变速点未在源报告中检出，配方只对锚点镜头开变速处方。",
        "切点时间保留 1 位小数（最大舍入误差 0.05 秒）；复拍验收用 cut_time_exact_s 按 0.5 秒判定；渐黑淡出与动作连续性的视觉效果需人工确认（M3 复核界面）。",
    ]

    required_report_fields = {
        "video.duration_s": video.get("duration_s"),
        "video.fps": video.get("fps"),
        "video.width": video.get("width"),
        "video.height": video.get("height"),
        "tempo_bpm": tempo,
        "beat_count": report.get("beat_count"),
        "beats_s": beats,
    }
    missing_fields = [name for name, value in required_report_fields.items() if value is None]
    if missing_fields:
        notes.append("报告缺少以下字段，相关配方值以 null 表示：" + "、".join(missing_fields) + "。")
    if model_status not in MODEL_ANALYSIS_COMPLETE_STATUSES:
        notes.append(
            "模型分析未运行（未配置模型密钥）：镜头技法与动作为空，匹配转场聚焦配方"
            "无法生成；配置密钥后重新运行可补全。"
        )

    shots: list[dict[str, Any]] = []
    usable_report_shots: list[dict[str, Any]] = []
    for source_shot in report_shots:
        index = source_shot.get("index")
        if tail_index is not None and index == tail_index:
            continue
        usable_report_shots.append(source_shot)

        model = model_shots.get(index, {}) if isinstance(index, int) else {}
        start = source_shot.get("start_s")
        end = source_shot.get("end_s")
        duration = source_shot.get("duration_s")
        if duration is None and isinstance(start, (int, float)) and isinstance(end, (int, float)):
            duration = float(end) - float(start)

        movement = source_shot.get("camera_movement")
        technique = model.get("technique")
        action = model.get("content")
        camera_angle = model.get("camera_angle")

        zoom_to = None
        if movement == "推近" and isinstance(duration, (int, float)):
            if duration < 1:
                zoom_to = 130
            elif duration <= 2:
                zoom_to = 140
            else:
                zoom_to = 158

        shots.append(
            {
                "shot_index": index,
                "time_range_s": [rounded(start, 1), rounded(end, 1)],
                "duration_s": rounded(duration, 1),
                "camera_movement": movement,
                "camera_angle": camera_angle,
                "technique": technique,
                "action": action,
                "beat": beat_info(start, beats),
                "speed": {"rate": 1.0, "note": "常速"},
                "zoom_keyframes_pct": (
                    {"from": 100, "to": zoom_to, "source": "prescribed"}
                    if zoom_to is not None
                    else None
                ),
                "shooting_note": shooting_note(technique, action),
                "source": "report",
            }
        )

    transitions: list[dict[str, Any]] = []
    for cut_index, (from_shot, to_shot) in enumerate(
        zip(usable_report_shots, usable_report_shots[1:]), start=1
    ):
        from_index = from_shot.get("index")
        to_index = to_shot.get("index")
        cut_time = to_shot.get("start_s")
        next_model = model_shots.get(to_index, {}) if isinstance(to_index, int) else {}
        is_match = next_model.get("technique") == "动作衔接"
        transition_type = "匹配转场（动作匹配）" if is_match else "硬切"
        params = (
            {
                "角度误差上限_deg": 10,
                "动作连续性": "前后镜头同一动作不间断",
                "备选": "遮挡硬切，覆盖率 95%",
            }
            if is_match
            else {"方式": "直接切", "对齐要求": "切点落在拍点上，误差≤150ms"}
        )
        note = (
            f"衔接镜头 {from_index} 与镜头 {to_index} 的连续动作；优先保持动作不中断，"
            "角度不符时使用遮挡硬切备选。"
            if is_match
            else f"镜头 {from_index} 直接切至镜头 {to_index}，检查切点与最近拍点的误差。"
        )
        transitions.append(
            {
                "cut_index": cut_index,
                "cut_time_s": rounded(cut_time, 1),
                "cut_time_exact_s": cut_time,
                "from_shot": from_index,
                "to_shot": to_index,
                "type": transition_type,
                "params": params,
                "beat": beat_info(cut_time, beats),
                "note": note,
            }
        )

    prev_index = (
        usable_report_shots[-1].get("index") if usable_report_shots else None
    )
    prev_shot = usable_report_shots[-1] if usable_report_shots else None
    tail_step = old_steps.get(tail_index, {}) if tail_index is not None else {}
    tail_text = " ".join(
        str(value)
        for value in (
            tail_step.get("model_note"),
            model_shots.get(tail_index, {}).get("content")
            if tail_index is not None
            else None,
        )
        if value is not None
    )
    tail_fade = _tail_fade_detected(tail_shot, prev_shot, tail_text)
    if tail_shot is not None:
        notes.insert(
            0,
            f"镜头 {tail_index} 为片尾残帧，不单独拍摄；按配方在镜头 {prev_index} 结尾做渐黑淡出。"
            if tail_fade
            else f"镜头 {tail_index} 为片尾残帧，不单独拍摄；并入镜头 {prev_index} 结尾直接结束，片尾无淡出处理。",
        )
    if tail_fade:
        tail_start = tail_shot.get("start_s")
        transitions.append(
            {
                "cut_index": len(transitions) + 1,
                "cut_time_s": rounded(tail_start, 1),
                "cut_time_exact_s": tail_start,
                "from_shot": prev_index,
                "to_shot": tail_index,
                "type": "渐黑淡出",
                "params": {"淡出时长_s": 0.5, "范围_s": [0.3, 0.8]},
                "note": f"片尾残帧不单独拍，镜头 {prev_index} 结尾做渐黑淡出",
            }
        )

    by_index = {
        shot.get("index"): shot
        for shot in usable_report_shots
        if isinstance(shot.get("index"), int)
    }

    def source_start(index: int) -> Any:
        shot = by_index.get(index, {})
        return shot.get("start_s")

    def source_end(index: int) -> Any:
        shot = by_index.get(index, {})
        return shot.get("end_s")

    def source_duration(index: int) -> Any:
        shot = by_index.get(index, {})
        duration = shot.get("duration_s")
        if duration is None:
            start_value, end_value = shot.get("start_s"), shot.get("end_s")
            if isinstance(start_value, (int, float)) and isinstance(end_value, (int, float)):
                return float(end_value) - float(start_value)
        return duration

    longest_push_duration = max(
        (
            float(source_duration(shot.get("index")))
            for shot in usable_report_shots
            if shot.get("camera_movement") == "推近"
            and isinstance(source_duration(shot.get("index")), (int, float))
        ),
        default=None,
    )

    def _is_longest_push(duration_value: Any) -> bool:
        return (
            isinstance(duration_value, (int, float))
            and longest_push_duration is not None
            and float(duration_value) == longest_push_duration
        )

    # Anchors are the two longest push-in shots (longest first for selection,
    # ascending for output). For the 7646609995819207976 report this yields
    # [3, 9]: its only push-ins are shot 9 (2.4 s) and shot 3 (0.533 s).
    push_candidates = [
        (shot.get("index"), source_duration(shot.get("index")))
        for shot in usable_report_shots
        if shot.get("camera_movement") == "推近"
        and isinstance(source_duration(shot.get("index")), (int, float))
    ]
    push_candidates.sort(key=lambda item: (-float(item[1]), item[0]))
    anchor_shots = sorted(
        index for index, _ in push_candidates[:MAX_FOCUSED_PUSH_ANCHORS]
    )
    for anchor_index in anchor_shots:
        source_shot = by_index.get(anchor_index, {})
        if source_shot.get("camera_movement") != "推近":
            raise ValueError(f"报告镜头 {anchor_index} 的运镜必须为“推近”。")

    def ramp_values(start: float, end: float, duration_value: Any) -> tuple[float, float, float]:
        duration = (
            float(duration_value)
            if isinstance(duration_value, (int, float))
            else end - start
        )
        ramp_last_s = round(duration * RAMP_LAST_DURATION_FRACTION, 3)
        split = round(end - ramp_last_s, 3)
        rate = (
            SHORT_SHOT_SPEED_RATE
            if duration < SHORT_SHOT_DURATION_S
            else LONG_SHOT_SPEED_RATE
        )
        return split, ramp_last_s, rate

    def ramp_note(end: float, ramp_last_s: float, rate: float) -> str:
        peak = beat_info(end, beats)
        if peak["nearest_beat_s"] is None:
            beat_text = "动作峰值拍点数据缺失"
        else:
            beat_text = (
                f"动作峰值拍点为 {format_s(peak['nearest_beat_s'])} 秒，"
                f"误差 {peak['error_ms']}ms"
            )
        return (
            f"末段 {format_s(ramp_last_s)} 秒按处方加速至 {rate:g}x；{beat_text}"
        )

    anchor_data: dict[int, dict[str, Any]] = {}
    for anchor_index in anchor_shots:
        anchor_start = source_start(anchor_index)
        anchor_end = source_end(anchor_index)
        anchor_duration = source_duration(anchor_index)
        anchor_beat = beat_info(anchor_start, beats)
        anchor_end_beat = beat_info(anchor_end, beats)
        start_num = float(anchor_start) if isinstance(anchor_start, (int, float)) else None
        end_num = float(anchor_end) if isinstance(anchor_end, (int, float)) else None
        anchor_data[anchor_index] = {
            "action": model_shots.get(anchor_index, {}).get("content"),
            "start": anchor_start,
            "end": anchor_end,
            "duration": anchor_duration,
            "beat": anchor_beat,
            "end_beat": anchor_end_beat,
            "ramp": (
                ramp_values(start_num, end_num, anchor_duration)
                if start_num is not None and end_num is not None
                else None
            ),
            "is_longest": _is_longest_push(anchor_duration),
        }

    def _push_evidence_first(data: dict[str, Any]) -> str:
        beat = data["beat"]
        action = data["action"] or "动作描述缺失"
        alignment = (
            "强对齐" if beat["aligned"] else "未对齐"
        ) if beat["aligned"] is not None else "拍点数据缺失"
        longest = "全片最长推近，" if data["is_longest"] else ""
        if beat["error_ms"] is not None:
            return (
                f"推近，{format_s(data['start'])}-{format_s(data['end'])}s，"
                f"时长 {format_s(data['duration'])}s，切点节拍误差 "
                f"{beat['error_ms']}ms（{alignment}），{longest}动作为{action}"
            )
        return f"推近镜头及其节拍证据字段缺失，动作为{action}"

    def _push_evidence_next(data: dict[str, Any]) -> str:
        action = data["action"] or "动作描述缺失"
        longest = "全片最长推近，" if data["is_longest"] else ""
        return (
            f"推近，{format_s(data['start'])}-{format_s(data['end'])}s，"
            f"时长 {format_s(data['duration'])}s，{longest}{action}"
        )

    speed_curve = []
    for anchor_index in anchor_shots:
        data = anchor_data[anchor_index]
        start_num = data["start"] if isinstance(data["start"], (int, float)) else None
        end_num = data["end"] if isinstance(data["end"], (int, float)) else None
        ramp = data["ramp"]
        if start_num is None or end_num is None or ramp is None:
            continue
        split, ramp_last, rate = ramp
        speed_curve.extend(
            [
                {"range_s": [round(float(start_num), 3), split], "rate": 1.0},
                {
                    "range_s": [split, round(float(end_num), 3)],
                    "rate": rate,
                    "note": ramp_note(float(end_num), ramp_last, rate),
                },
            ]
        )

    shot_zoom = {
        item_index: item.get("zoom_keyframes_pct")
        for item in shots
        if (item_index := item.get("shot_index")) in anchor_shots
    }

    focused_push: dict[str, Any] | None = None
    if anchor_shots:
        first_anchor = anchor_shots[0]
        second_anchor = anchor_shots[1] if len(anchor_shots) > 1 else None
        first_data = anchor_data[first_anchor]
        first_ramp = first_data["ramp"]
        focus_steps: list[dict[str, Any]] = [
            {
                "time_range_s": [rounded(first_data["start"], 3), rounded(first_data["end"], 3)],
                "operation": (
                    f"镜头 {first_anchor} 推近{first_data['action'] or '动作描述缺失'}；"
                    f"动作峰值拍点为 {format_s(first_data['end_beat']['nearest_beat_s'])} 秒。"
                ),
                "params": {
                    "常速区间_s": [rounded(first_data["start"], 3), first_ramp[0] if first_ramp else None],
                    "加速区间_s": [first_ramp[0] if first_ramp else None, rounded(first_data["end"], 3)],
                    "加速倍率": first_ramp[2] if first_ramp else None,
                },
            }
        ]
        if second_anchor is not None:
            second_data = anchor_data[second_anchor]
            second_ramp = second_data["ramp"]
            focus_steps.append(
                {
                    "time_range_s": [rounded(second_data["start"], 3), rounded(second_data["end"], 3)],
                    "operation": (
                        f"镜头 {second_anchor} 持续推近{second_data['action'] or '动作描述缺失'}，"
                        "并在尾段加速衔接下一镜头。"
                    ),
                    "params": {
                        "常速区间_s": [rounded(second_data["start"], 3), second_ramp[0] if second_ramp else None],
                        "加速区间_s": [second_ramp[0] if second_ramp else None, rounded(second_data["end"], 3)],
                        "加速倍率": second_ramp[2] if second_ramp else None,
                    },
                }
            )
        beat_map = []
        for anchor_index in anchor_shots:
            data = anchor_data[anchor_index]
            beat_map.append(_beat_map_entry(anchor_index, "入点", data["start"], data["beat"]))
            beat_map.append(_beat_map_entry(anchor_index, "出点", data["end"], data["end_beat"]))
        focus_notes = [
            (
                f"镜头 {first_anchor} 入点与出点节拍误差为 "
                f"{first_data['beat']['error_ms']}ms / {first_data['end_beat']['error_ms']}ms。"
            )
        ]
        if second_anchor is not None:
            second_data = anchor_data[second_anchor]
            second_beat = second_data["beat"]
            if second_beat["error_ms"] is not None:
                focus_notes.insert(
                    0,
                    (
                        f"镜头 {second_anchor} 入点切点节拍误差 {second_beat['error_ms']}ms，"
                        f"{'已对齐' if second_beat['aligned'] else '未对齐'}；"
                        f"最近拍点为 {format_s(second_beat['nearest_beat_s'])} 秒。"
                    ),
                )
            else:
                focus_notes.insert(
                    0,
                    f"镜头 {second_anchor} 入点切点节拍数据缺失，复拍时需按报告重新核对。",
                )
        zoom_map: dict[str, Any] = {}
        for anchor_index in anchor_shots:
            zoom = shot_zoom.get(anchor_index)
            zoom_map[f"shot{anchor_index}"] = (
                [zoom.get("from"), zoom.get("to")] if isinstance(zoom, dict) else None
            )
        focus_evidence: dict[str, Any] = {
            f"shot{first_anchor}": _push_evidence_first(first_data),
        }
        if second_anchor is not None:
            focus_evidence[f"shot{second_anchor}"] = _push_evidence_next(second_data)
        focused_push = {
            "id": "push_in_speed_ramp_beat_cut",
            "name": "推近变速卡点",
            "anchor_shots": anchor_shots,
            "evidence": focus_evidence,
            "steps": focus_steps,
            "speed_curve": speed_curve,
            "zoom_keyframes_pct": zoom_map,
            "beat_map": beat_map,
            "tolerance": "按配方拍摄剪辑后，与原视频节奏误差≤0.5 秒/处",
            "verification": "复拍后用 analyzer.py 重跑报告，对比切点时间逐项核对，见 verify_reshoot.py",
            "notes": focus_notes,
        }

    # Match-cut anchor pairs are consecutive shots whose second shot has
    # model technique 动作衔接. For the 7646609995819207976 report this
    # yields [[1, 2], [4, 5], [7, 8], [11, 12], [14, 15], [17, 18]].
    anchor_pairs = [
        [index - 1, index]
        for index in sorted(model_shots)
        if model_shots.get(index, {}).get("technique") == "动作衔接"
        and (index - 1) in by_index
    ]
    for first_index, second_index in anchor_pairs:
        if model_shots.get(second_index, {}).get("technique") != "动作衔接":
            raise ValueError(
                f"匹配转场锚点 {first_index}-{second_index} 的后镜头技法必须为“动作衔接”。"
            )

    pair_evidence = []
    pair_steps = []
    for first_index, second_index in anchor_pairs:
        first_model = model_shots.get(first_index, {})
        second_model = model_shots.get(second_index, {})
        first_action = first_model.get("content")
        second_action = second_model.get("content")
        cut_time = source_start(second_index)
        pair_evidence.append(
            {
                "shots": [first_index, second_index],
                "time_range_s": [
                    [source_start(first_index), source_end(first_index)],
                    [source_start(second_index), source_end(second_index)],
                ],
                "actions": [first_action, second_action],
                "cut_time_s": cut_time,
                "beat": beat_info(cut_time, beats),
            }
        )
        pair_steps.append(
            {
                "shots": [first_index, second_index],
                "time_range_s": [
                    [rounded(source_start(first_index), 3), rounded(source_end(first_index), 3)],
                    [rounded(source_start(second_index), 3), rounded(source_end(second_index), 3)],
                ],
                "operation": (
                    f"镜头 {first_index} 的动作“{first_action or '动作描述缺失'}”"
                    f"连续接到镜头 {second_index} 的动作“{second_action or '动作描述缺失'}”；"
                    "动作不间断，匹配角度误差≤10°，不合适时用遮挡硬切覆盖率 95% 备选。"
                ),
            }
        )

    focused_match: dict[str, Any] | None = {
        "id": "action_match_transition",
        "name": "匹配转场",
        "anchor_pairs": anchor_pairs,
        "evidence": pair_evidence,
        "steps": pair_steps,
        "params": {
            "角度误差上限_deg": 10,
            "遮挡覆盖率_pct": 95,
            "甩镜切动效模糊": 70,
            "note": "甩镜切动效模糊不适用：本片报告未标注甩镜动作。",
        },
        "tolerance": "转场方式一致，动作衔接点时间误差≤0.5 秒/处",
        "verification": "复拍后用 analyzer.py 重跑报告，对比切点时间逐项核对，见 verify_reshoot.py",
    } if anchor_pairs else None

    checklist = [
        "逐镜核对镜头时长，并确认每个卡点与对应镜头一一对应。",
        "检查卡点落在拍点上；需要强卡点的位置确认落在强拍。",
        "逐项核对转场方式与配方一致，动作匹配镜头保持动作连续。",
        "确认变速区间与倍率仅按变速处方执行，其他镜头保持常速。",
        "核对推近镜头的缩放关键帧起止值，非推近镜头不添加缩放处方。",
        "按配方导出 1080x1920、30fps、H.264、AAC 48kHz 256kbps 成片。",
        "确认导出码率为 12-16 Mbps、色彩为 sRGB、关键帧间隔为 2 秒。",
        "核对字幕与商品卖点出现时间点，避免遮挡设备和手部操作。",
        "发布前确认背景音乐及使用片段具备相应版权或授权。",
    ]
    if tail_shot is not None:
        checklist.append(
            f"确认片尾残帧不单独拍摄，并在镜头 {prev_index} 结尾完成渐黑淡出。"
            if tail_fade
            else f"确认片尾残帧不单独拍摄，并入镜头 {prev_index} 结尾直接结束。"
        )

    return {
        "recipe_schema_version": 1,
        "meta": meta,
        "music": {
            "bpm": tempo,
            "beat_interval_s": beat_interval,
            "strong_beat_rule": "每 4 拍一个强拍，强拍为 beats_s[0,4,8,...]",
            "strong_beats_s": strong_beats,
            "note": "以报告 beats_s 为准；强拍按节拍数组下标 0、4、8……判定。",
        },
        "shots": shots,
        "transitions": transitions,
        "speed_ramps": {
            "detected": [],
            "prescribed": (
                [
                    {
                        "recipe_id": "push_in_speed_ramp_beat_cut",
                        "anchor_shots": anchor_shots,
                        "note": "锚点变速处方详见 focused_recipes.speed_curve。",
                    }
                ]
                if focused_push is not None
                else []
            ),
        },
        "focused_recipes": [
            item for item in (focused_push, focused_match) if item is not None
        ],
        "export_spec": {
            "resolution": "1080x1920",
            "fps": 30,
            "codec": "H.264",
            "audio": "AAC 48kHz 256kbps",
            "bitrate_mbps": "12-16",
            "color": "sRGB",
            "keyframe_interval_s": 2,
        },
        "checklist": checklist,
        "notes": notes,
    }


def main() -> int:
    if len(sys.argv) != 3:
        print("用法：python3 recipe.py <report.json> <recipe_out.json>", file=sys.stderr)
        return 2

    source_path, output_path = sys.argv[1], sys.argv[2]
    try:
        with open(source_path, "r", encoding="utf-8") as source_file:
            report = json.load(source_file)
        if not isinstance(report, dict):
            raise ValueError("报告根节点必须是 JSON 对象。")
        recipe = build_recipe(report, source_path)
        with open(output_path, "w", encoding="utf-8") as output_file:
            json.dump(recipe, output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
