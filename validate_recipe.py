#!/usr/bin/env python3
"""Validate an M2 replication recipe against its M1 report.

v2: every video-specific expectation is derived from the report itself
instead of being hardcoded to one video (20 shots, fade 20→21, anchors
[3, 9]): expected shot indices are the report shots minus a trailing
residual frame (< 0.1 s), expected transitions are n-1 cuts plus a fade
only when the tail frame fades out, push-in anchors are the two longest
推近 shots, and match-cut pairs come from model technique 动作衔接.
Checks that need model_analysis (match-cut types, technique/action
non-null) are enforced only when the report's model_analysis is complete;
when it was skipped, the recipe must leave those fields null instead of
inventing them. There are now 14 checks: the new one verifies that the
tail-fade claims in notes/checklist agree with the transitions table; the
other 13 checks are unchanged.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any


# Keep in sync with recipe.py: a last shot shorter than this is a trailing
# residual frame, not a real shot.
TAIL_RESIDUAL_MAX_DURATION_S = 0.1
MAX_FOCUSED_PUSH_ANCHORS = 2
# Keep in sync with recipe.py: tail fade-to-black detection thresholds
# (tail-frame mean luminance, absolute and relative to the previous shot).
TAIL_FADE_MAX_LUMINANCE = 40.0
TAIL_FADE_PREV_LUMINANCE_RATIO = 0.5


def _resolve_frame_path(stored: Any) -> Path | None:
    """Resolve a report-relative frame path: as stored (CWD), else relative
    to this script's directory (the project root)."""
    if not isinstance(stored, str) or not stored:
        return None
    candidates = (
        Path(stored),
        Path(__file__).resolve().parent / stored,
    )
    for candidate in candidates:
        if candidate.is_file():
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


EXPORT_EXPECTED = {
    "resolution": "1080x1920",
    "fps": 30,
    "codec": "H.264",
    "audio": "AAC 48kHz 256kbps",
    "bitrate_mbps": "12-16",
    "color": "sRGB",
    "keyframe_interval_s": 2,
}


def load_json(path: str) -> tuple[Any, str | None]:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle), None
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, f"无法读取或解析文件：{path}"


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        converted = int(value)
        if isinstance(value, float) and not value.is_integer():
            return None
        return converted
    except (TypeError, ValueError, OverflowError):
        return None


def round_half_up(value: float, places: int = 0) -> float | int:
    factor = 10**places
    scaled = abs(value) * factor
    rounded_value = math.floor(scaled + 0.5)
    result = math.copysign(rounded_value / factor, value)
    return int(result) if places == 0 else result


def report_shot_map(report: Any) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    if not isinstance(report, dict) or not isinstance(report.get("shots"), list):
        return result
    for shot in report["shots"]:
        if not isinstance(shot, dict):
            continue
        index = as_int(shot.get("index"))
        if index is not None and index not in result:
            result[index] = shot
    return result


def _shot_duration_value(shot: dict[str, Any]) -> Any:
    duration = shot.get("duration_s")
    if is_number(duration):
        return duration
    start, end = shot.get("start_s"), shot.get("end_s")
    if is_number(start) and is_number(end):
        return float(end) - float(start)
    return None


def _is_tail_residual(shot: dict[str, Any]) -> bool:
    """A trailing residual frame is a last shot shorter than 0.1 s."""
    duration = _shot_duration_value(shot)
    return is_number(duration) and float(duration) < TAIL_RESIDUAL_MAX_DURATION_S


def _expected_shot_indices(
    report_shots: dict[int, dict[str, Any]],
) -> tuple[list[int], int | None]:
    """Usable shot indices: all report shots minus a trailing residual frame."""
    indices = sorted(report_shots)
    tail_index: int | None = None
    if indices and _is_tail_residual(report_shots[indices[-1]]):
        tail_index = indices[-1]
        indices = indices[:-1]
    return indices, tail_index


# Canonical status is "complete"; accept legacy native reports using "done" as well.
_MODEL_ANALYSIS_COMPLETE_STATUSES = ("complete", "done")


def _model_analysis_complete(report: dict[str, Any]) -> bool:
    return get_mapping(report.get("model_analysis")).get("status") in _MODEL_ANALYSIS_COMPLETE_STATUSES


def _model_shots(report: dict[str, Any]) -> dict[str, Any]:
    return get_mapping(get_mapping(report.get("model_analysis")).get("shots"))


def _expected_push_anchors(
    report_shots: dict[int, dict[str, Any]], usable_indices: list[int]
) -> list[int]:
    """The two longest push-in shots (longest first for selection)."""
    candidates = [
        (index, _shot_duration_value(report_shots[index]))
        for index in usable_indices
        if report_shots[index].get("camera_movement") == "推近"
        and is_number(_shot_duration_value(report_shots[index]))
    ]
    candidates.sort(key=lambda item: (-float(item[1]), item[0]))
    return sorted(index for index, _ in candidates[:MAX_FOCUSED_PUSH_ANCHORS])


def _expected_match_pairs(
    report: dict[str, Any], usable_indices: list[int]
) -> list[list[int]]:
    """Consecutive pairs whose second shot has model technique 动作衔接."""
    usable = set(usable_indices)
    model_shots = _model_shots(report)
    pairs: list[list[int]] = []
    for key in sorted(model_shots, key=lambda item: as_int(item) or 0):
        index = as_int(key)
        if index is None or (index - 1) not in usable:
            continue
        if get_mapping(model_shots.get(key)).get("technique") == "动作衔接":
            pairs.append([index - 1, index])
    return pairs


def _tail_fade_expected(report: dict[str, Any], tail_index: int | None) -> bool:
    """Mirror recipe.py's _tail_fade_detected: frame luminance first,
    model text as fallback."""
    if tail_index is None:
        return False
    shots = report_shot_map(report)
    tail_shot = shots.get(tail_index)
    if tail_shot is None:
        return False
    previous_indices = [index for index in shots if index < tail_index]
    prev_shot = shots[max(previous_indices)] if previous_indices else None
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
    steps = report.get("replication_recipe", {}).get("steps", [])
    tail_note = None
    if isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict) and as_int(step.get("shot_index")) == tail_index:
                tail_note = step.get("model_note")
                break
    content = get_mapping(_model_shots(report).get(str(tail_index))).get("content")
    text = " ".join(
        str(value) for value in (tail_note, content) if value is not None
    )
    return "渐黑" in text


def nearest_beat(time_s: float, beats: list[Any]) -> tuple[int, float] | None:
    valid = [(i, beat) for i, beat in enumerate(beats) if is_number(beat)]
    if not valid:
        return None
    index, beat = min(valid, key=lambda pair: (abs(time_s - float(pair[1])), pair[0]))
    return index, abs(time_s - float(beat)) * 1000.0


def get_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def has_chinese(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)


def zoom_pair_for_shot(value: Any, shot_index: int) -> tuple[Any, Any] | None:
    """Accept common recipe representations of per-shot zoom keyframes."""
    if not isinstance(value, dict):
        return None

    candidate_keys = (
        str(shot_index),
        f"shot{shot_index}",
        f"shot_{shot_index}",
        f"镜头{shot_index}",
    )
    for key in candidate_keys:
        item = value.get(key)
        if isinstance(item, dict):
            start = item.get("from", item.get("start"))
            end = item.get("to", item.get("end"))
            if start is not None or end is not None:
                return start, end
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            return item[0], item[1]

    entries = value.get("keyframes", value.get("shots"))
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict):
                continue
            index = as_int(item.get("shot_index", item.get("index")))
            if index == shot_index:
                return (
                    item.get("from", item.get("start")),
                    item.get("to", item.get("end")),
                )

    return None


def check_recipe(data: Any, report: Any, load_errors: list[str]) -> list[tuple[bool, str, str]]:
    recipe = data if isinstance(data, dict) else {}
    report_obj = report if isinstance(report, dict) else {}
    report_shots = report_shot_map(report_obj)
    recipe_shots = recipe.get("shots") if isinstance(recipe.get("shots"), list) else []
    transitions = recipe.get("transitions") if isinstance(recipe.get("transitions"), list) else []
    beats = report_obj.get("beats_s") if isinstance(report_obj.get("beats_s"), list) else []
    results: list[tuple[bool, str, str]] = []

    # Video-specific expectations, derived from the report (v2).
    expected_indices, tail_index = _expected_shot_indices(report_shots)
    usable_count = len(expected_indices)
    ma_complete = _model_analysis_complete(report_obj)
    expected_fade = _tail_fade_expected(report_obj, tail_index)
    expected_anchors = _expected_push_anchors(report_shots, expected_indices)
    expected_pairs = _expected_match_pairs(report_obj, expected_indices)

    def add(name: str, ok: bool, detail: str) -> None:
        results.append((ok, name, detail))

    required_top = (
        "meta",
        "music",
        "shots",
        "transitions",
        "speed_ramps",
        "focused_recipes",
        "export_spec",
        "checklist",
        "notes",
    )

    missing_top = [key for key in required_top if key not in recipe]
    if recipe.get("recipe_schema_version") != 1:
        missing_top.append("recipe_schema_version=1")
    add(
        "顶层字段完整",
        not missing_top and not load_errors,
        "字段齐全且版本为 1" if not missing_top and not load_errors else
        "缺少或不符合：" + "、".join(missing_top + load_errors),
    )

    indices = [as_int(get_mapping(item).get("shot_index")) for item in recipe_shots]
    valid_indices = [index for index in indices if index is not None]
    duplicates = sorted({index for index in valid_indices if valid_indices.count(index) > 1})
    missing_indices = sorted(set(expected_indices) - set(valid_indices))
    has_extra = any(index not in expected_indices for index in valid_indices)
    ok = len(recipe_shots) == usable_count and not duplicates and not missing_indices and not has_extra
    detail = (
        f"共 {usable_count} 条，编号 {expected_indices[0]} 至 {expected_indices[-1]} 完整且无重复"
        if ok and expected_indices
        else (
            f"数量 {len(recipe_shots)}；缺失编号 {missing_indices}；重复编号 {duplicates}"
            + ("；存在范围外编号" if has_extra else "")
        )
    )
    add("镜头数量与编号", ok, detail)

    time_issues: list[str] = []
    for item in recipe_shots:
        shot = get_mapping(item)
        index = as_int(shot.get("shot_index"))
        source = report_shots.get(index) if index is not None else None
        if source is None:
            time_issues.append(f"镜头{index if index is not None else '未知'}：报告中缺失")
            continue
        range_s = shot.get("time_range_s")
        if not isinstance(range_s, list) or len(range_s) != 2:
            time_issues.append(f"镜头{index}：时间范围缺失或格式错误")
        else:
            for label, recipe_value, report_key in (
                ("起点", range_s[0], "start_s"),
                ("终点", range_s[1], "end_s"),
            ):
                report_value = source.get(report_key)
                if not is_number(recipe_value) or not is_number(report_value) or abs(float(recipe_value) - float(report_value)) > 0.0500001:
                    time_issues.append(f"镜头{index}{label}：与报告不一致")
        recipe_duration = shot.get("duration_s")
        report_duration = source.get("duration_s")
        if (
            not is_number(recipe_duration)
            or not is_number(report_duration)
            or abs(float(recipe_duration) - float(report_duration)) > 0.0500001
        ):
            time_issues.append(f"镜头{index}时长：与报告不一致")
    add(
        "时间可追溯",
        not time_issues,
        f"{len(recipe_shots)} 条镜头的时间范围和时长均与报告一致" if not time_issues else "；".join(time_issues),
    )

    beat_issues: list[str] = []
    if not beats:
        beat_issues.append("报告缺少有效节拍列表")
    for item in recipe_shots:
        shot = get_mapping(item)
        index = as_int(shot.get("shot_index"))
        source = report_shots.get(index) if index is not None else None
        start = source.get("start_s") if source else None
        beat = get_mapping(shot.get("beat"))
        if not is_number(start) or not is_number(beat.get("error_ms")) or not beats:
            beat_issues.append(f"镜头{index if index is not None else '未知'}：节拍字段缺失")
            continue
        nearest = nearest_beat(float(start), beats)
        if nearest is None:
            beat_issues.append(f"镜头{index}：无法从报告计算最近节拍")
            continue
        beat_index, exact_error = nearest
        expected_error = round_half_up(exact_error)
        actual_error = float(beat["error_ms"])
        if abs(actual_error - expected_error) > 1:
            beat_issues.append(f"镜头{index}：误差值不一致")
        expected_aligned = expected_error <= 150
        if beat.get("aligned") is not expected_aligned:
            beat_issues.append(f"镜头{index}：对齐标记不一致")
        if beat.get("strong") is not (beat_index % 4 == 0):
            beat_issues.append(f"镜头{index}：强拍标记不一致")
    add(
        "节拍可追溯",
        not beat_issues,
        "误差、对齐和强拍标记均与报告一致" if not beat_issues else "；".join(beat_issues),
    )

    fade_items = [
        get_mapping(item)
        for item in transitions
        if get_mapping(item).get("type") == "渐黑淡出"
    ]
    transition_issues: list[str] = []
    expected_transition_total = max(usable_count - 1, 0) + (1 if expected_fade else 0)
    if len(transitions) != expected_transition_total:
        transition_issues.append(f"转场数量为 {len(transitions)}，应为 {expected_transition_total}")
    if len(fade_items) != (1 if expected_fade else 0):
        transition_issues.append(f"渐黑淡出数量为 {len(fade_items)}，应为 {1 if expected_fade else 0}")
    last_usable = expected_indices[-1] if expected_indices else None
    for transition in transitions:
        if transition.get("type") == "渐黑淡出":
            if as_int(transition.get("from_shot")) != last_usable or as_int(transition.get("to_shot")) != tail_index:
                transition_issues.append(f"渐黑淡出的镜头编号应为 {last_usable} 至 {tail_index}")
            final_shot = report_shots.get(tail_index) if tail_index is not None else None
            cut_time = transition.get("cut_time_s")
            final_start = final_shot.get("start_s") if final_shot else None
            if (
                not is_number(cut_time)
                or not is_number(final_start)
                or abs(float(cut_time) - float(final_start)) > 0.0500001
            ):
                transition_issues.append(f"渐黑淡出的切点时间与报告 {tail_index} 号镜头起点不一致")
            continue
        to_index = as_int(transition.get("to_shot"))
        target = report_shots.get(to_index) if to_index is not None else None
        if target is None:
            transition_issues.append(f"转场至镜头{to_index}：报告缺少镜头")
            continue
        if ma_complete:
            analysis = get_mapping(_model_shots(report_obj).get(str(to_index))) if to_index is not None else {}
            if not analysis:
                transition_issues.append(f"转场至镜头{to_index}：报告缺少模型分析")
                continue
            technique = analysis.get("technique")
        else:
            # No model analysis: technique is unknown, so only a hard cut
            # can be claimed; a missing analysis is not a defect here.
            technique = None
        expected_type = "匹配转场（动作匹配）" if technique == "动作衔接" else "硬切"
        if transition.get("type") != expected_type:
            transition_issues.append(f"转场至镜头{to_index}：类型应为“{expected_type}”")
    non_fade_count = len(transitions) - len(fade_items)
    add(
        "转场类型一致",
        not transition_issues,
        (
            f"{non_fade_count} 个切点"
            + ("及渐黑淡出" if expected_fade else "")
            + "均符合规则"
        ) if not transition_issues else "；".join(transition_issues),
    )

    topology_issues: list[str] = []
    non_fade = [get_mapping(item) for item in transitions if get_mapping(item).get("type") != "渐黑淡出"]
    expected_non_fade = max(usable_count - 1, 0)
    if len(non_fade) != expected_non_fade:
        topology_issues.append(f"非渐黑转场数量为 {len(non_fade)}，应为 {expected_non_fade}")
    for transition in transitions:
        if transition.get("type") != "渐黑淡出":
            continue
        final_shot = report_shots.get(tail_index) if tail_index is not None else None
        expected_start = final_shot.get("start_s") if final_shot else None
        exact_time = transition.get("cut_time_exact_s")
        if not is_number(exact_time) or not is_number(expected_start):
            topology_issues.append(f"渐黑淡出缺少可核对的精确切点时间或报告 {tail_index} 号镜头起点")
        elif abs(float(exact_time) - float(expected_start)) > 0.001:
            topology_issues.append(f"渐黑淡出的精确切点时间与报告 {tail_index} 号镜头起点不一致")

    ordered = sorted(non_fade, key=lambda item: as_int(item.get("cut_index")) or 0)
    cut_indices = [as_int(item.get("cut_index")) for item in ordered]
    if cut_indices != list(range(1, expected_non_fade + 1)):
        topology_issues.append(f"非渐黑转场 cut_index 必须连续为 1 至 {expected_non_fade}")
    previous_to = None
    for transition in ordered:
        cut_index = as_int(transition.get("cut_index"))
        from_index = as_int(transition.get("from_shot"))
        to_index = as_int(transition.get("to_shot"))
        if from_index is None or to_index is None or to_index != from_index + 1:
            topology_issues.append(f"切点{cut_index}的目标镜头必须紧邻来源镜头")
        if previous_to is not None and from_index != previous_to:
            topology_issues.append(f"切点{cut_index}与上一条转场链不连续")
        previous_to = to_index
        target = report_shots.get(to_index) if to_index is not None else None
        expected_start = target.get("start_s") if target else None
        cut_time = transition.get("cut_time_s")
        if not is_number(cut_time) or not is_number(expected_start):
            topology_issues.append(f"切点{cut_index}缺少可核对的展示时间或报告起点")
        elif abs(float(cut_time) - float(round_half_up(float(expected_start), 1))) > 0.0500001:
            topology_issues.append(f"切点{cut_index}的展示时间与目标镜头起点不一致")
        exact_time = transition.get("cut_time_exact_s")
        if not is_number(exact_time) or not is_number(expected_start):
            topology_issues.append(f"切点{cut_index}缺少可核对的精确切点时间或报告起点")
        elif abs(float(exact_time) - float(expected_start)) > 0.001:
            topology_issues.append(f"切点{cut_index}的精确切点时间与目标镜头起点不一致")
    add(
        "转场拓扑",
        not topology_issues,
        f"{expected_non_fade} 个非渐黑转场相邻、连续且切点编号和展示时间正确"
        if not topology_issues else "；".join(topology_issues),
    )

    cut_beat_issues: list[str] = []
    for transition in transitions:
        item = get_mapping(transition)
        if item.get("type") == "渐黑淡出":
            continue
        if "beat" not in item:
            cut_beat_issues.append(f"转场至镜头{item.get('to_shot', '未知')}：缺少 beat 字段")
            continue
        beat = get_mapping(item.get("beat"))
        to_index = as_int(item.get("to_shot"))
        target = report_shots.get(to_index) if to_index is not None else None
        start = target.get("start_s") if target else None
        if not is_number(start) or not beats or not is_number(beat.get("error_ms")):
            cut_beat_issues.append(f"转场至镜头{to_index}：无法核对节拍")
            continue
        nearest = nearest_beat(float(start), beats)
        if nearest is None:
            cut_beat_issues.append(f"转场至镜头{to_index}：无法计算最近节拍")
            continue
        beat_index, exact_error = nearest
        expected_error = round_half_up(exact_error)
        nearest_value = float(beats[beat_index])
        if abs(float(beat["error_ms"]) - expected_error) > 1:
            cut_beat_issues.append(f"转场至镜头{to_index}：误差值不一致")
        if not is_number(beat.get("nearest_beat_s")) or abs(float(beat["nearest_beat_s"]) - nearest_value) > 0.001:
            cut_beat_issues.append(f"转场至镜头{to_index}：最近拍点时间不一致")
        if beat.get("aligned") is not (float(beat["error_ms"]) <= 150):
            cut_beat_issues.append(f"转场至镜头{to_index}：对齐标记不一致")
        if beat.get("strong") is not (beat_index % 4 == 0):
            cut_beat_issues.append(f"转场至镜头{to_index}：强拍标记不一致")
    add(
        "切点节拍可追溯",
        not cut_beat_issues,
        f"{len(non_fade)} 个非渐黑切点的节拍字段均可追溯" if not cut_beat_issues else "；".join(cut_beat_issues),
    )

    focused = recipe.get("focused_recipes")
    focused_list = focused if isinstance(focused, list) else []
    focus1 = next(
        (get_mapping(item) for item in focused_list if get_mapping(item).get("id") == "push_in_speed_ramp_beat_cut"),
        {},
    )
    focus1_issues: list[str] = []
    raw_anchors = focus1.get("anchor_shots")
    anchors: list[int] = []
    if isinstance(raw_anchors, list):
        anchors = [a for a in (as_int(item) for item in raw_anchors) if a is not None]
    focus1_absent_note: str | None = None
    if not anchors:
        if expected_anchors:
            focus1_issues.append("缺少推近变速卡点聚焦配方")
        else:
            focus1_absent_note = "报告无推近镜头，聚焦配方不适用"
    elif anchors != expected_anchors:
        focus1_issues.append(f"锚点镜头应为 {expected_anchors}")
    for index in anchors:
        movement = report_shots.get(index, {}).get("camera_movement")
        if movement != "推近":
            focus1_issues.append(f"报告镜头{index}的运镜不是推近")

    anchor_expectations: dict[int, tuple[float, float, float, float, int]] = {}
    for index in anchors:
        source = report_shots.get(index)
        if source is None:
            focus1_issues.append(f"报告缺少锚点镜头{index}，无法重算变速和缩放期望值")
            continue
        duration = source.get("duration_s")
        start = source.get("start_s")
        end = source.get("end_s")
        if not is_number(duration):
            focus1_issues.append(f"报告缺少锚点镜头{index}时长数据，无法重算变速和缩放期望值")
            continue
        if not is_number(start) or not is_number(end):
            focus1_issues.append(f"报告锚点镜头{index}缺少有效起止时间，无法重算变速区间")
            continue
        duration_value = float(duration)
        start_value = float(start)
        end_value = float(end)
        expected_rate = 1.8 if duration_value < 1 else 1.5
        split = round(end_value - round(duration_value * 0.25, 3), 3)
        expected_zoom_end = 130 if duration_value < 1 else 140 if duration_value <= 2 else 158
        anchor_expectations[index] = (
            start_value,
            split,
            end_value,
            expected_rate,
            expected_zoom_end,
        )

    beat_map = focus1.get("beat_map")
    beat_map = beat_map if isinstance(beat_map, list) else []
    for index in anchors:
        entries = [
            get_mapping(entry)
            for entry in beat_map
            if as_int(get_mapping(entry).get("shot_index")) == index
        ]
        labels = [entry.get("cut") for entry in entries]
        if len(entries) != 2 or set(labels) != {"入点", "出点"}:
            focus1_issues.append(f"镜头{index}的 cut 标签必须恰为入点和出点")
            continue
        source = report_shots.get(index, {})
        for entry in entries:
            label = entry.get("cut")
            expected_time = source.get("start_s") if label == "入点" else source.get("end_s")
            cut_time = entry.get("cut_time_s")
            if (
                not is_number(cut_time)
                or not is_number(expected_time)
                or abs(float(cut_time) - float(expected_time)) > 0.001
            ):
                focus1_issues.append(f"镜头{index}{label}时间与报告不一致")
            error_ms = entry.get("error_ms")
            if not is_number(cut_time) or not is_number(error_ms) or not beats:
                focus1_issues.append(f"镜头{index}的节拍记录缺少切点或误差")
                continue
            nearest = nearest_beat(float(cut_time), beats)
            if nearest is None or abs(float(error_ms) - round_half_up(nearest[1])) > 1:
                focus1_issues.append(f"镜头{index}的切点节拍误差不一致")

    curve = focus1.get("speed_curve")
    curve = curve if isinstance(curve, list) else []
    curve_segments: list[dict[str, Any]] = []
    for segment in curve:
        segment_map = get_mapping(segment)
        range_s = segment_map.get("range_s")
        if (
            not isinstance(range_s, list)
            or len(range_s) != 2
            or not is_number(range_s[0])
            or not is_number(range_s[1])
        ):
            focus1_issues.append("变速曲线区间缺失或格式错误")
            continue
        if float(range_s[1]) <= float(range_s[0]):
            focus1_issues.append("变速曲线区间终点必须大于起点")
        rate = segment_map.get("rate")
        if not is_number(rate) or float(rate) not in {1.0, 1.5, 1.8}:
            focus1_issues.append("变速倍率必须属于 1.0、1.5、1.8")
        curve_segments.append(segment_map)
    if len(curve_segments) != 2 * len(anchors):
        focus1_issues.append(f"{len(anchors)} 个锚点应各有两段变速曲线")

    steps = focus1.get("steps")
    steps = steps if isinstance(steps, list) else []
    if len(steps) != len(anchors):
        focus1_issues.append(f"推近变速步骤应恰有 {len(anchors)} 条")
    for position, anchor_index in enumerate(anchors):
        if position >= len(steps):
            continue
        params = get_mapping(get_mapping(steps[position]).get("params"))
        constant_range = params.get("常速区间_s")
        accelerated_range = params.get("加速区间_s")
        for label, expected_range in (
            ("常速区间", constant_range),
            ("加速区间", accelerated_range),
        ):
            if (
                not isinstance(expected_range, list)
                or len(expected_range) != 2
                or not all(is_number(value) for value in expected_range)
            ):
                focus1_issues.append(f"镜头{anchor_index}步骤缺少{label}")
                continue
            segment_position = position * 2 + (0 if label == "常速区间" else 1)
            if segment_position >= len(curve_segments):
                continue
            actual_range = get_mapping(curve_segments[segment_position]).get("range_s")
            if (
                not isinstance(actual_range, list)
                or len(actual_range) != 2
                or abs(float(actual_range[0]) - float(expected_range[0])) > 0.001
                or abs(float(actual_range[1]) - float(expected_range[1])) > 0.001
            ):
                focus1_issues.append(f"镜头{anchor_index}变速曲线与步骤{label}不一致")

    for position, anchor_index in enumerate(anchors):
        expectation = anchor_expectations.get(anchor_index)
        if expectation is None:
            continue
        expected_start, expected_split, expected_end, expected_rate, _ = expectation
        expected_ranges = (
            (expected_start, expected_split),
            (expected_split, expected_end),
        )
        for segment_offset, expected_range in enumerate(expected_ranges):
            segment_position = position * 2 + segment_offset
            if segment_position >= len(curve_segments):
                continue
            segment = curve_segments[segment_position]
            actual_range = segment.get("range_s")
            if (
                not isinstance(actual_range, list)
                or len(actual_range) != 2
                or abs(float(actual_range[0]) - expected_range[0]) > 0.001
                or abs(float(actual_range[1]) - expected_range[1]) > 0.001
            ):
                focus1_issues.append(
                    f"镜头{anchor_index}变速曲线区间应为 "
                    f"[{expected_range[0]}, {expected_range[1]}]"
                )
            rate = segment.get("rate")
            expected_rate_for_segment = 1.0 if segment_offset == 0 else expected_rate
            if not is_number(rate) or float(rate) != expected_rate_for_segment:
                focus1_issues.append(
                    f"镜头{anchor_index}{'常速段' if segment_offset == 0 else '加速段'}"
                    f"倍率应为 {expected_rate_for_segment}"
                )

    zoom = focus1.get("zoom_keyframes_pct")
    for index in anchors:
        expectation = anchor_expectations.get(index)
        if expectation is None:
            continue
        expected = (100, expectation[4])
        pair = zoom_pair_for_shot(zoom, index)
        if (
            pair is None
            or len(pair) != 2
            or not all(is_number(value) for value in pair)
            or tuple(float(value) for value in pair) != tuple(float(value) for value in expected)
        ):
            focus1_issues.append(f"镜头{index}的推近关键帧应为 {list(expected)}")
    add(
        "聚焦配方1：推近变速卡点",
        not focus1_issues,
        focus1_absent_note
        or (
            "锚点、节拍、变速区间和推近关键帧均符合要求"
            if not focus1_issues
            else "；".join(focus1_issues)
        ),
    )

    focus2 = next(
        (get_mapping(item) for item in focused_list if get_mapping(item).get("id") == "action_match_transition"),
        {},
    )
    anchor_pairs = focus2.get("anchor_pairs")
    anchor_pairs = anchor_pairs if isinstance(anchor_pairs, list) else []
    valid_pairs: set[tuple[int, int]] = set()
    focus2_issues: list[str] = []
    focus2_absent_note: str | None = None
    if not anchor_pairs:
        if ma_complete and expected_pairs:
            focus2_issues.append("缺少动作匹配转场聚焦配方")
        elif not ma_complete:
            focus2_absent_note = "未提供：模型分析未运行，无动作衔接数据"
        else:
            focus2_absent_note = "未提供：报告无动作衔接镜头"
    evidence_items = focus2.get("evidence")
    evidence_items = evidence_items if isinstance(evidence_items, list) else []
    for pair in anchor_pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            focus2_issues.append("存在格式错误的锚点配对")
            continue
        a, b = as_int(pair[0]), as_int(pair[1])
        if a is None or b is None:
            focus2_issues.append("存在无法识别的锚点配对")
            continue
        valid_pairs.add((a, b))
        if b != a + 1:
            focus2_issues.append(f"锚点配对 {a}-{b} 必须相邻")
        model_shots = get_mapping(get_mapping(report_obj.get("model_analysis")).get("shots"))
        technique = get_mapping(model_shots.get(str(b))).get("technique")
        if technique != "动作衔接":
            focus2_issues.append(f"锚点配对 {a}-{b} 的后镜头不是动作衔接")
        matching_evidence = [
            get_mapping(item)
            for item in evidence_items
            if get_mapping(item).get("shots") == [a, b]
        ]
        if len(matching_evidence) != 1:
            focus2_issues.append(f"锚点配对 {a}-{b} 的切点证据应恰有一条")
        else:
            expected_start = report_shots.get(b, {}).get("start_s")
            evidence_time = matching_evidence[0].get("cut_time_s")
            if (
                not is_number(expected_start)
                or not is_number(evidence_time)
                or abs(float(evidence_time) - float(expected_start)) > 0.001
            ):
                focus2_issues.append(f"锚点配对 {a}-{b} 的证据切点时间与报告不一致")
        if not any(
            as_int(get_mapping(item).get("from_shot")) == a
            and as_int(get_mapping(item).get("to_shot")) == b
            and get_mapping(item).get("type") == "匹配转场（动作匹配）"
            for item in transitions
        ):
            focus2_issues.append(f"缺少锚点配对 {a}-{b} 的匹配转场")

    for item in transitions:
        transition = get_mapping(item)
        if transition.get("type") != "匹配转场（动作匹配）":
            continue
        pair = (as_int(transition.get("from_shot")), as_int(transition.get("to_shot")))
        if None in pair or pair not in valid_pairs:
            focus2_issues.append("存在未列入锚点配对的匹配转场")
    add(
        "聚焦配方2：动作匹配转场",
        not focus2_issues,
        focus2_absent_note
        or (
            "锚点配对与匹配转场双向一致"
            if not focus2_issues
            else "；".join(focus2_issues)
        ),
    )

    export_spec = get_mapping(recipe.get("export_spec"))
    export_issues = [
        key for key, expected in EXPORT_EXPECTED.items()
        if export_spec.get(key) != expected
    ]
    add(
        "导出规格",
        not export_issues,
        "七项规格均符合要求" if not export_issues else "不一致字段：" + "、".join(export_issues),
    )

    checklist = recipe.get("checklist")
    checklist = checklist if isinstance(checklist, list) else []
    notes = recipe.get("notes")
    notes = notes if isinstance(notes, list) else []
    checklist_ok = (
        len(checklist) >= 8
        and all(isinstance(item, str) and item.strip() and has_chinese(item) for item in checklist)
    )
    notes_ok = len(notes) >= 4
    detected = get_mapping(recipe.get("speed_ramps")).get("detected")
    detected_ok = detected == []
    add(
        "清单与说明",
        checklist_ok and notes_ok and detected_ok,
        (
            f"清单 {len(checklist)} 项、说明 {len(notes)} 项，且未虚构检出变速点"
            if checklist_ok and notes_ok and detected_ok
            else f"清单需至少 8 项且均为非空中文；说明需至少 4 项；检出变速点必须为空（当前清单 {len(checklist)} 项、说明 {len(notes)} 项）"
        ),
    )

    null_issues: list[str] = []
    required_shot_fields = (
        ("time_range_s", "时间范围"),
        ("duration_s", "时长"),
        ("camera_movement", "运镜"),
    )
    model_only_fields = (
        ("technique", "剪辑技法"),
        ("action", "动作"),
    )
    for item in recipe_shots:
        shot = get_mapping(item)
        if shot.get("source") != "report":
            continue
        index = as_int(shot.get("shot_index"))
        for key, label in required_shot_fields:
            if shot.get(key) is None:
                null_issues.append(f"镜头{index}缺少{label}")
        for key, label in model_only_fields:
            if ma_complete and shot.get(key) is None:
                null_issues.append(f"镜头{index}缺少{label}")
            elif not ma_complete and shot.get(key) is not None:
                null_issues.append(f"镜头{index}的{label}无模型分析支撑，疑似虚构")
        if get_mapping(shot.get("beat")).get("error_ms") is None:
            null_issues.append(f"镜头{index}缺少节拍误差")
    add(
        "无空值冒充实测",
        not null_issues,
        (
            "所有报告来源镜头的实测字段均非空"
            if ma_complete
            else "模型分析未运行：实测字段非空，技法与动作均为空（未虚构）"
        ) if not null_issues else "；".join(null_issues),
    )

    speed_issues: list[str] = []
    for item in recipe_shots:
        shot = get_mapping(item)
        speed = get_mapping(shot.get("speed"))
        rate = speed.get("rate")
        if not is_number(rate) or float(rate) != 1.0:
            speed_issues.append(f"镜头{shot.get('shot_index', '未知')}不是常速")
    add(
        "变速处方一致性",
        not speed_issues,
        "所有镜头均为常速，变速处方仅保留在聚焦配方曲线中"
        if not speed_issues else "；".join(speed_issues),
    )

    fade_entries = [
        item for item in transitions if get_mapping(item).get("type") == "渐黑淡出"
    ]
    claim_texts: list[str] = []
    for key in ("notes", "checklist"):
        items = recipe.get(key)
        if isinstance(items, list):
            claim_texts += [
                item
                for item in items
                if isinstance(item, str) and "片尾残帧" in item and "渐黑淡出" in item
            ]
    fade_consistent = (len(fade_entries) > 0) == (len(claim_texts) > 0) == expected_fade
    add(
        "片尾渐黑说明与转场一致",
        fade_consistent,
        f"渐黑淡出条目 {len(fade_entries)} 条，说明与清单中的片尾渐黑要求 {len(claim_texts)} 处"
        + f"，报告侧判定应有渐黑：{'是' if expected_fade else '否'}"
        + ("，三方一致" if fade_consistent else "，存在不一致"),
    )

    return results


def main() -> int:
    if len(sys.argv) != 3:
        print("用法：python3 validate_recipe.py <report.json> <recipe.json>")
        return 2

    report, report_error = load_json(sys.argv[1])
    recipe, recipe_error = load_json(sys.argv[2])
    results = check_recipe(recipe, report, [error for error in (report_error, recipe_error) if error])

    passed = 0
    for ok, name, detail in results:
        print(f"{'通过' if ok else '不通过'}：{name}（{detail}）")
        passed += int(ok)

    total = len(results)
    outcome = "通过" if passed == total else "不通过"
    print(f"验证结果：{outcome}（{passed}/{total} 项）")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
