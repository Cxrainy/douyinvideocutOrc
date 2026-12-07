#!/usr/bin/env python3
"""Compare a reshoot report with an M2 replication recipe."""

import json
import math
import sys
from pathlib import Path
from typing import Any


MATCH_TYPE = "匹配转场（动作匹配）"
FADE_TYPE = "渐黑淡出"
TIME_TOLERANCE_S = 0.5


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


def get_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def shots_list(report: Any) -> list[dict[str, Any]]:
    if not isinstance(report, dict) or not isinstance(report.get("shots"), list):
        return []
    return [item for item in report["shots"] if isinstance(item, dict)]


def shot_index(shot: dict[str, Any]) -> int | None:
    return as_int(shot.get("index"))


def technique_for_shot(report: Any, index: int) -> tuple[str | None, bool]:
    """Return a technique and whether the model analysis contains it."""
    model_analysis = get_mapping(get_mapping(report).get("model_analysis"))
    model_shots = get_mapping(model_analysis.get("shots"))
    entry = model_shots.get(str(index))
    if not isinstance(entry, dict) or "technique" not in entry:
        return None, False
    technique = entry.get("technique")
    if not isinstance(technique, str):
        return None, False
    return technique, True


def cut_time_for_transition(transition: dict[str, Any]) -> tuple[Any, str]:
    exact = transition.get("cut_time_exact_s")
    if is_number(exact):
        return exact, "精确时间"
    return transition.get("cut_time_s"), "舍入时间"


def main() -> int:
    if len(sys.argv) != 3:
        print("用法：python3 verify_reshoot.py <recipe.json> <reshoot_report.json>")
        return 2

    recipe, recipe_error = load_json(sys.argv[1])
    report, report_error = load_json(sys.argv[2])
    errors = [error for error in (recipe_error, report_error) if error]
    if errors:
        for error in errors:
            print(f"错误：{error}")
        return 2

    recipe_obj = recipe if isinstance(recipe, dict) else {}
    report_obj = report if isinstance(report, dict) else {}
    transitions_value = recipe_obj.get("transitions")
    transitions = transitions_value if isinstance(transitions_value, list) else []
    report_shots = shots_list(report_obj)

    cut_transitions = [
        get_mapping(item)
        for item in transitions
        if get_mapping(item).get("type") != FADE_TYPE
    ]
    fade_transitions = [
        get_mapping(item)
        for item in transitions
        if get_mapping(item).get("type") == FADE_TYPE
    ]

    cut_passed = 0
    cut_total = len(cut_transitions) + len(fade_transitions)
    transition_passed = 0
    transition_decidable = 0
    max_error = 0.0
    overall_ok = True
    matched_reshoot_indices: set[int] = set()

    for transition in cut_transitions:
        cut_time, time_source = cut_time_for_transition(transition)
        target_index = as_int(transition.get("to_shot"))
        if not is_number(cut_time) or target_index is None:
            print(
                f"不通过：切点至镜头{target_index if target_index is not None else '未知'}"
                f"（配方切点时间或目标镜头编号缺失；使用{time_source}）"
            )
            overall_ok = False
            continue

        candidates = [
            shot for shot in report_shots
            if is_number(shot.get("start_s"))
        ]
        if not candidates:
            print(
                f"不通过：切点至镜头{target_index}"
                f"（复拍报告没有可用镜头起点；使用{time_source}）"
            )
            overall_ok = False
            continue

        closest = min(
            candidates,
            key=lambda shot: (abs(float(shot["start_s"]) - float(cut_time)), shot_index(shot) or 0),
        )
        actual_index = shot_index(closest)
        error_s = abs(float(closest["start_s"]) - float(cut_time))
        max_error = max(max_error, error_s)
        index_ok = actual_index == target_index
        time_ok = error_s <= TIME_TOLERANCE_S
        duplicate_match = actual_index is not None and actual_index in matched_reshoot_indices
        if actual_index is not None:
            matched_reshoot_indices.add(actual_index)
        time_ok_all = index_ok and time_ok and not duplicate_match
        if not time_ok_all:
            overall_ok = False

        model_analysis_missing = not isinstance(report_obj.get("model_analysis"), dict)
        target_technique, target_technique_known = technique_for_shot(report_obj, target_index)
        transition_decidable_for_cut = False
        transition_consistent = False
        if model_analysis_missing or not target_technique_known:
            transition_text = "转场无法判定（复拍报告缺少 model_analysis 或目标镜头 technique）"
            overall_ok = False
        else:
            technique, technique_known = (
                technique_for_shot(report_obj, actual_index)
                if actual_index is not None
                else (None, False)
            )
            if technique_known:
                transition_decidable_for_cut = True
                transition_decidable += 1
                expected_match = transition.get("type") == MATCH_TYPE
                transition_consistent = (technique == "动作衔接") == expected_match
                if transition_consistent:
                    transition_passed += 1
                    transition_text = "转场一致"
                else:
                    overall_ok = False
                    transition_text = "转场不一致"
            else:
                transition_text = "转场无法判定（实际匹配镜头缺少 technique）"
                overall_ok = False

        cut_ok = time_ok_all and transition_decidable_for_cut and transition_consistent
        if cut_ok:
            cut_passed += 1

        if not index_ok:
            index_text = f"最近镜头编号为{actual_index if actual_index is not None else '未知'}，应为{target_index}"
        else:
            index_text = f"命中镜头{target_index}"
        if duplicate_match:
            index_text += "；复拍镜头被重复匹配"
        time_text = "时间通过" if time_ok else "时间超差"
        print(
            f"{'通过' if cut_ok else '不通过'}：切点至镜头{target_index}"
            f"（{index_text}；误差 {error_s:.3f} 秒，{time_text}；使用{time_source}；{transition_text}）"
        )

    for transition in fade_transitions:
        final_shots = [shot for shot in report_shots if shot_index(shot) == 21]
        cut_time, time_source = cut_time_for_transition(transition)
        if not final_shots:
            print("不通过：渐黑淡出（复拍报告缺少 21 号片尾镜头；渐黑视觉效果需人工确认）")
            overall_ok = False
            continue

        final_shot = final_shots[0]
        duration = final_shot.get("duration_s")
        notes = final_shot.get("notes")
        if isinstance(notes, list):
            notes_text = "；".join(str(item) for item in notes)
        elif isinstance(notes, str):
            notes_text = notes
        else:
            notes_text = ""
        evidence_ok = (is_number(duration) and float(duration) <= 0.1) or any(
            marker in notes_text for marker in ("残帧", "渐黑")
        )
        start_time = final_shot.get("start_s")
        time_error = (
            abs(float(start_time) - float(cut_time))
            if is_number(start_time) and is_number(cut_time)
            else None
        )
        if time_error is not None:
            max_error = max(max_error, time_error)
        time_ok = time_error is not None and time_error <= TIME_TOLERANCE_S
        fade_ok = evidence_ok and time_ok
        if fade_ok:
            cut_passed += 1
        else:
            overall_ok = False

        if evidence_ok:
            evidence_text = "片尾时长或说明符合要求"
        elif not is_number(duration):
            evidence_text = "片尾时长缺失，且说明未包含“残帧”或“渐黑”"
        else:
            evidence_text = f"片尾时长为 {float(duration):.3f} 秒，且说明未包含“残帧”或“渐黑”"
        if time_error is None:
            timing_text = "无法核对渐黑切点时间"
        else:
            timing_text = (
                f"切点时间误差 {time_error:.3f} 秒"
                f"（{'通过' if time_ok else '超差'}；使用{time_source}）"
            )
        print(
            f"{'通过' if fade_ok else '不通过'}：渐黑淡出"
            f"（{evidence_text}；{timing_text}；渐黑视觉效果需人工确认）"
        )

    if not cut_transitions and not fade_transitions:
        overall_ok = False
        print("不通过：配方中没有可验证的切点")

    print(
        f"复拍验证结果：{'通过' if overall_ok else '不通过'}"
        f"（{cut_passed}/{cut_total} 切点，转场一致 {transition_passed}/{transition_decidable}，"
        f"最大误差 {max_error:.3f} 秒）"
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
