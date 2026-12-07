#!/usr/bin/env python3
"""Analyze a short video and write a Chinese editing-analysis report."""
import glob
import json
import math
import re
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
CACHE = BASE / "data" / "cache"
EXPORT = BASE / "data" / "export"
MAX_DURATION_S = 180


SCHEMA_VERSION = 1


def derive_human_review_required(
    report: dict[str, Any], review_overlay: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """从报告真实信号派生 human_review_required 清单（需求 §3.3/§6）。

    只使用报告已有数据与复核记录，不编造任何项。旧版报告文件本身没有该
    字段时，由复核 API 在读取时派生（报告原文件不动）。
    与 backend/app/review.py 中的同名函数逻辑一致，两处修改时须同步。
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
    与 backend/app/review.py 中的同名函数逻辑一致，两处修改时须同步。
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

def _stage(name):
    """Emit a real stage milestone for the frontend progress tracker.

    Printed only when the pipeline actually reaches that milestone, so the
    task progress reflects real work (never a timer). The frontend parses
    lines starting with "[STAGE] ".
    """
    print(f"[STAGE] {name}", flush=True)


def run(cmd, timeout=600):
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=True
    )


def probe(path):
    result = run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate",
        "-of", "json", str(path),
    ])
    data = json.loads(result.stdout)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), {}
    )

    def parse_rate(value):
        try:
            numerator, denominator = value.split("/")
            return float(numerator) / float(denominator)
        except (ValueError, AttributeError, ZeroDivisionError):
            return 0.0

    fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(
        stream.get("r_frame_rate")
    )
    return {
        "duration_s": duration,
        "fps": fps,
        "width": int(stream.get("width", 0) or 0),
        "height": int(stream.get("height", 0) or 0),
    }


def choose_video():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1]).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到视频：{path}")
        return path, probe(path)

    candidates = []
    for item in sorted(glob.glob(str(RAW / "*.mp4"))):
        path = Path(item)
        try:
            info = probe(path)
            if 0 < info["duration_s"] <= MAX_DURATION_S:
                candidates.append((info["duration_s"], path, info))
        except Exception:
            continue
    if not candidates:
        raise RuntimeError("没有找到时长不超过 180 秒且可读取的 MP4 视频。")
    _, path, info = min(candidates, key=lambda item: item[0])
    return path, info


def scene_threshold() -> float:
    """Use the process environment or project .env; default to 20.0 if unset or invalid."""
    raw = os.environ.get("SCENE_DETECTION_THRESHOLD")
    if raw is None:
        try:
            for line in (BASE / ".env").read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip() == "SCENE_DETECTION_THRESHOLD":
                    raw = value.strip()
                    break
        except OSError:
            pass

    try:
        value = float(raw) if raw is not None else 20.0
        return value if math.isfinite(value) else 20.0
    except (TypeError, ValueError):
        return 20.0


def scene_list(path, duration):
    import scenedetect

    video = scenedetect.open_video(str(path))
    manager = scenedetect.SceneManager()
    manager.add_detector(scenedetect.ContentDetector(threshold=scene_threshold()))
    manager.detect_scenes(video)
    scenes = manager.get_scene_list()
    result = [
        (max(0.0, start.get_seconds()), min(duration, end.get_seconds()))
        for start, end in scenes
        if end.get_seconds() > start.get_seconds()
    ]
    return result or [(0.0, duration)]


def _margin_confidence(margin):
    """Saturating-normalize an unbounded raw optical-flow margin (px per sampled interval) into confidence [0, 1], using a 1.0 px scale (margin 1.0 -> 0.5)."""
    if math.isnan(margin):
        return 0.0
    if math.isinf(margin):
        return 1.0
    return margin / (margin + 1.0)


def analyze_flow(cap, start_s, end_s, fps, width, height):
    start_frame = max(0, int(round(start_s * fps)))
    end_frame = max(start_frame + 1, int(round(end_s * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    previous = None
    samples = []
    frame_index = start_frame
    while frame_index < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if (frame_index - start_frame) % 10 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                h, w = gray.shape
                yy, xx = np.mgrid[:h, :w]
                rx = xx.astype(np.float32) - (w - 1) / 2.0
                ry = yy.astype(np.float32) - (h - 1) / 2.0
                radius = np.sqrt(rx * rx + ry * ry)
                radius[radius == 0] = 1.0
                radial = (flow[..., 0] * rx + flow[..., 1] * ry) / radius
                samples.append((
                    float(np.mean(magnitude)),
                    float(np.mean(flow[..., 0])),
                    float(np.mean(flow[..., 1])),
                    float(np.mean(radial)),
                ))
            previous = gray
        frame_index += 1

    if samples:
        magnitude, dx, dy, divergence = np.mean(samples, axis=0).tolist()
    else:
        magnitude, dx, dy, divergence = 0.0, 0.0, 0.0, 0.0

    margin = None
    if magnitude < 0.35:
        movement = "静止"
        confidence = max(0.0, 0.35 - magnitude) / 0.35
    elif divergence > 0.25:
        movement = "推近"
        margin = divergence - 0.25
    elif divergence < -0.25:
        movement = "拉远"
        margin = abs(divergence) - 0.25
    elif abs(dx) > abs(dy):
        movement = "横移"
        margin = abs(dx) - abs(dy)
    else:
        movement = "俯仰"
        margin = abs(dy) - abs(dx)

    if margin is not None:
        confidence = _margin_confidence(margin)

    return movement, float(confidence), float(magnitude)


def extract_middle_frame(cap, start_s, end_s, out_path, fps):
    middle = (start_s + end_s) / 2.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(middle * fps))))
    ok, frame = cap.read()
    if not ok:
        return False
    return bool(cv2.imwrite(str(out_path), frame))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    EXPORT.mkdir(parents=True, exist_ok=True)
    path, info = choose_video()
    if info["duration_s"] > MAX_DURATION_S:
        print("视频超过 180 秒，已跳过。")
        return 0

    stem = path.stem
    _stage("FFmpeg预处理")
    normalized = CACHE / f"norm_{path.name}"
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(path),
        "-vf", "scale=-2:720,fps=30", "-c:v", "libx264",
        "-preset", "veryfast", "-c:a", "aac", str(normalized),
    ])

    norm_info = probe(normalized)
    duration = (
        norm_info["duration_s"]
        if norm_info["duration_s"] > 0
        else info["duration_s"]
    )
    _stage("镜头切分")
    scenes = scene_list(normalized, duration)
    cap = cv2.VideoCapture(str(normalized))
    frame_root = CACHE / f"frames_{stem}"
    frame_root.mkdir(parents=True, exist_ok=True)

    _stage("音频节拍提取")
    wav = CACHE / f"audio_{stem}.wav"
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(normalized),
        "-vn", "-ac", "1", "-ar", "22050", str(wav),
    ])
    import librosa

    audio, sr = librosa.load(str(wav), sr=22050)
    tempo, beat_frames = librosa.beat.beat_track(y=audio, sr=sr)
    tempo_array = np.asarray(tempo)
    tempo_bpm = float(tempo_array.flat[0]) if tempo_array.size else 0.0
    beats_s = librosa.frames_to_time(beat_frames, sr=sr).astype(float).tolist()

    ocr = None
    model = None
    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    except Exception:
        pass
    try:
        from ultralytics import YOLO
        weights = BASE / "yolov8n.pt"
        if weights.is_file():
            model = YOLO(str(weights))
    except Exception:
        pass

    _stage("光流运镜分析")
    ocr_stage_done = False
    shots = []
    for index, (start_s, end_s) in enumerate(scenes, start=1):
        movement, confidence, magnitude = analyze_flow(
            cap, start_s, end_s, 30.0, info["width"], info["height"]
        )
        frame_path = frame_root / f"shot_{index}.jpg"
        frame_ok = extract_middle_frame(
            cap, start_s, end_s, frame_path, 30.0
        )
        ocr_text = ""
        objects = []
        if frame_ok and ocr is not None:
            try:
                ocr_out = ocr(str(frame_path))
                result = ocr_out[0] if ocr_out else None
                if result:
                    ocr_text = " ".join(
                        str(item[1]).strip() for item in result
                        if len(item) > 1 and str(item[1]).strip()
                    )
            except Exception:
                pass
        if ocr is not None and frame_ok and not ocr_stage_done:
            _stage("OCR字幕识别")
            ocr_stage_done = True
        if frame_ok and model is not None:
            try:
                predictions = model(str(frame_path), verbose=False)
                if predictions and predictions[0].boxes is not None:
                    names = predictions[0].names
                    class_ids = predictions[0].boxes.cls.cpu().numpy().astype(int)
                    objects = sorted({
                        str(names[int(class_id)]) for class_id in class_ids
                    })
            except Exception:
                pass

        beat_error = None
        if beats_s:
            beat_error = round(min(abs(start_s - beat) for beat in beats_s) * 1000)
        # M1 acceptance (requirements v1.3 section 11): a strong beat-aligned
        # cut must be within 150 ms of a beat. Shots that start at 0.0 have
        # no preceding beat, and sub-0.1s shots are residual slivers; flag
        # them instead of treating a large error as a measurement failure.
        beat_aligned = beat_error is not None and beat_error <= 150
        shot_notes = []
        if start_s == 0.0 and not beat_aligned:
            shot_notes.append("开场镜头，视频起始处无前置节拍")
        if (end_s - start_s) < 0.1:
            shot_notes.append("片尾残帧（不足 0.1 秒）")
        shots.append({
            "index": index,
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "duration_s": round(end_s - start_s, 3),
            "camera_movement": movement,
            "movement_confidence": round(confidence, 4),
            "mean_flow_magnitude": round(magnitude, 4),
            "nearest_beat_error_ms": beat_error,
            "beat_aligned": beat_aligned,
            "notes": shot_notes,
            "ocr_text": ocr_text,
            "objects": objects,
            "frame": str(frame_path.relative_to(BASE)),
        })

    cap.release()
    selling_points = []
    for shot in shots:
        if shot["ocr_text"] or shot["objects"]:
            reason = (
                "画面包含文字信息，可能用于突出商品卖点或关键信息。"
                if shot["ocr_text"] else
                "画面呈现清晰主体，可能构成商品或内容展示时刻。"
            )
            selling_points.append({
                "shot_index": shot["index"],
                "start_s": shot["start_s"],
                "reason": reason,
            })

    first_shot = shots[0] if shots else None
    first_3s_count = sum(shot["start_s"] < 3.0 for shot in shots)
    mean_duration = (
        float(np.mean([shot["duration_s"] for shot in shots])) if shots else 0.0
    )
    cuts_per_minute = (
        max(0, len(shots) - 1) / duration * 60.0 if duration > 0 else 0.0
    )
    if first_shot and first_shot["ocr_text"]:
        hook_assessment = "开场包含可识别文字，可用于快速传达主题；建议结合画面节奏强化前三秒信息。"
    elif first_shot and first_shot["camera_movement"] != "静止":
        hook_assessment = "开场存在镜头运动，有助于吸引注意；建议尽早呈现核心主体或主题。"
    else:
        hook_assessment = "开场较为平稳，可考虑在前三秒加入醒目主体、文字或节奏变化。"

    recipe_steps = [{
        "shot_index": shot["index"],
        "time_range_s": [shot["start_s"], shot["end_s"]],
        "camera_movement": shot["camera_movement"],
        "edit_note": "保留该镜头的主体信息，并按节奏衔接前后镜头。",
    } for shot in shots]

    report = {
        "schema_version": SCHEMA_VERSION,
        "video": {
            "file": path.name,
            "duration_s": round(duration, 3),
            "fps": round(info["fps"], 3),
            "width": info["width"],
            "height": info["height"],
        },
        "tempo_bpm": round(tempo_bpm, 2),
        "beat_count": len(beats_s),
        "beats_s": [round(beat, 4) for beat in beats_s],
        "shots": shots,
        "hook": {
            "first_3s_shot_count": first_3s_count,
            "first_shot_movement": first_shot["camera_movement"] if first_shot else None,
            "first_shot_ocr": first_shot["ocr_text"] if first_shot else "",
        },
        "selling_points": selling_points,
        "traffic_analysis": {
            "mean_shot_duration_s": round(mean_duration, 3),
            "cuts_per_minute": round(cuts_per_minute, 2),
            "hook_assessment": hook_assessment,
        },
        "replication_recipe": {"steps": recipe_steps},
        "model_analysis": {
            "status": "pending",
            "note": "per-shot technique and camera angle are filled in by the video-model step",
        },
    }

    _stage("AI语义分析")
    model_summary = None
    model_config = None
    api_kind = "responses"
    try:
        import model_client

        model_config = model_client.load_model_config(BASE)
        if model_config and "opencode.ai" not in model_config["base_url"].lower():
            api_kind = "chat"
        model_summary = model_client.fill_model_analysis(
            report, BASE, frame_root, api_kind=api_kind
        )
    except Exception as exc:
        reason = (
            exc.reason
            if model_config is not None
            and "model_client" in locals()
            and isinstance(exc, model_client.ModelCallError)
            else "模型分析发生异常，已跳过。"
        )
        report["model_analysis"] = {
            "status": "error",
            "model": model_config["model"] if model_config else "gemini-4-argon",
            "api_kind": api_kind,
            "reason": reason,
            "shots": {},
            "failures": [],
            "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
        }
        print(f"模型分析：error（{reason}）")
    if model_summary is not None:
        if model_summary["status"] == "skipped":
            print("模型分析：skipped（未配置模型密钥）")
        else:
            annotated = len(report["model_analysis"].get("shots", {}))
            failed = len(report["model_analysis"].get("failures", []))
            print(
                f"模型分析：{model_summary['status']}，已标注 {annotated} 个镜头，"
                f"失败 {failed} 个，输入 {model_summary['input_tokens']} tokens，"
                f"输出 {model_summary['output_tokens']} tokens"
            )

    # 需求 §3.3/§6：新报告直接带 human_review_required 清单与流量转化节；
    # 派生只用报告已有数据，不编造（模型分析未完成时对应项会如实出现）。
    report["human_review_required"] = derive_human_review_required(report)
    report["viral_conversion"] = build_viral_conversion_section(report)

    _stage("生成报告")
    report_path = EXPORT / f"{stem}_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    movement_counts = {}
    for shot in shots:
        movement = shot["camera_movement"]
        movement_counts[movement] = movement_counts.get(movement, 0) + 1
    counts_text = "、".join(
        f"{movement}{count}个" for movement, count in movement_counts.items()
    ) or "无镜头"
    print(
        f"视频：{path.name}；镜头数：{len(shots)}；"
        f"节奏：{tempo_bpm:.1f} BPM；镜头运动：{counts_text}；"
        f"报告：{report_path}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"分析失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
