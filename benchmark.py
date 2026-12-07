#!/usr/bin/env python3
"""M0 CPU benchmark: per-video timing for each analysis stage.
Runs in WSL2. Writes benchmark.json + benchmark_summary.txt in the project dir.
Stages: ffmpeg normalize, PySceneDetect, optical flow, librosa beats,
RapidOCR (3 frames), YOLOv8n (3 frames). Peak RSS recorded per stage.
OCR history: PaddleOCR dropped 2026-12-06 22:30 — paddlepaddle 3.3.1 hit a
oneDNN kernel error (ConvertPirAttribute2RuntimeAttribute, Double array
attribute) and 3.0.0 hit a PIR strides attribute error; switched to
rapidocr-onnxruntime (ONNX Runtime, no Paddle dependency)."""
import glob
import json
import math
import os
import resource
import subprocess
import sys
import time

BASE = os.path.expanduser("~/projects/douyin-project")
RAW = os.path.join(BASE, "data", "raw")
CACHE = os.path.join(BASE, "data", "cache")
os.makedirs(CACHE, exist_ok=True)

def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run(cmd, timeout=600):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return time.time() - t0, r

def duration_s(path):
    """Video duration in seconds via ffprobe; 0.0 if it cannot be read."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0

def scene_threshold():
    """Use the process environment or project .env; default to 20.0 if unset or invalid."""
    raw = os.environ.get("SCENE_DETECTION_THRESHOLD")
    if raw is None:
        try:
            with open(os.path.join(BASE, ".env"), encoding="utf-8") as env_file:
                for line in env_file:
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


# User decision 2026-12-06 22:09: skip videos over 180 s to save time.
# The 193 s sample is above the 3-minute guidance and is the optical-flow
# bottleneck (~130 s per run).
MAX_DURATION_S = 180

results = []
for path in sorted(glob.glob(os.path.join(RAW, "*.mp4"))):
    name = os.path.basename(path)
    dur = duration_s(path)
    if dur > MAX_DURATION_S:
        print(f"=== {name} === skipped ({dur:.0f} s, over {MAX_DURATION_S} s)",
              flush=True)
        continue
    rec = {"file": name, "stages": {}}
    print(f"=== {name} ===", flush=True)
    norm = os.path.join(CACHE, "norm_" + name)
    # 1. ffmpeg normalize to 720p/30fps
    try:
        dt, r = run(["ffmpeg", "-y", "-v", "error", "-i", path,
                     "-vf", "scale=-2:720,fps=30", "-c:v", "libx264",
                     "-preset", "veryfast", "-c:a", "aac", norm])
        rec["stages"]["ffmpeg_normalize_s"] = round(dt, 1)
        print("  ffmpeg:", round(dt, 1), "s", flush=True)
    except Exception as e:
        rec["stages"]["ffmpeg_normalize_s"] = None
        rec["stages"]["ffmpeg_error"] = str(e)
        print("  ffmpeg FAILED:", e, flush=True)
        results.append(rec)
        continue
    # 2. scene detection
    try:
        import scenedetect
        t0 = time.time()
        video = scenedetect.open_video(norm)
        sm = scenedetect.SceneManager()
        sm.add_detector(scenedetect.ContentDetector(threshold=scene_threshold()))
        sm.detect_scenes(video)
        # Without cuts, get_scene_list() is empty and records 0 scenes; this counts one full-length scene without changing cut videos.
        scenes = sm.get_scene_list(start_in_scene=True)
        rec["stages"]["scenedetect_s"] = round(time.time() - t0, 1)
        rec["stages"]["scene_count"] = len(scenes)
        print("  scenedetect:", rec["stages"]["scenedetect_s"], "s, scenes:", len(scenes), flush=True)
    except Exception as e:
        rec["stages"]["scenedetect_s"] = None
        print("  scenedetect FAILED:", e, flush=True)
    # 3. optical flow (Lucas-Kanade on every 10th frame)
    try:
        import cv2
        import numpy as np
        t0 = time.time()
        cap = cv2.VideoCapture(norm)
        prev = None
        frames = 0
        mags = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            if frames % 10 != 0:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mags.append(float(np.mean(mag)))
            prev = gray
        cap.release()
        rec["stages"]["optical_flow_s"] = round(time.time() - t0, 1)
        rec["stages"]["flow_frames"] = len(mags)
        print("  optical_flow:", rec["stages"]["optical_flow_s"], "s", flush=True)
    except Exception as e:
        rec["stages"]["optical_flow_s"] = None
        print("  optical_flow FAILED:", e, flush=True)
    # 4. librosa beats (extract audio, beat track)
    try:
        import librosa
        t0 = time.time()
        wav = os.path.join(CACHE, "audio_" + os.path.splitext(name)[0] + ".wav")
        run(["ffmpeg", "-y", "-v", "error", "-i", norm, "-vn", "-ac", "1", "-ar", "22050", wav])
        y, sr = librosa.load(wav, sr=22050)
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        import numpy as np
        tempo_arr = np.asarray(tempo)
        tempo_val = float(tempo_arr.flat[0]) if tempo_arr.size else 0.0
        rec["stages"]["librosa_s"] = round(time.time() - t0, 1)
        rec["stages"]["tempo"] = tempo_val
        rec["stages"]["beat_count"] = int(len(beats))
        print("  librosa:", rec["stages"]["librosa_s"], "s, tempo:", round(tempo_val, 1), flush=True)
    except Exception as e:
        rec["stages"]["librosa_s"] = None
        print("  librosa FAILED:", e, flush=True)
    rec["peak_rss_mb"] = round(peak_mb(), 0)
    results.append(rec)

# 5+6. OCR and YOLO on 3 sampled frames of the shortest video processed this run.
# Use the shortest processed video, breaking ties by filename; extract frames at
# fixed 25/50/75% timestamps with ffmpeg fast seek so runs are comparable.
extra = {}
try:
    if not results:
        extra["extra_error"] = "no videos processed"
    else:
        candidates = []
        for r in results:
            name = r["file"]
            raw_path = os.path.join(RAW, name)
            candidates.append((duration_s(raw_path), name))

        source_duration, source_name = min(candidates, key=lambda item: (item[0], item[1]))
        norm_file = os.path.join(CACHE, "norm_" + source_name)
        stem = os.path.splitext(os.path.basename(source_name))[0]
        fractions = [(0.25, "25"), (0.50, "50"), (0.75, "75")]
        timestamps = [source_duration * fraction for fraction, _ in fractions]
        extra["ocr_yolo_source"] = source_name
        extra["frame_timestamps_s"] = [round(t, 2) for t in timestamps]

        frames = []
        for timestamp, (_, suffix) in zip(timestamps, fractions):
            frame_path = os.path.join(CACHE, f"frame_{stem}_{suffix}.jpg")
            _, proc = run(
                [
                    "ffmpeg", "-y", "-ss", str(timestamp), "-i", norm_file,
                    "-frames:v", "1", "-q:v", "2", frame_path,
                ],
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg frame extraction failed: {(proc.stderr or '')[-200:]}"
                )
            if not os.path.exists(frame_path) or os.path.getsize(frame_path) == 0:
                raise RuntimeError(f"ffmpeg frame extraction failed: frame missing or empty: {frame_path}")
            frames.append(frame_path)

        try:
            from rapidocr_onnxruntime import RapidOCR
            t0 = time.time()
            ocr = RapidOCR()
            for p in frames:
                ocr(p)
            extra["rapidocr_3frames_s"] = round(time.time() - t0, 1)
            print("rapidocr 3 frames:", extra["rapidocr_3frames_s"], "s", flush=True)
        except Exception as e:
            extra["rapidocr_error"] = str(e)[:200]
            print("rapidocr FAILED:", str(e)[:200], flush=True)

        try:
            from ultralytics import YOLO
            t0 = time.time()
            model = YOLO("yolov8n.pt")
            for p in frames:
                model(p, verbose=False)
            extra["yolov8n_3frames_s"] = round(time.time() - t0, 1)
            print("yolov8n 3 frames:", extra["yolov8n_3frames_s"], "s", flush=True)
        except Exception as e:
            extra["yolov8_error"] = str(e)[:200]
            print("yolov8 FAILED:", str(e)[:200], flush=True)
except Exception as e:
    extra["extra_error"] = str(e)[:200]

out = {"videos": results, "extra": extra}
with open(os.path.join(BASE, "benchmark.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
with open(os.path.join(BASE, "benchmark_summary.txt"), "w", encoding="utf-8") as f:
    for r in results:
        f.write(f"{r['file']}\n")
        for k, v in r["stages"].items():
            f.write(f"  {k}: {v}\n")
        f.write(f"  peak_rss_mb: {r.get('peak_rss_mb')}\n")
    f.write("extra:\n")
    for k, v in extra.items():
        f.write(f"  {k}: {v}\n")
print("=== BENCHMARK DONE ===", flush=True)
