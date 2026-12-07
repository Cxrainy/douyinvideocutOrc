"""Standard-library client for per-shot video model analysis."""
import base64
import errno
import json
import math
import os
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


DEFAULT_BASE_URL = "https://opencode.ai/zen/go"
DEFAULT_MODEL = "gemini-4-argon"

_PLACEHOLDER_MARKERS = (
    "replace_me",
    "your-",
    "your_",
    "changeme",
    "example",
    "placeholder",
    "xxx",
)

_TECHNIQUES = {
    "节奏踩点剪辑",
    "快切蒙太奇",
    "动作衔接",
    "情绪递进剪辑",
    "首三秒钩子",
    "常规剪辑",
}

_CAMERA_ANGLES = {
    "平视",
    "俯视",
    "仰视",
    "特写",
    "近景",
    "中景",
    "远景",
}


class ModelCallError(Exception):
    """Model-call failure containing only a short, safe reason category."""

    def __init__(self, reason):
        self.reason = reason
        self.usage = None
        super().__init__(reason)


def _read_settings(base_dir):
    settings = {}
    env_path = os.path.join(os.fspath(base_dir), ".env")

    try:
        with open(env_path, "r", encoding="utf-8") as env_file:
            for line in env_file:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                if key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"):
                    settings[key] = value
    except OSError:
        pass

    for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        if key in os.environ:
            settings[key] = os.environ[key]

    settings["OPENAI_MODEL"] = (
        settings.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL
    )
    settings["OPENAI_BASE_URL"] = (
        settings.get("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL
    )
    return settings


def load_model_config(base_dir):
    """Load model settings, returning None when the API key is not usable."""
    settings = _read_settings(base_dir)
    api_key = settings.get("OPENAI_API_KEY", "").strip()
    lowered_key = api_key.lower()

    if not api_key or any(marker in lowered_key for marker in _PLACEHOLDER_MARKERS):
        return None

    return {
        "base_url": settings["OPENAI_BASE_URL"],
        "api_key": api_key,
        "model": settings["OPENAI_MODEL"],
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _is_timeout_error(exc):
    if isinstance(exc, TimeoutError):
        return True

    reason = getattr(exc, "reason", None)
    if isinstance(reason, TimeoutError):
        return True

    return any(
        isinstance(node, OSError) and node.errno == errno.ETIMEDOUT
        for node in (exc, reason)
    )


def _is_connection_level_error(exc):
    if _is_timeout_error(exc):
        return False

    pending = [exc]
    seen = set()

    while pending:
        node = pending.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))

        if isinstance(
            node,
            (
                ConnectionResetError,
                ConnectionRefusedError,
                socket.gaierror,
                ssl.SSLError,
            ),
        ):
            return True

        if isinstance(node, OSError) and node.errno in {
            errno.ECONNRESET,
            errno.ECONNREFUSED,
        }:
            return True

        if isinstance(node, urllib.error.URLError):
            pending.append(getattr(node, "reason", None))

        pending.append(getattr(node, "__cause__", None))
        pending.append(getattr(node, "__context__", None))

    return False


def _openers_for(url):
    openers = [
        (
            "direct",
            urllib.request.build_opener(
                _NoRedirectHandler(), urllib.request.ProxyHandler({})
            ),
        )
    ]
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if urllib.request.getproxies().get(scheme):
        openers.append(
            (
                "proxy",
                urllib.request.build_opener(
                    _NoRedirectHandler(), urllib.request.ProxyHandler()
                ),
            )
        )
    return openers


def _post_json(url, payload, api_key, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        },
        method="POST",
    )

    openers = _openers_for(url)
    for index, (name, opener) in enumerate(openers):
        try:
            with opener.open(request, timeout=timeout) as response:
                response_body = response.read()
            break
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                raise ModelCallError("请求被重定向") from None
            raise ModelCallError("模型服务请求失败") from None
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            if _is_timeout_error(exc):
                raise ModelCallError("请求超时") from None
            if _is_connection_level_error(exc):
                if index + 1 < len(openers):
                    continue
                raise ModelCallError("网络连接失败") from None
            raise ModelCallError("网络连接失败") from None

    try:
        return json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ModelCallError("响应格式无效") from None

def _make_prompt(shot_meta):
    metadata = {
        "时长秒": shot_meta.get("duration_s"),
        "光流运动": shot_meta.get("camera_movement", ""),
        "OCR文字": shot_meta.get("ocr_text", ""),
        "检测物体": shot_meta.get("objects", []),
        "最近节拍误差毫秒": shot_meta.get("nearest_beat_error_ms"),
    }
    return (
        "你看到的是一条抖音开箱视频中的一个镜头关键帧。"
        "请结合镜头元数据判断剪辑手法、拍摄角度并描述画面。"
        "镜头元数据："
        + json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
        + "。严格只输出 JSON，且必须恰好包含 technique、camera_angle、content、confidence 四个键。"
        "technique 只能是：节奏踩点剪辑、快切蒙太奇、动作衔接、情绪递进剪辑、首三秒钩子、常规剪辑。"
        "camera_angle 只能是：平视、俯视、仰视、特写、近景、中景、远景。"
        "content 是一句中文句子，描述画面；confidence 是 0 到 1 的数字。"
        "不要额外键、Markdown 或解释。"
    )


def _extract_responses_text(data):
    try:
        output = data["output"]
        content = output[0]["content"]
        texts = [
            item["text"]
            for item in content
            if item.get("type") == "output_text" and isinstance(item.get("text"), str)
        ]
        if not texts:
            texts = [
                item["text"]
                for item in content
                if isinstance(item.get("text"), str)
            ]
        if not texts:
            raise KeyError
        return "\n".join(texts)
    except (KeyError, IndexError, TypeError):
        raise ModelCallError("响应内容缺失") from None


def _extract_chat_text(data):
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ModelCallError("响应内容缺失") from None

    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts = [
            item["text"]
            for item in text
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    raise ModelCallError("响应内容无效")


def _usage_value(usage, key):
    value = usage.get(key, 0) if isinstance(usage, dict) else 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _parse_annotation(text):
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].strip().lower() in ("```", "```json"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    try:
        annotation = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        raise ModelCallError("模型返回的 JSON 无效") from None

    expected_keys = {"technique", "camera_angle", "content", "confidence"}
    if not isinstance(annotation, dict) or set(annotation) != expected_keys:
        raise ModelCallError("模型返回字段无效")
    if annotation["technique"] not in _TECHNIQUES:
        raise ModelCallError("模型返回的剪辑手法无效")
    if annotation["camera_angle"] not in _CAMERA_ANGLES:
        raise ModelCallError("模型返回的拍摄角度无效")
    if not isinstance(annotation["content"], str) or not annotation["content"].strip():
        raise ModelCallError("模型返回的画面描述无效")
    if isinstance(annotation["confidence"], bool) or not isinstance(
        annotation["confidence"], (int, float)
    ):
        raise ModelCallError("模型返回的置信度无效")
    if not math.isfinite(float(annotation["confidence"])):
        raise ModelCallError("模型返回的置信度无效")

    annotation["content"] = annotation["content"].strip()
    annotation["confidence"] = max(0.0, min(1.0, float(annotation["confidence"])))
    return annotation


def analyze_shot(
    base_url,
    api_key,
    model,
    frame_path,
    shot_meta,
    api_kind="responses",
    timeout=120,
):
    """Send one keyframe for analysis and return its annotation and token usage."""
    # Accept a BASE_URL with or without a trailing /v1 (the .env example
    # shows a /v1 suffix); endpoints below always append their own /v1/...
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[: -len("/v1")]
    try:
        with open(frame_path, "rb") as frame_file:
            image_b64 = base64.b64encode(frame_file.read()).decode("ascii")
    except OSError:
        raise ModelCallError("关键帧读取失败") from None

    prompt = _make_prompt(shot_meta)
    image_url = "data:image/jpeg;base64," + image_b64

    if api_kind == "responses":
        endpoint = base_url.rstrip("/") + "/v1/responses"
        payload = {
            "model": model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": image_url},
                    ],
                }
            ],
        }
        headers_payload = payload
    elif api_kind == "chat":
        endpoint = base_url.rstrip("/") + "/v1/chat/completions"
        headers_payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        }
    else:
        raise ModelCallError("模型接口类型无效")

    data = _post_json(endpoint, headers_payload, api_key, timeout)
    usage_data = data.get("usage", {}) if isinstance(data, dict) else {}
    if api_kind == "responses":
        input_key = "input_tokens"
        output_key = "output_tokens"
    else:
        input_key = "prompt_tokens"
        output_key = "completion_tokens"
    usage = {
        "input_tokens": _usage_value(usage_data, input_key),
        "output_tokens": _usage_value(usage_data, output_key),
    }
    try:
        if api_kind == "responses":
            text = _extract_responses_text(data)
        else:
            text = _extract_chat_text(data)
        annotation = _parse_annotation(text)
    except ModelCallError as exc:
        # Keep the tokens of a completed API response even when the
        # annotation itself is unusable, so totals stay accurate.
        exc.usage = usage
        raise
    return annotation, usage


def _reason_for_failure(exc):
    if isinstance(exc, ModelCallError):
        return exc.reason
    return "模型分析失败"


def fill_model_analysis(report, base_dir, frames_dir, api_kind="responses"):
    """Fill per-shot model annotations in a report without writing the report."""
    settings = _read_settings(base_dir)
    config = load_model_config(base_dir)

    if config is None:
        report["model_analysis"] = {
            "status": "skipped",
            "reason": "未配置模型密钥，请在 .env 中配置 OPENAI_API_KEY 后重新运行",
            "model": settings["OPENAI_MODEL"],
        }
        return {
            "status": "skipped",
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    annotations = {}
    failures = []
    calls = 0
    input_tokens = 0
    output_tokens = 0
    last_call_end = None

    for shot in report.get("shots", []):
        shot_index = shot.get("index")
        shot_meta = {
            "index": shot_index,
            "start_s": shot.get("start_s"),
            "end_s": shot.get("end_s"),
            "duration_s": shot.get("duration_s"),
            "camera_movement": shot.get("camera_movement", ""),
            "ocr_text": shot.get("ocr_text", ""),
            "objects": shot.get("objects", []),
            "nearest_beat_error_ms": shot.get("nearest_beat_error_ms"),
        }
        frame_path = os.path.join(os.fspath(frames_dir), f"shot_{shot_index}.jpg")

        for attempt in range(2):
            if last_call_end is not None:
                elapsed = time.monotonic() - last_call_end
                if elapsed < 0.5:
                    time.sleep(0.5 - elapsed)

            calls += 1
            try:
                annotation, usage = analyze_shot(
                    config["base_url"],
                    config["api_key"],
                    config["model"],
                    frame_path,
                    shot_meta,
                    api_kind=api_kind,
                    timeout=120,
                )
                input_tokens += usage["input_tokens"]
                output_tokens += usage["output_tokens"]
                annotations[str(shot_index)] = annotation
                last_call_end = time.monotonic()
                break
            except ModelCallError as exc:
                last_call_end = time.monotonic()
                if getattr(exc, "usage", None):
                    input_tokens += exc.usage.get("input_tokens", 0)
                    output_tokens += exc.usage.get("output_tokens", 0)
                if attempt == 0:
                    time.sleep(1.0)
                    last_call_end = time.monotonic()
                else:
                    failures.append({
                        "shot_index": shot_index,
                        "reason": _reason_for_failure(exc),
                    })
            except Exception:
                last_call_end = time.monotonic()
                if attempt == 0:
                    time.sleep(1.0)
                    last_call_end = time.monotonic()
                else:
                    failures.append({
                        "shot_index": shot_index,
                        "reason": "模型分析失败",
                    })

    recipe_steps = report.get("replication_recipe", {}).get("steps", [])
    steps_by_index = {
        str(step.get("shot_index")): step
        for step in recipe_steps
        if isinstance(step, dict)
    }
    for shot_index, annotation in annotations.items():
        step = steps_by_index.get(shot_index)
        if step is not None:
            step["model_note"] = (
                f"{annotation['technique']}，{annotation['camera_angle']}："
                f"{annotation['content']}"
            )

    status = "partial" if failures else "complete"
    report["model_analysis"] = {
        "status": status,
        "model": config["model"],
        "api_kind": api_kind,
        "shots": annotations,
        "failures": failures,
        "usage": {
            "calls": calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }
    return {
        "status": status,
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
