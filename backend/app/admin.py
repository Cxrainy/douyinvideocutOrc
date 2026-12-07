"""Admin and model settings router for configuring and verifying OpenAI-compatible endpoints."""

import hashlib
import ipaddress
import json
import logging
import os
import socket
import errno
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import get_settings, parse_scene_detection_threshold

logger = logging.getLogger(__name__)

router = APIRouter()

_TARGET_KEYS = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "SCENE_DETECTION_THRESHOLD")
_PLACEHOLDER_MARKERS = (
    "replace_me",
    "your-",
    "your_",
    "changeme",
    "example",
    "placeholder",
    "xxx",
)
_DEFAULT_MODEL = "gemini-4-argon"
_PLACEHOLDER_KEY = "replace_me"
_EFFECTIVE_NOTE = "保存后立即生效，无需重启服务"


def _project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parents[2]


def _env_path() -> Path:
    """Return the path to the root .env file."""
    return _project_root() / ".env"


def _static_dir() -> Path:
    """Return the path to the static files directory."""
    return Path(__file__).resolve().parent / "static"


def _strip_quotes(val: str) -> str:
    """Strip matching surrounding single or double quotes from a string."""
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def _is_placeholder(value: Optional[str]) -> bool:
    """Return True if the value is empty or contains any known placeholder marker."""
    if not value or not value.strip():
        return True
    lower_val = value.strip().lower()
    return any(marker in lower_val for marker in _PLACEHOLDER_MARKERS)


def mask_key(key: Optional[str]) -> Optional[str]:
    """Mask an API key for safe display, keeping only the first and last 4 characters."""
    if not key:
        return None
    s = key.strip()
    if not s:
        return None
    if len(s) <= 8:
        return "••••••••"
    return f"{s[:4]}••••{s[-4:]}"


def _read_env_file() -> Dict[str, str]:
    """Read the target OPENAI_* keys from the .env file."""
    path = _env_path()
    result: Dict[str, str] = {}
    if not path.is_file():
        return result

    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return result

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        k = k.strip()
        if k in _TARGET_KEYS:
            result[k] = _strip_quotes(v)
    return result


def _write_env_file(updates: Dict[str, str]) -> None:
    """Atomically update target keys in .env while preserving all other lines and comments."""
    path = _env_path()
    existing_lines: list[str] = []
    if path.is_file():
        try:
            existing_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="读取配置文件失败") from exc

    filtered_updates = {k: v for k, v in updates.items() if k in _TARGET_KEYS}
    seen_keys: set[str] = set()
    new_lines: list[str] = []

    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k, _ = stripped.split("=", 1)
            k_clean = k.strip()
            if k_clean in filtered_updates:
                if k_clean not in seen_keys:
                    new_lines.append(f"{k_clean}={filtered_updates[k_clean]}\n")
                    seen_keys.add(k_clean)
                continue
        new_lines.append(line)

    if new_lines and not new_lines[-1].endswith(("\n", "\r")):
        new_lines[-1] += "\n"

    for k in _TARGET_KEYS:
        if k in filtered_updates and k not in seen_keys:
            new_lines.append(f"{k}={filtered_updates[k]}\n")
            seen_keys.add(k)

    parent_dir = path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_path_str = tempfile.mkstemp(dir=str(parent_dir), prefix=".env.tmp.")
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise HTTPException(status_code=500, detail="写入配置文件失败") from exc


def _effective_config() -> Dict[str, str]:
    """Compute effective configuration where os.environ overrides .env values."""
    env_file_vals = _read_env_file()
    eff: Dict[str, str] = {}
    for k in _TARGET_KEYS:
        val = env_file_vals.get(k, "")
        if k in os.environ:
            val = os.environ[k]
        eff[k] = val.strip()
    return eff


def analyzer_env() -> Dict[str, str]:
    """Build environment dictionary for analyzer subprocesses with fresh .env values."""
    env = os.environ.copy()
    file_vals = _read_env_file()
    for k in _TARGET_KEYS:
        if k in file_vals:
            env[k] = file_vals[k]
    return env


def _build_model_settings_response() -> Dict[str, Any]:
    """Construct the standard response payload for model configuration endpoints."""
    eff = _effective_config()
    raw_url = eff.get("OPENAI_BASE_URL", "")
    raw_key = eff.get("OPENAI_API_KEY", "")
    raw_model = eff.get("OPENAI_MODEL", "")

    base_url = raw_url if not _is_placeholder(raw_url) else None
    model = raw_model if raw_model and not _is_placeholder(raw_model) else _DEFAULT_MODEL
    api_key_configured = not _is_placeholder(raw_key)
    api_key_masked = mask_key(raw_key) if api_key_configured else None
    configured = bool(base_url and api_key_configured)

    return {
        "configured": configured,
        "base_url": base_url,
        "model": model,
        "api_key_masked": api_key_masked,
        "api_key_configured": api_key_configured,
        "needs_restart": False,
        "note": _EFFECTIVE_NOTE,
    }


def _validate_http_url(url: str) -> str:
    """Validate that a string is a syntactically valid HTTP/HTTPS URL within length limits."""
    if not isinstance(url, str):
        raise HTTPException(status_code=400, detail="接口地址格式无效")
    cleaned = url.strip()
    if not cleaned or len(cleaned) > 500:
        raise HTTPException(status_code=400, detail="接口地址长度需在 1 到 500 字符之间")
    if any(ch.isspace() for ch in cleaned):
        raise HTTPException(status_code=400, detail="接口地址不能包含空格")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="接口地址必须以 http:// 或 https:// 开头")
    return cleaned


def _hot_reload_env(updates: Dict[str, str]) -> None:
    """Update os.environ and clear cached settings."""
    for k, v in updates.items():
        if k in _TARGET_KEYS:
            os.environ[k] = v
    try:
        get_settings.cache_clear()
    except Exception:
        pass


_TEST_PASS_TTL_SECONDS = 600
_LAST_TEST_PASS: Dict[str, Any] = {}
_TEST_LOCK = threading.Lock()

_PROBE_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_MAX_PROBE_RESPONSE_BYTES = 1024 * 1024


def _normalize_model(raw: Optional[str]) -> str:
    """Return normalized model string or default if empty."""
    cleaned = (raw or "").strip()
    return cleaned if cleaned else _DEFAULT_MODEL


def _test_fingerprint(base_url: str, api_key: str, model: str) -> str:
    """Compute SHA-256 fingerprint for tested connection credentials."""
    norm_base = (base_url or "").strip()
    norm_key = (api_key or "").strip()
    norm_model = _normalize_model(model)
    raw = f"{norm_base}\n{norm_key}\n{norm_model}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _record_test_pass(fingerprint: str) -> None:
    """Record a successful test connection fingerprint with timestamp."""
    with _TEST_LOCK:
        _LAST_TEST_PASS.clear()
        _LAST_TEST_PASS["fingerprint"] = fingerprint
        _LAST_TEST_PASS["at"] = time.monotonic()


def _has_valid_test_pass(base_url: str, api_key: str, model: str) -> bool:
    """Verify if the given parameters have passed connection test within TTL."""
    expected = _test_fingerprint(base_url, api_key, model)
    now = time.monotonic()
    with _TEST_LOCK:
        stored_fp = _LAST_TEST_PASS.get("fingerprint")
        stored_at = _LAST_TEST_PASS.get("at")
        if not stored_fp or stored_at is None:
            return False
        if stored_fp != expected:
            return False
        if (now - float(stored_at)) >= _TEST_PASS_TTL_SECONDS:
            return False
        return True


def _clear_test_pass() -> None:
    """Clear stored connection test pass state."""
    with _TEST_LOCK:
        _LAST_TEST_PASS.clear()


class ModelSettingsPayload(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


class ModelTestPayload(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None


@router.get("/settings", include_in_schema=False)
def get_settings_page() -> FileResponse:
    """Serve the administration HTML interface."""
    html_path = _static_dir() / "admin.html"
    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="管理页面不存在")
    return FileResponse(html_path, media_type="text/html")


@router.get("/api/v1/settings/model")
def get_model_settings() -> Dict[str, Any]:
    """Return the current effective model configuration with a masked API key."""
    return _build_model_settings_response()


@router.post("/api/v1/settings/model")
def save_model_settings(payload: ModelSettingsPayload) -> Dict[str, Any]:
    """Validate and persist model configuration after verifying recent connection test pass."""
    base_url = _validate_http_url(payload.base_url or "")

    api_key = (payload.api_key or "").strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="密钥不能为空")
    if len(api_key) < 8 or len(api_key) > 500:
        raise HTTPException(status_code=400, detail="密钥长度需在 8 到 500 字符之间")
    if "\n" in api_key or "\r" in api_key:
        raise HTTPException(status_code=400, detail="密钥包含非法字符")
    lowered_key = api_key.lower()
    if any(marker in lowered_key for marker in _PLACEHOLDER_MARKERS):
        raise HTTPException(status_code=400, detail="请提供有效的密钥，不能使用占位符")

    model = _normalize_model(payload.model)
    if len(model) > 100 or "\n" in model or "\r" in model:
        raise HTTPException(status_code=400, detail="模型名称长度不能超过 100 字符且不能包含换行")

    if not _has_valid_test_pass(base_url, api_key, model):
        raise HTTPException(
            status_code=400,
            detail="请先点击「测试连接」，测试通过后再保存",
        )

    updates = {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY": api_key,
        "OPENAI_MODEL": model,
    }
    _write_env_file(updates)
    _hot_reload_env(updates)
    _clear_test_pass()
    logger.info("模型配置已更新")
    return _build_model_settings_response()



@router.post("/api/v1/settings/model/clear")
def clear_model_settings() -> Dict[str, Any]:
    """Clear the stored API key in .env and memory.

    The key is reset to the documented placeholder value (not an empty
    string) so that get_settings() — which requires a non-empty
    OPENAI_API_KEY — keeps working for the rest of the backend.
    A placeholder value counts as 'not configured' everywhere.
    """
    eff = _effective_config()
    updates = {
        "OPENAI_BASE_URL": eff.get("OPENAI_BASE_URL", ""),
        "OPENAI_API_KEY": _PLACEHOLDER_KEY,
        "OPENAI_MODEL": eff.get("OPENAI_MODEL", "") or _DEFAULT_MODEL,
    }
    _write_env_file(updates)
    _hot_reload_env({"OPENAI_API_KEY": _PLACEHOLDER_KEY})
    _clear_test_pass()
    logger.info("模型配置已更新")

    return _build_model_settings_response()


PROBE_SOCKET_TIMEOUT_S = 15
PROBE_DIRECT_SOCKET_TIMEOUT_S = 6
PROBE_TOTAL_DEADLINE_S = 25
_PROBE_SEMAPHORE = threading.BoundedSemaphore(4)


class _ProbeTimeout(Exception):
    pass


class _ProbeUnreachable(Exception):
    pass


class _ProbeUnexpected(Exception):
    pass


def _register_probe_socket(result, resp):
    try:
        fp = getattr(resp, "fp", None)
        raw = getattr(fp, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            result["socket"] = sock
    except Exception:
        pass


def _close_probe_socket(result):
    try:
        sock = result.get("socket")
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
    except Exception:
        pass


def _probe_exception_is_timeout(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (TimeoutError, socket.timeout)):
            return True
        if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ETIMEDOUT:
            return True
        if isinstance(exc, urllib.error.URLError):
            exc = getattr(exc, "reason", None)
            continue
        return False
    return False


def _raise_probe_exception(exc):
    if _probe_exception_is_timeout(exc):
        raise _ProbeTimeout() from exc
    if isinstance(exc, (urllib.error.URLError, OSError)):
        raise _ProbeUnreachable() from exc
    raise _ProbeUnexpected() from exc


def _probe_exception_is_connection_level(exc):
    if _probe_exception_is_timeout(exc):
        return False

    seen = set()
    pending = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))

        if isinstance(
            current,
            (
                ConnectionResetError,
                ConnectionRefusedError,
                socket.gaierror,
                ssl.SSLError,
            ),
        ):
            return True
        if isinstance(current, OSError) and getattr(current, "errno", None) in {
            errno.ECONNRESET,
            errno.ECONNREFUSED,
        }:
            return True

        if isinstance(current, urllib.error.URLError):
            pending.append(getattr(current, "reason", None))
        pending.append(getattr(current, "__cause__", None))
        pending.append(getattr(current, "__context__", None))

    return False


def _probe_openers_for(url):
    openers = [
        ("direct", urllib.request.build_opener(urllib.request.ProxyHandler({})))
    ]
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if urllib.request.getproxies().get(scheme):
        openers.append(("proxy", urllib.request.build_opener(urllib.request.ProxyHandler())))
    return openers


def _probe_target_is_public(req):
    """The host's no_proxy scope covers loopback/private addresses, so a proxy retry is only meaningful for public targets."""
    host = urllib.parse.urlsplit(req.full_url).hostname or ""
    if host == "localhost":
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return True


def _probe_exchange(openers, req):
    result = {}

    if isinstance(openers, list):
        normalized_openers = []
        for index, item in enumerate(openers):
            if isinstance(item, (tuple, list)) and len(item) == 2:
                name, opener = item
            else:
                name, opener = ("direct" if index == 0 else "proxy"), item
            normalized_openers.append((name, opener))
    else:
        normalized_openers = [("direct", openers)]

    proxy_retry_applies = len(normalized_openers) > 1 and _probe_target_is_public(req)

    def raise_probe_exception_with_via(exc):
        try:
            _raise_probe_exception(exc)
        except (_ProbeTimeout, _ProbeUnreachable, _ProbeUnexpected) as probe_exc:
            probe_exc.via = result.get("via", "direct")
            raise

    def exchange():
        try:
            for index, (name, opener) in enumerate(normalized_openers):
                result["via"] = name
                result.pop("socket", None)
                attempt_timeout = (
                    PROBE_DIRECT_SOCKET_TIMEOUT_S
                    if index == 0 and proxy_retry_applies
                    else PROBE_SOCKET_TIMEOUT_S
                )
                try:
                    try:
                        resp = opener.open(req, timeout=attempt_timeout)
                        _register_probe_socket(result, resp)
                        with resp:
                            result["value"] = (
                                "response",
                                getattr(resp, "status", 200),
                                resp.read(_MAX_PROBE_RESPONSE_BYTES),
                            )
                    except urllib.error.HTTPError as exc:
                        _register_probe_socket(result, exc)
                        try:
                            err_bytes = exc.read(_MAX_PROBE_RESPONSE_BYTES)
                        except Exception as read_exc:
                            if _probe_exception_is_timeout(read_exc):
                                result["error"] = read_exc
                                break
                            err_bytes = b""
                        result["value"] = ("http_error", exc.code, err_bytes)
                except Exception as exc:
                    if (
                        index + 1 < len(normalized_openers)
                        and (
                            _probe_exception_is_connection_level(exc)
                            or (
                                proxy_retry_applies
                                and _probe_exception_is_timeout(exc)
                            )
                        )
                    ):
                        continue
                    result["error"] = exc
                    break

                if "value" in result or "error" in result:
                    break
        finally:
            _PROBE_SEMAPHORE.release()

    if not _PROBE_SEMAPHORE.acquire(timeout=PROBE_TOTAL_DEADLINE_S):
        timeout_exc = _ProbeTimeout()
        timeout_exc.via = result.get("via", "direct")
        raise timeout_exc

    try:
        worker = threading.Thread(target=exchange, daemon=True)
    except Exception as exc:
        _PROBE_SEMAPHORE.release()
        raise_probe_exception_with_via(exc)

    try:
        worker.start()
    except Exception as exc:
        _PROBE_SEMAPHORE.release()
        raise_probe_exception_with_via(exc)

    try:
        worker.join(timeout=PROBE_TOTAL_DEADLINE_S)
    except Exception as exc:
        raise_probe_exception_with_via(exc)

    if worker.is_alive():
        _close_probe_socket(result)
        timeout_exc = _ProbeTimeout()
        timeout_exc.via = result.get("via", "direct")
        raise timeout_exc

    if "error" in result:
        raise_probe_exception_with_via(result["error"])
    if "value" not in result:
        unexpected_exc = _ProbeUnexpected()
        unexpected_exc.via = result.get("via", "direct")
        raise unexpected_exc
    return result["value"] + (result.get("via", "direct"),)


@router.post("/api/v1/settings/model/test")
def test_model_connection(payload: ModelTestPayload) -> Dict[str, Any]:
    """Probe OpenAI-compatible chat completions endpoint with a 1x1 image input."""
    base_url = _validate_http_url(payload.base_url or "")
    api_key = (payload.api_key or "").strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="密钥不能为空")
    if "\n" in api_key or "\r" in api_key:
        raise HTTPException(status_code=400, detail="密钥格式不正确")

    model = _normalize_model(payload.model)
    if "\n" in model or "\r" in model or len(model) > 100:
        raise HTTPException(status_code=400, detail="模型名称格式不正确")

    # Accept a BASE_URL with or without a trailing /v1 (the .env example
    # shows a /v1 suffix); the endpoint path always appends its own /v1/...
    stripped_base = base_url.rstrip("/")
    if stripped_base.endswith("/v1"):
        target_url = stripped_base + "/chat/completions"
    else:
        target_url = stripped_base + "/v1/chat/completions"
    request_payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "这张图片里有什么？只用一个词回答。"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{_PROBE_PNG_BASE64}"
                        },
                    },
                ],
            }
        ],
        "max_tokens": 16,
        "temperature": 0,
    }
    body_bytes = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "FastAPI-Model-Probe/1.0",
    }

    req = urllib.request.Request(
        target_url, data=body_bytes, headers=headers, method="POST"
    )

    # Direct connection first: loopback/private targets must not go through
    # the host proxy (it returns 502 for them). If the direct attempt fails
    # at the connection level, the exchange retries once via the system
    # proxy, which is how this host reaches public endpoints.
    openers = _probe_openers_for(target_url)
    via = "direct"

    try:
        exchange_kind, status_code, response_bytes, via = _probe_exchange(openers, req)
        if exchange_kind == "http_error":
            raw_bytes = b""
            err_text = response_bytes.decode("utf-8", errors="ignore").lower()

            if status_code in (401, 403):
                reason = "bad_key"
                message = "密钥无效或未授权"
            elif status_code == 404:
                reason = "not_found"
                message = "接口地址或模型不存在，请检查地址与模型名称"
            elif status_code == 402:
                reason = "quota"
                message = "额度不足"
            elif status_code == 429:
                reason = "quota"
                message = "额度不足或请求过于频繁"
            elif status_code == 400:
                image_keywords = (
                    "image",
                    "图片",
                    "vision",
                    "unsupported media",
                    "invalid image",
                    "multimodal",
                    "image_url",
                )
                quota_keywords = (
                    "quota",
                    "balance",
                    "insufficient",
                    "billing",
                    "credit",
                    "arrears",
                )
                if any(k in err_text for k in image_keywords):
                    reason = "image_unsupported"
                    message = "模型不支持图片输入"
                elif any(k in err_text for k in quota_keywords):
                    reason = "quota"
                    message = "额度不足"
                else:
                    reason = "bad_request"
                    message = "请求被拒绝，请检查地址、密钥与模型名称"
            elif 500 <= status_code < 600:
                reason = "server_error"
                message = "模型服务暂时不可用，请稍后重试"
            else:
                reason = "bad_request"
                message = "请求被拒绝，请检查地址、密钥与模型名称"

            logger.info("Model connection test failed: reason=%s, status=%s", reason, status_code)
            return {
                "ok": False,
                "http_status": status_code,
                "reason": reason,
                "message": message,
                "via": via,
            }
        raw_bytes = response_bytes
    except _ProbeTimeout as exc:
        via = getattr(exc, "via", via)
        logger.info("Model connection test failed: reason=timeout")
        return {
            "ok": False,
            "http_status": None,
            "reason": "timeout",
            "message": "连接超时，请检查接口地址或稍后重试",
            "via": via,
        }
    except _ProbeUnreachable as exc:
        via = getattr(exc, "via", via)
        logger.info("Model connection test failed: reason=unreachable")
        return {
            "ok": False,
            "http_status": None,
            "reason": "unreachable",
            "message": "无法连接该地址，请检查接口地址",
            "via": via,
        }
    except Exception as exc:
        via = getattr(exc, "via", via)
        logger.info("Model connection test failed: reason=bad_response, status=200")
        return {
            "ok": False,
            "http_status": 200,
            "reason": "bad_response",
            "message": "响应格式异常，模型可能不支持图片输入",
            "via": via,
        }

    if status_code != 200:
        logger.info("Model connection test failed: reason=bad_response, status=%s", status_code)
        return {
            "ok": False,
            "http_status": status_code,
            "reason": "bad_response",
            "message": "响应格式异常，模型可能不支持图片输入",
            "via": via,
        }

    try:
        parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except Exception:
        logger.info("Model connection test failed: reason=bad_response, status=200")
        return {
            "ok": False,
            "http_status": 200,
            "reason": "bad_response",
            "message": "响应格式异常，模型可能不支持图片输入",
            "via": via,
        }

    choices = parsed.get("choices") if isinstance(parsed, dict) else None
    content = None
    if isinstance(choices, list) and len(choices) > 0 and isinstance(choices[0], dict):
        msg_obj = choices[0].get("message")
        if isinstance(msg_obj, dict):
            content = msg_obj.get("content")

    if not isinstance(content, str) or not content.strip():
        logger.info("Model connection test failed: reason=bad_response, status=200")
        return {
            "ok": False,
            "http_status": 200,
            "reason": "bad_response",
            "message": "响应格式异常，模型可能不支持图片输入",
            "via": via,
        }

    _record_test_pass(_test_fingerprint(base_url, api_key, model))
    logger.info("Model connection test succeeded: reason=ok")
    return {
        "ok": True,
        "http_status": 200,
        "reason": "ok",
        "message": "连接成功，模型支持图片输入",
        "via": via,
    }



class SceneThresholdPayload(BaseModel):
    value: Any = None


def _validate_scene_threshold(value: Any) -> int:
    if isinstance(value, bool):
        parsed_value = None
    elif isinstance(value, int):
        parsed_value = value
    elif isinstance(value, str):
        stripped_value = value.strip()
        if stripped_value.isdigit():
            try:
                parsed_value = int(stripped_value)
            except ValueError:
                parsed_value = None
        else:
            parsed_value = None
    else:
        parsed_value = None

    if parsed_value is None or not 1 <= parsed_value <= 100:
        raise HTTPException(
            status_code=400,
            detail="切点检测阈值必须是 1 到 100 之间的整数",
        )
    return parsed_value



@router.post("/api/v1/settings/scene-threshold")
def save_scene_threshold(payload: SceneThresholdPayload) -> Dict[str, Any]:
    """Save the scene detection threshold; it takes effect immediately and requires no test-connection pass."""
    value = _validate_scene_threshold(payload.value)
    updates = {"SCENE_DETECTION_THRESHOLD": str(value)}
    _write_env_file(updates)
    _hot_reload_env(updates)
    return {
        "ok": True,
        "scene_detection_threshold": value,
        "needs_restart": False,
        "note": _EFFECTIVE_NOTE,
    }


@router.get("/api/v1/settings/status")
def get_service_status() -> Dict[str, Any]:
    """Return service status, upload limits, and non-recursive file counts for data directories."""
    max_upload = 2048
    try:
        settings = get_settings()
        max_upload = int(settings.max_upload_size_mb)
    except Exception:
        pass

    root = _project_root()
    dir_names = ("data/raw", "data/export", "data/tasks")
    directories = []
    for rel_name in dir_names:
        dir_path = root / rel_name
        exists = dir_path.is_dir()
        file_count = 0
        if exists:
            try:
                file_count = sum(1 for entry in os.scandir(dir_path) if entry.is_file())
            except OSError:
                file_count = 0
        directories.append(
            {
                "name": rel_name,
                "exists": exists,
                "files": file_count,
            }
        )

    scene_threshold = parse_scene_detection_threshold(
        _effective_config().get("SCENE_DETECTION_THRESHOLD")
    )
    model_info = _build_model_settings_response()
    return {
        "service": "running",
        "max_upload_size_mb": max_upload,
        "scene_detection_threshold": scene_threshold,
        "model_configured": model_info["configured"],
        "directories": directories,
    }


@router.get("/api/v1/settings/model/config-check")
def check_analyzer_config() -> Dict[str, Any]:
    """Verify in a child subprocess that model_client loads the current configuration."""
    root = _project_root()
    script = (
        "import json, sys; "
        f"sys.path.insert(0, {str(root)!r}); "
        "import model_client; "
        f"cfg = model_client.load_model_config({str(root)!r}); "
        "print(json.dumps({"
        "'configured': cfg is not None, "
        "'base_url': cfg.get('base_url') if cfg is not None else None, "
        "'model': cfg.get('model') if cfg is not None else None, "
        "'key_present': bool(cfg.get('api_key')) if cfg is not None else False"
        "}))"
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(root),
            env=analyzer_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="配置自检子进程启动失败") from exc

    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail="分析器配置自检执行失败")

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise HTTPException(status_code=500, detail="分析器配置自检未返回结果")

    try:
        data = json.loads(lines[-1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="解析分析器配置自检结果失败") from exc

    return {
        "configured": bool(data.get("configured")),
        "base_url": data.get("base_url"),
        "model": data.get("model"),
        "key_present": bool(data.get("key_present")),
        "analyzer_reads_env": True,
    }
