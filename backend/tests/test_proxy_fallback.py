"""Proxy-fallback tests for the model connection probe and the pipeline
model client (T0 follow-up).

Policy under test (backend/app/admin.py probe): the connection is
attempted directly first; if that attempt fails at the connection level
(connection reset, connection refused, or DNS resolution failure), it is
retried exactly once through the system proxy taken from the
http_proxy/https_proxy environment variables. Any HTTP response --
success or error status -- ends the sequence and is classified as before.
Correction (2026-12-07): when a proxy retry genuinely applies (a proxy
is configured and the target is public, i.e. outside the no_proxy scope
of loopback/private addresses), a direct-attempt timeout also triggers
the retry, and the direct attempt runs with the shortened socket
timeout PROBE_DIRECT_SOCKET_TIMEOUT_S so both attempts fit inside the
total deadline (6 + 15 < 25). For loopback/private targets nothing
changes: the direct attempt keeps the full PROBE_SOCKET_TIMEOUT_S and a
timeout ends the probe as a timeout. If both attempts time out, the
classification stays timeout. The probe keeps its total deadline: all
attempts run inside the same deadline budget.

model_client.py keeps the round-1 policy unchanged: connection-level
failures fall back once, timeouts never do, and its error mapping is
verbatim.

All tests use fake keys and injected fake openers only; no real network.
"""
import io
import json
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from app import admin

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import model_client  # noqa: E402

OK_BODY = json.dumps({"choices": [{"message": {"content": "tupian"}}]}).encode()


class FakeResponse:
    def __init__(self, status=200, body=b""):
        self.status = status
        self._body = body

    def read(self, n=-1):
        if n is None or n < 0:
            return self._body
        return self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeOpener:
    """Opener stand-in: behavior(req) returns a response or raises."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = 0

    def open(self, req, timeout=None):
        self.calls += 1
        return self.behavior(req)


class RecordingOpener(FakeOpener):
    """FakeOpener that also records the timeout of every open() call."""

    def __init__(self, behavior):
        super().__init__(behavior)
        self.timeouts = []

    def open(self, req, timeout=None):
        self.timeouts.append(timeout)
        return super().open(req, timeout=timeout)


def raise_reset(req):
    raise urllib.error.URLError(
        ConnectionResetError(104, "Connection reset by peer"))


def raise_refused(req):
    raise urllib.error.URLError(
        ConnectionRefusedError(111, "Connection refused"))


def raise_dns(req):
    raise urllib.error.URLError(
        socket.gaierror(-2, "Name or service not known"))


def raise_timeout(req):
    raise urllib.error.URLError(socket.timeout("timed out"))


def return_ok(req):
    return FakeResponse(200, OK_BODY)


def return_http_401(req):
    raise urllib.error.HTTPError(
        req.full_url, 401, "Unauthorized", {},
        io.BytesIO(b'{"error": "invalid api key"}'))


def probe_with_openers(openers, url="https://public.example"):
    payload = admin.ModelTestPayload(
        base_url=url, api_key="<redacted>", model="gpt-6-luna")
    with mock.patch.object(admin, "_probe_openers_for", return_value=openers):
        return admin.test_model_connection(payload)


class ProbeProxyFallbackTests(unittest.TestCase):

    def test_direct_reset_falls_back_to_proxy_bad_key(self):
        direct = FakeOpener(raise_reset)
        proxy = FakeOpener(return_http_401)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "bad_key")
        self.assertEqual(result["via"], "proxy")
        self.assertEqual(direct.calls, 1)
        self.assertEqual(proxy.calls, 1)

    def test_direct_success_never_touches_proxy(self):
        direct = FakeOpener(return_ok)
        proxy = FakeOpener(raise_reset)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertTrue(result["ok"])
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(result["via"], "direct")
        self.assertEqual(proxy.calls, 0)

    def test_direct_dns_failure_then_proxy_dns_failure_unreachable(self):
        direct = FakeOpener(raise_dns)
        proxy = FakeOpener(raise_dns)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "unreachable")
        self.assertEqual(result["via"], "proxy")
        self.assertEqual(proxy.calls, 1)

    def test_direct_timeout_falls_back_to_proxy(self):
        # Correction: a blackholed direct attempt (socket timeout) on a
        # public target must fall back to the proxy instead of ending
        # the probe as a timeout.
        direct = FakeOpener(raise_timeout)
        proxy = FakeOpener(return_ok)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertTrue(result["ok"])
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(result["via"], "proxy")
        self.assertEqual(direct.calls, 1)
        self.assertEqual(proxy.calls, 1)

    def test_direct_timeout_falls_back_to_proxy_bad_key(self):
        direct = FakeOpener(raise_timeout)
        proxy = FakeOpener(return_http_401)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "bad_key")
        self.assertEqual(result["via"], "proxy")
        self.assertEqual(proxy.calls, 1)

    def test_direct_timeout_then_proxy_timeout_stays_timeout(self):
        # Both legs timing out must still classify as timeout (a timeout
        # is never reclassified as another category by the fallback).
        direct = FakeOpener(raise_timeout)
        proxy = FakeOpener(raise_timeout)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "timeout")
        self.assertEqual(result["via"], "proxy")
        self.assertEqual(direct.calls, 1)
        self.assertEqual(proxy.calls, 1)

    def test_direct_timeout_no_fallback_for_private_target(self):
        # Loopback/private targets are outside the proxy scope (no_proxy):
        # a timeout there ends the probe exactly as before.
        direct = FakeOpener(raise_timeout)
        proxy = FakeOpener(return_ok)
        result = probe_with_openers(
            [("direct", direct), ("proxy", proxy)],
            url="http://10.255.255.1:9999")
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "timeout")
        self.assertEqual(result["via"], "direct")
        self.assertEqual(proxy.calls, 0)

    def test_attempt_socket_timeout_budget(self):
        # Public target with a proxy retry behind it: the direct attempt
        # gets the shortened socket timeout so 6 + 15 < 25 total.
        self.assertEqual(admin.PROBE_DIRECT_SOCKET_TIMEOUT_S, 6)
        self.assertEqual(admin.PROBE_SOCKET_TIMEOUT_S, 15)
        self.assertLess(
            admin.PROBE_DIRECT_SOCKET_TIMEOUT_S + admin.PROBE_SOCKET_TIMEOUT_S,
            admin.PROBE_TOTAL_DEADLINE_S)
        direct = RecordingOpener(raise_reset)
        proxy = RecordingOpener(return_ok)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertTrue(result["ok"])
        self.assertEqual(direct.timeouts, [admin.PROBE_DIRECT_SOCKET_TIMEOUT_S])
        self.assertEqual(proxy.timeouts, [admin.PROBE_SOCKET_TIMEOUT_S])

    def test_attempt_socket_timeout_budget_private_target(self):
        # Private target: no shortening -- the direct attempt keeps the
        # full socket timeout even if a proxy opener is present.
        direct = RecordingOpener(raise_reset)
        proxy = RecordingOpener(return_ok)
        probe_with_openers(
            [("direct", direct), ("proxy", proxy)],
            url="http://10.255.255.1:9999")
        self.assertEqual(direct.timeouts, [admin.PROBE_SOCKET_TIMEOUT_S])

    def test_attempt_socket_timeout_budget_single_opener(self):
        # Single-opener compatibility path keeps the full socket timeout.
        direct = RecordingOpener(return_ok)
        result = probe_with_openers([("direct", direct)])
        self.assertTrue(result["ok"])
        self.assertEqual(direct.timeouts, [admin.PROBE_SOCKET_TIMEOUT_S])

    def test_direct_refused_falls_back_to_proxy_success(self):
        direct = FakeOpener(raise_refused)
        proxy = FakeOpener(return_ok)
        result = probe_with_openers([("direct", direct), ("proxy", proxy)])
        self.assertTrue(result["ok"])
        self.assertEqual(result["via"], "proxy")

    def test_fallback_attempt_stays_within_total_deadline(self):
        release = threading.Event()

        def block(req):
            release.wait(timeout=30)
            return FakeResponse(200, OK_BODY)

        direct = FakeOpener(raise_reset)
        proxy = FakeOpener(block)
        payload = admin.ModelTestPayload(
            base_url="https://public.example", api_key="<redacted>",
            model="gpt-6-luna")
        try:
            with mock.patch.object(
                    admin, "_probe_openers_for",
                    return_value=[("direct", direct), ("proxy", proxy)]):
                with mock.patch.object(
                        admin, "PROBE_TOTAL_DEADLINE_S", 3, create=True):
                    start = time.monotonic()
                    result = admin.test_model_connection(payload)
                    elapsed = time.monotonic() - start
        finally:
            release.set()
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "timeout")
        self.assertLess(elapsed, 12)

    def test_probe_openers_builder_reflects_env_proxy(self):
        with mock.patch.object(
                urllib.request, "getproxies", return_value={}):
            openers = admin._probe_openers_for("https://public.example")
        self.assertEqual([name for name, _ in openers], ["direct"])
        with mock.patch.object(
                urllib.request, "getproxies",
                return_value={"https": "http://127.0.0.1:10090"}):
            openers = admin._probe_openers_for("https://public.example")
        self.assertEqual([name for name, _ in openers], ["direct", "proxy"])


class ModelClientProxyFallbackTests(unittest.TestCase):

    def call_post(self, openers):
        with mock.patch.object(
                model_client, "_openers_for", return_value=openers):
            return model_client._post_json(
                "https://public.example/v1/chat/completions",
                {"model": "gpt-6-luna"}, "sk-fake-t0", 10)

    def test_direct_reset_falls_back_to_proxy_success(self):
        direct = FakeOpener(raise_reset)
        proxy = FakeOpener(
            lambda req: FakeResponse(200, b'{"ok": true}'))
        data = self.call_post([("direct", direct), ("proxy", proxy)])
        self.assertEqual(data, {"ok": True})
        self.assertEqual(proxy.calls, 1)

    def test_direct_success_never_touches_proxy(self):
        direct = FakeOpener(lambda req: FakeResponse(200, b'{"a": 1}'))
        proxy = FakeOpener(raise_reset)
        data = self.call_post([("direct", direct), ("proxy", proxy)])
        self.assertEqual(data, {"a": 1})
        self.assertEqual(proxy.calls, 0)

    def test_http_error_does_not_fall_back(self):
        direct = FakeOpener(return_http_401)
        proxy = FakeOpener(return_ok)
        with self.assertRaises(model_client.ModelCallError) as ctx:
            self.call_post([("direct", direct), ("proxy", proxy)])
        self.assertEqual(ctx.exception.reason, "模型服务请求失败")
        self.assertEqual(proxy.calls, 0)

    def test_all_connection_failures_raise_network_error(self):
        direct = FakeOpener(raise_dns)
        proxy = FakeOpener(raise_reset)
        with self.assertRaises(model_client.ModelCallError) as ctx:
            self.call_post([("direct", direct), ("proxy", proxy)])
        self.assertEqual(ctx.exception.reason, "网络连接失败")
        self.assertEqual(proxy.calls, 1)

    def test_timeout_does_not_fall_back(self):
        direct = FakeOpener(raise_timeout)
        proxy = FakeOpener(return_ok)
        with self.assertRaises(model_client.ModelCallError) as ctx:
            self.call_post([("direct", direct), ("proxy", proxy)])
        self.assertEqual(ctx.exception.reason, "请求超时")
        self.assertEqual(proxy.calls, 0)

    def test_openers_builder_reflects_env_proxy(self):
        with mock.patch.object(
                urllib.request, "getproxies", return_value={}):
            openers = model_client._openers_for("https://public.example")
        self.assertEqual([name for name, _ in openers], ["direct"])
        with mock.patch.object(
                urllib.request, "getproxies",
                return_value={"https": "http://127.0.0.1:10090"}):
            openers = model_client._openers_for("https://public.example")
        self.assertEqual([name for name, _ in openers], ["direct", "proxy"])


if __name__ == "__main__":
    unittest.main()
