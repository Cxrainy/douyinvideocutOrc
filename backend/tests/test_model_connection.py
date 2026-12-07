"""Regression tests for the /settings model connection probe (T0 defect).

Defect: POST /api/v1/settings/model/test could block for 60s or forever.
The backend probe used urllib with a per-operation socket timeout of 60s
and no total deadline: DNS resolution is not covered by the socket timeout,
and a response that trickles bytes with gaps below the socket timeout keeps
resetting it, so resp.read() never returns. The settings page fetch had no
timeout of its own, so the UI sat on "testing..." indefinitely.

All tests use fake keys and localhost mock servers only. The probe function
is invoked in a watchdog thread so a hang fails the test instead of
blocking the suite.
"""
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from app import admin

OK_BODY = json.dumps({"choices": [{"message": {"content": "tupian"}}]}).encode()
WATCHDOG = 30


def make_server(mode, delay=0.0, trickle_gap=0.0, events=None):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get('Content-Length') or 0)
            self.rfile.read(length)
            if mode == 'unauthorized':
                body = b'{"error": "invalid api key"}'
                self.send_response(401)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif mode == 'slow':
                time.sleep(delay)
                self._ok()
            elif mode == 'trickle':
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(OK_BODY)))
                self.end_headers()
                try:
                    for i in range(len(OK_BODY)):
                        self.wfile.write(OK_BODY[i:i + 1])
                        self.wfile.flush()
                        time.sleep(trickle_gap)
                except (BrokenPipeError, ConnectionResetError):
                    if events is not None:
                        events.append('closed')
            else:
                self._ok()

        def _ok(self):
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(OK_BODY)))
            self.end_headers()
            self.wfile.write(OK_BODY)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def call_with_watchdog(url, watchdog_s=WATCHDOG):
    """Call the probe; return (result, elapsed) or (None, elapsed) if the
    probe did not return within watchdog_s seconds."""
    payload = admin.ModelTestPayload(
        base_url=url, api_key='sk-fake-t0-test', model='gemini-4-argon')
    box = {}

    def run():
        box['result'] = admin.test_model_connection(payload)

    start = time.monotonic()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(watchdog_s)
    elapsed = time.monotonic() - start
    if th.is_alive():
        return None, elapsed
    return box.get('result'), elapsed


class ModelConnectionProbeTests(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for srv in self.servers:
            srv.shutdown()
            srv.server_close()

    def serve(self, mode, **kw):
        srv = make_server(mode, **kw)
        self.servers.append(srv)
        return 'http://127.0.0.1:%d' % srv.server_address[1]

    # ---- guards: behaviour that already worked and must keep working ----

    def test_ok_mock_returns_success(self):
        url = self.serve('ok')
        result, _ = call_with_watchdog(url, 10)
        self.assertIsNotNone(result, 'probe did not return within 10s')
        self.assertTrue(result['ok'])
        self.assertEqual(result['reason'], 'ok')

    def test_401_returns_bad_key(self):
        url = self.serve('unauthorized')
        result, _ = call_with_watchdog(url, 10)
        self.assertIsNotNone(result, 'probe did not return within 10s')
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'bad_key')

    def test_bad_dns_returns_classified_failure(self):
        result, _ = call_with_watchdog('https://nonexistent.invalid')
        self.assertIsNotNone(result, 'probe did not return within 30s (bad DNS)')
        self.assertFalse(result['ok'])
        self.assertIn(result['reason'], ('unreachable', 'timeout'))

    # ---- defect regression tests (fail against the pre-fix code) ----

    def test_unroutable_returns_within_deadline(self):
        # 10.255.255.1 drops SYNs. Pre-fix this burned the full 60s socket
        # timeout; the fixed probe must return a classified failure fast.
        result, elapsed = call_with_watchdog('http://10.255.255.1:9999')
        self.assertIsNotNone(
            result, 'probe did not return within 30s (unroutable address)')
        self.assertFalse(result['ok'])
        self.assertIn(result['reason'], ('unreachable', 'timeout'))
        self.assertLess(elapsed, 30)

    def test_slow_response_is_classified_timeout(self):
        # Endpoint accepts the connection but answers after 30s. Pre-fix the
        # probe waited 60s and then misreported the timeout as "unreachable".
        url = self.serve('slow', delay=30)
        with mock.patch.object(admin, 'PROBE_SOCKET_TIMEOUT_S', 2, create=True), \
                mock.patch.object(admin, 'PROBE_TOTAL_DEADLINE_S', 5, create=True):
            result, elapsed = call_with_watchdog(url, 20)
        self.assertIsNotNone(
            result, 'probe did not return within 20s (slow endpoint)')
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'timeout')
        self.assertLess(elapsed, 20)

    def test_trickle_response_is_bounded(self):
        # Endpoint sends headers at once, then 1 byte every 4s. Every recv()
        # succeeds, so a per-operation socket timeout never fires; pre-fix
        # read() blocked indefinitely. The total deadline must bound it and
        # classify the outcome as a timeout.
        url = self.serve('trickle', trickle_gap=4)
        with mock.patch.object(admin, 'PROBE_SOCKET_TIMEOUT_S', 6, create=True), \
                mock.patch.object(admin, 'PROBE_TOTAL_DEADLINE_S', 5, create=True):
            result, elapsed = call_with_watchdog(url, 20)
        self.assertIsNotNone(result, 'probe hung on a trickling response body')
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'timeout')
        self.assertLess(elapsed, 20)

    def test_timeout_classification_covers_errno(self):
        # Review finding: a URLError whose reason is an OSError carrying
        # ETIMEDOUT must classify as a timeout, not as unreachable.
        import errno as errno_module
        import urllib.error
        timed_out = urllib.error.URLError(
            OSError(errno_module.ETIMEDOUT, 'Connection timed out'))
        self.assertTrue(admin._probe_exception_is_timeout(timed_out))
        refused = urllib.error.URLError(
            OSError(errno_module.ECONNREFUSED, 'Connection refused'))
        self.assertFalse(admin._probe_exception_is_timeout(refused))

    def test_trickle_worker_stopped_after_deadline(self):
        # Review finding: after the total deadline fires, the abandoned
        # worker must not keep the connection alive. With a steady trickle
        # (1 byte/s) the per-operation socket timeout never fires, so only
        # an explicit socket shutdown by the deadline path can stop it;
        # the server must observe the connection closing shortly after.
        events = []
        url = self.serve('trickle', trickle_gap=1, events=events)
        with mock.patch.object(admin, 'PROBE_SOCKET_TIMEOUT_S', 6, create=True), \
                mock.patch.object(admin, 'PROBE_TOTAL_DEADLINE_S', 3, create=True):
            result, elapsed = call_with_watchdog(url, 15)
        self.assertIsNotNone(result, 'probe did not return within 15s')
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'timeout')
        wait_until = time.monotonic() + 6
        while time.monotonic() < wait_until and 'closed' not in events:
            time.sleep(0.2)
        self.assertIn(
            'closed', events,
            'probe worker kept the trickle connection open after the deadline')

    def test_semaphore_held_until_worker_finishes(self):
        # Review finding, round 2: the probe slot must stay held for the
        # worker's whole lifetime. If _probe_exchange released the semaphore
        # when the main thread times out, workers stuck in DNS resolution
        # would accumulate unbounded despite the semaphore.
        import urllib.error
        import urllib.request

        release = threading.Event()

        class BlockingOpener:
            def open(self, req, timeout=None):
                release.wait(timeout=30)
                raise urllib.error.URLError('blocking opener released')

        req = urllib.request.Request('http://127.0.0.1:9/probe')
        old_semaphore = admin._PROBE_SEMAPHORE
        admin._PROBE_SEMAPHORE = threading.BoundedSemaphore(1)
        try:
            with mock.patch.object(admin, 'PROBE_TOTAL_DEADLINE_S', 1, create=True):
                with self.assertRaises(admin._ProbeTimeout):
                    admin._probe_exchange(BlockingOpener(), req)
                held = not admin._PROBE_SEMAPHORE.acquire(blocking=False)
                if not held:
                    admin._PROBE_SEMAPHORE.release()
                self.assertTrue(
                    held,
                    'probe slot was released while its worker was still blocked')
            release.set()
            acquired = admin._PROBE_SEMAPHORE.acquire(timeout=5)
            self.assertTrue(
                acquired,
                'probe slot was not released after the worker finished')
            if acquired:
                admin._PROBE_SEMAPHORE.release()
        finally:
            release.set()
            admin._PROBE_SEMAPHORE = old_semaphore


if __name__ == '__main__':
    unittest.main()
