"""
sherlock.server
===============

A zero-dependency web application: the Python standard library's
``http.server`` serves a JSON API and a single-page HTML/CSS/JS interface.

Why the standard library
------------------------
The demo has to run on any laptop in the lab with ``python app.py`` and nothing
else: no pip install, no Streamlit, no Flask, no CDN. So the server is
``ThreadingHTTPServer`` plus a small router, and the front end is one HTML file
with hand-written JavaScript and SVG.

Robustness (the professor will type things nobody planned for)
--------------------------------------------------------------
* request bodies are capped (512 kB) and must be JSON objects,
* every handler runs inside a try/except: a bug returns a JSON error with a
  message, never a stack trace to the browser and never a dead server,
* user input is validated in ``sherlock.models`` (length caps, id charset,
  numeric ranges), so an absurd string becomes a 400 with a readable reason,
* unknown routes return JSON 404 for ``/api/*`` and the app shell otherwise.

API
---
    GET  /api/health                     liveness + version
    GET  /api/meta                       course, team, concepts, algorithms
    GET  /api/cases                      case list with counts
    GET  /api/case/<case_id>             one case + current evidence + memory log
    POST /api/analyse                    {case_id, evidence_ids?, alpha?, ...}
    POST /api/evidence                   {case_id, evidence:{...}} -> adds + analyses
    POST /api/toggle                     {case_id, evidence_id, enabled}
    POST /api/reset                      {case_id}
    GET  /api/export/<case_id>           download the current case as JSON
    GET  /api/benchmark                  experimental results (if generated)
    GET  /                               the single-page app
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from . import config, engine
from .kb import KnowledgeBase
from .models import ValidationError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(ROOT, "web")
RESULTS_DIR = os.path.join(ROOT, "results")
MAX_BODY = 512 * 1024
# When a request is refused for being too large we still consume what the client
# is sending, up to this many bytes, before answering. Closing a socket that
# still holds unread request bytes makes the kernel send a TCP reset, which can
# destroy the 413 before the client reads it (the client sees a broken pipe
# instead). Draining first turns that race into a plain 413. The cap keeps a
# genuinely enormous body from being read into memory.
MAX_DRAIN = 4 * 1024 * 1024

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class ApiError(Exception):
    """An error with a client-facing status code."""

    def __init__(self, status: int, message: str, detail: str = ""):
        super().__init__(message)
        self.status = status
        self.message = message
        self.detail = detail


class SherlockApp:
    """Holds the knowledge base and turns API calls into engine calls."""

    def __init__(self, data_dir: Optional[str] = None, persist: bool = True):
        self.kb = KnowledgeBase(data_dir=data_dir, persist=persist) if data_dir else KnowledgeBase(persist=persist)
        self.started = time.time()
        self.analyses = 0
        self.last_payload: Dict[str, Dict[str, Any]] = {}

    # -- helpers ---------------------------------------------------------
    def _case(self, case_id: str):
        if not isinstance(case_id, str) or not case_id:
            raise ApiError(400, "case_id is required")
        try:
            return self.kb.get_case(case_id)
        except KeyError:
            raise ApiError(404, f"unknown case '{case_id}'",
                           "available: " + ", ".join(self.kb.case_ids())) from None

    def _clamp(self, value: Any, default: float, lo: float, hi: float, name: str) -> float:
        if value is None or value == "":
            return default
        try:
            out = float(value)
        except (TypeError, ValueError):
            raise ApiError(400, f"{name} must be a number") from None
        if out != out:
            raise ApiError(400, f"{name} must be a finite number")
        return max(lo, min(hi, out))

    # -- endpoints -------------------------------------------------------
    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "1.0.0",
            "uptime_seconds": round(time.time() - self.started, 1),
            "cases": len(self.kb.cases),
            "rules_loaded": len(self.kb.core_rules),
            "load_errors": self.kb.load_errors,
            "analyses_run": self.analyses,
        }

    def meta(self) -> Dict[str, Any]:
        return config.meta()

    def cases(self) -> Dict[str, Any]:
        return {"cases": self.kb.list_cases(), "count": len(self.kb.cases)}

    def case_detail(self, case_id: str) -> Dict[str, Any]:
        case = self._case(case_id)
        evidence = self.kb.effective_evidence(case_id)
        included = {ev.id for ev in evidence}
        rows = []
        for ev in case.evidence + [e for e in evidence if e.origin == "user"]:
            row = ev.as_dict()
            row["included"] = ev.id in included
            rows.append(row)
        detail = case.summary()
        detail["entities"] = [e.as_dict() for e in case.entities]
        detail["rules"] = [r.as_dict() for r in case.rules]
        return {
            "case": detail,
            "evidence": rows,
            "memory": self.kb.memory_report(case_id),
        }

    def analyse(self, body: Dict[str, Any]) -> Dict[str, Any]:
        case_id = body.get("case_id")
        case = self._case(case_id)
        include = body.get("evidence_ids")
        if include is not None and not isinstance(include, list):
            raise ApiError(400, "evidence_ids must be a list of evidence ids")
        evidence = self.kb.effective_evidence(case_id, include_ids=include)

        alpha = self._clamp(body.get("alpha"), config.DEFAULTS["alpha"], 0.0, 1.0, "alpha")
        threshold = self._clamp(body.get("decision_threshold"),
                                config.DEFAULTS["decision_threshold"], 0.0, 1.0, "decision_threshold")
        margin = self._clamp(body.get("margin_threshold"),
                             config.DEFAULTS["margin_threshold"], 0.0, 1.0, "margin_threshold")
        max_iter = int(self._clamp(body.get("max_iterations"),
                                   config.DEFAULTS["max_iterations"], 1, 200, "max_iterations"))

        previous = self.last_payload.get(case_id)
        payload = engine.analyse(case, evidence, alpha=alpha, decision_threshold=threshold,
                                 margin_threshold=margin, max_iterations=max_iter,
                                 previous=previous)
        self.last_payload[case_id] = payload
        self.analyses += 1
        self.kb.record_analysis(case_id, payload)
        payload["memory"] = self.kb.memory_report(case_id)
        return payload

    def add_evidence(self, body: Dict[str, Any]) -> Dict[str, Any]:
        case_id = body.get("case_id")
        self._case(case_id)
        evidence = body.get("evidence")
        if not isinstance(evidence, dict):
            raise ApiError(400, "evidence must be a JSON object",
                           "expected fields: kind, summary, claims[{s,r,o}], reliability")
        try:
            stored = self.kb.add_evidence(case_id, evidence)
        except ValidationError as exc:
            raise ApiError(400, str(exc)) from None
        payload = self.analyse(body)
        payload["added"] = stored.as_dict()
        return payload

    def toggle(self, body: Dict[str, Any]) -> Dict[str, Any]:
        case_id = body.get("case_id")
        self._case(case_id)
        evidence_id = body.get("evidence_id")
        if not isinstance(evidence_id, str):
            raise ApiError(400, "evidence_id is required")
        enabled = bool(body.get("enabled", True))
        try:
            self.kb.toggle_evidence(case_id, evidence_id, enabled)
        except KeyError:
            raise ApiError(404, f"evidence '{evidence_id}' is not part of this case") from None
        return self.analyse(body)

    def reset(self, body: Dict[str, Any]) -> Dict[str, Any]:
        case_id = body.get("case_id")
        self._case(case_id)
        self.kb.reset(case_id)
        self.last_payload.pop(case_id, None)
        return self.analyse(body)

    def export(self, case_id: str) -> Dict[str, Any]:
        return self.kb.export_case(case_id)

    def benchmark(self) -> Dict[str, Any]:
        path = os.path.join(RESULTS_DIR, "benchmark_summary.json")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {"available": False,
                    "note": "run `python -m sherlock.experiment` to generate the benchmark"}


class Handler(BaseHTTPRequestHandler):
    server_version = "DigitalSherlock/1.0"
    app: SherlockApp = None  # set by serve()

    # -- plumbing --------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # quieter console
        sys.stderr.write("[sherlock] %s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, status: int, body: bytes, content_type: str,
              extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str, detail: str = "") -> None:
        self._json(status, {"error": message, "detail": detail, "status": status})

    def _drain(self, length: int) -> None:
        """Read and discard the request body so the connection closes cleanly."""
        remaining = min(length, MAX_DRAIN)
        self.close_connection = True
        try:
            self.connection.settimeout(10.0)  # a client that stalls must not hold the thread
        except OSError:
            pass
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (OSError, ValueError):
            pass  # the peer gave up first; the response below is still the answer

    def _read_json(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "invalid Content-Length") from None
        if length > MAX_BODY:
            self._drain(length)
            raise ApiError(413, "request body too large", f"limit is {MAX_BODY} bytes")
        raw = self.rfile.read(length) if length else b"{}"
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError as exc:
            raise ApiError(400, "request body is not valid JSON", str(exc)) from None
        if not isinstance(data, dict):
            raise ApiError(400, "request body must be a JSON object")
        return data

    # -- routes ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/api/health":
                return self._json(200, self.app.health())
            if path == "/api/meta":
                return self._json(200, self.app.meta())
            if path == "/api/cases":
                return self._json(200, self.app.cases())
            if path.startswith("/api/case/"):
                return self._json(200, self.app.case_detail(path.split("/", 3)[3]))
            if path.startswith("/api/export/"):
                case_id = path.split("/", 3)[3]
                payload = self.app.export(case_id)
                body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
                return self._send(200, body, "application/json; charset=utf-8",
                                  {"Content-Disposition": f'attachment; filename="{case_id}.json"'})
            if path == "/api/benchmark":
                return self._json(200, self.app.benchmark())
            if path.startswith("/api/"):
                return self._error(404, f"no such endpoint: {path}")
            return self._serve_static(path)
        except ApiError as exc:
            return self._error(exc.status, exc.message, exc.detail)
        except Exception:  # never kill the demo
            traceback.print_exc()
            return self._error(500, "internal error", "see the server console for the traceback")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            body = self._read_json()
            if path == "/api/analyse":
                return self._json(200, self.app.analyse(body))
            if path == "/api/evidence":
                return self._json(200, self.app.add_evidence(body))
            if path == "/api/toggle":
                return self._json(200, self.app.toggle(body))
            if path == "/api/reset":
                return self._json(200, self.app.reset(body))
            return self._error(404, f"no such endpoint: {path}")
        except ApiError as exc:
            return self._error(exc.status, exc.message, exc.detail)
        except ValidationError as exc:
            return self._error(400, str(exc))
        except Exception:
            traceback.print_exc()
            return self._error(500, "internal error", "see the server console for the traceback")

    def _serve_static(self, path: str) -> None:
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        full = os.path.normpath(os.path.join(WEB_DIR, rel))
        if not full.startswith(WEB_DIR) or not os.path.isfile(full):
            # single-page app: unknown paths fall back to the shell
            full = os.path.join(WEB_DIR, "index.html")
            if not os.path.isfile(full):
                return self._error(404, "interface files are missing", "expected web/index.html")
        ext = os.path.splitext(full)[1].lower()
        try:
            with open(full, "rb") as fh:
                body = fh.read()
        except OSError as exc:
            return self._error(500, "cannot read interface file", str(exc))
        self._send(200, body, CONTENT_TYPES.get(ext, "application/octet-stream"))


def serve(host: str = "127.0.0.1", port: int = 8000, data_dir: Optional[str] = None,
          persist: bool = True, open_browser: bool = False) -> None:
    app = SherlockApp(data_dir=data_dir, persist=persist)
    Handler.app = app
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print("=" * 66)
    print("  Digital Sherlock - AI311 Computational Cognitive Sciences")
    print(f"  cases: {', '.join(app.kb.case_ids())}")
    print(f"  rules: {len(app.kb.core_rules)}   evidence items loaded: "
          f"{sum(len(c.evidence) for c in app.kb.cases.values())}")
    if app.kb.load_errors:
        print("  load warnings:")
        for err in app.kb.load_errors:
            print("   -", err)
    print(f"  serving on {url}  (Ctrl+C to stop)")
    print("=" * 66)
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[sherlock] stopped")
    finally:
        httpd.server_close()
