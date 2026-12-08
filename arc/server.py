"""arc-gemma control plane: dashboard, OpenAI/Anthropic proxy, live telemetry."""
from __future__ import annotations

import http.client
import json
import mimetypes
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine import EngineProcess
from .stats import StatsCollector

WEB_DIR = Path(os.environ.get("ARC_WEB_DIR", Path(__file__).resolve().parent.parent / "web"))


class ArcServer:
    def __init__(self, engine: EngineProcess | None, upstream_host: str, upstream_port: int,
                 gpu: Any, model_info: dict[str, Any], mtp: str | None,
                 dashboard_host: str = "127.0.0.1", dashboard_port: int = 8080,
                 auto_open: bool = False, plan: dict[str, Any] | None = None):
        self.engine = engine
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.gpu = gpu
        self.model_info = model_info
        self.mtp = mtp
        self.dashboard_host = dashboard_host
        self.dashboard_port = dashboard_port
        self.auto_open = auto_open
        self.plan = plan or (engine.plan if engine else {})
        self.stats = StatsCollector(f"http://{upstream_host}:{upstream_port}", self.plan)
        self.started = time.time()

    def serve(self) -> None:
        self.stats.start()
        handler = _make_handler(self)
        httpd = _QuietServer((self.dashboard_host, self.dashboard_port), handler)
        httpd.daemon_threads = True
        url = f"http://{self.dashboard_host}:{self.dashboard_port}/"
        print(f"arc-gemma dashboard: {url}")
        print(f"engine upstream    : http://{self.upstream_host}:{self.upstream_port}")
        if self.auto_open:
            import webbrowser
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        finally:
            self.stats.stop()
            if self.engine:
                self.engine.stop()
            httpd.server_close()

    # ---------------------------------------------------------------- helpers
    def status(self) -> dict[str, Any]:
        engine_status = self.engine.status() if self.engine else {
            "alive": True, "attached": True, "plan": self.plan,
        }
        return {
            "name": "arc-gemma",
            "version": "0.1.0",
            "gpu": self.gpu.__dict__ if hasattr(self.gpu, "__dict__") else self.gpu,
            "model": self.model_info,
            "mtp": self.mtp,
            "engine": engine_status,
            "upstream": f"http://{self.upstream_host}:{self.upstream_port}",
            "uptime_s": round(time.time() - self.started, 1),
        }

    def xray(self) -> dict[str, Any]:
        plan = self.plan
        info = self.model_info
        layers = int(info.get("layers") or 30)
        experts = int(info.get("experts") or 128)
        fits = plan.get("fits", True)
        return {
            "layers": layers,
            "experts": experts,
            "experts_used": info.get("experts_used", 8),
            "residency": 1.0 if fits else None,
            "tier": "VRAM" if fits else "partial",
            "verdict": plan.get("verdict", "resident"),
            "model_mib": plan.get("model_mib", 0),
            "kv_mib": plan.get("kv_mib", 0),
            "scratch_mib": plan.get("scratch_mib", 0),
            "headroom_gib": plan.get("headroom_gib", 0),
            "types": info.get("types", {}),
            "categories": info.get("categories_gib", info.get("categories", {})),
            "experts_active": info.get("experts_used", 8),
            "note": "All routed experts are resident in dedicated VRAM; no expert reads cross PCIe." if fits
                    else "Pack exceeds the dedicated budget; decode will spill. Rebuild with a smaller profile.",
        }

    # ---------------------------------------------------------------- upstream
    def upstream_conn(self, timeout: float = 600) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.upstream_host, self.upstream_port, timeout=timeout)


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _make_handler(app: ArcServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "arc-gemma/0.1"

        def log_message(self, fmt, *args):
            pass

        # ------------------------------------------------------------ plumbing
        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, obj: Any, status: int = 200):
            body = _json_bytes(obj)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, status: int = 200, ctype: str = "text/plain; charset=utf-8"):
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path):
            if not path.is_file():
                return self._send_text("not found", 404)
            data = path.read_bytes()
            ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") or ctype.endswith("javascript") else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length", "0") or 0)
            return self.rfile.read(n) if n else b""

        # ------------------------------------------------------------ GET
        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            path = u.path
            if path in ("/", "/index.html"):
                return self._send_file(WEB_DIR / "index.html")
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                target = (WEB_DIR / rel).resolve()
                if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
                    return self._send_text("forbidden", 403)
                return self._send_file(target)
            if path == "/health":
                alive = app.engine.alive if app.engine else True
                return self._send_json({"status": "ok" if alive else "engine_down", "name": "arc-gemma"})
            if path == "/api/status":
                return self._send_json(app.status())
            if path == "/api/stats":
                return self._send_json(app.stats.snapshot())
            if path == "/api/xray":
                return self._send_json(app.xray())
            if path == "/api/requests":
                return self._send_json(list(app.stats.requests))
            if path == "/api/config":
                cfg = app.engine.cfg if app.engine else None
                return self._send_json({
                    "model": str(cfg.model) if cfg else None,
                    "mtp": str(cfg.mtp) if cfg and cfg.mtp else None,
                    "ctx": cfg.ctx if cfg else None,
                    "ubatch": cfg.ubatch if cfg else None,
                    "kv_type": cfg.kv_type if cfg else None,
                    "n_max": cfg.n_max if cfg else None,
                    "command": app.engine.command if app.engine else None,
                })
            if path in ("/v1/models", "/props", "/slots", "/metrics"):
                return self._proxy("GET", path, b"", stream=False)
            return self._send_text("not found", 404)

        # ------------------------------------------------------------ POST
        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            path = u.path
            body = self._body()
            if path in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings",
                        "/v1/responses", "/completion", "/tokenize", "/detokenize"):
                return self._proxy("POST", path, body, stream=self._wants_stream(body))
            if path == "/api/chat":
                try:
                    obj = json.loads(body or b"{}")
                except Exception:
                    return self._send_json({"error": "invalid json"}, 400)
                obj.setdefault("stream", True)
                return self._proxy("POST", "/v1/chat/completions", _json_bytes(obj),
                                   stream=bool(obj.get("stream")))
            if path == "/v1/messages":
                return self._anthropic(body)
            return self._send_text("not found", 404)

        # ------------------------------------------------------------ proxy
        def _wants_stream(self, body: bytes) -> bool:
            try:
                return bool(json.loads(body or b"{}").get("stream"))
            except Exception:
                return False

        def _proxy(self, method: str, path: str, body: bytes, stream: bool):
            headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
            auth = self.headers.get("Authorization")
            if auth:
                headers["Authorization"] = auth
            key = self.headers.get("x-api-key")
            if key:
                headers["x-api-key"] = key
            conn = app.upstream_conn(timeout=600)
            t0 = time.time()
            try:
                conn.request(method, path, body=body or None, headers=headers)
                resp = conn.getresponse()
            except Exception as e:
                conn.close()
                return self._send_json({"error": {"message": f"engine unavailable: {e}", "type": "engine_error"}}, 502)

            if stream and resp.status == 200:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self._cors()
                self.end_headers()
                self.close_connection = True
                timings = None
                try:
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        # opportunistically capture timings from SSE payloads
                        if b'"timings"' in chunk:
                            for line in chunk.splitlines():
                                if line.startswith(b"data:") and b"timings" in line:
                                    try:
                                        obj = json.loads(line[5:].strip())
                                        timings = obj.get("timings") or timings
                                    except Exception:
                                        pass
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    conn.close()
                    rec = {"t": time.time(), "path": path, "stream": True,
                           "wall_ms": round((time.time() - t0) * 1000, 1)}
                    if timings:
                        rec.update(_timing_record(timings))
                    app.stats.record_request(rec)
                return

            data = resp.read()
            conn.close()
            self.send_response(resp.status)
            ctype = resp.getheader("Content-Type", "application/json")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)
            rec = {"t": time.time(), "path": path, "stream": False,
                   "wall_ms": round((time.time() - t0) * 1000, 1), "status": resp.status}
            try:
                obj = json.loads(data)
                if isinstance(obj, dict) and obj.get("timings"):
                    rec.update(_timing_record(obj["timings"]))
                usage = obj.get("usage") if isinstance(obj, dict) else None
                if usage:
                    rec["prompt_tokens"] = usage.get("prompt_tokens")
                    rec["completion_tokens"] = usage.get("completion_tokens")
            except Exception:
                pass
            app.stats.record_request(rec)

        # ------------------------------------------------------------ anthropic
        def _anthropic(self, body: bytes):
            try:
                req = json.loads(body or b"{}")
            except Exception:
                return self._send_json({"type": "error", "error": {"type": "invalid_request_error",
                                                                   "message": "invalid json"}}, 400)
            messages = []
            sys = req.get("system")
            if sys:
                if isinstance(sys, list):
                    sys = "\n".join(b.get("text", "") for b in sys if isinstance(b, dict))
                messages.append({"role": "system", "content": str(sys)})
            for m in req.get("messages", []):
                role = m.get("role", "user")
                content = m.get("content", "")
                if isinstance(content, list):
                    content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
                messages.append({"role": role, "content": content})
            oai = {
                "messages": messages,
                "max_tokens": req.get("max_tokens", 1024),
                "temperature": req.get("temperature", 1.0),
                "top_p": req.get("top_p", 1.0),
                "stream": bool(req.get("stream")),
            }
            conn = app.upstream_conn(timeout=600)
            try:
                conn.request("POST", "/v1/chat/completions", body=_json_bytes(oai),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read()
                conn.close()
            except Exception as e:
                return self._send_json({"type": "error", "error": {"type": "api_error", "message": str(e)}}, 502)
            try:
                obj = json.loads(data)
                text = obj["choices"][0]["message"].get("content") or ""
                finish = obj["choices"][0].get("finish_reason") or "end_turn"
                usage = obj.get("usage", {})
            except Exception:
                return self._send_json({"type": "error", "error": {"type": "api_error",
                                                                   "message": "bad upstream response"}}, 502)
            stop = {"stop": "end_turn", "length": "max_tokens"}.get(finish, "end_turn")
            out = {
                "id": "msg_" + os.urandom(8).hex(),
                "type": "message",
                "role": "assistant",
                "model": req.get("model", "gemma-4-26b-a4b"),
                "content": [{"type": "text", "text": text}],
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                          "output_tokens": usage.get("completion_tokens", 0)},
            }
            if req.get("stream"):
                # A compact Anthropic SSE translation: start, one text block, stop.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Connection", "close")
                self._cors()
                self.end_headers()
                self.close_connection = True
                def ev(name, data):
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                ev("message_start", {"type": "message_start", "message": {**out, "content": []}})
                ev("content_block_start", {"type": "content_block_start", "index": 0,
                                            "content_block": {"type": "text", "text": ""}})
                ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "text_delta", "text": text}})
                ev("content_block_stop", {"type": "content_block_stop", "index": 0})
                ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                      "usage": out["usage"]})
                ev("message_stop", {"type": "message_stop"})
                return
            return self._send_json(out)

    return Handler


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def _timing_record(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "predicted_n": t.get("predicted_n"),
        "predicted_ms": t.get("predicted_ms"),
        "predicted_per_second": t.get("predicted_per_second"),
        "draft_n": t.get("draft_n"),
        "draft_n_accepted": t.get("draft_n_accepted"),
    }
