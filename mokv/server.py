"""Standalone OpenAI-compatible HTTP server with MoKV endpoints.

Zero external web-framework dependencies (uses Python stdlib ThreadingHTTPServer).
Supports:
  - GET/HEAD /health
  - GET      /v1/models
  - POST     /v1/chat/completions  (stream=false and stream=true SSE)
  - POST     /v1/mokv/remember
  - GET      /v1/mokv/list
  - POST     /v1/mokv/forget
  - POST     /v1/mokv/route-debug
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .engine import BaseMoKVEngine, MockMoKVEngine, TransformersMoKVEngine
from .format import QuantFormat, parse_quant_format
from .router import MoKVRouterConfig

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB


class _HttpError(Exception):
    def __init__(self, status: int, message: str, close_conn: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.close_conn = close_conn


def create_mokv_server(
    engine: BaseMoKVEngine,
    host: str = "127.0.0.1",
    port: int = 8080,
    cors_origin: str = "",
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer wrapping `engine`."""
    lock = threading.Lock()
    expert_count_box = [len(engine.router)]

    class MoKVHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[mokv-server] {self.address_string()} - {fmt % args}")

        def _send_cors(self) -> None:
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers", "Content-Type, Authorization"
                )

        def _send_json(
            self, status: int, obj: Any, close_conn: bool = False
        ) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                if close_conn:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_json(self) -> dict[str, Any]:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                raise _HttpError(
                    411,
                    "Transfer-Encoding: chunked is not supported; send Content-Length",
                    close_conn=True,
                )
            cl_raw = self.headers.get("Content-Length")
            if cl_raw is None:
                return {}
            try:
                length = int(cl_raw)
            except ValueError as exc:
                raise _HttpError(400, f"Invalid Content-Length: {exc}", close_conn=True)
            if length < 0:
                raise _HttpError(400, "Negative Content-Length", close_conn=True)
            if length > max_body_bytes:
                raise _HttpError(
                    413,
                    f"Request body exceeds limit ({max_body_bytes} bytes)",
                    close_conn=True,
                )
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise _HttpError(400, f"Invalid JSON: {exc}")
            if not isinstance(parsed, dict):
                raise _HttpError(400, "JSON request body must be an object")
            return parsed

        def do_OPTIONS(self) -> None:
            try:
                self.send_response(204)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/health":
                try:
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_GET(self) -> None:
            try:
                self._dispatch_get()
            except _HttpError as err:
                self._send_json(
                    err.status,
                    {"error": {"message": err.message}},
                    close_conn=err.close_conn,
                )
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"Internal error: {exc}"}})

        def _dispatch_get(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if path == "/health":
                # Lock-free health response so probes never stall during inference
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.model_name,
                        "model_identify": engine.model_identify,
                        "quant_format": engine.quant_format.short_name,
                        "experts": expert_count_box[0],
                    },
                )
                return

            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "yoroxi-mokv",
                            }
                        ],
                    },
                )
                return

            if path == "/v1/mokv/list":
                ns = qs.get("namespace", [None])[0]
                with lock:
                    items = engine.list_experts(namespace=ns)
                self._send_json(200, {"experts": items, "count": len(items)})
                return

            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            try:
                self._dispatch_post()
            except _HttpError as err:
                self._send_json(
                    err.status,
                    {"error": {"message": err.message}},
                    close_conn=err.close_conn,
                )
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"Internal error: {exc}"}})

        def _dispatch_post(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            body = self._read_json()

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
                return

            if path == "/v1/mokv/remember":
                raw_text = body.get("text")
                if not isinstance(raw_text, str) or not raw_text.strip():
                    raise _HttpError(400, "'text' must be a non-empty string")
                ns_raw = body.get("namespace", "default")
                ns = ns_raw if isinstance(ns_raw, str) and ns_raw else "default"
                src_raw = body.get("source", "")
                source = src_raw if isinstance(src_raw, str) else ""
                tags_raw = body.get("tags", [])
                if tags_raw is None:
                    tags: list[str] = []
                elif isinstance(tags_raw, list) and all(
                    isinstance(t, str) for t in tags_raw
                ):
                    tags = list(tags_raw)
                else:
                    raise _HttpError(400, "'tags' must be a list of strings")
                chunk = bool(body.get("chunk", True))
                with lock:
                    res = engine.remember(
                        text=raw_text,
                        namespace=ns,
                        source=source,
                        tags=tags,
                        chunk=chunk,
                    )
                    expert_count_box[0] = len(engine.router)
                self._send_json(
                    200,
                    {
                        "stored_ids": res.stored_ids,
                        "total_bytes": res.total_bytes,
                        "superseded": [asdict(s) for s in res.superseded],
                    },
                )
                return

            if path == "/v1/mokv/forget":
                mem_id = body.get("mem_id")
                if not isinstance(mem_id, str) or not mem_id:
                    raise _HttpError(400, "'mem_id' must be a non-empty string")
                with lock:
                    deleted = engine.forget(mem_id)
                    expert_count_box[0] = len(engine.router)
                self._send_json(200, {"mem_id": mem_id, "deleted": deleted})
                return

            if path == "/v1/mokv/route-debug":
                query = body.get("query")
                if not isinstance(query, str):
                    raise _HttpError(400, "'query' must be a string")
                ns_raw = body.get("namespace", None)
                ns = ns_raw if isinstance(ns_raw, str) else None
                with lock:
                    dec = engine.route_debug(query, namespace=ns)
                self._send_json(
                    200,
                    {
                        "selected_ids": dec.selected_ids,
                        "abstained": dec.abstained,
                        "z_threshold": dec.z_threshold,
                        "median_score": dec.median_score,
                        "candidates": [asdict(c) for c in dec.candidates],
                    },
                )
                return

            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def _handle_chat_completions(self, body: dict[str, Any]) -> None:
            messages = body.get("messages")
            if (
                not isinstance(messages, list)
                or not messages
                or not all(isinstance(m, dict) for m in messages)
            ):
                raise _HttpError(
                    400, "'messages' must be a non-empty list of message objects"
                )

            try:
                max_tokens = int(body.get("max_tokens", 256))
                temperature = float(body.get("temperature", 0.0))
            except (TypeError, ValueError) as exc:
                raise _HttpError(400, f"Invalid generation parameter: {exc}")
            if max_tokens < 1 or max_tokens > 32768:
                raise _HttpError(400, "'max_tokens' must be in [1, 32768]")
            if not math.isfinite(temperature) or temperature < 0.0 or temperature > 5.0:
                raise _HttpError(400, "'temperature' must be finite and in [0.0, 5.0]")

            stream = bool(body.get("stream", False))
            mokv_opts = body.get("mokv")
            if mokv_opts is None:
                mokv_opts = {}
            elif not isinstance(mokv_opts, dict):
                raise _HttpError(400, "'mokv' must be an object")

            mode_raw = mokv_opts.get("mode", "auto")
            mokv_mode = mode_raw if isinstance(mode_raw, str) else "auto"
            ns_raw = mokv_opts.get("namespace", "default")
            namespace = ns_raw if isinstance(ns_raw, str) and ns_raw else "default"
            remember_input = bool(mokv_opts.get("remember_input", False))

            with lock:
                if remember_input:
                    for m in messages:
                        if m.get("role") in ("user", "tool") and isinstance(
                            m.get("content"), str
                        ) and m["content"].strip():
                            engine.remember(
                                m["content"],
                                namespace=namespace,
                                source="chat_input",
                            )
                    expert_count_box[0] = len(engine.router)
                res = engine.generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    mokv_mode=mokv_mode,
                    namespace=namespace,
                )

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            finish_reason = "length" if res.completion_tokens >= max_tokens else "stop"

            if not stream:
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res.text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        },
                        "mokv": {
                            "experts_used": res.unique_experts_used,
                            "elapsed_ms": round(res.elapsed_ms, 2),
                        },
                    },
                )
                return

            # SSE streaming response
            try:
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()

                chunks = [
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": res.text},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_name,
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": finish_reason}
                        ],
                        "mokv": {"experts_used": res.unique_experts_used},
                    },
                ]
                for ch in chunks:
                    line = f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode(
                        "utf-8"
                    )
                    self.wfile.write(line)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer((host, port), MoKVHandler)
    server.daemon_threads = True
    return server


def add_serve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    parser.add_argument(
        "--model", default="", help="HuggingFace model ID or local path"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic zero-GPU mock engine (for testing/demos)",
    )
    parser.add_argument(
        "--store", default="./mokv_store", help="Directory for `.mokv` files"
    )
    parser.add_argument(
        "--quant",
        default="int4",
        choices=["int4", "k8v4", "int8", "fp16"],
        help="On-disk `.mokv` KV quantization format",
    )
    parser.add_argument("--device", default="auto", help="PyTorch device / device_map")
    parser.add_argument("--top-k", type=int, default=2, help="Max co-activated experts")
    parser.add_argument(
        "--mmr-overlap",
        type=float,
        default=0.60,
        help="Routing MMR Gate IDF overlap threshold",
    )
    parser.add_argument(
        "--supersede-jaccard",
        type=float,
        default=0.70,
        help="Write-time near-duplicate superseding Jaccard threshold",
    )
    parser.add_argument(
        "--kv-capacity",
        type=int,
        default=1024,
        help="Max KV token slots reserved for dynamic MoKV experts",
    )
    parser.add_argument(
        "--cors-origin",
        default="",
        help="Enable CORS for a single origin (default: disabled)",
    )


def run_server_from_args(args: argparse.Namespace) -> None:
    quant: QuantFormat = parse_quant_format(args.quant)
    rcfg = MoKVRouterConfig(top_k=args.top_k, mmr_overlap=args.mmr_overlap)
    if args.mock or not args.model:
        engine: BaseMoKVEngine = MockMoKVEngine(
            store_dir=args.store,
            model_name=args.model or "mock-mokv-tiny",
            quant_format=quant,
            router_config=rcfg,
            supersede_jaccard=args.supersede_jaccard,
        )
    else:
        engine = TransformersMoKVEngine(
            model_id_or_path=args.model,
            store_dir=args.store,
            quant_format=quant,
            device=args.device,
            router_config=rcfg,
            supersede_jaccard=args.supersede_jaccard,
            kv_capacity=args.kv_capacity,
        )

    srv = create_mokv_server(
        engine,
        host=args.host,
        port=args.port,
        cors_origin=getattr(args, "cors_origin", ""),
    )
    print(
        f"yoroxi-mokv server listening on http://{args.host}:{args.port} "
        f"(model={engine.model_name}, quant={quant.short_name}, "
        f"experts={len(engine.router)}, store={args.store})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down yoroxi-mokv server...")
    finally:
        srv.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mokv-server",
        description="Standalone OpenAI-compatible server with MoKV (Mixture of KV)",
    )
    add_serve_args(parser)
    args = parser.parse_args(argv)
    run_server_from_args(args)


if __name__ == "__main__":
    main()
