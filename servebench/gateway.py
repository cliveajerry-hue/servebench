"""ServeBench gateway: an OpenAI-style front door for llama-server.

Adds a request queue with a concurrency limit, an optional exact-match response cache,
per-request metrics (Prometheus at /metrics plus one JSON line per request) and /health.

Run inside WSL2 from the repo:
    ENGINE_URL=http://127.0.0.1:8080 ~/servebench-venv/bin/python -m uvicorn \
        servebench.gateway:create_app --factory --host 127.0.0.1 --port 8000
"""
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.background import BackgroundTask

from servebench.cache import ResponseCache

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)


@dataclass(frozen=True)
class Settings:
    engine_url: str = "http://127.0.0.1:8080"
    max_concurrency: int = 4
    max_queue: int = 16
    cache_enabled: bool = False
    cache_ttl_s: float = 300.0
    cache_max_entries: int = 1000
    request_timeout_s: float = 120.0
    log_path: str = "results/raw/gateway_requests.jsonl"

    def __post_init__(self):
        if self.max_concurrency < 1 or self.max_queue < 0 or self.cache_max_entries < 1 or self.request_timeout_s <= 0:
            raise ValueError(f"bad gateway settings: {self}")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            engine_url=env("ENGINE_URL", cls.engine_url).rstrip("/"),
            max_concurrency=int(env("MAX_CONCURRENCY", cls.max_concurrency)),
            max_queue=int(env("MAX_QUEUE", cls.max_queue)),
            cache_enabled=env("CACHE_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"),
            cache_ttl_s=float(env("CACHE_TTL_S", cls.cache_ttl_s)),
            cache_max_entries=int(env("CACHE_MAX_ENTRIES", cls.cache_max_entries)),
            request_timeout_s=float(env("REQUEST_TIMEOUT_S", cls.request_timeout_s)),
            log_path=env("LOG_PATH", cls.log_path),
        )


def error(status: int, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "code": status}}, status_code=status, headers=headers)


def cache_key(body: dict) -> str:
    # stream flags do not change the answer, so stream and non-stream requests share entries
    return json.dumps({k: v for k, v in body.items() if k not in ("stream", "stream_options")}, sort_keys=True)


def replay(entry: dict, stream: bool) -> Response:
    """Rebuild a cached answer as a normal completion or as SSE."""
    base = {"id": f"chatcmpl-cache-{uuid.uuid4().hex[:12]}", "created": int(time.time()), "model": entry["model"]}
    headers = {"X-Cache": "hit"}
    if not stream:
        message = {"role": "assistant", "content": entry["content"]}
        return JSONResponse(
            {**base, "object": "chat.completion", "usage": entry["usage"],
             "choices": [{"index": 0, "message": message, "finish_reason": entry["finish_reason"]}]},
            headers=headers,
        )
    base["object"] = "chat.completion.chunk"
    events = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": entry["content"]}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": entry["finish_reason"]}]},
        {**base, "choices": [], "usage": entry["usage"]},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return Response(body, media_type="text/event-stream", headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    client = httpx.AsyncClient(base_url=s.engine_url, timeout=httpx.Timeout(s.request_timeout_s, connect=5.0))
    cache = ResponseCache(s.cache_max_entries, s.cache_ttl_s) if s.cache_enabled else None
    slots = asyncio.Semaphore(s.max_concurrency)
    admitted = 0  # requests running on the engine plus requests waiting for a slot
    log_path = Path(s.log_path)

    reg = CollectorRegistry()
    m_requests = Counter("servebench_requests", "Requests by status code and cache result", ["status", "cache"], registry=reg)
    m_queue_wait = Histogram("servebench_queue_wait_seconds", "Time waiting for an engine slot", buckets=BUCKETS, registry=reg)
    m_ttft = Histogram("servebench_ttft_seconds", "Time to first token (streaming, status 200)", buckets=BUCKETS, registry=reg)
    m_latency = Histogram("servebench_latency_seconds", "Total request latency (status 200)", buckets=BUCKETS, registry=reg)
    m_prompt = Counter("servebench_prompt_tokens", "Prompt tokens in served answers", registry=reg)
    m_completion = Counter("servebench_completion_tokens", "Output tokens in served answers", registry=reg)
    m_in_flight = Gauge("servebench_in_flight", "Requests running on the engine", registry=reg)
    m_queued = Gauge("servebench_queued", "Requests waiting for an engine slot", registry=reg)

    def finish(rec: dict, t0: float, response: Response | None = None) -> Response | None:
        """Record one finished request in Prometheus and the JSON lines log."""
        if response is not None:
            rec["status"] = response.status_code
        rec["latency_s"] = round(time.perf_counter() - t0, 6)
        m_requests.labels(str(rec["status"]), rec["cache"]).inc()
        if rec["status"] == 200:
            m_latency.observe(rec["latency_s"])
            if rec["ttft_s"] is not None:
                m_ttft.observe(rec["ttft_s"])
        if rec["queue_wait_s"] is not None:
            m_queue_wait.observe(rec["queue_wait_s"])
        m_prompt.inc(rec["prompt_tokens"] or 0)
        m_completion.inc(rec["completion_tokens"] or 0)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return response

    def take_usage(rec: dict, usage: dict | None) -> None:
        usage = usage or {}
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = usage.get("completion_tokens")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        yield
        await client.aclose()

    app = FastAPI(title="ServeBench gateway", lifespan=lifespan)

    @app.get("/health")
    async def health():
        try:
            ok = (await client.get("/health", timeout=5.0)).status_code == 200
        except httpx.HTTPError:
            ok = False
        return JSONResponse({"gateway": "ok", "engine": "ok" if ok else "down"}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        nonlocal admitted
        t0 = time.perf_counter()
        rec = {"ts": time.time(), "id": uuid.uuid4().hex[:12], "stream": False, "cache": "skip", "status": None,
               "queue_wait_s": None, "ttft_s": None, "latency_s": None, "prompt_tokens": None, "completion_tokens": None}
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return finish(rec, t0, error(400, "body must be a JSON object with a non-empty 'messages' list"))
        stream = rec["stream"] = bool(body.get("stream"))

        key = None
        if cache is not None and body.get("temperature") == 0:
            key = cache_key(body)
            hit = cache.get(key)
            if hit is not None:
                rec["cache"] = "hit"
                take_usage(rec, hit["usage"])
                if stream:
                    rec["ttft_s"] = round(time.perf_counter() - t0, 6)
                return finish(rec, t0, replay(hit, stream))
            rec["cache"] = "miss"

        if admitted >= s.max_concurrency + s.max_queue:
            return finish(rec, t0, error(429, "gateway queue is full, retry later", {"Retry-After": "1"}))
        admitted += 1
        m_queued.inc()
        tq = time.perf_counter()
        try:
            # shortcut: a client that leaves while queued still gets its engine turn, fine for load tests
            await slots.acquire()
        except BaseException:
            admitted -= 1
            raise
        finally:
            m_queued.dec()
        m_in_flight.inc()
        rec["queue_wait_s"] = round(time.perf_counter() - tq, 6)

        released = False

        def release() -> None:
            nonlocal admitted, released
            if not released:
                released = True
                admitted -= 1
                slots.release()
                m_in_flight.dec()

        st = {"parts": [], "finish_reason": None, "usage": None, "done": False, "closed": False}

        async def close_stream() -> None:
            """Free the slot, record metrics, close the engine stream. Safe to call twice."""
            if st["closed"]:
                return
            st["closed"] = True
            if rec["status"] is None:
                rec["status"] = 499  # client disconnected
            release()
            take_usage(rec, st["usage"])
            if key is not None and st["done"]:
                cache.put(key, {"content": "".join(st["parts"]), "finish_reason": st["finish_reason"],
                                "usage": st["usage"], "model": body.get("model")})
            finish(rec, t0)
            # closing the engine connection makes llama-server stop generating, so it must not be cancelled
            with anyio.CancelScope(shield=True):
                await resp.aclose()

        async def relay():
            try:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            st["done"] = True
                        else:
                            chunk = json.loads(data)
                            st["usage"] = chunk.get("usage") or st["usage"]
                            for choice in chunk.get("choices") or []:
                                piece = (choice.get("delta") or {}).get("content")
                                if piece:
                                    if rec["ttft_s"] is None:
                                        rec["ttft_s"] = round(time.perf_counter() - t0, 6)
                                    st["parts"].append(piece)
                                st["finish_reason"] = choice.get("finish_reason") or st["finish_reason"]
                    yield line + "\n\n"
                rec["status"] = 200
            except httpx.HTTPError as exc:
                # headers already went out as 200, so report the failure inside the stream
                rec["status"] = 502
                yield f"data: {json.dumps({'error': {'message': f'engine stream failed: {type(exc).__name__}'}})}\n\n"
            finally:
                await close_stream()

        async def after_response() -> None:
            # covers a disconnect cancel that lands at a yield or before the generator ever started
            await gen.aclose()
            await close_stream()

        payload = {**body, "stream_options": {"include_usage": True}} if stream else body
        handed_off = False
        try:
            try:
                resp = await client.send(client.build_request("POST", "/v1/chat/completions", json=payload), stream=True)
                if resp.status_code != 200 or not stream:
                    await resp.aread()
                    await resp.aclose()
            except httpx.TimeoutException:
                return finish(rec, t0, error(504, f"engine timed out after {s.request_timeout_s}s"))
            except httpx.HTTPError as exc:
                return finish(rec, t0, error(503, f"engine unavailable at {s.engine_url}: {type(exc).__name__}"))
            if resp.status_code != 200:
                # engine 4xx (bad request, prompt too long) is the client's problem, engine 5xx is ours
                status = resp.status_code if resp.status_code < 500 else 502
                return finish(rec, t0, error(status, f"engine returned {resp.status_code}: {resp.text[:500]}"))
            if not stream:
                data = resp.json()
                take_usage(rec, data.get("usage"))
                if key is not None:
                    choice = data["choices"][0]
                    cache.put(key, {"content": choice["message"]["content"], "finish_reason": choice.get("finish_reason"),
                                    "usage": data.get("usage"), "model": data.get("model")})
                return finish(rec, t0, JSONResponse(data, headers={"X-Cache": rec["cache"]}))
            gen = relay()
            handed_off = True
            return StreamingResponse(gen, media_type="text/event-stream", headers={"X-Cache": rec["cache"]},
                                     background=BackgroundTask(after_response))
        finally:
            if not handed_off:
                release()

    return app
