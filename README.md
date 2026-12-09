# ServeBench

A small LLM inference service on a laptop CPU, measured end to end: latency, throughput and answer quality, before and after each optimization.

Status: Phase 1 (gateway) done. Load tests, results, charts and the full README come in later phases.

Engine: llama.cpp `llama-server` (official Linux CPU build b12977, run in WSL2). Models: Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct (GGUF). All numbers are laptop CPU numbers, not GPU numbers.

## Phase 1: the gateway

`servebench/gateway.py` is a FastAPI service in front of `llama-server`:

- `POST /v1/chat/completions`, OpenAI style, streaming and non-streaming. Streams pass through chunk by chunk. The gateway always asks the engine for token usage.
- Request queue: `MAX_CONCURRENCY` requests run on the engine at once and up to `MAX_QUEUE` more wait. Past that the gateway returns 429 with `Retry-After`. If a client disconnects mid-stream, the engine request is cancelled and the slot is freed.
- Response cache (off by default): exact match on the request, only for `temperature` 0, LRU with a TTL. A streaming cache hit replays the stored answer as SSE. The `X-Cache` header says `hit`, `miss` or `skip`.
- Metrics: `GET /metrics` in Prometheus format (queue wait, time to first token, latency, tokens, requests by status and cache result), plus one JSON line per request in `results/raw/gateway_requests.jsonl` (not committed).
- `GET /health` checks the gateway and the engine.
- Errors: engine down gives 503, engine error gives 502, engine timeout gives 504, a bad body gives 400.

Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `ENGINE_URL` | `http://127.0.0.1:8080` | llama-server address |
| `MAX_CONCURRENCY` | 4 | requests sent to the engine at once |
| `MAX_QUEUE` | 16 | extra requests allowed to wait |
| `CACHE_ENABLED` | false | turn on the response cache |
| `CACHE_TTL_S` | 300 | cache entry lifetime in seconds |
| `CACHE_MAX_ENTRIES` | 1000 | cache size |
| `REQUEST_TIMEOUT_S` | 120 | max wait for engine data |
| `LOG_PATH` | `results/raw/gateway_requests.jsonl` | per-request log |

## How to run (WSL2)

```bash
cd /mnt/c/Users/clive/servebench
# engine
~/tools/llama-b12977/*/llama-server -m ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8080 -c 4096 -np 2 &
# gateway
ENGINE_URL=http://127.0.0.1:8080 MAX_CONCURRENCY=2 ~/servebench-venv/bin/python -m uvicorn \
    servebench.gateway:create_app --factory --host 127.0.0.1 --port 8000
# try it
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}'
curl -s localhost:8000/metrics | grep ^servebench_
```

## Tests

Tests use a fake engine (`tests/fake_engine.py`, no model), so they run anywhere:

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

CI runs the same steps on every push.
