# ServeBench

A small LLM inference service on a laptop CPU, measured end to end: latency, throughput and answer quality, before and after each optimization.

Status: Phase 2 (load tester and baseline) done. Optimizations, the quality eval and the full README come in later phases.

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

## Phase 2: workloads, load tester, baseline

Workloads (`servebench/workloads/`, built by `python -m scripts.build_workloads`) come from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0, pinned revision, seed 2026). Each file stores its source, license, seed and a sha256 of its content.

| Workload | What it is | Used for |
|---|---|---|
| `a_short` | 48 short chat prompts | baseline and most experiments |
| `b_prefix` | one long shared system prompt (a 650 to 900 word Dolly context) plus 48 short questions | prefix caching |
| `c_repeated` | 48 requests from 24 prompts, 12 asked once and 12 asked 3 times | response cache |

Each workload has a DEV split and a FINAL split with no shared prompts. FINAL is locked in code: loading it raises an error unless `SERVEBENCH_PHASE5=1` is set, which happens only for the one Phase 5 run. Settings are picked on DEV only.

`servebench/loadtest.py` is a closed-loop load tester (asyncio and httpx, streaming):

- N users (1, 2, 4, 8) share one fixed list of 48 requests. Each user sends its next request as soon as its last one ends. A few warmup requests run first and are not counted.
- Every request asks for 128 tokens with `ignore_eos`, so every answer is exactly 128 tokens long. A shorter answer counts as an error.
- Measured at the client: time to first token (TTFT), total latency, time per output token after the first, output tokens (from usage) and errors. Per level: p50, p95 and p99, requests per second and output tokens per second (completed requests over wall time), error rate.
- 3 repeats, run repeat by repeat (1, 2, 4, 8 users, then again). The results file shows each repeat plus the median, min and max across repeats.
- Works against the gateway or straight against `llama-server`.

The baseline (`scripts/phase2_baseline.py`) runs 0.5B Q4_K_M with 1 slot, 8 threads and prompt caching off, through the gateway with its cache off and `MAX_CONCURRENCY` 1, on DEV `a_short`. It also compares 1 user straight to `llama-server` against 1 user through the gateway to measure gateway overhead. Output: `results/phase2_baseline.json` (hardware, engine version, full server args, gateway settings, workload hash, stats and every request) and charts in `results/charts/`.

```bash
# inside WSL2, from /mnt/c/Users/clive/servebench, with nothing heavy running
~/servebench-venv/bin/python -m scripts.phase2_baseline
# or point the load tester at any running endpoint
~/servebench-venv/bin/python -m servebench.loadtest --url http://127.0.0.1:8000 --workload a_short --out results/raw/try.json
```

The runner stops if Windows CPU is above 15% before it starts. While it runs it asks Windows to stay awake (no Modern Standby, power settings unchanged), and it saves any standby or Windows Update events from that time in the results file, because both slow a laptop CPU a lot. The load tester runs in the same WSL2 VM as the engine, so it shares the CPU. Laptop CPU numbers are not GPU numbers.

## Tests

Tests use a fake engine (`tests/fake_engine.py`, no model), so they run anywhere:

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

CI runs the same steps on every push.
