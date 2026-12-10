# ServeBench

A small LLM inference service on a laptop CPU, measured end to end: latency, throughput and answer quality, before and after each optimization.

Status: Phase 5 (the final run) done. The full README comes in Phase 6. Phases 2 to 4 used DEV data only and are labeled DEV. The final numbers are in [Final results](#final-results-final-workloads-and-test-set).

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

## Phase 2: workloads, load tester, baseline (DEV)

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

## Phase 3: optimizations on DEV workloads

Phase 2 showed about 20% drift between repeats on this laptop, so no experiment is compared with the old Phase 2 numbers. `scripts/phase3.py` reruns every experiment's control in the same session:

- Paired and interleaved: each repeat runs every config of an experiment once, and the config order rotates from repeat to repeat. llama-server is restarted for each config, with a 30 s cooldown before each run. When a config has a cache on, the engine and gateway restart at every user level too, so a cache never carries over from one level to the next.
- Experiments run in order and each one uses the picks before it: threads, parallel slots, prompt prefix cache, gateway response cache, model and quantization, gateway overhead.
- A Windows helper keeps the laptop awake and logs `% Processor Performance` and `% Processor Time` every 5 s. Every result stores those samples, the power mode, the Windows Update pause and any standby or update events.
- A repeat is thrown out and redone (and the results file says so) if the idle check fails, a standby or update event happens, a run errors, or a cell runs at under 85% of its median CPU performance across repeats.

```bash
~/servebench-venv/bin/python -m scripts.phase3            # skips experiments already saved
~/servebench-venv/bin/python -m scripts.phase3 --smoke    # tiny dry run into results/raw/phase3_smoke/
```

Output: `results/phase3_<experiment>.json` (hardware, server args, gateway settings, workload hash, every repeat and request, CPU samples, events, the pick and its rule), `results/phase3_summary.json` and `results/charts/phase3_<experiment>.png`.

### Phase 3 results (DEV, 3 paired repeats each)

Run on Dec 9, 2026, 3.9 hours, Intel Core Ultra 7 258V, WSL2 Ubuntu 26.04, power mode Best performance, plugged in, Windows Update paused. No standby or update events, every idle check passed (2.5% to 9.7% Windows CPU), no repeat thrown out. Under load the CPU ran at 131% to 183% of base speed (median 142%), so no heat slowdown showed up. Cells are the median of 3 repeats with min to max in brackets. These numbers are for picking settings only. The final numbers come from the locked Phase 5 run.

**a. Threads** (1 slot, `a_short`). Pick: **6 threads** (highest output tok/s at 4 users). With 8 threads llama-server competes with the load tester and gateway for the 8 cores.

| Threads | tok/s, 1 user | tok/s, 4 users |
|---|---|---|
| 4 | 74.9 (73.9 to 75.1) | 75.3 (75.3 to 75.6) |
| 6 | 84.6 (84.0 to 84.6) | 81.1 (80.7 to 83.0) |
| 8 | 61.4 (50.8 to 69.8) | 66.5 (66.0 to 70.0) |

**b. Parallel slots, continuous batching** (6 threads, `-c 4096` per slot, gateway `MAX_CONCURRENCY` = slots, `a_short`). Pick: **8 slots** (highest output tok/s at 8 users, 0 errors). At 8 users that is 1.63 times the throughput of 1 slot and a 34% lower p95 latency (12.67 s to 8.33 s).

| Slots | tok/s, 8 users | p95 latency, 8 users | median TTFT, 8 users |
|---|---|---|---|
| 1 | 81.6 (81.3 to 81.7) | 12.67 s (12.61 to 12.77) | 11117 ms (11108 to 11128) |
| 2 | 104.8 (103.9 to 105.4) | 9.97 s (9.87 to 10.72) | 7543 ms (7489 to 7551) |
| 4 | 126.7 (125.7 to 127.2) | 8.18 s (8.16 to 8.39) | 4591 ms (4586 to 4627) |
| 8 | 133.3 (132.5 to 134.1) | 8.33 s (8.23 to 8.74) | 1108 ms (1103 to 1127) |

**c. Prompt prefix cache** (`b_prefix`: about 1020 prompt tokens per request, of which about 1005 are reused when the cache is on). Pick: **on**. Median TTFT over all requests was 204 ms on vs 6575 ms off. The cost is a tail: the first request in each slot after a restart still has to read the whole prompt, so p95 latency at 8 users is 32.0 s with the cache on.

| Users | TTFT off | TTFT on | tok/s off | tok/s on |
|---|---|---|---|---|
| 1 | 3304 ms (3284 to 3324) | 88 ms (87 to 108) | 25.7 (25.5 to 25.9) | 73.3 (56.9 to 74.2) |
| 2 | 4986 ms (4948 to 5092) | 182 ms (181 to 183) | 27.4 (27.4 to 27.5) | 85.0 (82.5 to 85.2) |
| 4 | 6720 ms (6699 to 6725) | 224 ms (215 to 229) | 28.6 (28.5 to 28.6) | 90.0 (89.6 to 90.7) |
| 8 | 10056 ms (9893 to 10132) | 393 ms (392 to 409) | 29.0 (28.9 to 29.3) | 79.6 (79.6 to 79.9) |

**d. Gateway response cache** (`c_repeated`: 24 different prompts in 48 requests, so 50% is the best possible hit rate). No pick by design. The cache stays off for later runs because the load tester replays the same list. Hit rate was 50% at 1 and 4 users and 44% at 8 users, where some repeats arrive while the first copy is still running.

| Users | median latency off | median latency on | hit rate |
|---|---|---|---|
| 1 | 1.44 s (1.44 to 1.44) | 0.66 s (0.65 to 0.67) | 50% |
| 4 | 3.69 s (3.68 to 3.70) | 1.79 s (1.78 to 1.83) | 50% |
| 8 | 6.80 s (6.79 to 6.85) | 5.30 s (5.27 to 5.64) | 44% |

**e. Model and quantization** (6 threads, 8 slots, prompt cache on, `a_short`). No pick: Phase 4 measures quality first. Q8_0 beat Q4_K_M for the 0.5B model at 4 users on this CPU.

| Model | tok/s, 1 user | tok/s, 4 users |
|---|---|---|
| 0.5B Q4_K_M | 88.2 (86.2 to 88.7) | 137.7 (127.0 to 138.7) |
| 0.5B Q8_0 | 82.2 (81.8 to 82.2) | 156.4 (156.3 to 157.5) |
| 1.5B Q4_K_M | 42.3 (41.8 to 42.5) | 66.7 (66.7 to 67.2) |
| 1.5B Q8_0 | 30.3 (30.1 to 30.6) | 57.6 (57.3 to 57.7) |

**f. Gateway overhead** (fake engine with zero delay, 1 user, 1440 requests per path, direct and gateway runs interleaved). The gateway adds **3.4 ms at p50 and 3.8 ms at p95** (direct 1.59 ms p50, through the gateway 5.04 ms p50).

Settings carried into Phase 4: 0.5B Q4_K_M as the default model (still open), 6 threads, 8 slots, prompt cache on, gateway response cache off. Charts: `results/charts/phase3_*.png`.

## Phase 4: quality eval and freeze (DEV)

Data: 700 questions from the AG News test split ([fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news), pinned revision, seed 2026), built by `python -m scripts.build_eval` (needs pyarrow, only for that one build). 200 are DEV and 500 are TEST, with no overlap. The card's license field says "unknown" and its summary says the AG corpus is for research and other non-commercial use. Both are stored in the data files. TEST is locked the same way as the FINAL workloads (`SERVEBENCH_PHASE5=1`), and no model has seen it.

The eval (`servebench/evaluate.py`): zero-shot topic classification through the gateway with the Phase 3 settings (6 threads, 8 slots, prompt cache on, gateway cache off), 8 questions at a time. There is one prompt, written before any result: the labels World, Sports, Business and Sci/Tech, answer with only the label. Temperature 0, max 8 tokens, normal generation. The parser is strict: it trims whitespace and punctuation at the ends and then needs a case-insensitive exact match, so anything else is invalid and counts as wrong. Intervals are bootstrap 95% (10,000 resamples). Differences are paired (the same resampled questions for both models). A prompt fix was allowed only if a model gave over 20% invalid answers. None did (3.5% at most), so prompt v1 stands.

Results on the 200 DEV questions (`results/phase4_eval.json`, every answer included). Speed is from the Phase 3 models experiment (DEV `a_short`, median of 3 repeats):

| Model | DEV accuracy (95% interval) | invalid | tok/s, 1 user | tok/s, 4 users |
|---|---|---|---|---|
| 0.5B Q4_K_M | 68.5% (62.0 to 75.0) | 1.5% | 88.2 | 137.7 |
| 0.5B Q8_0 | 66.5% (60.0 to 73.0) | 3.5% | 82.2 | 156.4 |
| 1.5B Q4_K_M | 71.5% (65.0 to 77.5) | 1.0% | 42.3 | 66.7 |
| 1.5B Q8_0 | 83.0% (77.5 to 88.0) | 0.0% | 30.3 | 57.6 |

Paired differences (accuracy points, 95% interval): 0.5B Q4 minus Q8 +2.0 (-1.5 to +5.5). 1.5B Q4 minus Q8 -11.5 (-18.0 to -5.0). 0.5B minus 1.5B at Q4 -3.0 (-10.0 to +4.0), at Q8 -16.5 (-22.0 to -11.0). Only the two gaps that involve 1.5B Q8_0 are clearly above noise. Repeatability: 0.5B Q4_K_M asked twice on fresh engines changed 1 answer of 200 (68.5% then 69.0%).

Freeze rule (set before the results): pick the most accurate model on DEV. If another model is within 2 points of it and faster at 4 users, pick the fastest such model instead. Pick: **1.5B Q8_0** (83.0%, the next best is 11.5 points behind). It is also the slowest model, about 2.4 times slower than 0.5B Q4_K_M at 4 users. Threads, slots and caches were picked on 0.5B Q4_K_M in Phase 3 and are carried over unchanged.

`results/frozen.json` holds the frozen config, server args, engine build, the eval prompt and parser, hashes of the eval data, prompt, parser and all workloads, and the Phase 5 run list (serving and model comparison, amended before the final run as described below, prefix cache, response cache, all 4 models on FINAL `a_short`, all 4 models on the 500 TEST questions). `results/frozen.sha256` holds its hash. Phase 5 calls `scripts.phase4.check_frozen()` first and stops if either file changed after its commit or any hash differs. Chart: `results/charts/phase4_speed_quality.png`.

## Final results (FINAL workloads and TEST set)

The frozen plan in `results/frozen.json` was run once by `scripts/phase5.py`. It used the FINAL workloads (48 requests per level, never used before) and the 500 locked TEST questions. Settings were not changed after the freeze. One change was made to the plan before the run, with no FINAL or TEST data loaded, and it is recorded in `frozen.json` under `amendments`. As frozen, run a compared the baseline (0.5B Q4_K_M, plain serving) with the frozen config (1.5B Q8_0, tuned serving), which changes the model and the serving at once. So run a now has 4 configs, and each serving gain is measured on one model at a time.

- Plain serving: 8 threads, 1 slot, no caches (the Phase 2 baseline settings). Tuned serving: 6 threads, 8 slots with continuous batching, prompt cache on, gateway cache off (the frozen settings).
- Runs a to d use the Phase 3 design: 3 paired, interleaved repeats, the config order rotates, the engine restarts per config with a 30 s cooldown, and there are idle checks, standby and update checks, CPU logging and redo rules. Run e asks each model all 500 TEST questions once through the gateway, 8 at a time.
- Run on Dec 10, 2026, one session, no crash and no resume. It took 6.9 hours (24,773 s, the estimate was 7.5 h). Intel Core Ultra 7 258V, WSL2 Ubuntu 26.04, power mode Best performance, plugged in from start to end, Windows Update paused. There were no standby or update events and every idle check passed (1.9% to 5.3% Windows CPU). One check failed once (Windows telemetry at 17.5%) and passed on the retry a minute later. No repeat was thrown out or redone, and every request returned without error. Under load the CPU ran at 130% to 164% of base speed (median per cell and repeat). 20 of the 4,943 CPU samples read 0% performance while CPU time was about 80%, which is a counter read glitch and not a slowdown.
- Every number below is from `results/final.json` and `results/final_<run>.json`. Load test cells are the median of 3 repeats with min to max in brackets. Laptop CPU numbers, not GPU numbers.

**a. Plain vs tuned serving, per model** (`a_short` FINAL).

| Config | tok/s, 1 user | tok/s, 8 users | p95 latency, 8 users | median TTFT, 8 users |
|---|---|---|---|---|
| 0.5B Q4_K_M plain (baseline) | 72.5 (71.8 to 76.3) | 70.4 (68.0 to 73.4) | 15.94 s (14.79 to 16.98) | 12573 ms (12034 to 13060) |
| 0.5B Q4_K_M tuned | 89.8 (87.7 to 90.9) | 147.0 (146.7 to 147.1) | 7.39 s (7.38 to 7.42) | 576 ms (560 to 586) |
| 1.5B Q8_0 plain | 25.6 (24.7 to 25.6) | 25.3 (25.3 to 25.4) | 42.83 s (42.66 to 44.15) | 35461 ms (35296 to 35511) |
| 1.5B Q8_0 tuned (frozen) | 30.8 (30.8 to 30.9) | 64.0 (63.6 to 64.3) | 17.27 s (17.13 to 17.44) | 1490 ms (1450 to 1512) |

At 8 users tuned serving gave **0.5B Q4_K_M 2.09 times the throughput, a 21.8 times lower median TTFT and a 54% lower p95 latency**, and **1.5B Q8_0 2.53 times the throughput, a 23.8 times lower median TTFT and a 60% lower p95**. Within each paired repeat the throughput gain was 2.00 to 2.16 times (0.5B) and 2.52 to 2.53 times (1.5B). All 4 levels for every config are in `final.json`. Charts: `results/charts/final_a_*.png`.

**b. Prompt prefix cache off vs on** (frozen config, `b_prefix` FINAL). Median TTFT over all requests: 19.8 s off, 0.53 s on. The tail stays long with the cache on, because the first request in each slot still reads the whole long prompt.

| Users | TTFT off | TTFT on | p95 latency off | p95 latency on |
|---|---|---|---|---|
| 1 | 9963 ms (9941 to 9969) | 241 ms (236 to 241) | 14.80 s (14.78 to 14.86) | 5.12 s (5.02 to 5.21) |
| 2 | 15054 ms (14408 to 16082) | 461 ms (459 to 472) | 26.91 s (26.58 to 27.16) | 6.91 s (6.81 to 6.93) |
| 4 | 20094 ms (20094 to 20129) | 570 ms (552 to 577) | 57.22 s (57.22 to 57.77) | 40.20 s (39.91 to 40.41) |
| 8 | 27995 ms (27981 to 28042) | 975 ms (952 to 988) | 122.08 s (119.35 to 124.42) | 89.53 s (89.29 to 90.95) |

**c. Gateway response cache off vs on** (frozen config, `c_repeated` FINAL, 50% is the best possible hit rate). The tok/s with the cache on is served speed (hits are replayed by the gateway), not generation speed. The cache halved median latency at 1 user. At 4 and 8 users the median barely moved, because the median request is still a miss, and repeats that arrive while the first copy is still running miss too.

| Users | median latency off | median latency on | hit rate | served tok/s off | served tok/s on |
|---|---|---|---|---|---|
| 1 | 4.13 s (4.08 to 4.13) | 1.94 s (1.93 to 1.96) | 50% | 31.1 | 61.4 |
| 4 | 8.73 s (8.71 to 8.75) | 8.52 s (8.50 to 8.55) | 46% | 58.4 | 99.3 |
| 8 | 15.45 s (15.40 to 15.50) | 15.72 s (15.69 to 15.77) | 38% | 65.5 | 94.6 |

**d. Model and quantization** (tuned serving, `a_short` FINAL), output tok/s:

| Model | 1 user | 4 users |
|---|---|---|
| 0.5B Q4_K_M | 88.0 (87.8 to 88.1) | 136.5 (136.5 to 137.9) |
| 0.5B Q8_0 | 83.6 (83.6 to 83.8) | 156.5 (156.2 to 156.8) |
| 1.5B Q4_K_M | 42.4 (42.2 to 43.0) | 66.4 (66.3 to 67.3) |
| 1.5B Q8_0 | 30.6 (30.4 to 30.7) | 56.5 (53.5 to 56.6) |

**e. AG News accuracy on the 500 TEST questions** (tuned serving, prompt v1, bootstrap 95% intervals):

| Model | TEST accuracy | correct | invalid |
|---|---|---|---|
| 0.5B Q4_K_M | 65.4% (61.2 to 69.6) | 327 | 2.0% |
| 0.5B Q8_0 | 63.8% (59.6 to 68.0) | 319 | 2.6% |
| 1.5B Q4_K_M | 70.6% (66.6 to 74.4) | 353 | 1.0% |
| 1.5B Q8_0 | 76.6% (72.8 to 80.2) | 383 | 1.2% |

Paired differences (accuracy points, 95% interval): 0.5B Q4 minus Q8 +1.6 (-0.2 to +3.6). 1.5B Q4 minus Q8 -6.0 (-10.4 to -1.6). 0.5B minus 1.5B at Q4 -5.2 (-10.2 to 0.0), at Q8 -12.8 (-16.4 to -9.2). The frozen model scored 76.6% on TEST, 6.4 points below its 83.0% on DEV. That drop is expected, because DEV was used to pick it. Speed vs quality chart: `results/charts/final_e_speed_quality.png`.

```bash
~/servebench-venv/bin/python -m scripts.phase5            # the real run (refuses if results/final.json exists)
~/servebench-venv/bin/python -m scripts.phase5 --smoke    # tiny dry run on DEV data into results/raw/phase5_smoke/
```

## Tests

Tests use a fake engine (`tests/fake_engine.py`, no model), so they run anywhere:

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

CI runs the same steps on every push.
