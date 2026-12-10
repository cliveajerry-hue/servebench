# ServeBench

[![CI](https://github.com/cliveajerry-hue/servebench/actions/workflows/ci.yml/badge.svg)](https://github.com/cliveajerry-hue/servebench/actions/workflows/ci.yml)

ServeBench is a small LLM inference service and a measurement kit around it. A FastAPI gateway sits in front of llama.cpp's `llama-server` and adds streaming, a request queue, a response cache and per-request metrics. A load tester measures latency, time to first token (TTFT) and throughput at 1 to 8 users, and an eval harness scores answer quality on AG News. Every optimization was measured before and after on the same workloads, settings were picked on DEV data only, and the final numbers come from one locked run. Everything ran on one laptop CPU (Intel Core Ultra 7 258V, 8 cores) inside WSL2 Ubuntu 26.04, with Qwen2.5 0.5B and 1.5B Instruct in GGUF format. These are laptop CPU numbers, not GPU numbers.

## Headline results

From the one final run in [results/final.json](results/final.json) on FINAL workloads and 500 locked TEST questions. "Plain" serving is the starting point: 8 threads, 1 slot, no caches. "Tuned" serving is what DEV picked: 6 threads, 8 slots with continuous batching, prompt prefix cache on. Each cell is the median of 3 paired repeats.

**Tuned vs plain serving at 8 concurrent users** (`a_short` workload, 128 output tokens per request):

| Model | Output tok/s | Median TTFT | p95 latency |
|---|---|---|---|
| 0.5B Q4_K_M | 70.4 to 147.0 (**2.09x**) | 12.57 s to 0.58 s (**21.8x lower**) | 15.94 s to 7.39 s (**54% lower**) |
| 1.5B Q8_0 | 25.3 to 64.0 (**2.53x**) | 35.46 s to 1.49 s (**23.8x lower**) | 42.83 s to 17.27 s (**60% lower**) |

- **Prompt prefix cache:** on a workload where every request shares a long system prompt (about 1,140 prompt tokens per request, about 1,125 of them reused from the cache), median TTFT fell from 19.8 s to 0.53 s with 1.5B Q8_0 (all user levels pooled).
- **Gateway overhead:** 3.4 ms at p50 and 3.8 ms at p95, measured in Phase 3 against a fake engine with zero delay (1,440 requests per path, 1 user), so it is the gateway's own cost and not model time.
- **Quality on 500 held-out AG News questions** (zero-shot topic classification, bootstrap 95% intervals):

| Model | TEST accuracy | 95% interval |
|---|---|---|
| 0.5B Q4_K_M | 65.4% | 61.2 to 69.6 |
| 0.5B Q8_0 | 63.8% | 59.6 to 68.0 |
| 1.5B Q4_K_M | 70.6% | 66.6 to 74.4 |
| 1.5B Q8_0 (picked on DEV) | 76.6% | 72.8 to 80.2 |

Every resume number is listed with its source file and JSON path in [results/facts.json](results/facts.json), and a test checks it against that file.

## Architecture

```mermaid
flowchart LR
    LT["Load tester<br/>asyncio, 1 to 8 users"] -->|"OpenAI-style HTTP, streaming"| GW
    EH["Eval harness<br/>AG News, 8 at a time"] -->|"OpenAI-style HTTP"| GW
    subgraph GW["FastAPI gateway"]
        direction TB
        RC["Response cache<br/>exact match, TTL, off by default"] --> Q["Queue<br/>max concurrency, 429 when full"]
        MET["Metrics<br/>/metrics and a JSON line per request"]
    end
    GW -->|"streaming passthrough"| LS["llama-server (llama.cpp b12977)<br/>parallel slots, continuous batching, prompt cache"]
    LS --- M[("Qwen2.5 GGUF models")]
    LT --> R[("results/*.json and charts")]
    EH --> R
```

- **Gateway** ([servebench/gateway.py](servebench/gateway.py)): `POST /v1/chat/completions`, streaming and non-streaming, passes the stream through chunk by chunk. A request first checks the response cache (exact match, temperature 0 only, LRU with a TTL, off by default). A miss then waits in the queue: `MAX_CONCURRENCY` requests run on the engine at once and up to `MAX_QUEUE` more wait, past that the gateway returns 429 with `Retry-After`. If a client disconnects, the engine request is cancelled. `GET /metrics` exposes Prometheus metrics (queue wait, TTFT, latency, tokens, status, cache result). Engine down gives 503, engine error 502, engine timeout 504.
- **Load tester** ([servebench/loadtest.py](servebench/loadtest.py)): closed loop, N users share a fixed list of 48 requests, each user sends its next request as soon as the last one ends. Warmup requests are not counted. Every request asks for exactly 128 tokens (`ignore_eos`), so speed does not depend on answer length. It reports p50, p95 and p99 latency, TTFT, time per output token, requests per second, output tokens per second and errors.
- **Eval harness** ([servebench/evaluate.py](servebench/evaluate.py)): one fixed zero-shot prompt (labels World, Sports, Business, Sci/Tech, answer with the label only), temperature 0, a strict parser where anything but an exact label counts as wrong, bootstrap intervals and paired differences between models.

Gateway settings are environment variables:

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

## Method

The goal was numbers that hold up, so the setup works like a train and test split for systems work.

- **DEV vs FINAL workloads.** Three workloads built from databricks-dolly-15k: `a_short` (48 short chat prompts), `b_prefix` (one long shared system prompt plus 48 short questions, for prefix caching) and `c_repeated` (48 requests from 24 prompts, half of them repeated, for the response cache). Each has a DEV split and a FINAL split with no shared prompts. Each file stores its source, seed and a SHA256 of its content.
- **DEV vs TEST questions, locked in code.** 700 AG News questions split into 200 DEV and 500 TEST. Loading a FINAL workload or the TEST questions raises an error unless `SERVEBENCH_PHASE5=1` is set, and only the final run script sets it.
- **Paired and interleaved runs.** Laptop speed drifted about 20% between sessions, so no result is compared with an old run. Each experiment reruns its own control in the same session. Each of 3 repeats runs every config once, and the config order rotates from repeat to repeat. The engine restarts for every config with a 30 s cooldown, and caches never carry over between user levels.
- **Idle checks and CPU logging.** A run only starts if Windows CPU use is under 15%. A Windows helper keeps the laptop awake and logs `% Processor Performance` and `% Processor Time` every 5 s. Standby and Windows Update events are saved with each result. A repeat is thrown out and redone if an idle check fails, an event happens, a run errors, or the CPU ran under 85% of its median speed. No repeat was thrown out in the final run.
- **Freeze rule.** Settings were picked on DEV only: threads, slots and caches in Phase 3, then the model in Phase 4 with a rule written before any eval result (the most accurate model on DEV, unless one within 2 points is faster). The pick, the server args, the eval prompt and parser and the hashes of all data went into [results/frozen.json](results/frozen.json), with its own hash in [results/frozen.sha256](results/frozen.sha256). The final run checks both and stops on any mismatch.
- **One amendment before the final run.** As frozen, run a compared the baseline (0.5B Q4_K_M, plain serving) with the frozen config (1.5B Q8_0, tuned serving). That mixed a model change with the serving changes, so the gap could not be split into what tuned serving buys and what the bigger model costs. Run a was changed to 4 paired configs, each model with plain and tuned serving. No FINAL workload or TEST question had been loaded, and the frozen pick did not change. The amendment is recorded in `frozen.json` under `amendments` and was committed before the run.
- **Hardware with every result.** Each results file stores the CPU, cores, RAM, Windows and WSL2 versions, power mode, engine build and full server args.

The DEV experiments behind each pick (threads, slots, prefix cache, response cache, model and quantization, gateway overhead, DEV accuracy) are in the [development log](docs/development-log.md).

## Final results

The frozen plan ran once on Dec 10, 2026 in one session of 6.9 hours: Intel Core Ultra 7 258V, 8 cores, WSL2 Ubuntu 26.04 with 8 vCPUs and 15.4 GB RAM, power mode Best performance, plugged in. There were no standby or update events, every request returned without error, and the CPU ran at 130% to 164% of base speed under load (median per cell and repeat). Load test cells are the median of 3 repeats with min to max in brackets. Raw per-run data is in `results/final_<run>.json`.

**a. Plain vs tuned serving, per model** (`a_short` FINAL). Plain: 8 threads, 1 slot, no caches. Tuned: 6 threads, 8 slots, prompt cache on.

| Config | tok/s, 1 user | tok/s, 8 users | p95 latency, 8 users | median TTFT, 8 users |
|---|---|---|---|---|
| 0.5B Q4_K_M plain (baseline) | 72.5 (71.8 to 76.3) | 70.4 (68.0 to 73.4) | 15.94 s (14.79 to 16.98) | 12573 ms (12034 to 13060) |
| 0.5B Q4_K_M tuned | 89.8 (87.7 to 90.9) | 147.0 (146.7 to 147.1) | 7.39 s (7.38 to 7.42) | 576 ms (560 to 586) |
| 1.5B Q8_0 plain | 25.6 (24.7 to 25.6) | 25.3 (25.3 to 25.4) | 42.83 s (42.66 to 44.15) | 35461 ms (35296 to 35511) |
| 1.5B Q8_0 tuned (frozen) | 30.8 (30.8 to 30.9) | 64.0 (63.6 to 64.3) | 17.27 s (17.13 to 17.44) | 1490 ms (1450 to 1512) |

Within each paired repeat the 8-user throughput gain was 2.00 to 2.16 times for 0.5B and 2.52 to 2.53 times for 1.5B. All 4 user levels for every config are in `final.json`.

![Output tokens per second, plain vs tuned](results/charts/final_a_throughput.png)
![Median TTFT, plain vs tuned](results/charts/final_a_ttft.png)
![p95 latency, plain vs tuned](results/charts/final_a_latency_p95.png)

**b. Prompt prefix cache off vs on** (frozen config, `b_prefix` FINAL). Median TTFT over all requests: 19.8 s off, 0.53 s on.

| Users | TTFT off | TTFT on | p95 latency off | p95 latency on |
|---|---|---|---|---|
| 1 | 9963 ms (9941 to 9969) | 241 ms (236 to 241) | 14.80 s (14.78 to 14.86) | 5.12 s (5.02 to 5.21) |
| 2 | 15054 ms (14408 to 16082) | 461 ms (459 to 472) | 26.91 s (26.58 to 27.16) | 6.91 s (6.81 to 6.93) |
| 4 | 20094 ms (20094 to 20129) | 570 ms (552 to 577) | 57.22 s (57.22 to 57.77) | 40.20 s (39.91 to 40.41) |
| 8 | 27995 ms (27981 to 28042) | 975 ms (952 to 988) | 122.08 s (119.35 to 124.42) | 89.53 s (89.29 to 90.95) |

![TTFT with prefix cache off and on](results/charts/final_b_ttft.png)

**c. Gateway response cache off vs on** (frozen config, `c_repeated` FINAL, 50% is the best possible hit rate). With the cache on, tok/s is served speed (hits are replayed by the gateway), not generation speed.

| Users | median latency off | median latency on | hit rate | served tok/s off | served tok/s on |
|---|---|---|---|---|---|
| 1 | 4.13 s (4.08 to 4.13) | 1.94 s (1.93 to 1.96) | 50% | 31.1 | 61.4 |
| 4 | 8.73 s (8.71 to 8.75) | 8.52 s (8.50 to 8.55) | 46% | 58.4 | 99.3 |
| 8 | 15.45 s (15.40 to 15.50) | 15.72 s (15.69 to 15.77) | 38% | 65.5 | 94.6 |

![Median latency with response cache off and on](results/charts/final_c_latency.png)

**d. Model and quantization** (tuned serving, `a_short` FINAL), output tok/s:

| Model | 1 user | 4 users |
|---|---|---|
| 0.5B Q4_K_M | 88.0 (87.8 to 88.1) | 136.5 (136.5 to 137.9) |
| 0.5B Q8_0 | 83.6 (83.6 to 83.8) | 156.5 (156.2 to 156.8) |
| 1.5B Q4_K_M | 42.4 (42.2 to 43.0) | 66.4 (66.3 to 67.3) |
| 1.5B Q8_0 | 30.6 (30.4 to 30.7) | 56.5 (53.5 to 56.6) |

On this CPU Q4_K_M was not faster than Q8_0 for the 0.5B model at 4 users. For 1.5B, Q4_K_M was 1.4 times faster at 1 user and 1.2 times at 4 users.

![Output tokens per second per model](results/charts/final_d_throughput.png)

**e. AG News accuracy on the 500 TEST questions** (tuned serving, bootstrap 95% intervals):

| Model | TEST accuracy | correct | invalid answers |
|---|---|---|---|
| 0.5B Q4_K_M | 65.4% (61.2 to 69.6) | 327 | 2.0% |
| 0.5B Q8_0 | 63.8% (59.6 to 68.0) | 319 | 2.6% |
| 1.5B Q4_K_M | 70.6% (66.6 to 74.4) | 353 | 1.0% |
| 1.5B Q8_0 | 76.6% (72.8 to 80.2) | 383 | 1.2% |

Paired differences (accuracy points, 95% interval): 0.5B Q4 minus Q8 +1.6 (-0.2 to +3.6). 1.5B Q4 minus Q8 -6.0 (-10.4 to -1.6). 0.5B minus 1.5B at Q4 -5.2 (-10.2 to 0.0), at Q8 -12.8 (-16.4 to -9.2).

![Speed vs quality per model](results/charts/final_e_speed_quality.png)

## Honest limits

- **Laptop CPU, not GPU.** One Intel Core Ultra 7 258V. These numbers say nothing about GPU serving, and no GPU, CUDA or vLLM result is claimed. vLLM was tried in Phase 0 and only ran in a slow eager mode, so it was dropped.
- **WSL2.** The engine ran in a WSL2 VM with 8 vCPUs and 15.4 GB RAM on Windows 11, not on bare Linux.
- **The load tester shares the CPU.** Load tester, gateway and engine ran on the same 8 cores. That is part of why 6 engine threads beat 8.
- **Threads and slots were tuned on 0.5B Q4_K_M** and carried over to 1.5B Q8_0 unchanged. They may not be the best settings for the bigger model.
- **Fixed 128-token outputs.** Every load test request generates exactly 128 tokens with `ignore_eos`. Real traffic has mixed answer lengths.
- **Cold-slot p95 tail with prefix caching.** The first request in each slot after an engine restart still reads the whole long prompt, so p95 latency stays long with the cache on (89.5 s at 8 users on `b_prefix`). The median TTFT gain is real, the tail is not fixed.
- **The response cache only helps at 1 user.** At 4 and 8 users repeats often arrive while the first copy is still running, and with no request coalescing they miss. Median latency barely moved there. Its tok/s is served speed, not generated speed.
- **One quality task.** AG News topic classification with one zero-shot prompt. It does not measure chat quality, reasoning or long answers.
- **TEST is lower than DEV.** 1.5B Q8_0 scored 83.0% on DEV and 76.6% on TEST. Some drop is expected, because DEV was used to pick the model.
- **Small runs.** 48 requests per user level and 3 repeats. The min to max ranges show the spread, but rare tail events can still be missed.

## How to run it

Needs Windows 11 with WSL2 (Ubuntu 26.04 was used). The timed scripts call `powershell.exe` through WSL interop for the idle check, keep-awake and CPU logging, so they need WSL on Windows. Tests run anywhere.

1. llama.cpp release [b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977), official Linux CPU build, into `~/tools`:

```bash
mkdir -p ~/tools/llama-b12977 && cd ~/tools/llama-b12977
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-ubuntu-x64.tar.gz
echo "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b  llama-b12977-bin-ubuntu-x64.tar.gz" | sha256sum -c
tar xzf llama-b12977-bin-ubuntu-x64.tar.gz
```

2. The 4 models from the official Qwen GGUF repos into `~/models` (the scripts load them from the Linux disk):

```bash
mkdir -p ~/models && cd ~/models
curl -LO https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
curl -LO https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf
curl -LO https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
curl -LO https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q8_0.gguf
sha256sum -c <<'EOF'
74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  qwen2.5-0.5b-instruct-q4_k_m.gguf
ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e  qwen2.5-0.5b-instruct-q8_0.gguf
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  qwen2.5-1.5b-instruct-q4_k_m.gguf
d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8  qwen2.5-1.5b-instruct-q8_0.gguf
EOF
```

3. A Python 3.12 venv (made with [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.12 ~/servebench-venv
uv pip install --python ~/servebench-venv/bin/python -r requirements-dev.txt
```

4. Try the service by hand, from the repo folder in WSL2:

```bash
~/tools/llama-b12977/*/llama-server -m ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8080 -c 4096 -np 2 &
ENGINE_URL=http://127.0.0.1:8080 MAX_CONCURRENCY=2 ~/servebench-venv/bin/python -m uvicorn \
    servebench.gateway:create_app --factory --host 127.0.0.1 --port 8000 &
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}'
curl -s localhost:8000/metrics | grep ^servebench_
```

5. The scripts in order, each with `~/servebench-venv/bin/python -m`, from the repo folder and with nothing heavy running:

| Step | Command | Output |
|---|---|---|
| Hardware record | `scripts.hardware` | `results/hardware.json` |
| Smoke test and gate | `scripts.smoke` | `results/phase0_smoke.json` |
| Build workloads (already committed) | `scripts.build_workloads` | `servebench/workloads/*.json` |
| Build AG News splits (already committed, needs pyarrow) | `scripts.build_eval` | `servebench/evalsets/*.json` |
| Baseline | `scripts.phase2_baseline` | `results/phase2_baseline.json` |
| Optimizations on DEV (about 4 hours) | `scripts.phase3` | `results/phase3_*.json` |
| DEV eval and freeze | `scripts.phase4` | `results/phase4_eval.json`, `results/frozen.json` |
| Final run (about 7 hours) | `scripts.phase5` | `results/final*.json` |

`scripts.phase3` skips experiments that already have a results file. `scripts.phase4` refuses to run if `results/frozen.json` exists and `scripts.phase5` refuses if `results/final.json` exists, so freezing and the final run happen once. To redo them on your machine, start from a copy of the repo without those files. Both `scripts.phase3` and `scripts.phase5` take `--smoke` for a short dry run on DEV data into `results/raw/`.

## Tests

Tests use a fake engine ([tests/fake_engine.py](tests/fake_engine.py)), so they need no model and run anywhere. They cover the gateway (streaming, queue limit, cache, metrics, errors), the load tester stats, the workload and TEST locks, the eval parser and bootstrap, the Phase 3 and Phase 5 runners, and a check that every value in `results/facts.json` matches its source file.

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

GitHub Actions runs the same steps on every push.

## Data and licenses

- **Code:** MIT license, see [LICENSE](LICENSE). The MIT license covers the code in this repo only, not the data or the models.
- **Workloads:** built from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) by Databricks, licensed [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The workload files in `servebench/workloads/` are derived from it (prompts selected and arranged, pinned revision, seed 2026) and are shared under the same CC BY-SA 3.0 license.
- **Eval data:** AG News from [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news) (pinned revision, seed 2026). The dataset card lists the license as unknown and says the AG corpus is provided for research and other non-commercial use. It is used here for non-commercial research only. Please cite: Xiang Zhang, Junbo Zhao, Yann LeCun. Character-level Convolutional Networks for Text Classification. Advances in Neural Information Processing Systems 28 (NIPS 2015).
- **Models:** Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct GGUF by the Qwen team, Apache 2.0. Model files are not in this repo.
- **Engine:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), used as a prebuilt release. No llama.cpp code was written for this project.
