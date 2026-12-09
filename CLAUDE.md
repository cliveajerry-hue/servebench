Project 3 Spec: ServeBench, a measured LLM inference service on a laptop CPU

Status: SPEC AGREED Dec 9, 2026. Phase 0 next. Working name "ServeBench" (can change before the repo goes public). Built with Claude Code (Opus 5.5, one session per phase). Folder C:\Users\clive\servebench. The repo's CLAUDE.md is a copy of this plan plus the working rules at the bottom.

## Why this project

Fit checks on Dec 8 showed one gap: no measured inference speed on the resume. NVIDIA AI Inference Systems scored 50/100 for exactly that (it lists vLLM, inference benchmarking, Python and C/C++). Microsoft AI/ML (200042197) asks for "inference services, evaluation frameworks, infrastructure for AI at scale, performance optimization". AI infra is also the backup target. AlertSense shows an LLM app. TaxiCast shows a trained model with honest testing. ServeBench shows serving a model and measuring it: latency, throughput, quality, and what each optimization really buys. Interview line: "I wanted to know what actually makes LLM serving fast, so I built a small inference service, a load tester and an eval harness, and measured every change before and after."

## What it does

- Runs open small LLMs on the laptop CPU with llama.cpp's server (llama-server, continuous batching, OpenAI-style API). vLLM is tried in Phase 0 (CPU backend in WSL2). It's only used, and only claimed, if it actually runs.
- Gateway (Clive's code, Python FastAPI): OpenAI-style endpoint in front of the engine, streaming passthrough, request queue with a max-concurrency limit (returns 429 when full), exact-match response cache with a TTL, per-request metrics (time to first token, total latency, tokens in and out), and a /metrics endpoint.
- Load tester (Clive's code, Python asyncio): fixed workloads, concurrency sweep (1, 2, 4, 8 users), warmup, 3 repeats. Reports p50, p95 and p99 latency, time to first token, requests per second, output tokens per second, and error rate. Saves JSON and charts.
- Eval harness (Clive's code): measures answer quality for each setup on a public labeled dataset, so every speed gain shows its quality cost.
- Experiments, each measured before and after: quantization (Q4_K_M vs Q8_0), batching (1 vs several parallel slots), prompt prefix caching on and off, gateway response cache on repeated traffic, CPU thread count, model size (0.5B vs 1.5B).
- README with results tables, charts, honest limits. CI on every push (tests run with a fake engine, no model download).

## Models and data (all public)

- Models: Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct in GGUF format (Apache 2.0). Others only if Phase 0 shows these don't work.
- Quality eval: AG News topic classification (4 labels, exact-match scoring). Split once: 200 dev questions for picking settings, 500 test questions locked for the final run.
- Workloads: (a) short chat prompts, (b) long prompts that share one system prompt (tests prefix caching), (c) traffic with repeated questions (tests the response cache). Prompts made from public text only.
- Model files stay out of git.

## Honesty rules (same as TaxiCast)

- Pick settings on dev workloads and the dev eval set only. Freeze everything in results/frozen.json. Then one final run on the locked test set and final workloads.
- Every number in the README and on the resume comes from a committed results file.
- Record the hardware (CPU model, cores, RAM, Windows or WSL2) with every result. Laptop CPU numbers are not GPU numbers, and the README says so.
- No claims about vLLM, GPUs, CUDA or C++ unless they were really used. Using llama.cpp is "used llama.cpp", not "wrote C++".
- Cost per 1,000 requests only if the service is actually run on Azure in the optional phase, labeled as estimated from the Azure list price and the measured CPU time.

## Phases (targets, move on early when done)

- Phase 0, setup and gate (Dec 9 to 10): record laptop specs. Install llama-server (official ggml-org/llama.cpp GitHub release, CPU build) and download the two models. Smoke test: tokens per second for each model and quantization at 1 user. Time-boxed (about 1 hour) try of vLLM CPU in WSL2. Gate: 0.5B Q4 must reach a usable speed (roughly 10+ output tokens per second at 1 user). If not, pick a smaller model before going on. Decide vLLM yes or no.
- Phase 1, gateway (Dec 10 to 11): FastAPI gateway with streaming, queue limit, response cache (off by default), per-request metrics. pytest tests with a fake engine. GitHub Actions CI.
- Phase 2, load tester and baseline (Dec 11 to 12): load tester and workloads. Baseline run (0.5B Q4, 1 slot, no caches) at 1, 2, 4, 8 users. Results JSON plus charts.
- Phase 3, optimizations on dev workloads (Dec 12 to 14): each experiment one at a time vs baseline: parallel slots, prefix cache, response cache, threads, Q8 vs Q4, 1.5B vs 0.5B.
- Phase 4, eval harness (Dec 13 to 14): AG News accuracy per setup on the 200 dev questions. Speed vs quality table. Pick the final "best" setup on dev only, then freeze.
- Phase 5, final run (Dec 15): one run of the frozen setups on the final workloads and the 500 locked test questions. results/final.json.
- Phase 6, README, CI, facts (Dec 15 to 16): README (architecture diagram, results tables, charts, honest limits, how to run), MIT license, results/facts.json for resume-facts.md.
- Optional Phase 7, Azure (only if time): run the gateway plus 0.5B engine on Azure Container Apps (CPU) for real cloud latency and an estimated cost per 1,000 requests.

## Target resume bullets (numbers filled in only from real results)

- Built an LLM inference service on CPU (FastAPI gateway in front of llama.cpp) with streaming, a request queue, response caching and per-request metrics, plus a load tester measuring p50/p95 latency, time to first token and throughput at 1 to 8 concurrent users.
- Raised throughput X times and cut p95 latency by Y% with continuous batching and prefix caching, each measured before and after on the same workloads.
- Built an eval harness that scores every setup on 500 held-out AG News questions: Q4 quantization ran X times faster than Q8 for a Z point accuracy change.

After Project 3 is done it replaces Munchie on the AI/ML version (and the future AI infra version). Munchie stays on SWE and Cloud.

## CLAUDE.md working rules

- Windows 11 with Smart App Control: always use the .venv Python and run tools as python -m. If a downloaded .exe is blocked, stop and tell Clive, don't try to get around it.
- Smart App Control blocks the Windows llama.cpp build (Dec 9), so the engine and all timed runs use WSL2 (Ubuntu 26.04), with the Linux venv at ~/servebench-venv and models in ~/models. Code stays in this Windows repo. Run timed scripts from /mnt/c/Users/clive/servebench with ~/servebench-venv/bin/python -m.
- Commits authored by Clive only. No Claude co-author lines.
- Never commit model files, large outputs or secrets.
- Never use the locked test set or final workloads for picking settings. Every README number must come from a committed results file. Record hardware with every result.
- Plain, simple language. No em dashes or semicolons.
- End every reply with a status line: "✅ DONE", "⏳ STILL RUNNING" or "⏸️ PAUSED", plus what to send back.
- Abel copies and pastes the full output back to the planning chat himself. No export files.
