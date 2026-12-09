"""Phase 0 smoke test: each model and quant at 1 user, 5 fixed prompts, one at a time.

Measures time to first token (TTFT) and output tokens per second, saves results/phase0_smoke.json.
Runs inside WSL2 (Smart App Control blocks the Windows build). From the repo on /mnt/c:
    ~/servebench-venv/bin/python -m scripts.smoke
"""
import json
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from scripts.hardware import collect

PORT = 8089
URL = f"http://127.0.0.1:{PORT}"
MAX_TOKENS = 128
MODELS = [
    "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "qwen2.5-0.5b-instruct-q8_0.gguf",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "qwen2.5-1.5b-instruct-q8_0.gguf",
]
PROMPTS = [
    "Explain what a CPU cache is in three sentences.",
    "Write a short haiku about autumn rain.",
    "List five common uses of the Python programming language.",
    "What is the difference between latency and throughput?",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
]
WARMUP = "Say hello."
MODELS_DIR = Path.home() / "models"  # Linux disk in WSL2, avoids loading through /mnt/c


def server_exe() -> Path:
    found = sorted((Path.home() / "tools").rglob("llama-server"))
    assert found, "llama-server not found under ~/tools (run inside WSL2)"
    return found[0]


def wait_ready(proc: subprocess.Popen, timeout: float = 120, url: str = URL) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"{proc.args[0]} exited with code {proc.returncode}")
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


def ask(client: httpx.Client, prompt: str) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    t_first = None
    usage, timings, text = None, None, []
    with client.stream("POST", f"{URL}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    t_first = t_first or time.perf_counter()
                    text.append(piece)
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
    t_end = time.perf_counter()
    out_tokens = usage["completion_tokens"]
    assert out_tokens > 0 and t_first, "no tokens streamed"
    decode_s = t_end - t_first
    return {
        "prompt": prompt,
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": out_tokens,
        "ttft_ms": round((t_first - t0) * 1000, 1),
        "total_ms": round((t_end - t0) * 1000, 1),
        # decode speed after the first token, the usual "output tokens per second"
        "output_tok_per_s": round((out_tokens - 1) / decode_s, 2) if out_tokens > 1 else None,
        "end_to_end_tok_per_s": round(out_tokens / (t_end - t0), 2),
        "server_predicted_per_s": round(timings["predicted_per_second"], 2) if timings else None,
        "server_prompt_ms": round(timings["prompt_ms"], 1) if timings else None,
        "text_preview": "".join(text)[:120],
    }


def run_model(exe: Path, model: str) -> dict:
    args = [str(exe), "-m", str(MODELS_DIR / model), "--port", str(PORT), "-c", "4096", "-np", "1"]
    log_path = Path("results/raw") / f"llama-server_{Path(model).stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            t_load = time.perf_counter()
            wait_ready(proc)
            load_s = time.perf_counter() - t_load
            with httpx.Client(timeout=300) as client:
                ask(client, WARMUP)
                rows = [ask(client, p) for p in PROMPTS]
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    med = lambda k: round(statistics.median(r[k] for r in rows), 2)
    return {
        "model": model,
        "server_args": args[1:],
        "load_s": round(load_s, 1),
        "median_ttft_ms": med("ttft_ms"),
        "median_output_tok_per_s": med("output_tok_per_s"),
        "median_end_to_end_tok_per_s": med("end_to_end_tok_per_s"),
        "median_server_predicted_per_s": med("server_predicted_per_s") if rows[0]["server_predicted_per_s"] else None,
        "requests": rows,
    }


def main() -> None:
    exe = server_exe()
    version = subprocess.run([str(exe), "--version"], check=False, capture_output=True, text=True)
    out = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "hardware": collect(),
        "engine": {"name": "llama.cpp llama-server (official Linux CPU build, b12977)", "exe": exe.as_posix(), "version": (version.stdout + version.stderr).strip()},
        "settings": {"users": 1, "max_tokens": MAX_TOKENS, "temperature": 0, "ctx": 4096, "parallel_slots": 1,
                     "threads": "llama-server default", "warmup_requests": 1, "prompts": PROMPTS},
        "results": [],
    }
    for model in MODELS:
        print(f"== {model}", flush=True)
        res = run_model(exe, model)
        out["results"].append(res)
        print(f"   TTFT {res['median_ttft_ms']} ms, {res['median_output_tok_per_s']} tok/s", flush=True)
    Path("results/phase0_smoke.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
