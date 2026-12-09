"""Closed-loop load tester for an OpenAI-style streaming chat endpoint (the gateway or llama-server itself).

N users share one fixed queue of requests. Each user sends its next request as soon as its last one
finished. Every level (number of users) runs the same list. Repeats run level by level (1, 2, 4, 8, then again).
Speed requests use ignore_eos, so every answer should be exactly max_tokens long. A shorter one counts as an error.

    python -m servebench.loadtest --url http://127.0.0.1:8000 --workload a_short --out results/x.json
"""
import argparse
import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from servebench import workloads

CHAT = "/v1/chat/completions"
METRICS = ("latency_s", "ttft_s", "tpot_s")


def percentile(xs: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not xs:
        return None
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(records: list[dict], wall_s: float) -> dict:
    """Stats for one run of one level. Percentiles over completed requests from all users together."""
    ok = [r for r in records if r["error"] is None]
    out = {"requests": len(records), "completed": len(ok), "errors": len(records) - len(ok),
           "error_rate": (len(records) - len(ok)) / len(records) if records else 0.0, "wall_s": wall_s,
           "req_per_s": len(ok) / wall_s if wall_s > 0 else None,
           "output_tok_per_s": sum(r["output_tokens"] for r in ok) / wall_s if wall_s > 0 else None}
    for m in METRICS:
        vals = [r[m] for r in ok if r[m] is not None]
        for q in (50, 95, 99):
            out[f"{m[:-2]}_p{q}_s"] = percentile(vals, q)
    return out


def spread(runs: list[dict]) -> dict:
    """Median, min and max of every stat across repeats."""
    out = {}
    for k in runs[0]:
        vals = [r[k] for r in runs if r[k] is not None]
        out[k] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)} if vals else None
    return out


def request_body(w: dict, prompt: str, max_tokens: int, cache_prompt: bool) -> dict:
    return {"model": "servebench", "messages": workloads.messages(w, prompt), "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "ignore_eos": True, "cache_prompt": cache_prompt}


async def one_request(client: httpx.AsyncClient, url: str, body: dict) -> dict:
    """Send one streaming request and time it at the client."""
    rec = {"status": None, "error": None, "ttft_s": None, "latency_s": None, "tpot_s": None,
           "prompt_tokens": None, "output_tokens": None, "cache_n": None, "x_cache": None}
    usage = timings = None
    t_first = None
    t0 = time.perf_counter()
    try:
        async with client.stream("POST", url + CHAT, json=body) as r:
            rec["status"], rec["x_cache"] = r.status_code, r.headers.get("x-cache")
            if r.status_code != 200:
                await r.aread()
                rec["error"] = f"HTTP {r.status_code}"
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if "error" in chunk:
                        rec["error"] = f"stream error: {chunk['error']}"[:200]
                    for c in chunk.get("choices") or []:
                        if t_first is None and (c.get("delta") or {}).get("content"):
                            t_first = time.perf_counter()
                    usage = chunk.get("usage") or usage
                    timings = chunk.get("timings") or timings
    except httpx.HTTPError as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
    t_end = time.perf_counter()
    rec["latency_s"] = t_end - t0
    if t_first is not None:
        rec["ttft_s"] = t_first - t0
    if usage:
        rec["prompt_tokens"], rec["output_tokens"] = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if timings:
        rec["cache_n"] = timings.get("cache_n")
    n = rec["output_tokens"] or 0
    if t_first is not None and n > 1:
        rec["tpot_s"] = (t_end - t_first) / (n - 1)
    if rec["error"] is None and (t_first is None or n != body["max_tokens"]):
        rec["error"] = f"expected {body['max_tokens']} output tokens, got {rec['output_tokens']}"
    for k in METRICS:
        rec[k] = None if rec[k] is None else round(rec[k], 6)  # microseconds are plenty, keeps results files small
    return rec


async def run_level(client: httpx.AsyncClient, url: str, w: dict, users: int, max_tokens: int,
                    cache_prompt: bool) -> tuple[list[dict], float]:
    todo = iter(enumerate(w["requests"]))  # one shared queue, users pull from it in turn
    records = []
    t_start = time.perf_counter()

    async def user(u: int) -> None:
        for i, prompt in todo:
            t = time.perf_counter() - t_start
            rec = await one_request(client, url, request_body(w, prompt, max_tokens, cache_prompt))
            records.append({"user": u, "request_index": i, "start_s": round(t, 6), **rec})

    await asyncio.gather(*(user(u) for u in range(users)))
    return records, time.perf_counter() - t_start


async def run(url: str, w: dict, levels: list[int], repeats: int = 3, max_tokens: int = 128,
              cache_prompt: bool = False, timeout_s: float = 600.0) -> dict:
    """Warm up once, then run every level once per repeat. Returns stats and every request record."""
    t0 = time.perf_counter()
    out = {"started_at": datetime.now(UTC).isoformat(timespec="seconds"), "url": url,
           "workload": {"name": w["name"], "split": w["split"], "sha256": w["sha256"], "requests": len(w["requests"])},
           "settings": {"levels": levels, "repeats": repeats, "max_tokens": max_tokens, "temperature": 0,
                        "ignore_eos": True, "cache_prompt": cache_prompt, "warmup_requests": len(w["warmup"]),
                        "order": "repeat by repeat, each repeat runs every level in order"}}
    runs = {u: [] for u in levels}
    records = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0),
                                 limits=httpx.Limits(max_connections=max(levels) + 4)) as client:
        for prompt in w["warmup"]:
            warm = await one_request(client, url, request_body(w, prompt, max_tokens, cache_prompt))
            if warm["error"]:
                raise RuntimeError(f"warmup failed: {warm['error']}")
        for rep in range(repeats):
            for users in levels:
                recs, wall = await run_level(client, url, w, users, max_tokens, cache_prompt)
                stats = summarize(recs, wall)
                runs[users].append({"repeat": rep, **stats})
                records += [{"repeat": rep, "users": users, **r} for r in recs]
                f = lambda x: "n/a" if x is None else f"{x:.3f}"
                print(f"repeat {rep + 1}/{repeats} users {users}: p50 {f(stats['latency_p50_s'])}s "
                      f"ttft p50 {f(stats['ttft_p50_s'])}s {f(stats['output_tok_per_s'])} tok/s "
                      f"errors {stats['errors']} wall {wall:.0f}s", flush=True)
    out["levels"] = [{"users": u, "per_repeat": runs[u],
                      "across_repeats": spread([{k: v for k, v in r.items() if k != "repeat"} for r in runs[u]]),
                      "pooled": summarize([r for r in records if r["users"] == u],
                                          sum(r["wall_s"] for r in runs[u]))}
                     for u in levels]
    out["duration_s"] = time.perf_counter() - t0
    out["requests"] = records
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="gateway or llama-server base URL")
    ap.add_argument("--workload", default="a_short", choices=workloads.NAMES)
    ap.add_argument("--split", default="dev", choices=("dev", "final"), help="final needs SERVEBENCH_PHASE5=1")
    ap.add_argument("--users", default="1,2,4,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--cache-prompt", action="store_true", help="let llama-server reuse cached prompt prefixes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = workloads.load(a.workload, a.split)
    res = asyncio.run(run(a.url, w, [int(u) for u in a.users.split(",")], a.repeats, a.max_tokens, a.cache_prompt))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
