"""AG News zero-shot topic classification: the eval splits (TEST locked until Phase 5), one prompt, a strict parser,
scoring and bootstrap intervals. run() asks every question through an OpenAI-style endpoint (the gateway).

The splits are built once by scripts/build_eval.py into servebench/evalsets/.
"""
import asyncio
import hashlib
import inspect
import json
import os
import string
import time
from pathlib import Path

import httpx
import numpy as np

from servebench.workloads import PHASE5_FLAG, content_hash

DIR = Path(__file__).parent / "evalsets"
SPLITS = ("dev", "test")
LABELS = ("World", "Sports", "Business", "Sci/Tech")  # AG News label ids 0 to 3
# v1 was written on Dec 9, 2026, before any model answered a question. One fix is allowed, only if some model gives
# over INVALID_LIMIT invalid answers on DEV. The fix then applies to every model and both versions stay logged.
PROMPTS = {
    "v1": {"system": "You classify news articles by topic. The topics are: World, Sports, Business, Sci/Tech. "
                     "Reply with only the topic label, exactly as written here, and nothing else.",
           "user": "Article: {text}"},
}
INVALID_LIMIT = 0.20
MAX_TOKENS = 8  # every label is a few tokens, an answer much longer than that is invalid anyway
N_BOOT, SEED = 10_000, 2026


def path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown eval split {split!r}")
    return DIR / f"ag_news_{split}.json"


def load(split: str = "dev") -> dict:
    if split == "test" and os.environ.get(PHASE5_FLAG) != "1":
        raise PermissionError(f"the TEST questions are locked until Phase 5 (set {PHASE5_FLAG}=1 only for the final run)")
    d = json.loads(path(split).read_text(encoding="utf-8"))
    if content_hash(d) != d["sha256"]:
        raise ValueError(f"{path(split).name} does not match its sha256, the file was edited")
    return d


def file_hash(split: str) -> str:
    """Content hash of a split file without unlocking it (for frozen.json, nothing is asked)."""
    return content_hash(json.loads(path(split).read_text(encoding="utf-8")))


def prompt_hash(version: str) -> str:
    return hashlib.sha256(json.dumps(PROMPTS[version], sort_keys=True).encode()).hexdigest()


def parser_hash() -> str:
    return hashlib.sha256(inspect.getsource(parse).encode()).hexdigest()


def messages(text: str, version: str = "v1") -> list[dict]:
    p = PROMPTS[version]
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(text=text)}]


def parse(answer: str | None) -> str | None:
    """Strict: trim whitespace and punctuation at both ends, then a case-insensitive exact match to one label."""
    a = (answer or "").strip(string.whitespace + string.punctuation).casefold()
    return next((lab for lab in LABELS if lab.casefold() == a), None)


def score(items: list[dict], answers: list[str | None]) -> list[dict]:
    out = []
    for it, ans in zip(items, answers, strict=True):
        pred = parse(ans)
        out.append({"id": it["id"], "label": it["label"], "answer": ans, "pred": pred, "valid": pred is not None,
                    "correct": pred == it["label"]})
    return out


def bootstrap_ci(x, n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95% percentile interval of the mean of x, resampling questions with replacement."""
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    return [float(v) for v in np.percentile(x[idx].mean(axis=1), [2.5, 97.5])]


def summary(records: list[dict]) -> dict:
    correct = [r["correct"] for r in records]
    invalid = sum(not r["valid"] for r in records)
    return {"n": len(records), "correct": sum(correct), "accuracy": sum(correct) / len(records),
            "accuracy_ci95": bootstrap_ci(correct), "invalid": invalid, "invalid_rate": invalid / len(records)}


def paired(a: list[dict], b: list[dict]) -> dict:
    """Accuracy of a minus b on the same questions, with a paired bootstrap 95% interval (same resample for both)."""
    assert [r["id"] for r in a] == [r["id"] for r in b], "paired runs must cover the same questions in the same order"
    d = np.array([r["correct"] for r in a], dtype=float) - np.array([r["correct"] for r in b], dtype=float)
    return {"diff": float(d.mean()), "ci95": bootstrap_ci(d), "only_a_correct": int((d > 0).sum()),
            "only_b_correct": int((d < 0).sum())}


async def run(url: str, items: list[dict], version: str = "v1", concurrency: int = 8,
              timeout_s: float = 300.0) -> list[dict]:
    """Ask every question once, at most `concurrency` at a time. Temperature 0, normal generation (no ignore_eos).
    Returns one scored record per item, in item order. Any HTTP error stops the run."""
    sem = asyncio.Semaphore(concurrency)

    async def ask(client: httpx.AsyncClient, it: dict) -> dict:
        body = {"model": "servebench", "messages": messages(it["text"], version), "temperature": 0,
                "max_tokens": MAX_TOKENS, "cache_prompt": True}
        async with sem:
            t0 = time.perf_counter()
            r = await client.post(url + "/v1/chat/completions", json=body)
            r.raise_for_status()
            d = r.json()
        ch = d["choices"][0]
        return {"answer": ch["message"]["content"], "finish_reason": ch.get("finish_reason"),
                "output_tokens": (d.get("usage") or {}).get("completion_tokens"),
                "latency_s": round(time.perf_counter() - t0, 4)}

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0),
                                 limits=httpx.Limits(max_connections=concurrency + 2)) as client:
        got = await asyncio.gather(*(ask(client, it) for it in items))
    return [{**s, **g} for s, g in zip(score(items, [g["answer"] for g in got]), got, strict=True)]
