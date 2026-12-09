"""Fixed load test workloads (JSON files next to this module) and the lock on the FINAL splits.

FINAL workloads are for the one Phase 5 run only. Loading one needs SERVEBENCH_PHASE5=1 in the environment.
"""
import hashlib
import json
import os
from pathlib import Path

DIR = Path(__file__).parent
NAMES = ("a_short", "b_prefix", "c_repeated")
N_REQUESTS = 48
N_WARMUP = 4
PHASE5_FLAG = "SERVEBENCH_PHASE5"


def content_hash(w: dict) -> str:
    body = {k: v for k, v in w.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load(name: str, split: str = "dev") -> dict:
    if name not in NAMES or split not in ("dev", "final"):
        raise ValueError(f"unknown workload {name!r} split {split!r}")
    if split == "final" and os.environ.get(PHASE5_FLAG) != "1":
        raise PermissionError(f"FINAL workloads are locked until Phase 5 (set {PHASE5_FLAG}=1 only for the final run)")
    w = json.loads((DIR / f"{name}_{split}.json").read_text(encoding="utf-8"))
    if content_hash(w) != w["sha256"]:
        raise ValueError(f"{name}_{split}.json does not match its sha256, the file was edited")
    return w


def messages(w: dict, prompt: str) -> list[dict]:
    return ([{"role": "system", "content": w["system"]}] if w.get("system") else []) + [{"role": "user", "content": prompt}]
