"""Build the load test workloads from databricks-dolly-15k (CC BY-SA 3.0) into servebench/workloads/*.json.

Three workloads, each with a DEV and a FINAL split that share no prompts:
  a_short     48 short chat prompts
  b_prefix    one long shared system prompt (a ~750 word Dolly context) plus 48 short questions
  c_repeated  48 requests drawn from 24 unique prompts, 12 asked once and 12 asked 3 times
Run once (needs network for the first download): python -m scripts.build_workloads
"""
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

from servebench.workloads import DIR, N_REQUESTS, N_WARMUP, content_hash

REPO = "databricks/databricks-dolly-15k"
REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
SEED = 2026
SOURCE = {"dataset": REPO, "revision": REVISION, "file": "databricks-dolly-15k.jsonl", "license": "CC BY-SA 3.0",
          "url": f"https://huggingface.co/datasets/{REPO}", "seed": SEED}
SYSTEM = ("You are a helpful assistant. Here is a reference document.\n\n{context}\n\n"
          "Answer the user's question in a few sentences.")


def short_prompts(rows: list[dict]) -> list[str]:
    """Unique short questions with no context, in a fixed shuffled order."""
    seen, out = set(), []
    for r in rows:
        text = " ".join(r["instruction"].split())
        if (r["category"] in ("open_qa", "general_qa", "brainstorming", "creative_writing") and not r["context"].strip()
                and 4 <= len(text.split()) <= 30 and text.isascii() and text.lower() not in seen):
            seen.add(text.lower())
            out.append(text)
    random.Random(SEED).shuffle(out)
    return out


def write(name: str, split: str, description: str, requests: list[str], warmup: list[str], system: str | None = None,
          extra: dict | None = None) -> None:
    assert len(requests) == N_REQUESTS and len(warmup) == N_WARMUP
    w = {"name": name, "split": split, "description": description, "source": {**SOURCE, **(extra or {})},
         "system": system, "warmup": warmup, "requests": requests}
    w["sha256"] = content_hash(w)
    (DIR / f"{name}_{split}.json").write_text(json.dumps(w, indent=1) + "\n", encoding="utf-8")
    print(f"{name}_{split}: {len(requests)} requests, {len(set(requests))} unique, sha256 {w['sha256'][:12]}")


def main() -> None:
    path = hf_hub_download(REPO, SOURCE["file"], repo_type="dataset", revision=REVISION)
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    pool = iter(short_prompts(rows))
    take = lambda n: [next(pool) for _ in range(n)]  # every take is disjoint from the others

    long_ctx = [(i, r) for i, r in enumerate(rows) if 650 <= len(r["context"].split()) <= 900 and r["context"].isascii()]
    ctx = dict(zip(("dev", "final"), random.Random(SEED).sample(long_ctx, 2), strict=True))

    for split in ("dev", "final"):
        write("a_short", split, "Short chat prompts, one per request.", take(N_REQUESTS), take(N_WARMUP))

        i, r = ctx[split]
        write("b_prefix", split, "One long shared system prompt plus a short question per request (prefix caching).",
              take(N_REQUESTS), take(N_WARMUP), system=SYSTEM.format(context=" ".join(r["context"].split())),
              extra={"system_context_row": i, "system_context_words": len(r["context"].split())})

        once, thrice = take(12), take(12)
        mixed = once + thrice * 3
        random.Random(f"{SEED}-{split}").shuffle(mixed)
        write("c_repeated", split, "24 unique prompts, 12 asked once and 12 asked 3 times (response cache).",
              mixed, take(N_WARMUP))


if __name__ == "__main__":
    main()
