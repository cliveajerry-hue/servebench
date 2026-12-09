"""Build the AG News eval splits into servebench/evalsets/: 200 DEV and 500 TEST questions, no overlap.

Source: the test split of fancyzhx/ag_news on Hugging Face at a pinned revision. Texts that appear more than once
are dropped first, then one seeded sample of 700 is cut into DEV (first 200) and TEST (last 500).
TEST is locked until Phase 5 (servebench.evaluate.load). Nothing from TEST is printed.
Run once inside WSL2 (needs network, and pyarrow, which only this script uses):
    ~/servebench-venv/bin/python -m scripts.build_eval
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from servebench.evaluate import DIR, LABELS, path
from servebench.workloads import content_hash

REPO = "fancyzhx/ag_news"
REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
FILE = "data/test-00000-of-00001.parquet"
SEED = 2026
N_DEV, N_TEST = 200, 500


def section(card: str, title: str) -> str:
    return card.split(f"### {title}\n", 1)[1].split("\n#", 1)[0].strip()


def main() -> None:
    card = Path(hf_hub_download(REPO, "README.md", repo_type="dataset", revision=REVISION)).read_text(encoding="utf-8")
    source = {"dataset": REPO, "revision": REVISION, "file": FILE, "split": "test",
              "url": f"https://huggingface.co/datasets/{REPO}", "seed": SEED,
              "license_field_in_card": re.search(r"^license:\n- (.+)$", card, re.MULTILINE).group(1),
              "licensing_information_in_card": section(card, "Licensing Information"),
              "dataset_summary_in_card": section(card, "Dataset Summary"),
              "citation": "Xiang Zhang, Junbo Zhao, Yann LeCun. Character-level Convolutional Networks for Text "
                          "Classification. NIPS 2015."}
    rows = pq.read_table(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)).to_pylist()
    counts = Counter(r["text"] for r in rows)
    unique = [i for i, r in enumerate(rows) if counts[r["text"]] == 1]
    picked = random.Random(SEED).sample(unique, N_DEV + N_TEST)
    for split, ids in (("dev", picked[:N_DEV]), ("test", picked[N_DEV:])):
        items = [{"id": i, "text": rows[i]["text"], "label": LABELS[rows[i]["label"]]} for i in ids]
        d = {"name": "ag_news", "split": split, "source": {**source, "rows_in_split": len(rows),
                                                            "rows_with_unique_text": len(unique)},
             "labels": list(LABELS), "label_counts": dict(Counter(it["label"] for it in items)), "items": items}
        d["sha256"] = content_hash(d)
        path(split).parent.mkdir(exist_ok=True)
        path(split).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
        print(f"{split}: {len(items)} questions, sha256 {d['sha256'][:12]}", flush=True)
    print(f"from {len(rows)} rows, {len(unique)} with a unique text, into {DIR}")


if __name__ == "__main__":
    main()
