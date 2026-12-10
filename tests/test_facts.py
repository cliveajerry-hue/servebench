"""results/facts.json must match the results files it quotes, so resume numbers cannot drift."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_fact_matches_its_source():
    facts = json.loads((ROOT / "results" / "facts.json").read_text(encoding="utf-8"))["facts"]
    assert facts
    assert len({f["id"] for f in facts}) == len(facts)
    sources = {}
    for f in facts:
        assert f["unit"] and f["what"]
        v = sources.setdefault(f["source"], json.loads((ROOT / f["source"]).read_text(encoding="utf-8")))
        for key in f["path"]:
            v = v[key]
        assert f["value"] == v, f["id"]
        if "rounded" in f:
            assert f["rounded"] == round(v, f["digits"]), f["id"]
