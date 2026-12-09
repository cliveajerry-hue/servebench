import json

import pytest

from servebench import workloads


def test_final_is_locked_without_phase5_flag(monkeypatch):
    monkeypatch.delenv(workloads.PHASE5_FLAG, raising=False)
    for name in workloads.NAMES:
        with pytest.raises(PermissionError):
            workloads.load(name, "final")
    monkeypatch.setenv(workloads.PHASE5_FLAG, "yes")  # only exactly "1" unlocks
    with pytest.raises(PermissionError):
        workloads.load("a_short", "final")


def test_dev_and_final_share_no_prompts(monkeypatch):
    monkeypatch.setenv(workloads.PHASE5_FLAG, "1")
    texts = {}
    for split in ("dev", "final"):
        texts[split] = set()
        for name in workloads.NAMES:
            w = workloads.load(name, split)
            assert len(w["requests"]) == workloads.N_REQUESTS and len(w["warmup"]) == workloads.N_WARMUP
            texts[split] |= set(w["requests"]) | set(w["warmup"]) | ({w["system"]} if w["system"] else set())
    assert not texts["dev"] & texts["final"]


def test_workload_shapes():
    a, b, c = (workloads.load(n) for n in workloads.NAMES)
    assert len(set(a["requests"])) == 48 and a["system"] is None
    assert len(b["system"].split()) > 600 and workloads.messages(b, "q")[0]["role"] == "system"
    counts = sorted(c["requests"].count(p) for p in set(c["requests"]))
    assert counts == [1] * 12 + [3] * 12
    assert a["source"]["license"] == "CC BY-SA 3.0" and a["source"]["seed"] == 2026


def test_edited_file_fails_hash(tmp_path, monkeypatch):
    w = workloads.load("a_short")
    w["requests"][0] = "something else"
    (tmp_path / "a_short_dev.json").write_text(json.dumps(w))
    monkeypatch.setattr(workloads, "DIR", tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        workloads.load("a_short")
