import asyncio
import json

import pytest

from scripts import phase4
from servebench import evaluate, workloads
from servebench.workloads import content_hash

ITEMS = [{"id": 1, "text": "Team wins the cup", "label": "Sports"}, {"id": 2, "text": "Talks in Geneva", "label": "World"},
         {"id": 3, "text": "Shares fall", "label": "Business"}, {"id": 4, "text": "New chip", "label": "Sci/Tech"}]


@pytest.mark.parametrize("answer,want", [
    ("Sports", "Sports"), (" sports.\n", "Sports"), ("SCI/TECH", "Sci/Tech"), ("Sci/Tech!", "Sci/Tech"),
    ("**World**", "World"), ("business", "Business"),
    ("Topic: Sports", None), ("Science", None), ("Sci Tech", None), ("World Sports", None), ("", None), (None, None),
])
def test_parser_is_strict(answer, want):
    assert evaluate.parse(answer) == want


def test_score_and_summary():
    recs = evaluate.score(ITEMS, ["Sports", "world.", "The answer is Business", "Sports"])
    assert [r["correct"] for r in recs] == [True, True, False, False]
    assert [r["valid"] for r in recs] == [True, True, False, True]
    s = evaluate.summary(recs)
    assert (s["n"], s["correct"], s["accuracy"], s["invalid"], s["invalid_rate"]) == (4, 2, 0.5, 1, 0.25)
    lo, hi = s["accuracy_ci95"]
    assert 0 <= lo <= 0.5 <= hi <= 1
    with pytest.raises(ValueError):
        evaluate.score(ITEMS, ["Sports"])


def test_bootstrap():
    assert evaluate.bootstrap_ci([1] * 50) == [1.0, 1.0]
    x = [1] * 160 + [0] * 40
    lo, hi = evaluate.bootstrap_ci(x)
    assert lo < 0.8 < hi and 0.05 < hi - lo < 0.15  # binomial se is about 0.028, so the 95% width is about 0.11
    assert evaluate.bootstrap_ci(x) == [lo, hi]  # fixed seed


def test_paired_difference():
    a = evaluate.score(ITEMS, ["Sports", "World", "Business", "x"])
    b = evaluate.score(ITEMS, ["Sports", "x", "x", "Sci/Tech"])
    p = evaluate.paired(a, b)
    assert p["diff"] == 0.25 and p["only_a_correct"] == 2 and p["only_b_correct"] == 1
    assert evaluate.paired(a, a) == {"diff": 0.0, "ci95": [0.0, 0.0], "only_a_correct": 0, "only_b_correct": 0}
    with pytest.raises(AssertionError):
        evaluate.paired(a, b[::-1])


def test_test_split_is_locked(monkeypatch):
    monkeypatch.delenv(workloads.PHASE5_FLAG, raising=False)
    with pytest.raises(PermissionError):
        evaluate.load("test")
    monkeypatch.setenv(workloads.PHASE5_FLAG, "yes")  # only exactly "1" unlocks
    with pytest.raises(PermissionError):
        evaluate.load("test")
    assert len(evaluate.load("dev")["items"]) == 200
    assert len(evaluate.file_hash("test")) == 64  # hashing for frozen.json does not need the unlock


def test_dev_and_test_splits(monkeypatch):
    monkeypatch.setenv(workloads.PHASE5_FLAG, "1")
    dev, test = evaluate.load("dev"), evaluate.load("test")
    assert len(dev["items"]) == 200 and len(test["items"]) == 500
    assert not {i["id"] for i in dev["items"]} & {i["id"] for i in test["items"]}
    assert not {i["text"] for i in dev["items"]} & {i["text"] for i in test["items"]}
    assert {i["label"] for i in dev["items"] + test["items"]} == set(evaluate.LABELS)
    assert dev["source"]["revision"] == test["source"]["revision"] and dev["source"]["license_field_in_card"] == "unknown"


def test_edited_split_fails_hash(tmp_path, monkeypatch):
    d = evaluate.load("dev")
    d["items"][0]["label"] = "World" if d["items"][0]["label"] != "World" else "Sports"
    (tmp_path / "ag_news_dev.json").write_text(json.dumps(d))
    monkeypatch.setattr(evaluate, "DIR", tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        evaluate.load("dev")


def test_small_eval_through_gateway_and_fake_engine(engine, gateway):
    url, _ = gateway()
    engine.tokens = ["Sports", "."]
    recs = asyncio.run(evaluate.run(url, ITEMS, concurrency=2))
    assert [r["id"] for r in recs] == [1, 2, 3, 4] and all(r["answer"] == "Sports." for r in recs)
    assert evaluate.summary(recs)["accuracy"] == 0.25 and evaluate.summary(recs)["invalid"] == 0
    body = engine.last_body
    assert body["temperature"] == 0 and body["max_tokens"] == evaluate.MAX_TOKENS and "ignore_eos" not in body
    assert body["messages"][0]["content"] == evaluate.PROMPTS["v1"]["system"]
    engine.tokens = ["Topic: ", "Sports"]
    assert evaluate.summary(asyncio.run(evaluate.run(url, ITEMS)))["invalid_rate"] == 1.0


def test_freeze_rule():
    tok = {"a": 50.0, "b": 100.0, "c": 150.0, "d": 200.0}
    assert phase4.freeze_pick({"a": 0.90, "b": 0.80, "c": 0.70, "d": 0.60}, tok)[0] == "a"
    # b and c are within 2 points of a and faster, c is the fastest such model, d is too far behind
    assert phase4.freeze_pick({"a": 0.90, "b": 0.89, "c": 0.885, "d": 0.875}, tok)[0] == "c"
    assert phase4.freeze_pick({"a": 0.865, "b": 0.845, "c": 0.5, "d": 0.5}, tok)[0] == "b"  # exactly 2 points counts
    assert phase4.freeze_pick({"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.90}, tok)[0] == "d"  # best is already fastest
    assert phase4.freeze_pick({"a": 0.90, "b": 0.5, "c": 0.5, "d": 0.5}, {**tok, "a": 300.0})[0] == "a"


def test_check_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(phase4, "git_changes", lambda *p: "")
    f, h = tmp_path / "frozen.json", tmp_path / "frozen.sha256"
    frozen = {"config": {"model": "m"}, "hashes": phase4.current_hashes("v1")}
    f.write_text(json.dumps(frozen))
    h.write_text(content_hash(frozen) + "\n")
    assert phase4.check_frozen(f, h)["config"] == {"model": "m"}

    f.write_text(json.dumps({**frozen, "config": {"model": "other"}}))  # edited after the freeze
    with pytest.raises(RuntimeError, match="does not match"):
        phase4.check_frozen(f, h)

    bad = {**frozen, "hashes": {**frozen["hashes"], "eval_parser_sha256": "0" * 64}}  # the parser changed since
    f.write_text(json.dumps(bad))
    h.write_text(content_hash(bad))
    with pytest.raises(RuntimeError, match="eval_parser_sha256 changed"):
        phase4.check_frozen(f, h)

    f.write_text(json.dumps(frozen))
    h.write_text(content_hash(frozen))
    monkeypatch.setattr(phase4, "git_changes", lambda *p: " M results/frozen.json")
    with pytest.raises(RuntimeError, match="not committed"):
        phase4.check_frozen(f, h)


def test_git_changes_sees_committed_and_untracked_files(tmp_path):
    assert phase4.git_changes(phase4.Path("requirements.txt")) == ""
    assert phase4.git_changes(tmp_path / "frozen.json") != ""  # outside the repo, never clean
