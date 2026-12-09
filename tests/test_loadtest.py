import asyncio

import pytest

from servebench import charts, loadtest
from tests.fake_engine import TOKENS

N = len(TOKENS)  # the fake engine always answers with these tokens, so max_tokens N means "full length"
WORKLOAD = {"name": "tiny", "split": "dev", "sha256": "x", "system": None,
            "warmup": ["warm up"], "requests": [f"question {i}" for i in range(6)]}


def rec(latency, ttft=0.1, tokens=4, error=None):
    return {"error": error, "latency_s": latency, "ttft_s": ttft, "tpot_s": 0.01, "output_tokens": tokens}


def test_percentile_matches_linear_interpolation():
    xs = [5, 1, 3, 2, 4]  # sorted: 1..5
    assert loadtest.percentile(xs, 50) == 3
    assert loadtest.percentile(xs, 0) == 1 and loadtest.percentile(xs, 100) == 5
    assert loadtest.percentile(xs, 95) == pytest.approx(4.8)
    assert loadtest.percentile(list(range(1, 101)), 99) == pytest.approx(99.01)
    assert loadtest.percentile([7.0], 99) == 7.0
    assert loadtest.percentile([], 50) is None


def test_summarize_counts_only_completed_requests():
    recs = [rec(1.0), rec(2.0), rec(3.0), rec(9.9, error="HTTP 429")]
    s = loadtest.summarize(recs, wall_s=2.0)
    assert (s["requests"], s["completed"], s["errors"], s["error_rate"]) == (4, 3, 1, 0.25)
    assert s["req_per_s"] == 1.5 and s["output_tok_per_s"] == 6.0
    assert s["latency_p50_s"] == 2.0 and s["latency_p99_s"] == pytest.approx(2.98)


def test_summarize_all_failed():
    s = loadtest.summarize([rec(1.0, error="boom")], wall_s=1.0)
    assert s["completed"] == 0 and s["latency_p50_s"] is None and s["output_tok_per_s"] == 0


def test_spread_median_min_max():
    out = loadtest.spread([{"a": 3.0, "b": None}, {"a": 1.0, "b": None}, {"a": 2.0, "b": 5.0}])
    assert out["a"] == {"median": 2.0, "min": 1.0, "max": 3.0}
    assert out["b"] == {"median": 5.0, "min": 5.0, "max": 5.0}


def test_load_test_through_gateway(engine, gateway, tmp_path):
    engine.token_delay = 0.01
    url, _ = gateway(max_concurrency=1, max_queue=8)
    res = asyncio.run(loadtest.run(url, WORKLOAD, levels=[1, 2, 4], repeats=2, max_tokens=N))
    assert [lv["users"] for lv in res["levels"]] == [1, 2, 4]
    # every level ran the full shared list exactly once per repeat
    for users in (1, 2, 4):
        for rep in range(2):
            idx = sorted(r["request_index"] for r in res["requests"] if r["users"] == users and r["repeat"] == rep)
            assert idx == list(range(6))
    assert {r["user"] for r in res["requests"] if r["users"] == 4} == {0, 1, 2, 3}
    # order: repeat by repeat, not one level three times
    assert [(r["repeat"], r["users"]) for r in res["requests"][::6]] == [(0, 1), (0, 2), (0, 4), (1, 1), (1, 2), (1, 4)]
    for r in res["requests"]:
        assert r["error"] is None and r["output_tokens"] == N
        assert 0 < r["ttft_s"] <= r["latency_s"] and r["tpot_s"] > 0
    lv = res["levels"][2]
    assert lv["pooled"]["completed"] == 12 and lv["across_repeats"]["errors"]["max"] == 0
    assert engine.max_active == 1  # gateway MAX_CONCURRENCY held
    assert engine.calls == 1 + 3 * 2 * 6  # warmup plus every level of every repeat
    body = engine.last_body
    assert body["ignore_eos"] is True and body["cache_prompt"] is False and body["max_tokens"] == N
    paths = charts.plot(res, tmp_path, "t", "note")
    assert len(paths) == 3 and all(p.stat().st_size > 1000 for p in paths)


def test_short_answers_and_429_count_as_errors(engine, gateway):
    engine.first_delay = 0.2
    url, _ = gateway(max_concurrency=1, max_queue=0)
    w = {**WORKLOAD, "warmup": []}
    res = asyncio.run(loadtest.run(url, w, levels=[3], repeats=1, max_tokens=N + 1))
    errors = [r["error"] for r in res["requests"]]
    assert any(e == "HTTP 429" for e in errors)
    assert any(e and e.startswith("expected") for e in errors)
    assert res["levels"][0]["pooled"]["completed"] == 0
