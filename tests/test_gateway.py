import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from servebench.cache import ResponseCache
from servebench.gateway import Settings
from tests.fake_engine import TOKENS

CHAT = "/v1/chat/completions"
ANSWER = "".join(TOKENS)


def ask(url, stream=False, temperature=0.0, **extra):
    body = {"model": "fake", "messages": [{"role": "user", "content": "say hello to the world"}],
            "max_tokens": 16, "temperature": temperature, "stream": stream, **extra}
    return httpx.post(url + CHAT, json=body, timeout=10)


def sse_events(text):
    lines = [ln[6:] for ln in text.split("\n\n") if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(ln) for ln in lines[:-1]]


def stream_text(text):
    return "".join((c.get("delta") or {}).get("content") or "" for e in sse_events(text) for c in e["choices"])


def metric(url, name, **labels):
    text = httpx.get(url + "/metrics").text
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == name and all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return None


def log_lines(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def wait_for(check, timeout=3.0):
    deadline = time.time() + timeout
    while not check():
        assert time.time() < deadline, "condition not met in time"
        time.sleep(0.02)


def test_non_stream_passthrough(engine, gateway):
    url, _ = gateway()
    r = ask(url)
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["message"]["content"] == ANSWER
    assert data["usage"]["completion_tokens"] == len(TOKENS)
    assert "stream_options" not in engine.last_body


def test_stream_chunk_order_and_usage(engine, gateway):
    url, log = gateway()
    r = ask(url, stream=True)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    pieces = [c["delta"]["content"] for e in events for c in e["choices"] if c["delta"].get("content")]
    assert pieces == TOKENS
    assert engine.last_body["stream_options"] == {"include_usage": True}
    assert events[-1]["usage"]["completion_tokens"] == len(TOKENS)
    rec = log_lines(log)[-1]
    assert rec["status"] == 200 and rec["stream"] is True
    assert rec["prompt_tokens"] == 5 and rec["completion_tokens"] == len(TOKENS)
    assert 0 < rec["ttft_s"] <= rec["latency_s"]
    assert metric(url, "servebench_completion_tokens_total") == len(TOKENS)


def test_queue_full_returns_429(engine, gateway):
    url, log = gateway(max_concurrency=1, max_queue=1)
    engine.first_delay = 0.5
    with ThreadPoolExecutor(3) as pool:
        responses = list(pool.map(lambda _: ask(url), range(3)))
    codes = sorted(r.status_code for r in responses)
    assert codes == [200, 200, 429]
    rejected = next(r for r in responses if r.status_code == 429)
    assert rejected.headers["Retry-After"] == "1"
    assert engine.max_active == 1
    assert metric(url, "servebench_requests_total", status="429") == 1
    assert metric(url, "servebench_requests_total", status="200") == 2
    waits = sorted(rec["queue_wait_s"] for rec in log_lines(log) if rec["status"] == 200)
    assert waits[1] >= 0.4  # the queued request waited for the first one


def test_client_disconnect_frees_slot(engine, gateway):
    url, log = gateway(max_concurrency=1, max_queue=0)
    engine.token_delay = 1.0
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    with httpx.stream("POST", url + CHAT, json=body, timeout=10) as r:
        for line in r.iter_lines():
            if '"content": "Hello"' in line:
                break
    # leaving the block closes the connection mid-stream
    wait_for(lambda: metric(url, "servebench_in_flight") == 0)
    wait_for(lambda: engine.active == 0)  # the engine request was cancelled too
    assert log_lines(log)[-1]["status"] == 499
    engine.token_delay = 0.0
    assert ask(url).status_code == 200  # the slot is free again


def test_cache_hit_and_miss(engine, gateway):
    url, log = gateway(cache_enabled=True)
    first, second = ask(url), ask(url)
    assert (first.headers["X-Cache"], second.headers["X-Cache"]) == ("miss", "hit")
    assert second.json()["choices"][0]["message"]["content"] == ANSWER
    assert second.json()["usage"]["completion_tokens"] == len(TOKENS)
    streamed = ask(url, stream=True)  # a streaming hit replays the stored answer as SSE
    assert streamed.headers["X-Cache"] == "hit"
    assert stream_text(streamed.text) == ANSWER
    assert engine.calls == 1
    assert ask(url, max_tokens=32).headers["X-Cache"] == "miss"  # different sampling settings, different key
    assert engine.calls == 2
    assert metric(url, "servebench_requests_total", status="200", cache="hit") == 2
    assert [rec["cache"] for rec in log_lines(log)] == ["miss", "hit", "hit", "miss"]


def test_stream_miss_fills_cache(engine, gateway):
    url, _ = gateway(cache_enabled=True)
    assert ask(url, stream=True).headers["X-Cache"] == "miss"
    hit = ask(url)
    assert hit.headers["X-Cache"] == "hit"
    assert hit.json()["choices"][0]["message"]["content"] == ANSWER
    assert engine.calls == 1


def test_cache_ttl_expiry(engine, gateway):
    url, _ = gateway(cache_enabled=True, cache_ttl_s=0.3)
    assert ask(url).headers["X-Cache"] == "miss"
    assert ask(url).headers["X-Cache"] == "hit"
    time.sleep(0.4)
    assert ask(url).headers["X-Cache"] == "miss"
    assert engine.calls == 2


def test_no_cache_when_temperature_above_zero(engine, gateway):
    url, _ = gateway(cache_enabled=True)
    assert [ask(url, temperature=0.7).headers["X-Cache"] for _ in range(2)] == ["skip", "skip"]
    assert engine.calls == 2


def test_cache_off_by_default(engine, gateway):
    url, _ = gateway()
    assert [ask(url).headers["X-Cache"] for _ in range(2)] == ["skip", "skip"]
    assert engine.calls == 2


def test_cache_lru_eviction():
    cache = ResponseCache(max_entries=2, ttl_s=60)
    cache.put("a", {"v": 1})
    cache.put("b", {"v": 2})
    assert cache.get("a") == {"v": 1}  # a is now most recent
    cache.put("c", {"v": 3})
    assert cache.get("b") is None and cache.get("a") and cache.get("c")


def test_engine_error_gives_502(engine, gateway):
    url, _ = gateway()
    engine.fail_status = 500
    r = ask(url)
    assert r.status_code == 502
    assert "engine returned 500" in r.json()["error"]["message"]
    assert metric(url, "servebench_in_flight") == 0


def test_engine_down_gives_503(gateway):
    url, _ = gateway(engine_url="http://127.0.0.1:9")  # nothing listens on port 9
    r = ask(url)
    assert r.status_code == 503
    assert "engine unavailable" in r.json()["error"]["message"]
    assert httpx.get(url + "/health").status_code == 503
    assert metric(url, "servebench_requests_total", status="503") == 1


def test_engine_timeout_gives_504(engine, gateway):
    url, _ = gateway(request_timeout_s=0.2)
    engine.first_delay = 1.0
    assert ask(url).status_code == 504


def test_health_ok(gateway):
    url, _ = gateway()
    r = httpx.get(url + "/health")
    assert r.status_code == 200 and r.json() == {"gateway": "ok", "engine": "ok"}


def test_bad_request_gives_400(gateway):
    url, _ = gateway()
    assert httpx.post(url + CHAT, json={"messages": []}).status_code == 400
    assert httpx.post(url + CHAT, content=b"not json").status_code == 400


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENCY", "2")
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("ENGINE_URL", "http://engine:8080/")
    s = Settings.from_env()
    assert (s.max_concurrency, s.cache_enabled, s.engine_url) == (2, True, "http://engine:8080")
    with pytest.raises(ValueError):
        Settings(max_concurrency=0)
