import socket
from types import SimpleNamespace

import pytest

from scripts import phase3
from servebench import charts

TINY = {"name": "tiny", "split": "dev", "sha256": "x", "system": None, "warmup": ["warm up"],
        "requests": ["q1", "q2", "q1", "q2"]}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(phase3, "ENGINE_PORT", free_port())
    monkeypatch.setattr(phase3, "GATEWAY_PORT", free_port())
    cpu = tmp_path / "cpu.csv"
    with open(tmp_path / "e.log", "w") as elog, open(tmp_path / "g.log", "w") as glog:
        yield SimpleNamespace(exe=None, raw=tmp_path, elog=elog, glog=glog, cpu_csv=cpu)


def test_cpu_samples_are_cut_to_the_run_window(tmp_path):
    f = tmp_path / "cpu.csv"
    f.write_text("100.0,150.0,20.0\n105.0,90.0,80.0\n110.0,130.0,85.0\nbroken\n115.0,99.0,99.0\n")
    got = phase3.cpu_samples(f, 104, 111)
    assert got == [[105.0, 90.0, 80.0], [110.0, 130.0, 85.0]]
    assert phase3.cpu_summary(got) == {"samples": 2, "perf_median": 110.0, "perf_min": 90.0, "cpu_median": 82.5}
    assert phase3.cpu_summary([])["perf_median"] is None
    assert phase3.cpu_samples(tmp_path / "missing.csv", 0, 1) == []


def test_rotate_gives_each_config_each_position():
    names = ["a", "b", "c"]
    orders = [phase3.rotate(names, k) for k in range(3)]
    assert orders == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert phase3.rotate(names, 4) == orders[1]


def test_server_args_and_gateway_follow_the_config(tmp_path):
    cfg = {**phase3.BASE, "slots": 4, "threads": 6, "prompt_cache": True}
    args = phase3.server_args(cfg)
    assert args[args.index("-c") + 1] == "16384" and args[args.index("-np") + 1] == "4"
    assert args[args.index("-t") + 1] == "6" and "--cache-prompt" in args and "--cache-ram" not in args
    off = phase3.server_args(phase3.BASE)
    assert off[-3:] == ["--no-cache-prompt", "--cache-ram", "0"] and off[off.index("-c") + 1] == "4096"
    env = phase3.gateway_env(cfg, tmp_path)
    assert env["MAX_CONCURRENCY"] == "4" and env["CACHE_ENABLED"] == "false"


def test_specs_carry_picks_and_fresh_levels():
    cur = {**phase3.BASE, "threads": 6, "slots": 4}
    assert all(c["threads"] == 6 for c in phase3.spec("slots", cur)["configs"].values())
    assert not phase3.spec("threads", cur)["fresh_per_level"]
    assert phase3.spec("prefix_cache", cur)["fresh_per_level"]
    assert phase3.spec("response_cache", cur)["fresh_per_level"]
    models = phase3.spec("models", {**cur, "prompt_cache": True})
    assert list(models["configs"]) == ["0.5B Q4_K_M", "0.5B Q8_0", "1.5B Q4_K_M", "1.5B Q8_0"]
    assert models["fresh_per_level"]
    assert phase3.spec("gateway_overhead", cur)["configs"]["direct"]["via_gateway"] is False


def rep(attempt, perf, problems=()):
    levels = [{"users": 1, "cpu": {"perf_median": p}} for p in perf]
    return {"attempt": attempt, "problems": list(problems), "events": [], "idle_check": {},
            "runs": {"x": {"levels": levels}}}


def test_cpu_drops_flags_only_the_slow_repeat():
    reps = [rep(0, [150, 150]), rep(1, [150, 100]), rep(2, [140, 148])]
    drops = phase3.cpu_drops(reps)
    assert list(drops) == [1] and "100%" in drops[1]
    assert phase3.cpu_drops([rep(0, [None]), rep(1, [None])]) == {}


def test_run_experiment_redoes_disturbed_repeats(monkeypatch):
    plan = {0: rep(0, [150]), 1: rep(1, [150], ["standby"]), 2: rep(2, [90]), 3: rep(3, [149]), 4: rep(4, [151])}
    monkeypatch.setattr(phase3, "run_repeat", lambda sp, w, attempt, ctx: plan[attempt])
    acc, thrown, notes = phase3.run_experiment({"configs": {"x": {}}}, {}, SimpleNamespace(repeats=3))
    # 1 thrown for standby, then 2 thrown for its CPU drop and redone as 4
    assert [r["attempt"] for r in acc] == [0, 3, 4] and [r["attempt"] for r in thrown] == [1, 2] and not notes


def test_run_experiment_stops_at_the_redo_limit(monkeypatch):
    monkeypatch.setattr(phase3, "run_repeat", lambda sp, w, attempt, ctx: rep(attempt, [150], ["update"]))
    acc, thrown, notes = phase3.run_experiment({"configs": {"x": {}}}, {}, SimpleNamespace(repeats=2))
    assert len(thrown) == 3 and [r["attempt"] for r in acc] == [3] and "redo limit" in notes[0]


def lv(users, tok, errors=0):
    return {"users": users, "across_repeats": {"output_tok_per_s": {"median": tok}, "errors": {"max": errors}}}


def test_pick_rules():
    sp = phase3.spec("threads", dict(phase3.BASE))
    agg = {"t4": {"levels": [lv(1, 50), lv(4, 60)]}, "t6": {"levels": [lv(1, 70), lv(4, 58)]},
           "t8": {"levels": [lv(1, 40), lv(4, 55)]}}
    assert phase3.decide("threads", sp, agg)[0] == {"threads": 4}  # decided at 4 users, not 1
    sp = phase3.spec("slots", dict(phase3.BASE))
    agg = {f"np{n}": {"levels": [lv(8, t, e)]} for n, t, e in ((1, 50, 0), (2, 80, 0), (4, 120, 0), (8, 150, 2))}
    settings, why = phase3.decide("slots", sp, agg)
    assert settings == {"slots": 4} and "(errors)" in why
    sp = phase3.spec("prefix_cache", dict(phase3.BASE))
    agg = {"off": {"all_levels": {"ttft_p50_s": 0.9}}, "on": {"all_levels": {"ttft_p50_s": 0.3}}}
    assert phase3.decide("prefix_cache", sp, agg)[0] == {"prompt_cache": True}
    agg["on"]["all_levels"]["ttft_p50_s"] = 1.0
    assert phase3.decide("prefix_cache", sp, agg)[0] == {"prompt_cache": False}


def test_overhead_runs_end_to_end_on_the_fake_engine(ctx, tmp_path):
    sp = phase3.spec("gateway_overhead", dict(phase3.BASE))
    reps = []
    for attempt in range(2):
        order = phase3.rotate(list(sp["configs"]), attempt)
        reps.append({"attempt": attempt, "runs": {n: phase3.run_config(sp, sp["configs"][n], TINY, ctx) for n in order}})
    for r in reps:
        for run in r["runs"].values():
            assert [x["error"] for x in run["requests"]] == [None] * 4
            assert set(run["levels"][0]["cpu"]) >= {"samples", "perf_median"}
    assert all(x["x_cache"] is None for x in reps[0]["runs"]["direct"]["requests"])  # straight to the engine
    assert all(x["x_cache"] == "skip" for x in reps[0]["runs"]["gateway"]["requests"])  # through the gateway
    agg = phase3.aggregate(sp, reps, tmp_path)
    o = phase3.overhead(agg)
    assert o["requests_per_path"] == 8 and len(o["latency_p50_ms_per_repeat"]) == 2
    assert "gateway adds" in phase3.decide("gateway_overhead", sp, agg)[1]
    path = charts.plot_configs({n: c["levels"] for n, c in agg.items()}, "latency_p50_s", "t", "ms", 1000,
                               tmp_path / "c.png", "note")
    assert path.stat().st_size > 1000


def test_response_cache_starts_fresh_at_every_level(ctx, tmp_path):
    sp = phase3.spec("response_cache", dict(phase3.BASE))
    sp.update(levels=[1, 2], max_tokens=4)
    cfg = {**sp["configs"]["on"], "engine": "fake"}
    run = phase3.run_config(sp, cfg, TINY, ctx)
    for users in (1, 2):
        hits = [x["x_cache"] for x in run["requests"] if x["users"] == users]
        # without a fresh gateway the second level would be all hits
        assert hits.count("hit") >= 1 and hits.count("miss") >= 2
    agg = phase3.aggregate({**sp, "configs": {"on": cfg}}, [{"attempt": 0, "runs": {"on": run}}], tmp_path)
    assert 0 < agg["on"]["levels"][0]["extras"]["cache_hit_rate"] <= 0.5
