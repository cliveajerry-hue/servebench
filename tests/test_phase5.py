import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import phase3, phase4, phase5
from scripts.phase3 import short
from servebench import evaluate, loadtest

ITEMS = [{"id": i, "text": f"story {i}", "label": evaluate.LABELS[i % 4]} for i in range(6)]
PLAN = json.loads(Path("results/frozen.json").read_text(encoding="utf-8"))["phase5_runs"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def level(users: int, tok: float, ttft: float, p95: float) -> dict:
    per = [{"output_tok_per_s": tok * f, "latency_p50_s": p95 / 2 * f, "latency_p95_s": p95 * f, "ttft_p50_s": ttft * f,
            "errors": 0} for f in (0.95, 1.0, 1.05)]
    return {"users": users, "per_repeat": per, "across_repeats": loadtest.spread(per), "extras": {"cache_hit_rate": 0.5}}


def load_result(names, levels, split="final") -> dict:
    configs = {n: {"levels": [level(u, 10.0 * (i + 1) * u, 1.0 / (i + 1), 10.0 / (i + 1)) for u in levels],
                   "all_levels": {"ttft_p50_s": 0.2}} for i, n in enumerate(names)}
    return {"what": "x", "run_at": "t", "duration_s": 1.0, "smoke": False, "engine": {"name": "llama"},
            "power_at_start": {}, "power_at_end": {}, "repeats_accepted": 3, "cooldown_s": 30, "notes": [],
            "thrown_out": [{"attempt": 1, "problems": ["standby"]}],
            "workload": {"name": "a_short", "split": split, "requests_per_level": 48}, "configs": configs}


def test_ratios_are_tuned_over_plain_per_model():
    res = load_result(["p", "t"], [1, 8])
    r = phase5.ratios(res, [{"model": "m", "plain": "p", "tuned": "t"}])[0]
    assert r["throughput_x"] == pytest.approx(2.0) and r["ttft_x_faster"] == pytest.approx(2.0)
    assert r["p95_change_pct"] == pytest.approx(-50.0)
    assert r["per_repeat"]["throughput_x"] == [2.0, 2.0, 2.0]  # paired repeat by repeat
    h = phase5.headline(res)["t"][1]
    assert h["users"] == 8 and h["output_tok_per_s"]["median"] == pytest.approx(160.0) and h["cache_hit_rate"] == 0.5


def test_save_is_atomic_and_saved_runs_are_skipped(tmp_path):
    runs = [{"id": "a"}, {"id": "b"}]
    phase5.save(tmp_path / "final_a.json", {"x": 1})
    assert not list(tmp_path.glob("*.tmp")) and json.loads((tmp_path / "final_a.json").read_text()) == {"x": 1}
    assert phase5.pending(runs, tmp_path) == [{"id": "b"}]


def test_check_args_catches_a_changed_engine_command():
    cfg = dict(phase3.BASE)
    run = {"id": "a", "configs": {"x": cfg}, "server_args": {"x": phase3.server_args(cfg)}}
    phase5.check_args(run)
    run["server_args"]["x"] = run["server_args"]["x"][:-1]
    with pytest.raises(RuntimeError, match="server args differ"):
        phase5.check_args(run)


def test_plan_has_the_amended_run_a():
    a = PLAN[0]
    assert list(a["configs"]) == ["0.5B Q4_K_M plain", "0.5B Q4_K_M tuned", "1.5B Q8_0 plain", "1.5B Q8_0 tuned"]
    assert a["configs"]["0.5B Q4_K_M plain"] == phase3.BASE and [r["id"] for r in PLAN] == list("abcde")
    assert a["configs"]["1.5B Q8_0 tuned"]["slots"] == 8 and a["configs"]["1.5B Q8_0 plain"]["slots"] == 1


def test_run_eval_end_to_end_with_a_crash_redone(tmp_path, monkeypatch):
    monkeypatch.setattr(phase3, "ENGINE_PORT", free_port())
    monkeypatch.setattr(phase3, "GATEWAY_PORT", free_port())
    monkeypatch.setattr(phase3, "wait_idle", lambda ctx: ({"windows_cpu_pct_mean": 1.0}, True))
    monkeypatch.setattr(phase3, "power_state", lambda: {"plugged_in": True})
    monkeypatch.setattr(phase5, "system_events", lambda s: [])
    real, calls = phase3.start, []

    def flaky(cfg, ctx):
        calls.append(cfg["model"])
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(cfg, ctx)

    monkeypatch.setattr(phase3, "start", flaky)
    models = (phase3.Q4_05, phase3.Q8_05)
    run = {"configs": {short(m): {**phase3.BASE, "model": m, "engine": "fake"} for m in models},
           "prompt_version": "v1", "concurrency": 2}
    with open(tmp_path / "e.log", "w") as elog, open(tmp_path / "g.log", "w") as glog:
        ctx = SimpleNamespace(raw=tmp_path, elog=elog, glog=glog, cpu_csv=tmp_path / "cpu.csv", cooldown=0, idle_tries=1)
        out = phase5.run_eval(run, ITEMS, ctx)
    first = out["models"][short(models[0])]
    assert [c["error"] for c in first["crashed_and_redone"]] == ["RuntimeError: boom"] and len(calls) == 3
    for m in out["models"].values():  # the fake engine says "Hello, world!", never a label
        assert m["summary"]["n"] == 6 and m["summary"]["invalid"] == 6 and m["idle_ok"]
    assert out["paired_differences"] == [{"a": "0.5B Q4_K_M", "b": "0.5B Q8_0", "diff": 0.0, "ci95": [0.0, 0.0],
                                          "only_a_correct": 0, "only_b_correct": 0}]


def test_finish_writes_final_json_and_charts(tmp_path):
    frozen = {"config": {"model": "m"}, "amendments": [{"date": "2026-12-10"}], "phase5_runs": PLAN}
    for r in PLAN[:4]:
        phase5.save(tmp_path / f"final_{r['id']}.json", load_result(list(r["configs"]), r["levels"]))
    e = PLAN[4]
    recs = {n: evaluate.score(ITEMS, [it["label"] if j < i + 3 else "x" for j, it in enumerate(ITEMS)])
            for i, n in enumerate(e["configs"])}
    phase5.save(tmp_path / "final_e.json", {
        "what": "e", "run_at": "t", "duration_s": 1.0, "power_at_start": {}, "power_at_end": {},
        "dataset": {"split": "test", "questions": 6},
        "models": {n: {"summary": evaluate.summary(r), "crashed_and_redone": [], "records": r} for n, r in recs.items()},
        "paired_differences": []})
    sessions = [{"started_unix": time.time() - 100, "duration_s": 60.0, "hardware": {"cpu_model": "cpu"}},
                {"started_unix": time.time() - 30, "duration_s": 20.0, "hardware": {"cpu_model": "cpu"}}]
    final = phase5.finish(frozen, tmp_path, sessions, tmp_path / "missing.csv")
    assert final["resumed"] and final["total_run_time_s"] == 80.0 and final["amendments"]
    assert [r["model"] for r in final["a"]["tuned_vs_plain_at_8_users"]] == ["0.5B Q4_K_M", "1.5B Q8_0"]
    assert final["e"]["accuracy"]["1.5B Q8_0"]["accuracy"] == 1.0
    assert final["thrown_out_and_redone"]["b"]["thrown_out"][0]["problems"] == ["standby"]
    assert json.loads((tmp_path / "final.json").read_text())["e"] == final["e"]
    pngs = sorted(p.name for p in (tmp_path / "charts").glob("final_*.png"))
    assert len(pngs) == 7 and "final_e_speed_quality.png" in pngs
    assert all("hardware" not in s for s in final["sessions"])
    assert phase4.FROZEN_HASH.read_text().strip() == final["frozen_sha256"]
