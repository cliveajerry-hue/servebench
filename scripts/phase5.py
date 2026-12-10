"""Phase 5: the one final run of the frozen plan in results/frozen.json, on the FINAL workloads and the TEST questions.

1. scripts.phase4.check_frozen() first, stop on any problem. Refuse to start if results/final.json exists.
2. Runs a to d: the Phase 3 paired runner (3 repeats, rotating order, 30 s cooldowns, idle checks, keep-awake, CPU
   logging, standby and update checks, redo rules) on FINAL workloads. Run e: the eval harness on the 500 TEST
   questions through the gateway with the frozen settings, one run per model.
3. Each finished run is saved at once as results/final_<run>.json and never run again. After a crash a restart does
   only the unfinished runs. Every start is a session in results/raw/phase5/sessions.json and in final.json.
4. results/final.json (headline numbers, hardware, power, conditions, what was thrown out, total time) and charts in
   results/charts/final_*.png.

Run inside WSL2 from the repo on /mnt/c:
    ~/servebench-venv/bin/python -m scripts.phase5            # the real run, once
    ~/servebench-venv/bin/python -m scripts.phase5 --smoke    # tiny dry run on DEV data into results/raw/phase5_smoke/
"""
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from scripts import phase3, phase4
from scripts.hardware import collect
from scripts.phase2_baseline import system_events
from scripts.phase3 import short
from scripts.smoke import server_exe
from servebench import charts, evaluate, workloads
from servebench.workloads import PHASE5_FLAG

RESULTS = phase4.RESULTS
FINAL = RESULTS / "final.json"
SMOKE_REQUESTS, SMOKE_QUESTIONS = 4, 8
LOAD_KEYS = ("output_tok_per_s", "latency_p50_s", "latency_p95_s", "ttft_p50_s", "errors")
# (run, stat, file name part, title, y label, scale)
CODE = ("scripts/phase5.py", "scripts/phase3.py", "scripts/phase4.py", "servebench/loadtest.py",
        "servebench/evaluate.py", "servebench/gateway.py", "servebench/cache.py")
CHARTS = (("a", "output_tok_per_s", "throughput", "Plain vs tuned serving: output tokens per second", "tokens / s", 1),
          ("a", "latency_p95_s", "latency_p95", "Plain vs tuned serving: p95 latency", "seconds", 1),
          ("a", "ttft_p50_s", "ttft", "Plain vs tuned serving: median time to first token", "milliseconds", 1000),
          ("b", "ttft_p50_s", "ttft", "Prompt prefix cache: median time to first token", "milliseconds", 1000),
          ("c", "latency_p50_s", "latency", "Gateway response cache: median latency (served)", "seconds", 1),
          ("d", "output_tok_per_s", "throughput", "Model and quantization: output tokens per second", "tokens / s", 1))


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def save(path: Path, obj) -> None:
    """Write through a temp file, so a crash never leaves a half-written file that looks finished."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def pending(runs: list[dict], out: Path) -> list[dict]:
    """Runs without a saved results file. A saved run is never run again."""
    return [r for r in runs if not (out / f"final_{r['id']}.json").exists()]


def check_args(run: dict) -> None:
    """The engine commands Phase 5 starts must be exactly the frozen ones."""
    for name, cfg in run["configs"].items():
        if phase3.server_args(cfg) != run["server_args"][name]:
            raise RuntimeError(f"run {run['id']} {name}: server args differ from frozen.json")


def run_load(run: dict, w: dict, ctx) -> dict:
    sp = {**run, "fresh_per_level": any(c["prompt_cache"] or c["gateway_cache"] for c in run["configs"].values())}
    power = phase3.power_state()
    accepted, thrown, notes = phase3.run_experiment(sp, w, ctx)
    return {"workload": {"name": w["name"], "split": w["split"], "sha256": w["sha256"],
                         "requests_per_level": len(w["requests"]), "warmup": len(w["warmup"])},
            "levels": run["levels"], "max_tokens": 128, "fresh_engine_per_level": sp["fresh_per_level"],
            "cooldown_s": ctx.cooldown, "repeats_wanted": ctx.repeats, "repeats_accepted": len(accepted),
            "power_at_start": power, "power_at_end": phase3.power_state(),
            "configs": phase3.aggregate(sp, accepted, ctx.raw), "notes": notes,
            "thrown_out": [{"attempt": r["attempt"], "problems": r["problems"], "events": r["events"],
                            "idle_check": r["idle_check"]} for r in thrown],
            "repeats": accepted + thrown}


def run_eval(run: dict, items: list[dict], ctx) -> dict:
    """Each model once on the questions, through the gateway with its frozen settings, after a cooldown and an idle
    check. Accuracy does not depend on speed, so a disturbed run is kept with its conditions recorded. Only a crashed
    run is redone, at most MAX_REDOS times, and the crash is recorded."""
    power, models = phase3.power_state(), {}
    for name, cfg in run["configs"].items():
        crashed = []
        while True:
            time.sleep(ctx.cooldown)
            idle, idle_ok = phase3.wait_idle(ctx)
            t0, procs, recs, err = time.time(), [], None, None
            try:
                procs = phase3.start(cfg, ctx)
                recs = asyncio.run(evaluate.run(phase3.url(phase3.GATEWAY_PORT), items, run["prompt_version"],
                                                run["concurrency"]))
            except Exception as exc:  # noqa: BLE001  recorded and redone
                err = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                phase3.stop(procs)
            t1 = time.time()
            cond = {"idle_check": idle, "idle_ok": idle_ok, "events": system_events(t1 - t0),
                    "cpu": phase3.cpu_summary(phase3.cpu_samples(ctx.cpu_csv, t0, t1)), "duration_s": round(t1 - t0, 1)}
            if recs is not None:
                break
            crashed.append({**cond, "error": err})
            print(f"e {name} CRASHED, redo: {err}", flush=True)
            if len(crashed) > phase3.MAX_REDOS:
                raise RuntimeError(f"run e {name} crashed {len(crashed)} times, last: {err}")
        s = evaluate.summary(recs)
        print(f"e {name}: accuracy {s['accuracy']:.1%} {[round(x * 100, 1) for x in s['accuracy_ci95']]} "
              f"invalid {s['invalid_rate']:.1%} in {cond['duration_s']:.0f} s", flush=True)
        models[name] = {"config": cfg, "server_args": phase3.server_args(cfg),
                        "gateway_settings": phase3.gateway_env(cfg, ctx.raw), **cond, "summary": s,
                        "crashed_and_redone": crashed, "records": recs}
    pairs = [{"a": short(x), "b": short(y), **evaluate.paired(models[short(x)]["records"], models[short(y)]["records"])}
             for x, y in phase4.PAIRS if short(x) in models and short(y) in models]
    return {"power_at_start": power, "power_at_end": phase3.power_state(), "models": models,
            "paired_differences": pairs}


def headline(res: dict) -> dict:
    """Median, min and max of the headline stats per config and user level, plus the response cache hit rate."""
    return {name: [{"users": lv["users"], **{k: lv["across_repeats"][k] for k in LOAD_KEYS},
                    "cache_hit_rate": lv["extras"]["cache_hit_rate"]} for lv in c["levels"]]
            for name, c in res["configs"].items()}


def ratios(res: dict, pairs: list[dict], users: int = 8) -> list[dict]:
    """Tuned vs plain serving for each model: ratio of medians, and the same ratio within each paired repeat."""
    out = []
    for p in pairs:
        pl, tu = (phase3.at(res["configs"], p[k], users) for k in ("plain", "tuned"))
        med = lambda lv, k: lv["across_repeats"][k]["median"]
        per = lambda k, f, pl=pl, tu=tu: [round(f(t[k], q[k]), 3)
                                          for q, t in zip(pl["per_repeat"], tu["per_repeat"], strict=True)]
        out.append({"model": p["model"], "users": users,
                    "throughput_x": med(tu, "output_tok_per_s") / med(pl, "output_tok_per_s"),
                    "ttft_x_faster": med(pl, "ttft_p50_s") / med(tu, "ttft_p50_s"),
                    "p95_change_pct": (med(tu, "latency_p95_s") / med(pl, "latency_p95_s") - 1) * 100,
                    "per_repeat": {"throughput_x": per("output_tok_per_s", lambda t, q: t / q),
                                   "ttft_x_faster": per("ttft_p50_s", lambda t, q: q / t),
                                   "p95_change_pct": per("latency_p95_s", lambda t, q: (t / q - 1) * 100)}})
    return out


def finish(frozen: dict, out: Path, sessions: list[dict], cpu_csv: Path) -> dict:
    """results/final.json and the charts, from the saved final_<run>.json files only."""
    plan = {r["id"]: r for r in frozen["phase5_runs"]}
    res = {k: json.loads((out / f"final_{k}.json").read_text()) for k in plan}
    load, e = [k for k in plan if k != "e"], res["e"]
    smoke = res["a"]["smoke"]
    starts = [s["started_unix"] for s in sessions]
    cpu = phase3.cpu_samples(cpu_csv, min(starts), time.time())
    final = {
        "finished_at": now(), "smoke": smoke,
        "note": ("SMOKE TEST on DEV data, not results. " if smoke else "") +
                "The frozen plan in results/frozen.json run once, on FINAL workloads and the 500 TEST questions. "
                "Laptop CPU (WSL2) numbers, not GPU numbers. Load test cells: median, min and max of the paired repeats.",
        "hardware": sessions[0]["hardware"], "engine": res["a"]["engine"], "frozen_config": frozen["config"],
        "frozen_sha256": phase4.FROZEN_HASH.read_text().strip(), "amendments": frozen.get("amendments", []),
        "conditions": {k: {"what": res[k]["what"], "run_at": res[k]["run_at"], "duration_s": res[k]["duration_s"],
                           "power_at_start": res[k]["power_at_start"], "power_at_end": res[k]["power_at_end"],
                           **({"workload": res[k]["workload"], "repeats_accepted": res[k]["repeats_accepted"],
                               "cooldown_s": res[k]["cooldown_s"]} if k != "e" else {"dataset": res[k]["dataset"]})}
                       for k in plan},
        "a": {"roles": plan["a"].get("roles"), "table": headline(res["a"]),
              "tuned_vs_plain_at_8_users": ratios(res["a"], plan["a"].get("ratios", []))},
        "b": {"table": headline(res["b"]),
              "ttft_p50_all_levels_s": {n: c["all_levels"]["ttft_p50_s"] for n, c in res["b"]["configs"].items()}},
        "c": {"table": headline(res["c"]),
              "note": "with the cache on, latency and tok/s are served speed (hits are replayed by the gateway), "
                      "not generation speed"},
        "d": {"table": headline(res["d"])},
        "e": {"accuracy": {n: {k: m["summary"][k] for k in ("n", "correct", "accuracy", "accuracy_ci95", "invalid",
                                                              "invalid_rate")} for n, m in e["models"].items()},
              "paired_differences": e["paired_differences"]},
        "thrown_out_and_redone": {
            **{k: {"thrown_out": [{"attempt": t["attempt"], "problems": t["problems"]} for t in res[k]["thrown_out"]],
                   "notes": res[k]["notes"]} for k in load},
            "e": {n: [c["error"] for c in m["crashed_and_redone"]] for n, m in e["models"].items()}},
        "cpu_log": {**phase3.cpu_summary(cpu), "perf_max": max((s[1] for s in cpu), default=None),
                    "note": "Windows '% Processor Performance' (100 = base clock) and '% Processor Time', every 5 s"},
        "sessions": [{k: v for k, v in s.items() if k != "hardware"} for s in sessions], "resumed": len(sessions) > 1,
        "total_run_time_s": round(sum(s.get("duration_s") or 0 for s in sessions), 1),
        "first_start_to_end_s": round(time.time() - min(starts), 1),
    }
    save(out / "final.json", final)
    tag = lambda r: f"{r['workload']['name']} {r['workload']['split'].upper()}, {r['workload']['requests_per_level']} " \
                    f"requests per level, WSL2 on {final['hardware']['cpu_model']}. Median of {r['repeats_accepted']} " \
                    "paired repeats, bars min to max."
    for k, key, part, title, ylabel, scale in CHARTS:
        charts.plot_configs({n: c["levels"] for n, c in res[k]["configs"].items()}, key, title, ylabel, scale,
                            out / "charts" / f"final_{k}_{part}.png", tag(res[k]))
    tok4 = {n: phase3.at(res["d"]["configs"], n, 4)["across_repeats"]["output_tok_per_s"] for n in e["models"]}
    points = {n: {"tok": tok4[n]["median"], "tok_min": tok4[n]["min"], "tok_max": tok4[n]["max"],
                  "acc": m["summary"]["accuracy"], "acc_lo": m["summary"]["accuracy_ci95"][0],
                  "acc_hi": m["summary"]["accuracy_ci95"][1]} for n, m in e["models"].items()}
    split = e["dataset"]["split"].upper()
    charts.plot_speed_quality(points, out / "charts" / "final_e_speed_quality.png",
                              f"AG News {split} ({e['dataset']['questions']} questions), bars: bootstrap 95% interval.\n"
                              f"Speed: run d, {tag(res['d'])}", ylabel=f"AG News {split} accuracy (%)")
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny dry run on DEV data only, into results/raw/phase5_smoke/")
    a = ap.parse_args()
    frozen = phase4.check_frozen()  # first: stops on any change to the frozen plan, its hash or the locked data
    runs = frozen["phase5_runs"]
    for run in runs:
        check_args(run)
    if a.smoke:
        os.environ.pop(PHASE5_FLAG, None)  # FINAL and TEST stay locked, so any slip raises PermissionError
        out = raw = RESULTS / "raw" / "phase5_smoke"
        shutil.rmtree(out, ignore_errors=True)
    else:
        if FINAL.exists():
            sys.exit(f"{FINAL} already exists, Phase 5 runs once")
        os.environ[PHASE5_FLAG] = "1"  # only here, only for this process and its children
        out, raw = RESULTS, RESULTS / "raw" / "phase5"
    raw.mkdir(parents=True, exist_ok=True)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    sessions_path = raw / "sessions.json"
    sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else []
    todo = pending(runs, out)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    session = {"started_at": now(), "started_unix": time.time(), "git_commit": git,
               "code_sha256": {c: hashlib.sha256(Path(c).read_bytes()).hexdigest() for c in CODE},
               "resume": len(todo) < len(runs) or bool(sessions),
               "already_saved": [r["id"] for r in runs if r not in todo], "finished_runs": [], "ended_at": None,
               "duration_s": None, "error": None, "hardware": collect()}
    sessions.append(session)
    save(sessions_path, sessions)
    print(f"Phase 5 {'SMOKE ' if a.smoke else ''}session {len(sessions)}: to do {[r['id'] for r in todo]}, "
          f"already saved {session['already_saved']}", flush=True)

    exe = server_exe()
    version = subprocess.run([str(exe), "--version"], check=False, capture_output=True, text=True)
    engine = {"name": "llama.cpp llama-server (official Linux CPU build, b12977)", "exe": exe.as_posix(),
              "version": (version.stdout + version.stderr).strip()}
    flag, cpu_csv = raw / "helper.flag", raw / "cpu.csv"
    flag.touch()
    cpu_csv.touch()
    winpath = lambda p: subprocess.run(["wslpath", "-w", str(p.resolve())], check=True, capture_output=True,
                                       text=True).stdout.strip()
    helper_cmd = phase3.HELPER.replace("AddHours(12)", "AddHours(24)")  # the whole run may pass 12 h after a resume
    assert helper_cmd != phase3.HELPER
    helper = subprocess.Popen(["powershell.exe", "-NoProfile", "-Command",
                               helper_cmd.format(flag=winpath(flag), out=winpath(cpu_csv))])
    t0 = time.time()
    try:
        with open(raw / "llama-server.log", "a") as elog, open(raw / "gateway.log", "a") as glog:
            ctx = SimpleNamespace(exe=exe, raw=raw, elog=elog, glog=glog, cpu_csv=cpu_csv, repeats=1,
                                  cooldown=2 if a.smoke else phase3.COOLDOWN_S,
                                  idle_tries=1 if a.smoke else phase3.IDLE_TRIES)
            for run in todo:
                print(f"== run {run['id']}: {run['what']}", flush=True)
                t_run = time.time()
                if run["id"] == "e":
                    d = evaluate.load("dev" if a.smoke else run["eval_split"])
                    items = d["items"][:SMOKE_QUESTIONS] if a.smoke else d["items"]
                    if not a.smoke and len(items) != run["questions"]:
                        raise RuntimeError(f"expected {run['questions']} TEST questions, got {len(items)}")
                    res = {"dataset": {"split": d["split"], "sha256": d["sha256"], "questions": len(items),
                                       "label_counts": d["label_counts"] if not a.smoke else None, "source": d["source"]},
                           "eval": {k: frozen["eval"][k] for k in ("prompt_version", "max_tokens", "temperature",
                                                                   "concurrency", "bootstrap")},
                           **run_eval(run, items, ctx)}
                else:
                    ctx.repeats = 1 if a.smoke else run["repeats"]
                    w = workloads.load(run["workload"], "dev" if a.smoke else run["split"])
                    if a.smoke:
                        w = {**w, "requests": w["requests"][:SMOKE_REQUESTS], "warmup": w["warmup"][:1]}
                    res = run_load(run, w, ctx)
                save(out / f"final_{run['id']}.json",
                     {"run": run["id"], "what": run["what"], "run_at": now(), "smoke": a.smoke,
                      "session_started_at": session["started_at"], "hardware": session["hardware"], "engine": engine,
                      **res, "duration_s": round(time.time() - t_run, 1)})
                session["finished_runs"].append(run["id"])
                save(sessions_path, sessions)
                print(f"== run {run['id']} saved after {time.time() - t_run:.0f} s", flush=True)
    except BaseException as exc:
        session["error"] = f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        session["ended_at"], session["duration_s"] = now(), round(time.time() - t0, 1)
        save(sessions_path, sessions)
        flag.unlink(missing_ok=True)  # the helper exits within one sample
        helper.wait(timeout=60)
    final = finish(frozen, out, sessions, cpu_csv)
    print(json.dumps({k: final[k] for k in ("a", "e", "total_run_time_s", "thrown_out_and_redone")}, indent=1))
    print("done:", out / "final.json", flush=True)


if __name__ == "__main__":
    main()
