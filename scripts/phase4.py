"""Phase 4: AG News accuracy of all 4 models on the 200 DEV questions, speed vs quality, and the freeze.

1. Stop if results/frozen.json exists (freezing happens once). Idle check, keep the laptop awake.
2. For each model: start llama-server and the gateway with the Phase 3 DEV picks, ask all 200 DEV questions
   (as many at once as there are slots), stop. Then 0.5B Q4_K_M again on a fresh engine (repeatability).
3. Accuracy, invalid rate, bootstrap 95% intervals, paired differences, speed from results/phase3_models.json.
4. If no model is over the invalid limit (or this is the one allowed prompt fix), freeze: results/frozen.json
   plus results/frozen.sha256. Phase 5 must call check_frozen() before it does anything.
The TEST questions are never loaded here.

Run inside WSL2 from the repo on /mnt/c:
    ~/servebench-venv/bin/python -m scripts.phase4 [--prompt v1]
"""
import argparse
import asyncio
import inspect
import json
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from scripts import phase3
from scripts.hardware import collect
from scripts.phase2_baseline import KEEP_AWAKE, system_events
from scripts.phase3 import short
from scripts.smoke import server_exe
from servebench import charts, evaluate, workloads
from servebench.workloads import content_hash

RESULTS = Path("results")
FROZEN, FROZEN_HASH = RESULTS / "frozen.json", RESULTS / "frozen.sha256"
MODELS = (phase3.Q4_05, phase3.Q8_05, phase3.Q4_15, phase3.Q8_15)
REPEAT_MODEL = phase3.Q4_05  # the Phase 3 default model, asked twice to see how stable the answers are
PAIRS = ((phase3.Q4_05, phase3.Q8_05), (phase3.Q4_15, phase3.Q8_15),
         (phase3.Q4_05, phase3.Q4_15), (phase3.Q8_05, phase3.Q8_15))
MARGIN_POINTS = 2.0
FREEZE_RULE = ("Pick the most accurate model on DEV. If another model is within 2 accuracy points of it and faster "
               "at 4 users (median output tok/s, Phase 3 models experiment on DEV a_short), pick the fastest such "
               "model instead. Fixed on Dec 9, 2026, before any eval result.")


def freeze_pick(acc: dict[str, float], tok4: dict[str, float]) -> tuple[str, str]:
    """Returns (picked model, why) under FREEZE_RULE. acc is a fraction, tok4 is tok/s at 4 users."""
    best = max(acc, key=acc.get)
    close = [m for m in acc if m != best and (acc[best] - acc[m]) * 100 <= MARGIN_POINTS + 1e-9 and tok4[m] > tok4[best]]
    if not close:
        return best, f"{short(best)} is the most accurate ({acc[best]:.1%}) and no model within 2 points is faster"
    pick = max(close, key=tok4.get)
    return pick, (f"{short(best)} is the most accurate ({acc[best]:.1%}, {tok4[best]:.1f} tok/s at 4 users), "
                  f"{short(pick)} is within 2 points ({acc[pick]:.1%}) and the fastest such model "
                  f"({tok4[pick]:.1f} tok/s at 4 users)")


def repeatability(a: list[dict], b: list[dict]) -> dict:
    assert [r["id"] for r in a] == [r["id"] for r in b]
    changed = [(x, y) for x, y in zip(a, b, strict=True) if x["answer"] != y["answer"]]
    return {"questions": len(a), "raw_answer_changed": len(changed),
            "label_changed": sum(x["pred"] != y["pred"] for x, y in zip(a, b, strict=True)),
            "correctness_changed": sum(x["correct"] != y["correct"] for x, y in zip(a, b, strict=True)),
            "accuracy_first": evaluate.summary(a)["accuracy"], "accuracy_second": evaluate.summary(b)["accuracy"],
            "changes": [{"id": x["id"], "first": x["answer"], "second": y["answer"]} for x, y in changed]}


def speed(path: Path = RESULTS / "phase3_models.json") -> dict[str, dict]:
    """Phase 3 output tok/s (median, min, max over 3 repeats) per model file and user level."""
    m = json.loads(path.read_text())
    return {c["config"]["model"]: {lv["users"]: lv["across_repeats"]["output_tok_per_s"] for lv in c["levels"]}
            for c in m["configs"].values()}


def current_hashes(version: str) -> dict:
    """Everything Phase 5 must find unchanged. Reads the locked files only to hash them."""
    wl = {f"workload_{n}_{s}_sha256": content_hash(json.loads((workloads.DIR / f"{n}_{s}.json").read_text(encoding="utf-8")))
          for n in workloads.NAMES for s in ("dev", "final")}
    return {"eval_prompt_version": version, "eval_prompt_sha256": evaluate.prompt_hash(version),
            "eval_parser_sha256": evaluate.parser_hash(), "eval_max_tokens": evaluate.MAX_TOKENS,
            "eval_dev_sha256": evaluate.file_hash("dev"), "eval_test_sha256": evaluate.file_hash("test"), **wl}


def git_changes(*paths: Path) -> str:
    """Empty when every path is committed and unchanged since its commit."""
    r = subprocess.run(["git", "status", "--porcelain", "--ignored", "--", *map(str, paths)],
                       capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else f"git failed: {r.stderr.strip()}"


def check_frozen(frozen: Path = FROZEN, hash_file: Path = FROZEN_HASH) -> dict:
    """Phase 5 calls this first and must stop if it raises. frozen.json must match its stored hash, both files must be
    committed with no change since, and the eval prompt, parser, eval data and workloads must still be as frozen."""
    f = json.loads(frozen.read_text(encoding="utf-8"))
    problems = []
    if content_hash(f) != hash_file.read_text().strip():
        problems.append(f"{frozen.name} does not match {hash_file.name}")
    if changes := git_changes(frozen, hash_file):
        problems.append(f"not committed, or changed since its commit: {changes}")
    now = current_hashes(f["hashes"]["eval_prompt_version"])
    problems += [f"{k} changed since the freeze" for k in sorted(set(now) | set(f["hashes"])) if now.get(k) != f["hashes"].get(k)]
    if problems:
        raise RuntimeError("frozen.json check failed: " + "; ".join(problems))
    return f


def phase5_runs(F: dict, version: str) -> list[dict]:
    paired = {"split": "final", "repeats": 3,
              "design": "paired and interleaved like Phase 3: every config once per repeat, order rotates each repeat, "
                        "llama-server restarted per config with a 30 s cooldown, fresh engine and gateway per user "
                        "level when a config has a cache on"}
    runs = [
        {"id": "a", "what": "Phase 2 baseline config vs the frozen config", "workload": "a_short", "levels": [1, 2, 4, 8],
         "configs": {"baseline": phase3.BASE, "frozen": F}, **paired},
        {"id": "b", "what": "prompt prefix cache off vs on, frozen config", "workload": "b_prefix", "levels": [1, 2, 4, 8],
         "configs": {"off": {**F, "prompt_cache": False}, "on": F}, **paired},
        {"id": "c", "what": "gateway response cache off vs on, frozen config", "workload": "c_repeated", "levels": [1, 4, 8],
         "configs": {"off": F, "on": {**F, "gateway_cache": True}}, **paired},
        {"id": "d", "what": "all 4 models, frozen settings", "workload": "a_short", "levels": [1, 4],
         "configs": {short(m): {**F, "model": m} for m in MODELS}, **paired},
        {"id": "e", "what": "all 4 models on the 500 locked TEST questions, one run each, frozen settings",
         "eval_split": "test", "questions": 500, "prompt_version": version, "concurrency": F["slots"], "repeats": 1,
         "configs": {short(m): {**F, "model": m} for m in MODELS}},
    ]
    for r in runs:
        r["server_args"] = {n: phase3.server_args(c) for n, c in r["configs"].items()}
    return runs


def estimate_hours(dev_eval_s: float, model: str) -> dict:
    """Rough Phase 5 time from the Phase 3 run times on the same laptop (same request counts per level) and the DEV
    eval time. a uses the Phase 3 slots runs (1 slot and 8 slots, 6 threads) as stand-ins for its two configs.
    Phase 3 ran a, b and c on 0.5B Q4_K_M, so runs of the frozen model are scaled by its 1-user speed ratio."""
    load = lambda e: json.loads((RESULTS / f"phase3_{e}.json").read_text())
    slots = [r for r in load("slots")["repeats"] if not r["problems"]]
    per = lambda n: statistics.mean(r["runs"][n]["duration_s"] for r in slots)
    sp = speed()
    k = sp[phase3.Q4_05][1]["median"] / sp[model][1]["median"]
    s = {"a": 3 * (per("np1") + per("np8") * k + 2 * phase3.COOLDOWN_S), "b": load("prefix_cache")["duration_s"] * k,
         "c": load("response_cache")["duration_s"] * k, "d": load("models")["duration_s"], "e": dev_eval_s * 500 / 200}
    return {**{x: round(v / 3600, 2) for x, v in s.items()}, "total": round(sum(s.values()) / 3600, 1),
            "frozen_model_slowdown_vs_0.5B_Q4": round(k, 2),
            "basis": "Phase 3 run durations (including cooldowns and idle checks, runs of the frozen model scaled by "
                     "its 1-user tok/s ratio to 0.5B Q4_K_M) and Phase 4 DEV eval time x 2.5"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="v1", choices=list(evaluate.PROMPTS))
    a = ap.parse_args()
    if FROZEN.exists():
        sys.exit(f"{FROZEN} already exists, freezing happens once")
    t_all = time.time()
    settings = json.loads((RESULTS / "phase3_summary.json").read_text())["final_settings"]
    raw = RESULTS / "raw"
    exe = server_exe()
    version = subprocess.run([str(exe), "--version"], check=False, capture_output=True, text=True)
    engine = {"name": "llama.cpp llama-server (official Linux CPU build, b12977)", "exe": exe.as_posix(),
              "version": (version.stdout + version.stderr).strip()}
    hardware = collect()
    ctx = SimpleNamespace(exe=exe, raw=raw, idle_tries=phase3.IDLE_TRIES)
    idle, ok = phase3.wait_idle(ctx)
    print("idle check:", json.dumps(idle), flush=True)
    if not ok:
        sys.exit("laptop is busy, close heavy apps and rerun")
    power = phase3.power_state()
    dev = evaluate.load("dev")

    flag = raw / "keep_awake.flag"
    flag.touch()
    win_flag = subprocess.run(["wslpath", "-w", str(flag.resolve())], check=True, capture_output=True, text=True).stdout.strip()
    awake = subprocess.Popen(["powershell.exe", "-NoProfile", "-Command", KEEP_AWAKE.format(flag=win_flag)])
    runs = []
    try:
        with open(raw / "phase4_llama-server.log", "a") as elog, open(raw / "phase4_gateway.log", "a") as glog:
            ctx.elog, ctx.glog = elog, glog
            for i, m in enumerate((*MODELS, REPEAT_MODEL)):
                cfg = {**settings, "model": m}
                procs = phase3.start(cfg, ctx)
                try:
                    t0 = time.time()
                    recs = asyncio.run(evaluate.run(phase3.url(phase3.GATEWAY_PORT), dev["items"], a.prompt, cfg["slots"]))
                    dur = time.time() - t0
                finally:
                    phase3.stop(procs)
                s = evaluate.summary(recs)
                print(f"{short(m)}{' (again)' if i >= len(MODELS) else ''}: accuracy {s['accuracy']:.1%} "
                      f"{[round(x * 100, 1) for x in s['accuracy_ci95']]} invalid {s['invalid_rate']:.1%} "
                      f"in {dur:.0f} s", flush=True)
                runs.append({"run": i, "model": m, "name": short(m), "repeat_of": short(m) if i >= len(MODELS) else None,
                             "config": cfg, "server_args": phase3.server_args(cfg),
                             "gateway_settings": phase3.gateway_env(cfg, raw), "duration_s": round(dur, 1),
                             "summary": s, "records": recs})
    finally:
        flag.unlink(missing_ok=True)  # the keep-awake helper exits within 5 s
    awake.wait(timeout=30)
    events = system_events(time.time() - t_all)

    first = {r["model"]: r for r in runs[:len(MODELS)]}
    sp = speed()
    table = [{"model": short(m), "accuracy": first[m]["summary"]["accuracy"],
              "accuracy_ci95": first[m]["summary"]["accuracy_ci95"], "invalid_rate": first[m]["summary"]["invalid_rate"],
              "output_tok_s_1_user": sp[m][1], "output_tok_s_4_users": sp[m][4]} for m in MODELS]
    pairs = [{"a": short(x), "b": short(y), **evaluate.paired(first[x]["records"], first[y]["records"])} for x, y in PAIRS]
    over = [short(m) for m in MODELS if first[m]["summary"]["invalid_rate"] > evaluate.INVALID_LIMIT]
    freeze = None
    if not over or a.prompt != "v1":
        acc = {m: first[m]["summary"]["accuracy"] for m in MODELS}
        tok4 = {m: sp[m][4]["median"] for m in MODELS}
        pick, why = freeze_pick(acc, tok4)
        freeze = {"rule": FREEZE_RULE, "pick": short(pick), "model": pick, "why": why,
                  "dev_accuracy": {short(m): v for m, v in acc.items()},
                  "output_tok_s_4_users": {short(m): v for m, v in tok4.items()}}
    dev_eval_s = sum(first[m]["duration_s"] for m in MODELS)
    out = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"), "hardware": hardware, "idle_check": idle,
        "power_at_start": power, "power_at_end": phase3.power_state(), "system_events_during_run": events,
        "engine": engine, "settings_from_phase3": settings,
        "dataset": {"split": "dev", "sha256": dev["sha256"], "questions": len(dev["items"]),
                    "label_counts": dev["label_counts"], "source": dev["source"]},
        "eval": {"task": "zero-shot topic classification", "prompt_version": a.prompt, "prompt": evaluate.PROMPTS[a.prompt],
                 "prompt_sha256": evaluate.prompt_hash(a.prompt), "parser": inspect.getsource(evaluate.parse),
                 "parser_sha256": evaluate.parser_hash(), "max_tokens": evaluate.MAX_TOKENS, "temperature": 0,
                 "ignore_eos": False, "concurrency": settings["slots"], "path": "gateway (cache off) to llama-server",
                 "bootstrap": {"resamples": evaluate.N_BOOT, "seed": evaluate.SEED, "interval": "95% percentile"}},
        "prompt_fix": {"invalid_limit": evaluate.INVALID_LIMIT, "models_over_limit": over,
                       "fix_allowed": bool(over) and a.prompt == "v1"},
        "accuracy_table": table, "paired_differences": pairs,
        "repeatability": {"model": short(REPEAT_MODEL), **repeatability(first[REPEAT_MODEL]["records"], runs[-1]["records"])},
        "freeze": freeze, "runs": runs, "duration_s": round(time.time() - t_all, 1),
    }
    (RESULTS / "phase4_eval.json").write_text(json.dumps(out, indent=1) + "\n")
    points = {short(m): {"tok": sp[m][4]["median"], "tok_min": sp[m][4]["min"], "tok_max": sp[m][4]["max"],
                         "acc": first[m]["summary"]["accuracy"], "acc_lo": first[m]["summary"]["accuracy_ci95"][0],
                         "acc_hi": first[m]["summary"]["accuracy_ci95"][1]} for m in MODELS}
    charts.plot_speed_quality(points, RESULTS / "charts" / "phase4_speed_quality.png",
                              "AG News DEV (200 questions), bars: bootstrap 95% interval.\n"
                              "Speed: Phase 3, DEV a_short, "
                              f"median of 3 repeats, bars min to max. WSL2 on {hardware['cpu_model']}.")
    if freeze is None:
        print("NOT FROZEN: over the invalid limit with prompt v1, one prompt fix is allowed:", over)
        return
    F = {**settings, "model": freeze["model"]}
    frozen = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Picked on DEV workloads and the DEV eval set only. Phase 5 runs exactly this, once.",
        "hardware": hardware, "engine": engine, "config": F, "server_args": phase3.server_args(F),
        "gateway_settings": {k: v for k, v in phase3.gateway_env(F, raw).items() if k != "LOG_PATH"},
        "freeze_rule": FREEZE_RULE, "freeze_decision": {k: v for k, v in freeze.items() if k != "rule"},
        "eval": {k: out["eval"][k] for k in ("prompt_version", "prompt", "parser", "max_tokens", "temperature",
                                              "ignore_eos", "concurrency", "bootstrap")},
        "hashes": current_hashes(a.prompt),
        "phase5_runs": phase5_runs(F, a.prompt),
        "phase5_estimated_hours": estimate_hours(dev_eval_s, freeze["model"]),
        "phase5_guard": "Phase 5 calls scripts.phase4.check_frozen() first and stops on any mismatch: this file vs "
                        "results/frozen.sha256, git shows a change to either file, or any hash under 'hashes' differs.",
    }
    FROZEN.write_text(json.dumps(frozen, indent=1) + "\n")
    FROZEN_HASH.write_text(content_hash(frozen) + "\n")
    print("FROZEN:", freeze["pick"], "-", freeze["why"], "| Phase 5 estimate:", frozen["phase5_estimated_hours"], flush=True)


if __name__ == "__main__":
    main()
