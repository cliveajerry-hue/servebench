"""Phase 3: one optimization at a time on DEV workloads, each paired and interleaved with its own control.

Experiments run in order and each one uses the picks before it:
  threads -> slots -> prefix_cache -> response_cache -> models -> gateway_overhead
In every repeat each config runs once (llama-server restarted for it, 30 s cooldown before it), and the config
order rotates from repeat to repeat, so slow drift hits every config about the same.
A repeat is thrown out and redone (at most MAX_REDOS times per experiment) if the idle check fails, a standby or
Windows Update event happens, a run errors, or the CPU performance counter clearly drops (CPU_DROP).
A Windows helper keeps the laptop awake and logs '% Processor Performance' and '% Processor Time' every 5 s.

Run inside WSL2 from the repo on /mnt/c:
    ~/servebench-venv/bin/python -m scripts.phase3              # skips experiments already saved
    ~/servebench-venv/bin/python -m scripts.phase3 --smoke      # tiny dry run into results/raw/phase3_smoke/
"""
import argparse
import asyncio
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from scripts.hardware import collect, ps
from scripts.phase2_baseline import MAX_IDLE_CPU_PCT, idle_check, system_events
from scripts.smoke import MODELS_DIR, server_exe, wait_ready
from servebench import charts, loadtest, workloads

ENGINE_PORT, GATEWAY_PORT = 8089, 8000
COOLDOWN_S, MAX_REDOS, CPU_DROP, IDLE_TRIES = 30, 2, 0.85, 10
Q4_05, Q8_05 = "qwen2.5-0.5b-instruct-q4_k_m.gguf", "qwen2.5-0.5b-instruct-q8_0.gguf"
Q4_15, Q8_15 = "qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen2.5-1.5b-instruct-q8_0.gguf"
# the Phase 2 baseline: 0.5B Q4, 8 threads, 1 slot, no caches
BASE = {"model": Q4_05, "threads": 8, "slots": 1, "prompt_cache": False, "gateway_cache": False,
        "engine": "llama", "via_gateway": True}
ORDER = ("threads", "slots", "prefix_cache", "response_cache", "models", "gateway_overhead")
OVERLAYS = {"ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
            "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
            "00000000-0000-0000-0000-000000000000": "Balanced"}
# keeps Windows awake (no Modern Standby) and logs the two CPU counters while the flag file exists, 12 h at most.
# One Get-Counter call takes SampleInterval seconds, so the loop samples every 5 s.
HELPER = (
    "Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern "
    "uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483651); "
    "$end = (Get-Date).AddHours(12); "
    "$c = '\\Processor Information(_Total)\\% Processor Performance','\\Processor(_Total)\\% Processor Time'; "
    "while ((Test-Path '{flag}') -and (Get-Date) -lt $end) {{ "
    "$s = (Get-Counter $c -SampleInterval 5 -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples; "
    "if ($s) {{ $line = [string]::Format([Globalization.CultureInfo]::InvariantCulture, '{{0:F3}},{{1:F1}},{{2:F1}}', "
    "[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000, ($s | ? Path -like '*performance').CookedValue, "
    "($s | ? Path -like '*processor time').CookedValue); Add-Content -Path '{out}' -Value $line }} }}"
)


def url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def short(model: str) -> str:
    return model.removeprefix("qwen2.5-").removesuffix(".gguf").replace("-instruct-", " ").upper()


def spec(name: str, cur: dict) -> dict:
    """One experiment, built from the current settings (the baseline plus every pick so far)."""
    if name == "threads":
        s = {"workload": "a_short", "levels": [1, 4], "configs": {f"t{t}": {**cur, "threads": t} for t in (4, 6, 8)},
             "rule": "highest median output tok/s at 4 users"}
    elif name == "slots":
        s = {"workload": "a_short", "levels": [1, 2, 4, 8],
             "configs": {f"np{n}": {**cur, "slots": n} for n in (1, 2, 4, 8)},
             "rule": "highest median output tok/s at 8 users, with 0 errors at 8 users in every repeat"}
    elif name == "prefix_cache":
        s = {"workload": "b_prefix", "levels": [1, 2, 4, 8],
             "configs": {k: {**cur, "prompt_cache": v} for k, v in (("off", False), ("on", True))},
             "rule": "keep it on if it lowers the median TTFT (all requests, all user levels, all repeats)"}
    elif name == "response_cache":
        s = {"workload": "c_repeated", "levels": [1, 4, 8],
             "configs": {k: {**cur, "gateway_cache": v} for k, v in (("off", False), ("on", True))},
             "rule": "no pick, report the hit rate. The cache stays off for later experiments, because the load "
                     "tester replays the same request list and would turn them into pure cache hits"}
    elif name == "models":
        s = {"workload": "a_short", "levels": [1, 4], "configs": {short(m): {**cur, "model": m} for m in (Q4_05, Q8_05, Q4_15, Q8_15)},
             "rule": "no pick, Phase 4 adds quality first"}
    elif name == "gateway_overhead":
        fake = {**cur, "engine": "fake", "slots": 1, "gateway_cache": False}
        s = {"workload": "a_short", "list_times": 10, "max_tokens": 4, "levels": [1],
             "configs": {"direct": {**fake, "via_gateway": False}, "gateway": fake},
             "rule": "no pick, report gateway minus direct latency at 1 user, fake engine with zero delay"}
    else:
        raise ValueError(name)
    # a cache on any config can carry over from one user level to the next, so then every level starts fresh
    s["fresh_per_level"] = any(c["prompt_cache"] or c["gateway_cache"] for c in s["configs"].values())
    return s


def server_args(cfg: dict) -> list[str]:
    args = ["-m", str(MODELS_DIR / cfg["model"]), "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
            "-np", str(cfg["slots"]), "-t", str(cfg["threads"]), "-c", str(4096 * cfg["slots"]), "--cont-batching"]
    return args + (["--cache-prompt"] if cfg["prompt_cache"] else ["--no-cache-prompt", "--cache-ram", "0"])


def gateway_env(cfg: dict, raw: Path) -> dict:
    return {"ENGINE_URL": url(ENGINE_PORT), "MAX_CONCURRENCY": str(cfg["slots"]), "MAX_QUEUE": "32",
            "CACHE_ENABLED": str(cfg["gateway_cache"]).lower(), "REQUEST_TIMEOUT_S": "300",
            "LOG_PATH": str(raw / "phase3_gateway_requests.jsonl")}


def rotate(names: list[str], k: int) -> list[str]:
    k %= len(names)
    return names[k:] + names[:k]


def start(cfg: dict, ctx) -> list[subprocess.Popen]:
    """Start the engine (and the gateway in front of it) and wait until both answer /health."""
    procs = []
    try:
        if cfg["engine"] == "fake":
            cmd = [sys.executable, "-m", "uvicorn", "tests.fake_engine:create_fake_engine", "--factory",
                   "--host", "127.0.0.1", "--port", str(ENGINE_PORT), "--log-level", "warning"]
        else:
            cmd = [str(ctx.exe), *server_args(cfg)]
        ctx.elog.write(f"\n=== {datetime.now(UTC).isoformat(timespec='seconds')} {' '.join(cmd)}\n")
        ctx.elog.flush()
        procs.append(subprocess.Popen(cmd, stdout=ctx.elog, stderr=subprocess.STDOUT))
        wait_ready(procs[-1], url=url(ENGINE_PORT))
        if cfg["via_gateway"]:
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "servebench.gateway:create_app", "--factory", "--host", "127.0.0.1",
                 "--port", str(GATEWAY_PORT), "--log-level", "warning"],
                env={**os.environ, **gateway_env(cfg, ctx.raw)}, stdout=ctx.glog, stderr=subprocess.STDOUT))
            wait_ready(procs[-1], url=url(GATEWAY_PORT))
        return procs
    except BaseException:
        stop(procs)
        raise


def stop(procs: list[subprocess.Popen]) -> None:
    for p in reversed(procs):
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def cpu_samples(path: Path, t0: float, t1: float) -> list[list[float]]:
    """[unix time, % processor performance, % processor time] samples taken between t0 and t1."""
    if not path.exists():
        return []
    with open(path) as f:
        rows = [[float(x) for x in r] for r in csv.reader(f) if len(r) == 3]
    return [r for r in rows if t0 <= r[0] <= t1]


def cpu_summary(samples: list[list[float]]) -> dict:
    if not samples:
        return {"samples": 0, "perf_median": None, "perf_min": None, "cpu_median": None}
    perf, cpu = [s[1] for s in samples], [s[2] for s in samples]
    return {"samples": len(samples), "perf_median": statistics.median(perf), "perf_min": min(perf),
            "cpu_median": statistics.median(cpu)}


def run_config(sp: dict, cfg: dict, w: dict, ctx) -> dict:
    """One run of one config: every user level once. Fresh engine and gateway per level if sp says so."""
    levels, records, procs = [], [], []
    t_run = time.time()
    try:
        for i, users in enumerate(sp["levels"]):
            fresh = i == 0 or sp["fresh_per_level"]
            if fresh:
                stop(procs)
                procs = start(cfg, ctx)
            t0 = time.time()
            res = asyncio.run(loadtest.run(url(GATEWAY_PORT if cfg["via_gateway"] else ENGINE_PORT),
                                           w if fresh else {**w, "warmup": []}, [users], repeats=1,
                                           max_tokens=sp.get("max_tokens", 128), cache_prompt=cfg["prompt_cache"]))
            t1 = time.time()
            samples = cpu_samples(ctx.cpu_csv, t0, t1)
            stats = {k: v for k, v in res["levels"][0]["per_repeat"][0].items() if k != "repeat"}
            levels.append({"users": users, "started_at": t0, "ended_at": t1, "stats": stats,
                           "cpu": cpu_summary(samples), "cpu_samples": samples})
            records += [{k: v for k, v in r.items() if k != "repeat"} for r in res["requests"]]
    finally:
        stop(procs)
    return {"levels": levels, "requests": records, "duration_s": round(time.time() - t_run, 1)}


def wait_idle(ctx) -> tuple[dict, bool]:
    for i in range(ctx.idle_tries):
        idle = idle_check()
        if idle["windows_cpu_pct_mean"] <= MAX_IDLE_CPU_PCT:
            return idle, True
        print(f"idle check {i + 1}/{ctx.idle_tries} failed: {idle}", flush=True)
        time.sleep(60)
    return idle, False


def run_repeat(sp: dict, w: dict, attempt: int, ctx) -> dict:
    order = rotate(list(sp["configs"]), attempt)
    time.sleep(ctx.cooldown)
    idle, ok = wait_idle(ctx)
    rep = {"attempt": attempt, "order": order, "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "idle_check": idle, "problems": [] if ok else [f"idle check failed: {idle['windows_cpu_pct_mean']}% CPU"],
           "runs": {}}
    t0 = time.time()
    for i, name in enumerate(order):
        if i:
            time.sleep(ctx.cooldown)
        print(f"-- attempt {attempt} run {i + 1}/{len(order)}: {name}", flush=True)
        try:
            rep["runs"][name] = run_config(sp, sp["configs"][name], w, ctx)
        except Exception as exc:  # noqa: BLE001  recorded and redone, a crash should not lose the night
            rep["problems"].append(f"{name} failed: {type(exc).__name__}: {exc}"[:300])
            break
    rep["events"] = system_events(time.time() - t0)
    if rep["events"]:
        rep["problems"].append("standby or Windows Update events during the repeat")
    rep["duration_s"] = round(time.time() - t0, 1)
    return rep


def cpu_drops(reps: list[dict]) -> dict[int, str]:
    """Repeats where some (config, users) cell ran at under CPU_DROP of that cell's median CPU performance."""
    out = {}
    for name in reps[0]["runs"]:
        for i, lv in enumerate(reps[0]["runs"][name]["levels"]):
            vals = {r["attempt"]: r["runs"][name]["levels"][i]["cpu"]["perf_median"] for r in reps}
            vals = {k: v for k, v in vals.items() if v is not None}
            if len(vals) < 2:
                continue
            ref = statistics.median(vals.values())
            for att, v in vals.items():
                if v < CPU_DROP * ref and att not in out:
                    out[att] = (f"CPU performance dropped: {name} at {lv['users']} users ran at {v:.0f}% vs "
                                f"median {ref:.0f}% across repeats")
    return out


def run_experiment(sp: dict, w: dict, ctx) -> tuple[list[dict], list[dict], list[str]]:
    """Returns accepted repeats, thrown-out repeats and notes. Redoes disturbed repeats within the budget."""
    accepted, thrown, notes = [], [], []
    attempt, budget = 0, ctx.repeats + MAX_REDOS
    while attempt < budget:
        while len(accepted) < ctx.repeats and attempt < budget:
            rep = run_repeat(sp, w, attempt, ctx)
            attempt += 1
            (thrown if rep["problems"] else accepted).append(rep)
            print(f"attempt {rep['attempt']} {'THROWN OUT: ' + '; '.join(rep['problems']) if rep['problems'] else 'ok'}",
                  flush=True)
        drops = cpu_drops(accepted) if len(accepted) == ctx.repeats else {}
        if not drops:
            break
        for rep in [r for r in accepted if r["attempt"] in drops]:
            rep["problems"].append(drops[rep["attempt"]])
            print(f"attempt {rep['attempt']} THROWN OUT: {drops[rep['attempt']]}", flush=True)
            accepted.remove(rep)
            thrown.append(rep)
    if len(accepted) < ctx.repeats:
        notes.append(f"redo limit reached: only {len(accepted)} clean repeats of {ctx.repeats}")
        usable = [r for r in thrown if len(r["runs"]) == len(sp["configs"])]
        if not accepted and usable:
            keep = usable[-1]
            thrown.remove(keep)
            accepted = [keep]
            notes.append(f"no clean repeat, kept attempt {keep['attempt']} despite: {keep['problems']}")
    if not accepted:
        raise RuntimeError(f"no usable repeat: {[r['problems'] for r in thrown]}")
    return accepted, thrown, notes


def extras(recs: list[dict]) -> dict:
    ok = [r for r in recs if r["error"] is None]
    nums = lambda k: sorted(r[k] for r in ok if r.get(k) is not None)
    mmm = lambda xs: {"median": statistics.median(xs), "min": xs[0], "max": xs[-1]} if xs else None
    return {"ttft_p50_s": loadtest.percentile(nums("ttft_s"), 50),
            "latency_p50_s": loadtest.percentile(nums("latency_s"), 50),
            "latency_p95_s": loadtest.percentile(nums("latency_s"), 95),
            "prompt_tokens": mmm(nums("prompt_tokens")), "cache_n": mmm(nums("cache_n")),
            "cache_hit_rate": sum(r.get("x_cache") == "hit" for r in recs) / len(recs) if recs else None}


def aggregate(sp: dict, reps: list[dict], raw: Path) -> dict:
    out = {}
    for name, cfg in sp["configs"].items():
        levels = []
        for i, users in enumerate(sp["levels"]):
            per = [r["runs"][name]["levels"][i] for r in reps]
            stats = [lv["stats"] for lv in per]
            recs = [x for r in reps for x in r["runs"][name]["requests"] if x["users"] == users]
            levels.append({"users": users, "per_repeat": stats, "across_repeats": loadtest.spread(stats),
                           "pooled": loadtest.summarize(recs, sum(s["wall_s"] for s in stats)), "extras": extras(recs),
                           "cpu_perf_median_per_repeat": [lv["cpu"]["perf_median"] for lv in per]})
        all_recs = [x for r in reps for x in r["runs"][name]["requests"]]
        out[name] = {"config": cfg, "server_args": server_args(cfg) if cfg["engine"] == "llama" else "fake engine",
                     "gateway_settings": gateway_env(cfg, raw) if cfg["via_gateway"] else None,
                     "levels": levels, "all_levels": extras(all_recs)}
    return out


def at(agg: dict, name: str, users: int) -> dict:
    return next(lv for lv in agg[name]["levels"] if lv["users"] == users)


def decide(exp: str, sp: dict, agg: dict) -> tuple[dict, str]:
    """Returns (settings to carry forward, why)."""
    tok = lambda name, users: at(agg, name, users)["across_repeats"]["output_tok_per_s"]["median"]
    if exp == "threads":
        best = max(agg, key=lambda n: tok(n, 4))
        return {"threads": sp["configs"][best]["threads"]}, f"{best}: {tok(best, 4):.1f} tok/s at 4 users, " + \
            ", ".join(f"{n} {tok(n, 4):.1f}" for n in agg)
    if exp == "slots":
        ok = [n for n in agg if at(agg, n, 8)["across_repeats"]["errors"]["max"] == 0]
        if not ok:
            return {}, "no slot count had 0 errors at 8 users, kept the current setting"
        best = max(ok, key=lambda n: tok(n, 8))
        return {"slots": sp["configs"][best]["slots"]}, f"{best}: {tok(best, 8):.1f} tok/s at 8 users, " + \
            ", ".join(f"{n} {tok(n, 8):.1f}" + ("" if n in ok else " (errors)") for n in agg)
    if exp == "prefix_cache":
        off, on = agg["off"]["all_levels"]["ttft_p50_s"], agg["on"]["all_levels"]["ttft_p50_s"]
        keep = on < off
        return {"prompt_cache": keep}, f"median TTFT on {on * 1000:.0f} ms vs off {off * 1000:.0f} ms, " + \
            ("kept on" if keep else "kept off")
    if exp == "response_cache":
        hit = at(agg, "on", sp["levels"][-1])["extras"]["cache_hit_rate"]
        return {}, f"no pick by design, hit rate {hit:.0%} at {sp['levels'][-1]} users"
    if exp == "gateway_overhead":
        o = overhead(agg)
        return {}, f"gateway adds {o['latency_p50_ms']:.2f} ms at p50 and {o['latency_p95_ms']:.2f} ms at p95"
    return {}, "no pick by design"


def overhead(agg: dict) -> dict:
    """Gateway minus direct, pooled over all requests, plus the paired per-repeat p50 differences."""
    d, g = at(agg, "direct", 1), at(agg, "gateway", 1)
    out = {f"{k[:-2]}_ms": round((g["pooled"][k] - d["pooled"][k]) * 1000, 3)
           for k in ("latency_p50_s", "latency_p95_s", "ttft_p50_s", "ttft_p95_s")}
    pairs = [(gs["latency_p50_s"] - ds["latency_p50_s"]) * 1000 for ds, gs in zip(d["per_repeat"], g["per_repeat"])]
    out["latency_p50_ms_per_repeat"] = [round(x, 3) for x in pairs]
    out["requests_per_path"] = d["pooled"]["requests"]
    return out


CHART = {"threads": ("output_tok_per_s", "Threads: output tokens per second", "tokens / s", 1),
         "slots": ("output_tok_per_s", "Parallel slots: output tokens per second", "tokens / s", 1),
         "prefix_cache": ("ttft_p50_s", "Prompt prefix cache: median time to first token", "milliseconds", 1000),
         "response_cache": ("latency_p50_s", "Gateway response cache: median latency", "seconds", 1),
         "models": ("output_tok_per_s", "Model and quantization: output tokens per second", "tokens / s", 1),
         "gateway_overhead": ("latency_p50_s", "Gateway overhead (fake engine): median latency", "milliseconds", 1000)}


def power_state() -> dict:
    # each value as its own string, because powercfg prints no line break at the end
    lines = ps("\"$(powercfg /getactivescheme)\"; "
               "\"$((Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes').ActiveOverlayAcPowerScheme)\"; "
               "\"$((Get-CimInstance Win32_Battery).BatteryStatus)\"; "
               "\"$((Get-ItemProperty 'HKLM:\\SOFTWARE\\Microsoft\\WindowsUpdate\\UX\\Settings' -ErrorAction SilentlyContinue).PauseUpdatesExpiryTime)\""
               ).splitlines() + ["", "", "", ""]
    return {"power_scheme": lines[0].strip(), "power_mode_ac": OVERLAYS.get(lines[1].strip(), lines[1].strip()),
            "plugged_in": lines[2].strip() == "2", "windows_update_paused_until": lines[3].strip() or None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="tiny dry run (4 requests per level, 1 repeat, short cooldown)")
    ap.add_argument("--redo", action="store_true", help="rerun experiments that already have a results file")
    a = ap.parse_args()
    t_all = time.time()
    raw = Path("results/raw")
    out_dir = raw / "phase3_smoke" if a.smoke else Path("results")
    if a.smoke:
        shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "charts").mkdir(parents=True, exist_ok=True)
    exe = server_exe()
    version = subprocess.run([str(exe), "--version"], check=False, capture_output=True, text=True)
    hardware = collect()
    flag, cpu_csv = raw / "phase3_helper.flag", raw / ("phase3_smoke_cpu.csv" if a.smoke else "phase3_cpu.csv")
    flag.touch()
    winpath = lambda p: subprocess.run(["wslpath", "-w", str(p.resolve())], check=True, capture_output=True,
                                       text=True).stdout.strip()
    cpu_csv.touch()
    helper = subprocess.Popen(["powershell.exe", "-NoProfile", "-Command",
                               HELPER.format(flag=winpath(flag), out=winpath(cpu_csv))])
    summary_path = out_dir / "phase3_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() and not a.redo else {}
    summary.update({"hardware": hardware, "repeats": a.repeats, "smoke": a.smoke, "order": list(ORDER),
                    "baseline_settings": BASE, "workload_split": "dev"})
    summary.setdefault("picks", {})
    cur = dict(BASE)
    with open(raw / "phase3_llama-server.log", "a") as elog, open(raw / "phase3_gateway.log", "a") as glog:
        ctx = SimpleNamespace(exe=exe, raw=raw, elog=elog, glog=glog, cpu_csv=cpu_csv, repeats=1 if a.smoke else a.repeats,
                              cooldown=2 if a.smoke else COOLDOWN_S, idle_tries=1 if a.smoke else IDLE_TRIES)
        try:
            for exp in ORDER:
                path = out_dir / f"phase3_{exp}.json"
                if path.exists() and not a.redo:
                    cur.update(json.loads(path.read_text())["pick"]["settings"])
                    print(f"== {exp}: already saved, using its pick", flush=True)
                    continue
                sp = spec(exp, cur)
                w = workloads.load(sp["workload"], "dev")
                if sp.get("list_times"):
                    w = {**w, "requests": w["requests"] * sp["list_times"]}
                if a.smoke:
                    w = {**w, "requests": w["requests"][:24 if sp.get("list_times") else 4], "warmup": w["warmup"][:1]}
                print(f"== {exp}: {list(sp['configs'])} users {sp['levels']} on {sp['workload']}", flush=True)
                t0 = time.time()
                power = power_state()
                accepted, thrown, notes = run_experiment(sp, w, ctx)
                agg = aggregate(sp, accepted, raw)
                settings, why = decide(exp, sp, agg)
                cur.update(settings)
                pick = {"settings": settings, "rule": sp["rule"], "why": why, "settings_after": dict(cur)}
                print(f"PICK {exp}: {settings} ({why})", *notes, sep="\n  ", flush=True)
                result = {
                    "experiment": exp, "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "hardware": hardware, "power_at_start": power, "power_at_end": power_state(),
                    "engine": {"name": "llama.cpp llama-server (official Linux CPU build, b12977)",
                               "version": (version.stdout + version.stderr).strip()},
                    "workload": {"name": w["name"], "split": w["split"], "sha256": w["sha256"],
                                 "requests_per_level": len(w["requests"]), "warmup": len(w["warmup"])},
                    "levels": sp["levels"], "max_tokens": sp.get("max_tokens", 128),
                    "fresh_engine_per_level": sp["fresh_per_level"], "cooldown_s": ctx.cooldown,
                    "repeats_wanted": ctx.repeats, "repeats_accepted": len(accepted),
                    "design": "paired and interleaved, every config once per repeat, order rotates each repeat",
                    "configs": agg, "pick": pick, "notes": notes,
                    "thrown_out": [{"attempt": r["attempt"], "problems": r["problems"], "events": r["events"],
                                    "idle_check": r["idle_check"]} for r in thrown],
                    "repeats": accepted + thrown, "duration_s": round(time.time() - t0, 1),
                }
                if exp == "gateway_overhead":
                    result["overhead"] = summary["gateway_overhead_ms"] = overhead(agg)
                path.write_text(json.dumps(result, indent=1) + "\n")
                key, title, ylabel, scale = CHART[exp]
                note = (f"{w['name']} DEV, {len(w['requests'])} requests per level, WSL2 on {hardware['cpu_model']}. "
                        f"Median of {len(accepted)} paired repeats, bars min to max.")
                charts.plot_configs({n: c["levels"] for n, c in agg.items()}, key, title, ylabel, scale,
                                    out_dir / "charts" / f"phase3_{exp}.png", note)
                summary["picks"][exp] = {**pick, "thrown_out_repeats": len(thrown), "notes": notes,
                                         "duration_s": result["duration_s"]}
                summary["final_settings"] = dict(cur)
                summary_path.write_text(json.dumps(summary, indent=1) + "\n")
        finally:
            flag.unlink(missing_ok=True)  # the helper exits within one sample
    helper.wait(timeout=60)
    summary["total_duration_s_this_session"] = round(time.time() - t_all, 1)
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print("done in", summary["total_duration_s_this_session"], "s", flush=True)


if __name__ == "__main__":
    main()
