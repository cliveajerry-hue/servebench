"""Phase 2 baseline: 0.5B Q4_K_M, 1 slot, no prompt cache, no response cache, DEV workload a_short.

1. Check the laptop is idle (Windows CPU plus WSL load), stop if not.
2. Start llama-server and the gateway with the exact settings below.
3. Check that prompt caching is really off (same prompt twice, engine reports cache_n 0).
4. Load test through the gateway at 1, 2, 4, 8 users, 3 repeats.
5. Gateway overhead: 1 user, straight to llama-server vs through the gateway, 3 alternating pairs.
6. Save results/phase2_baseline.json and charts in results/charts/.

Run inside WSL2 from the repo on /mnt/c:
    ~/servebench-venv/bin/python -m scripts.phase2_baseline
"""
import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from scripts.hardware import collect, ps
from scripts.smoke import MODELS_DIR, server_exe, wait_ready
from servebench import charts, loadtest, workloads

MODEL = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
ENGINE_PORT, GATEWAY_PORT = 8089, 8000
ENGINE, GATEWAY = f"http://127.0.0.1:{ENGINE_PORT}", f"http://127.0.0.1:{GATEWAY_PORT}"
SERVER_ARGS = ["-m", str(MODELS_DIR / MODEL), "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
               "-np", "1", "-t", "8", "-c", "4096", "--cont-batching", "--no-cache-prompt", "--cache-ram", "0"]
GATEWAY_ENV = {"ENGINE_URL": ENGINE, "MAX_CONCURRENCY": "1", "MAX_QUEUE": "32", "CACHE_ENABLED": "false",
               "REQUEST_TIMEOUT_S": "300", "LOG_PATH": "results/raw/phase2_gateway_requests.jsonl"}
LEVELS, REPEATS, OVERHEAD_PAIRS = [1, 2, 4, 8], 3, 3
MAX_IDLE_CPU_PCT = 15.0
# asks Windows to stay awake (no Modern Standby, display on) while the flag file exists, 2 hours at most.
# No power settings change. Run 1 on Dec 9 was slowed by standby and an update install.
KEEP_AWAKE = ("Add-Type -Name P -Namespace W -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern "
              "uint SetThreadExecutionState(uint f);'; [void][W.P]::SetThreadExecutionState([uint32]2147483651); "
              "$end = (Get-Date).AddHours(2); while ((Test-Path '{flag}') -and (Get-Date) -lt $end) {{ Start-Sleep 5 }}")


def idle_check() -> dict:
    """Windows total CPU over 5 seconds, the busiest Windows processes and the WSL load average."""
    samples = ps("(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 -MaxSamples 5)"
                 ".CounterSamples.CookedValue")
    cpu = [float(x) for x in samples.split()]
    top = ps("(Get-Counter '\\Process(*)\\% Processor Time' -SampleInterval 2 -MaxSamples 1 -ErrorAction SilentlyContinue)"
             ".CounterSamples | Where-Object { $_.InstanceName -notin '_total','idle' } | Sort-Object CookedValue "
             "-Descending | Select-Object -First 5 | ForEach-Object { '{0}={1:N0}' -f $_.InstanceName,$_.CookedValue }")
    return {"windows_cpu_pct_mean": round(statistics.mean(cpu), 1), "windows_top_processes_pct_of_one_core": top.split(),
            "wsl_loadavg": Path("/proc/loadavg").read_text().split()[:3], "max_allowed_cpu_pct": MAX_IDLE_CPU_PCT}


def system_events(seconds: float) -> list[str]:
    """Modern Standby enter/exit and Windows Update installs in the last `seconds`, from the Windows System log."""
    cmd = (f"Get-WinEvent -FilterHashtable @{{LogName='System'; StartTime=(Get-Date).AddSeconds(-{int(seconds) + 60})}} "
           "-ErrorAction SilentlyContinue | Where-Object { ($_.ProviderName -eq 'Microsoft-Windows-Kernel-Power' -and "
           "$_.Id -in 506,507) -or ($_.ProviderName -eq 'Microsoft-Windows-WindowsUpdateClient' -and $_.Id -in 19,20,43) } "
           "| ForEach-Object { '{0:s} {1}' -f $_.TimeCreated, ($_.Message -split \"`n\")[0].Trim() }")
    return [line for line in ps(cmd).splitlines() if line.strip()]


def prompt_cache_check() -> dict:
    """Send one prompt twice with cache_prompt false. With caching off the engine reuses nothing."""
    w = workloads.load("a_short")
    body = {**loadtest.request_body(w, w["warmup"][0], 16, cache_prompt=False), "stream": False}
    body.pop("stream_options")
    runs = [httpx.post(ENGINE + loadtest.CHAT, json=body, timeout=120).json()["timings"] for _ in range(2)]
    out = {"cache_n": [t["cache_n"] for t in runs], "prompt_n": [t["prompt_n"] for t in runs]}
    assert out["cache_n"] == [0, 0] and out["prompt_n"][0] == out["prompt_n"][1], f"prompt cache not off: {out}"
    return out


def overhead(w: dict) -> dict:
    """Alternate direct and gateway runs at 1 user so slow drift hits both paths equally."""
    runs = {"direct": [], "gateway": []}
    for _ in range(OVERHEAD_PAIRS):
        for path, url in (("direct", ENGINE), ("gateway", GATEWAY)):
            print(f"overhead: {path}", flush=True)
            res = asyncio.run(loadtest.run(url, w, [1], repeats=1))
            runs[path].append({**res["levels"][0]["per_repeat"][0], "requests": res["requests"]})
    med = {p: {k: statistics.median(r[k] for r in rs) for k in ("ttft_p50_s", "latency_p50_s", "output_tok_per_s")}
           for p, rs in runs.items()}
    diff = {f"{k[:-2]}_ms": round((med["gateway"][k] - med["direct"][k]) * 1000, 2) for k in ("ttft_p50_s", "latency_p50_s")}
    return {"users": 1, "pairs": OVERHEAD_PAIRS, "median_of_runs": med, "gateway_minus_direct": diff,
            "runs": {p: [{k: v for k, v in r.items() if k != "requests"} for r in rs] for p, rs in runs.items()},
            "requests": {p: [x for r in rs for x in r["requests"]] for p, rs in runs.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="run even if the laptop is not idle")
    force = ap.parse_args().force
    t0 = time.perf_counter()
    idle = idle_check()
    print("idle check:", json.dumps(idle), flush=True)
    if idle["windows_cpu_pct_mean"] > MAX_IDLE_CPU_PCT and not force:
        sys.exit(f"laptop is busy ({idle['windows_cpu_pct_mean']}% CPU), close heavy apps and rerun")

    exe = server_exe()
    version = subprocess.run([str(exe), "--version"], check=False, capture_output=True, text=True)
    w = workloads.load("a_short", "dev")
    raw = Path("results/raw")
    raw.mkdir(parents=True, exist_ok=True)
    flag = raw / "keep_awake.flag"
    flag.touch()
    win_flag = subprocess.run(["wslpath", "-w", str(flag.resolve())], check=True, capture_output=True, text=True).stdout.strip()
    awake = subprocess.Popen(["powershell.exe", "-NoProfile", "-Command", KEEP_AWAKE.format(flag=win_flag)])
    with open(raw / "phase2_llama-server.log", "w") as elog, open(raw / "phase2_gateway.log", "w") as glog:
        engine = subprocess.Popen([str(exe), *SERVER_ARGS], stdout=elog, stderr=subprocess.STDOUT)
        gateway = None
        try:
            wait_ready(engine, url=ENGINE)
            gateway = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "servebench.gateway:create_app", "--factory", "--host", "127.0.0.1",
                 "--port", str(GATEWAY_PORT), "--log-level", "warning"],
                env={**os.environ, **GATEWAY_ENV}, stdout=glog, stderr=subprocess.STDOUT)
            wait_ready(gateway, url=GATEWAY)
            cache_check = prompt_cache_check()
            print("prompt cache check:", cache_check, flush=True)
            t_base = time.perf_counter()
            base = asyncio.run(loadtest.run(GATEWAY, w, LEVELS, REPEATS))
            base_s = time.perf_counter() - t_base
            t_over = time.perf_counter()
            over = overhead(w)
            over_s = time.perf_counter() - t_over
        finally:
            flag.unlink(missing_ok=True)  # the keep-awake helper exits within 5 s
            for proc in (gateway, engine):
                if proc is not None:
                    proc.terminate()
                    proc.wait(timeout=30)
    awake.wait(timeout=30)
    events = system_events(time.perf_counter() - t0)
    if events:
        print("WARNING: standby or Windows Update events during the run, numbers may be disturbed:", *events, sep="\n  ")

    cache_n = [r["cache_n"] for r in base["requests"] + over["requests"]["direct"] + over["requests"]["gateway"]]
    out = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "hardware": collect(),
        "idle_check": idle,
        "system_events_during_run": events,
        "engine": {"name": "llama.cpp llama-server (official Linux CPU build, b12977)", "exe": exe.as_posix(),
                   "version": (version.stdout + version.stderr).strip(), "model": MODEL, "server_args": SERVER_ARGS},
        "gateway": {"settings": GATEWAY_ENV, "url": GATEWAY},
        "load_generator": "servebench.loadtest in the same WSL2 VM as the engine (shares the CPU)",
        "prompt_cache_check": {**cache_check, "max_cache_n_in_all_runs": max(c or 0 for c in cache_n)},
        "workload": base["workload"],
        "baseline": base,
        "gateway_overhead": over,
        "durations_s": {"baseline": round(base_s, 1), "overhead": round(over_s, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    Path("results/phase2_baseline.json").write_text(json.dumps(out, indent=1) + "\n")
    note = (f"{MODEL}, llama-server b12977, 1 slot, 8 threads, WSL2 on {out['hardware']['cpu_model']}\n"
            "DEV workload a_short. Points are the median of 3 repeats, bars show min to max.")
    for p in charts.plot(base, "results/charts", "phase2_baseline", note):
        print("chart:", p)
    print("durations:", out["durations_s"], "overhead:", over["gateway_minus_direct"])


if __name__ == "__main__":
    main()
