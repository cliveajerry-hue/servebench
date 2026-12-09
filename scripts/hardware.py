"""Record laptop hardware (Windows host plus the WSL2 engine side) to results/hardware.json.

Works from Windows or from inside WSL2 (uses WSL interop for powershell.exe and wsl.exe).
Run: python -m scripts.hardware
"""
import json
import platform
import subprocess
from pathlib import Path

DISTRO = "Ubuntu"
IN_WSL = platform.system() == "Linux"
# reads the engine side, the same command whether we are inside WSL2 or on Windows
WSL_PROBE = ". /etc/os-release; echo $VERSION_ID; uname -r; nproc; awk '/MemTotal/ {print $2}' /proc/meminfo"


def ps(cmd: str) -> str:
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], check=False, capture_output=True, text=True)
    return out.stdout.strip()


def wsl_side() -> dict:
    cmd = ["sh", "-c", WSL_PROBE] if IN_WSL else ["wsl.exe", "-d", DISTRO, "--", "sh", "-c", WSL_PROBE]
    try:
        lines = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=60).stdout.split()
        version, kernel, vcpus, mem_kb = lines[:4]
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return {"installed": False}
    return {
        "installed": True,
        "distro": f"{DISTRO} {version}",
        "kernel": kernel,
        "vcpus": int(vcpus),
        "ram_gb": round(int(mem_kb) / 1024**2, 1),
    }


def collect() -> dict:
    cpu = json.loads(ps("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"))
    ram = int(ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"))
    # BatteryStatus 2 means on AC power
    battery = ps("(Get-CimInstance Win32_Battery).BatteryStatus")
    wsl = wsl_side()
    return {
        "cpu_model": cpu["Name"].strip(),
        "physical_cores": cpu["NumberOfCores"],
        "logical_threads": cpu["NumberOfLogicalProcessors"],
        "cpu_max_mhz_reported": cpu["MaxClockSpeed"],
        "ram_gb": round(ram / 1024**3, 1),
        "os": ps("(Get-CimInstance Win32_OperatingSystem).Caption"),
        "os_version": ps("(Get-CimInstance Win32_OperatingSystem).Version"),
        "os_display_version": ps("(Get-ItemProperty 'HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion').DisplayVersion"),
        "power_plugged_in": battery == "2" if battery else None,
        "wsl2": wsl,
        "engine_env": f"WSL2 {wsl['distro']}" if wsl["installed"] else "Windows",
        "python": platform.python_version(),
    }


if __name__ == "__main__":
    info = collect()
    assert info["cpu_model"] and info["ram_gb"] > 0, "hardware probe returned nothing"
    Path("results/hardware.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
