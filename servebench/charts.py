"""Charts for a load test result: latency, TTFT and output tokens per second vs users.

Each point is the median across repeats. The bar shows min to max across repeats.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
PALETTE = (BLUE, ORANGE, "#2a9d55", "#8a55c8")


def _axes(title: str, ylabel: str, users: list[int] | None = None, xlabel: str = "concurrent users"):
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    if users:
        ax.set_xscale("log", base=2)
        ax.set_xticks(users, [str(u) for u in users])
        ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)
    return fig, ax


def _series(ax, levels: list[dict], key: str, color: str, label: str, scale: float, direct_label: bool) -> None:
    users = [lv["users"] for lv in levels]
    st = [lv["across_repeats"][key] for lv in levels]
    med = [s["median"] * scale for s in st]
    err = [[(s["median"] - s["min"]) * scale for s in st], [(s["max"] - s["median"]) * scale for s in st]]
    ax.errorbar(users, med, yerr=err, color=color, linewidth=2, marker="o", markersize=6, capsize=3,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    if direct_label:
        ax.annotate(label, (users[-1], med[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9)


def plot_configs(configs: dict[str, list[dict]], key: str, title: str, ylabel: str, scale: float,
                 path: str | Path, note: str) -> Path:
    """One line per config (levels as in a load test result), median with min to max bars. Returns the path."""
    users = sorted({lv["users"] for levels in configs.values() for lv in levels})
    fig, ax = _axes(title, ylabel, users)
    n = len(configs)
    for i, (name, levels) in enumerate(configs.items()):
        nudge = 1.06 ** (i - (n - 1) / 2)  # side by side so the bars do not hide each other
        _series(ax, [{**lv, "users": lv["users"] * nudge} for lv in levels], key, PALETTE[i % len(PALETTE)],
                name, scale, direct_label=False)
    ax.legend(frameon=False, loc="best", labelcolor=INK)
    ax.set_ylim(bottom=0)
    ax.set_xlim(users[0] / 1.4, users[-1] * 1.4)
    fig.text(0.01, 0.01, note, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return Path(path)


def plot(result: dict, outdir: str | Path, prefix: str, note: str) -> list[Path]:
    """Write three PNGs and return their paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    levels = result["levels"]
    users = [lv["users"] for lv in levels]
    specs = [
        ("latency", "Request latency vs users", "seconds", [("latency_p50_s", BLUE, "p50"), ("latency_p95_s", ORANGE, "p95")], 1),
        ("ttft", "Time to first token vs users", "milliseconds", [("ttft_p50_s", BLUE, "p50"), ("ttft_p95_s", ORANGE, "p95")], 1000),
        ("throughput", "Output tokens per second vs users", "tokens / s", [("output_tok_per_s", BLUE, "output tok/s")], 1),
    ]
    paths = []
    for name, title, ylabel, series, scale in specs:
        fig, ax = _axes(title, ylabel, users)
        for key, color, label in series:
            _series(ax, levels, key, color, label, scale, direct_label=len(series) > 1)
        if len(series) > 1:
            ax.legend(frameon=False, loc="upper left", labelcolor=INK)
        ax.set_ylim(bottom=0)
        ax.set_xlim(users[0] / 1.3, users[-1] * 1.6)
        fig.text(0.01, 0.01, note, fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        path = outdir / f"{prefix}_{name}.png"
        fig.savefig(path, facecolor="white")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_speed_quality(points: dict[str, dict], path: str | Path, note: str,
                       ylabel: str = "AG News DEV accuracy (%)") -> Path:
    """One point per model: accuracy with its 95% interval (vertical bar) vs output tok/s with min to max across
    repeats (horizontal bar). Each point is a dict with tok, tok_min, tok_max, acc, acc_lo, acc_hi. Returns the path."""
    fig, ax = _axes("Speed vs quality per model", ylabel, xlabel="output tokens / s at 4 users")
    for i, (name, p) in enumerate(points.items()):
        ax.errorbar(p["tok"], p["acc"] * 100, xerr=[[p["tok"] - p["tok_min"]], [p["tok_max"] - p["tok"]]],
                    yerr=[[(p["acc"] - p["acc_lo"]) * 100], [(p["acc_hi"] - p["acc"]) * 100]], fmt="o",
                    color=PALETTE[i % len(PALETTE)], markersize=7, capsize=3, markeredgecolor="white",
                    markeredgewidth=1.5)
        ax.annotate(name, (p["tok"], p["acc"] * 100), xytext=(8, 4), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(0, max(p["tok_max"] for p in points.values()) * 1.25)
    fig.text(0.01, 0.01, note, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return Path(path)
