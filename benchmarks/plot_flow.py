#!/usr/bin/env python3
"""Render a five-provider pipeline flowchart from profile fragments.

Reads ``benchmarks/results/profile_<provider>_<case>.json`` (written by
``profile_case.py``) and draws one vertical flow per provider, in the style of
the warpDESC pipeline figures: rounded pastel boxes coloured by role, connected
top-to-bottom with arrowed elbow connectors, fanning out from a shared input
box and back into a shared output box.

Each box shows the measured stage time (median of 9 calls), and the box height
is proportional to ``log10(1 + ms)`` so a 0.05 ms GPU kernel and an 868 ms
direct-DFT sum are both visible on one figure.  Colours:

* setup    (grey, hatched)  - one-time makeplan / XLA JIT compile
* dispatch (blue)           - host launch / Python / setpts / enqueue
* compute  (green)          - the transform kernel (NUFFT or direct DFT)
* datamove (orange)         - phase-buffer build / result fetch

Usage::

    python benchmarks/plot_flow.py --case cmp_t2_2d_4k
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

# role -> (fill, border)
ROLE = {
    "setup":    ("#e9ecef", "#6c757d"),
    "dispatch": ("#d9e6f5", "#2f5f9e"),
    "compute":  ("#d6ecd8", "#2f8f4f"),
    "datamove": ("#fbe7d4", "#c9772e"),
}
LEGEND = {
    "setup":    "one-time setup (plan build / JIT compile)",
    "dispatch": "host dispatch / launch / setpts",
    "compute":  "transform compute (NUFFT or direct-DFT kernel)",
    "datamove": "data prep / result fetch",
}
ORDER = ["warp-gpu", "jax-gpu", "warp-cpu", "jax-cpu", "numpy-cpu"]

TC = "#1f2d3d"   # box text
NC = "#5b6675"   # note text
ARROW = "#5a6472"

SHORT = {
    "host dispatch + setpts + enqueue": "host dispatch",
    "XLA host dispatch": "XLA dispatch",
    "GPU NUFFT kernel": "GPU NUFFT",
    "result fetch": "fetch",
    "XLA dispatch + CPU NUFFT": "CPU NUFFT",
    "host dispatch + CPU NUFFT": "CPU NUFFT",
    "build phase buffer": "phase buffer",
    "direct DFT  exp + sum": "direct DFT",
    "setup (one-time)": "setup",
}
NOTE = {
    "host dispatch + setpts + enqueue": "cached plan · setpts",
    "XLA host dispatch": "launch overhead",
    "GPU NUFFT kernel": "",
    "result fetch": "device → host",
    "XLA dispatch + CPU NUFFT": "synchronous CPU",
    "host dispatch + CPU NUFFT": "1 thread",
    "build phase buffer": "Kx·Ky·Q floats",
    "direct DFT  exp + sum": "O(K·Q) = 16.8M MACs",
}


def _h(ms: float) -> float:
    return 0.62 + 0.52 * math.log10(1.0 + max(ms, 1e-4))


def _ms(ms: float) -> str:
    if ms >= 100:
        return f"{ms:.0f} ms"
    if ms >= 1:
        return f"{ms:.2f} ms"
    if ms >= 0.01:
        return f"{ms:.3f} ms"
    return f"{ms:.4f} ms"


def _setup_name(label: str) -> str:
    if "makeplan" in label:
        return "makeplan"
    if "JIT" in label:
        return "JIT compile"
    return "setup"


def _rect(ax, cx, top, w, h, role):
    fill, border = ROLE[role]
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, top), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fill, edgecolor=border, linewidth=1.7,
        hatch="///" if role == "setup" else None, zorder=3))


def draw_box(ax, cx, top, w, h, role, name, ms, note):
    _rect(ax, cx, top, w, h, role)
    cy = top + h / 2
    if note:
        ax.text(cx, cy - 0.17, name, ha="center", va="center", fontsize=9.5,
                color=TC, fontweight="bold", zorder=4)
        ax.text(cx, cy + 0.03, _ms(ms), ha="center", va="center", fontsize=12,
                color=TC, fontweight="bold", zorder=4)
        ax.text(cx, cy + 0.24, note, ha="center", va="center", fontsize=7.2,
                color=NC, style="italic", zorder=4)
    else:
        ax.text(cx, cy - 0.10, name, ha="center", va="center", fontsize=9.5,
                color=TC, fontweight="bold", zorder=4)
        ax.text(cx, cy + 0.12, _ms(ms), ha="center", va="center", fontsize=12,
                color=TC, fontweight="bold", zorder=4)


def draw_label_box(ax, cx, top, w, h, role, title, note):
    _rect(ax, cx, top, w, h, role)
    cy = top + h / 2
    ax.text(cx, cy - 0.14, title, ha="center", va="center", fontsize=10,
            color=TC, fontweight="bold", zorder=4)
    ax.text(cx, cy + 0.14, note, ha="center", va="center", fontsize=8,
            color=NC, zorder=4)


def down_arrow(ax, x, y0, y1):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.4,
                                shrinkA=0, shrinkB=0), zorder=2)


def main() -> int:
    parser = argparse.ArgumentParser(description="pipeline flowchart")
    parser.add_argument("--case", default="cmp_t2_2d_4k")
    parser.add_argument("--providers", default=",".join(ORDER),
                        help="comma-separated provider columns, in ORDER")
    parser.add_argument("--profile-dir", type=Path,
                        default=Path("benchmarks/results"))
    parser.add_argument("--outdir", type=Path, default=Path("benchmarks/figures"))
    args = parser.parse_args()

    selected = [p for p in ORDER if p in set(args.providers.split(","))]
    unknown = set(args.providers.split(",")) - set(ORDER)
    if unknown:
        raise SystemExit(f"unknown provider(s): {', '.join(sorted(unknown))}")

    case_file = args.profile_dir / f"profile_{args.case}.json"
    if not case_file.exists():
        raise SystemExit(
            f"missing {case_file}; run profile_case.py once per provider for "
            f"--case {args.case}")
    case_data = json.loads(case_file.read_text())
    data = case_data["providers"]
    missing = [p for p in selected if p not in data]
    if missing:
        raise SystemExit(f"providers not in {case_file.name}: "
                         f"{', '.join(missing)}")

    n = len(selected)
    cw = 1.8
    xs = [(i + 0.5) * 10.0 / n for i in range(n)]
    cx_center = 5.0
    AG = 0.55           # arrow gap between boxes
    top_y, top_h = 0.55, 1.0
    bus_y = 1.5
    first_top = 2.5

    # compute each column's boxes and bottom
    cols = {}
    for i, p in enumerate(selected):
        r = data[p]
        boxes = []
        if r["setup_ms"] > 0:
            boxes.append(("setup", _setup_name(r["setup_label"]),
                          r["setup_ms"], "one-time, cached"))
        for s in r["stages"]:
            boxes.append((s["color"], SHORT.get(s["label"], s["label"]),
                          s["ms"], NOTE.get(s["label"], s.get("note", ""))))
        cursor = first_top
        tops = []
        for role, name, ms, note in boxes:
            h = _h(ms)
            tops.append((cursor, h, role, name, ms, note))
            cursor += h + AG
        cols[p] = {"x": xs[i], "tops": tops, "bottom": cursor - AG,
                   "total": r["total_ms"], "setup": r["setup_ms"]}

    max_bottom = max(c["bottom"] for c in cols.values())
    bus2_y = max_bottom + 0.5
    bot_y, bot_h = bus2_y + 0.4, 1.0

    fig, ax = plt.subplots(figsize=(11.6, 11.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(bot_y + bot_h + 0.5, -0.7)
    ax.axis("off")

    # shared input box
    wl = case_data["workload"]
    draw_label_box(ax, cx_center, top_y, 3.8, top_h, "dispatch",
                   "shared input (seed 123)",
                   f"source c[k]  K={wl['k']} · points  Q={wl['q']}")

    # fan-out bus
    ax.plot([cx_center, cx_center], [top_y + top_h, bus_y],
            color=ARROW, lw=1.4, zorder=2)
    ax.plot([xs[0], xs[-1]], [bus_y, bus_y], color=ARROW, lw=1.4, zorder=2)
    for c in cols.values():
        ax.plot([c["x"], c["x"]], [bus_y, c["tops"][0][0]],
                color=ARROW, lw=1.4, zorder=2)
        down_arrow(ax, c["x"], bus_y, c["tops"][0][0])

    # columns: provider header + boxes + arrows
    baseline = max(selected, key=lambda p: cols[p]["total"])
    base_total = cols[baseline]["total"]
    for p in selected:
        c = cols[p]
        x = c["x"]
        head = f"{p}\nper-call {_ms(c['total'])}"
        if p != baseline:
            head += f"\n{base_total / c['total']:.0f}\u00d7 vs {baseline}"
        else:
            head += "\nbaseline"
        ax.text(x, 1.95, head, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=TC, linespacing=1.2, zorder=4)
        for j, (top, h, role, name, ms, note) in enumerate(c["tops"]):
            draw_box(ax, x, top, cw, h, role, name, ms, note)
            if j < len(c["tops"]) - 1:
                down_arrow(ax, x, top + h, c["tops"][j + 1][0])

    # fan-in bus
    for c in cols.values():
        ax.plot([c["x"], c["x"]], [c["bottom"], bus2_y], color=ARROW, lw=1.4, zorder=2)
    ax.plot([xs[0], xs[-1]], [bus2_y, bus2_y], color=ARROW, lw=1.4, zorder=2)
    ax.plot([cx_center, cx_center], [bus2_y, bot_y], color=ARROW, lw=1.4, zorder=2)
    down_arrow(ax, cx_center, bus2_y, bot_y)

    # shared output box
    draw_label_box(ax, cx_center, bot_y, 3.8, bot_h, "compute",
                   "shared output", "NUFFT result at Q target points")

    # legend (below the output box)
    handles = [Patch(facecolor=ROLE[k][0], edgecolor=ROLE[k][1],
                     hatch="///" if k == "setup" else None, label=LEGEND[k])
               for k in ["setup", "dispatch", "compute", "datamove"]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.015),
              ncol=2, fontsize=8.5, frameon=False)

    w = case_data["workload"]
    title = ("Pipeline & per-stage time\n"
             f"{args.case}  (type-{w['type']} {w['dim']}D, K={w['k']}, Q={w['q']}, "
             f"{case_data['n_pair_ops']:,} pairs)")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12, linespacing=1.35)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"flow_{args.case}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"figure: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
