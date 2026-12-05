#!/usr/bin/env python3
"""Plot the unified Phase 7 result JSON for all selected providers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


AXIS_PREFIX = {"k": "scale_k_", "q": "scale_q_", "ntrans": "scale_b_",
               "eps": "core_t2_2d_eps_"}
AXIS_LABEL = {"k": "K (total modes)", "q": "Q (points)",
              "ntrans": "ntrans", "eps": "eps"}
METRIC_LABEL = {"median_ms": "median latency (ms)",
                "gpair_s": "throughput (Gpair/s)"}
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
          "#8c564b", "#17becf"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def _latest_results(path: Path | None) -> Path:
    if path is not None:
        return path
    files = sorted(Path("benchmarks/results").glob("results-*.json"))
    if not files:
        raise SystemExit("no benchmarks/results/results-*.json found")
    return files[-1]


def _latest_runs(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for run in data.get("runs", []):
        provider = run["provider"]
        old = result.get(provider)
        if old is None or run.get("created_utc", "") > old.get("created_utc", ""):
            result[provider] = run
    return result


def _cases_by_provider(runs: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict]]:
    return {provider: {case["case_id"]: case for case in run["cases"]}
            for provider, run in runs.items()}


def _value(case: dict[str, Any], metric: str) -> float | None:
    if case.get("status") != "ok":
        return None
    value = case.get("metrics", {}).get(metric)
    return float(value) if value is not None else None


def _line_plot(outdir: Path, metric: str, axis: str, providers: list[str],
               cases: dict[str, dict[str, dict]], logx: bool, log_y: bool,
               max_ratio: float) -> None:
    prefix = AXIS_PREFIX[axis]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    series: dict[str, list[tuple[float, float]]] = {}
    all_y: list[float] = []
    for provider in providers:
        selected = []
        for cid, case in cases.get(provider, {}).items():
            if not cid.startswith(prefix):
                continue
            w = case["workload"]
            x = w.get(axis if axis != "ntrans" else "ntrans")
            if x is None:
                x = w.get("eps") if axis == "eps" else None
            y = _value(case, metric)
            if x is not None and y is not None:
                selected.append((float(x), y))
                all_y.append(y)
        if selected:
            selected.sort()
            series[provider] = selected
    plotted = False
    baseline = min(all_y) if all_y else None
    for idx, provider in enumerate(providers):
        selected = series.get(provider)
        if not selected:
            continue
        if max_ratio and baseline:
            # Drop individual points that are too far from the fastest
            # provider so slow CPU references cannot flatten GPU curves.
            selected = [(x, y) for x, y in selected
                        if y <= baseline * max_ratio]
        if not selected:
            continue
        x, y = zip(*selected)
        ax.plot(x, y, marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)], label=provider, lw=1.8,
                ms=5)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    if logx:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
        ymin = min(all_y) if all_y else None
        if ymin:
            ax.set_ylim(bottom=max(10.0 ** (math.floor(math.log10(ymin)) - 1),
                                   ymin / 5.0))
    ax.set_xlabel(AXIS_LABEL[axis])
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    ax.set_title(f"{METRIC_LABEL.get(metric, metric)} vs {AXIS_LABEL[axis]}"
                 + (" (log scale)" if log_y else ""))
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    name = f"{metric}_vs_{axis}.png"
    fig.savefig(outdir / name, dpi=170)
    plt.close(fig)


def _bar_plot(outdir: Path, metric: str, providers: list[str],
              cases: dict[str, dict[str, dict]], max_ratio: float,
              bar_log: bool = False) -> None:
    case_ids = sorted({
        cid for provider in providers for cid, case in cases.get(provider, {}).items()
        if case["suite"] == "compare"
    })
    if not case_ids:
        return
    width = 0.8 / max(1, len(providers))
    x = np.arange(len(case_ids))
    fig, ax = plt.subplots(figsize=(max(8, len(case_ids) * 0.7), 4.8))
    # Build the value matrix and drop per-case outliers (for example NumPy
    # direct DFT on GPU cases) without mutating the loaded results.
    matrix: dict[str, list[float | None]] = {}
    for cid in case_ids:
        values = [
            _value(cases.get(provider, {}).get(cid), metric)
            for provider in providers
        ]
        finite = [value for value in values if value is not None]
        if finite and max_ratio:
            fastest = min(finite)
            values = [
                None if value is not None and value > fastest * max_ratio
                else value
                for value in values
            ]
        matrix[cid] = values

    finite_all = [value for vals in matrix.values() for value in vals
                  if value is not None]
    # Log bars are drawn from a positive floor so the GPU values stay visible
    # even when a CPU provider is orders of magnitude slower.
    floor = (10.0 ** (math.floor(math.log10(min(finite_all))) - 1)
             if (bar_log and finite_all) else 0.0)
    if bar_log and finite_all:
        ax.set_yscale("log")

    for idx, provider in enumerate(providers):
        values = [matrix[cid][idx] for cid in case_ids]
        xs = x + (idx - (len(providers) - 1) / 2) * width
        valid = [i for i, value in enumerate(values) if value is not None]
        if not valid:
            continue
        if bar_log:
            heights = [values[i] - floor for i in valid]
            ax.bar([xs[i] for i in valid], heights, width=width,
                   bottom=floor, color=COLORS[idx % len(COLORS)],
                   label=provider)
        else:
            ax.bar([xs[i] for i in valid], [values[i] for i in valid],
                   width=width, color=COLORS[idx % len(COLORS)],
                   label=provider)
    if bar_log and finite_all:
        ax.set_ylim(bottom=floor, top=max(finite_all) * 1.6)
    ax.set_xticks(x)
    ax.set_xticklabels(case_ids, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    ax.set_title(f"compare: {METRIC_LABEL.get(metric, metric)}"
                 + (" (log scale)" if bar_log else ""))
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / f"compare_{metric}.png", dpi=170)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=None,
                        help="result JSON to read (default: latest results-*.json)")
    parser.add_argument("--providers", default=None,
                        help="comma-separated provider filter")
    parser.add_argument("--exclude-providers", default="",
                        help="comma-separated providers to omit")
    parser.add_argument("--max-ratio", type=float, default=0.0,
                        help="drop points above this factor of the fastest "
                             "result; 0 keeps every point (default)")
    parser.add_argument("--metrics", default="median_ms,gpair_s",
                        help="comma-separated metrics to plot")
    parser.add_argument("--outdir", type=Path, default=Path("benchmarks/figures"),
                        help="output directory for generated PNGs")
    parser.add_argument("--no-lines", action="store_true",
                        help="skip scaling line plots")
    parser.add_argument("--no-bars", action="store_true",
                        help="skip compare bar plots")
    parser.add_argument("--bar-log", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="log y axis for compare bars so CPU/GPU values "
                             "stay comparable (default: on)")
    parser.add_argument("--logx", action=argparse.BooleanOptionalAction,
                        default=True, help="logarithmic x axis (default: on)")
    parser.add_argument("--line-log", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="log y axis for scaling line plots so all four "
                             "providers stay visible (default: on)")
    parser.add_argument("--loglog", action="store_true",
                        help="legacy alias of --line-log")
    args = parser.parse_args()

    path = _latest_results(args.results)
    data = json.loads(path.read_text())
    runs = _latest_runs(data)
    all_providers = sorted(runs)
    providers = (sorted(p.strip() for p in args.providers.split(",")
                        if p.strip())
                 if args.providers else all_providers)
    missing = [p for p in providers if p not in runs]
    if missing:
        raise SystemExit(f"providers not found: {', '.join(missing)}")
    excluded = {p.strip() for p in args.exclude_providers.split(",") if p.strip()}
    providers = [p for p in providers if p not in excluded]
    cases = _cases_by_provider(runs)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.no_lines:
        for metric in metrics:
            for axis in ("k", "q", "ntrans", "eps"):
                _line_plot(args.outdir, metric, axis, providers, cases,
                           args.logx, (args.line_log or args.loglog),
                           args.max_ratio)
    if not args.no_bars:
        for metric in metrics:
            _bar_plot(args.outdir, metric, providers, cases, args.max_ratio,
                      args.bar_log)
    print(f"read {path}")
    print(f"providers: {', '.join(providers)}")
    print(f"figures: {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
