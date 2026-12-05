"""Common runner: cases + timing + JSON result merge."""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import cases as case_module
from .inputs import make_inputs
from .oracle import call_reference, relative_error
from .providers import Prepared, Provider
from .results import merge_run, results_path
from .timing import measure


METRIC_KEYS = (
    "cold_ms", "median_ms", "p95_ms", "min_ms", "max_ms", "std_ms",
    "plan_ms", "setpts_ms", "execute_ms", "gpair_s", "rel_err", "checked",
    "memory_mb",
)


def _workload(case: case_module.Case) -> dict[str, Any]:
    return {
        "type": case.nufft_type,
        "dim": case.dim,
        "dtype": case.dtype,
        "n_modes": list(case.n_modes) or None,
        "n_target": case.n_target or None,
        "k": case.k,
        "q": case.n_points,
        "ntrans": case.ntrans,
        "eps": case.eps,
        "points": case.points,
    }


def _row(case: case_module.Case, status: str, metrics: dict[str, Any] | None = None,
         *, skip_reason: str | None = None, error: str | None = None,
         notes: str = "") -> dict[str, Any]:
    values = {key: None for key in METRIC_KEYS}
    if metrics:
        values.update(metrics)
    return {
        "case_id": case.case_id,
        "suite": case.suite,
        "workload": _workload(case),
        "status": status,
        "metrics": values,
        "skip_reason": skip_reason,
        "error": error,
        "notes": notes,
    }


def _timed(prepared: Prepared, case: case_module.Case, args) -> dict[str, Any]:
    # Cold timing includes the first call after clearing provider state.
    cold_ms = None
    if prepared.cold:
        if prepared.reset is not None:
            prepared.reset()
        started = time.perf_counter()
        prepared.fn()
        prepared.sync()
        cold_ms = (time.perf_counter() - started) * 1e3
    stats = measure(prepared.fn, prepared.sync, args.warmup, args.batches,
                    args.reps)
    gpair = case.pair_ops / (stats["median_ms"] * 1e-3) / 1e9
    return {
        "cold_ms": cold_ms,
        "median_ms": stats["median_ms"],
        "p95_ms": stats["p95_ms"],
        "min_ms": stats["min_ms"],
        "max_ms": stats["max_ms"],
        "std_ms": stats["std_ms"],
        "gpair_s": gpair,
        "checked": False,
    }


def run_provider(provider: Provider, default_max_ops: int = 0) -> int:
    parser = argparse.ArgumentParser(
        description=f"{provider.name} Phase 7 benchmark runner"
    )
    parser.add_argument("--suite", default="compare",
                        choices=tuple(case_module.SUITES),
                        help="case suite to run (default: compare)")
    parser.add_argument("--case", action="append", default=[],
                        help="case id to run; may be repeated")
    parser.add_argument("--reps", type=int, default=5,
                        help="timed calls per batch")
    parser.add_argument("--batches", type=int, default=3,
                        help="number of timed batches")
    parser.add_argument("--warmup", type=int, default=2,
                        help="warmup calls before timing")
    parser.add_argument("--seed", type=int, default=123,
                        help="RNG seed for source and point generation")
    parser.add_argument("--max-ops", type=int, default=default_max_ops,
                        help="mark cases skipped above K*Q*ntrans; 0 disables")
    parser.add_argument("--max-check-ops", type=int, default=20_000_000,
                        help="skip direct-DFT correctness above this size")
    parser.add_argument("--results-dir", type=Path,
                        default=Path("benchmarks/results"),
                        help="directory for date-stamped result JSON")
    parser.add_argument("--results-file", type=Path, default=None,
                        help="explicit result JSON path (overrides --results-dir)")
    parser.add_argument("--run-id", default=None,
                        help="unique run id; rerunning the same id replaces it")
    parser.add_argument("--device", type=int, default=None,
                        help="accepted for compatibility; set by the GPU runner")
    parser.add_argument("--list-cases", action="store_true",
                        help="list selected cases and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the selected count and exit")
    args = parser.parse_args()

    selected = case_module.select_cases(args.suite, args.case)
    if args.list_cases:
        for case in selected:
            print(f"{case.case_id:34s} {case.suite:8s} "
                  f"t{case.nufft_type} {case.dim}D {case.dtype} "
                  f"K={case.k} Q={case.n_points} B={case.ntrans}")
        return 0
    if args.dry_run:
        print(f"{provider.name}: {len(selected)} cases, suite={args.suite}")
        return 0

    path = args.results_file or results_path(args.results_dir)
    run_id = args.run_id or (
        provider.name + "-" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    rows = []
    print(f"provider={provider.name} suite={args.suite} cases={len(selected)}")
    for case in selected:
        if not provider.supports(case):
            rows.append(_row(case, "unsupported",
                             skip_reason=f"{provider.name} does not support "
                                         f"{case.dtype}"))
            print(f"{case.case_id:34s} unsupported")
            continue
        if args.max_ops and case.pair_ops > args.max_ops:
            rows.append(_row(case, "skipped",
                             skip_reason=f"K*Q*ntrans={case.pair_ops} > "
                                         f"{args.max_ops}"))
            print(f"{case.case_id:34s} skipped (ops={case.pair_ops})")
            continue
        inputs = make_inputs(case, seed=args.seed)
        try:
            prepared = provider.prepare(case, inputs)
            checked = False
            rel_err = None
            if provider.name == "numpy-cpu":
                checked = True
                rel_err = 0.0
            elif case.pair_ops <= args.max_check_ops:
                ref = call_reference(case, inputs)
                got = prepared.to_numpy(prepared.fn())
                rel_err = relative_error(got, ref)
                tol = (max(1e-10, case.eps * 20.0) if case.dtype == "double"
                       else max(5e-5, case.eps * 20.0))
                checked = rel_err <= tol
                if not checked:
                    rows.append(_row(case, "failed",
                                     {"rel_err": rel_err, "checked": False},
                                     error=f"correctness error {rel_err:.3e} "
                                           f"> {tol:.3e}"))
                    print(f"{case.case_id:34s} FAILED err={rel_err:.2e}")
                    continue
            metrics = _timed(prepared, case, args)
            metrics["rel_err"] = rel_err
            metrics["checked"] = checked
            rows.append(_row(case, "ok", metrics))
            print(f"{case.case_id:34s} {metrics['median_ms']:9.4f} ms  "
                  f"{metrics['gpair_s']:10.2f} Gpair/s"
                  + (f"  err={rel_err:.1e}" if rel_err is not None else ""))
        except Exception as exc:  # keep the rest of the matrix running
            rows.append(_row(case, "failed", error=f"{type(exc).__name__}: {exc}"))
            print(f"{case.case_id:34s} FAILED {type(exc).__name__}: {exc}")

    run = {
        "run_id": run_id,
        "provider": provider.name,
        "platform": provider.platform,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": provider.environment(),
        "settings": {
            "suite": args.suite,
            "reps": args.reps,
            "batches": args.batches,
            "warmup": args.warmup,
            "seed": args.seed,
            "max_ops": args.max_ops,
            "max_check_ops": args.max_check_ops,
        },
        "cases": rows,
    }
    merge_run(path, run)
    print(f"results: {path}")
    return 0
