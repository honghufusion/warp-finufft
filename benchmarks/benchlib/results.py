"""One date-stamped JSON result store with atomic merge."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def results_path(results_dir: Path, date: str | None = None) -> Path:
    day = date or datetime.now(timezone.utc).date().isoformat()
    return results_dir / f"results-{day}.json"


def _empty(date: str) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "date": date, "runs": []}


def load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _empty(path.stem.removeprefix("results-"))
    data = json.loads(path.read_text())
    if data.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"unsupported result schema: {data.get('schema_version')}")
    return data


def merge_run(path: Path, run: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = load(path)
        runs = data.setdefault("runs", [])
        replacement = None
        for idx, old in enumerate(runs):
            if old.get("run_id") == run.get("run_id"):
                replacement = idx
                break
        if replacement is None:
            runs.append(run)
        else:
            runs[replacement] = run
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                   dir=path.parent)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, path)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
        fcntl.flock(lock, fcntl.LOCK_UN)
    return data
