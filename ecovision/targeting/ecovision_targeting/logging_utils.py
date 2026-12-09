# MIT License -- see LICENSE file.
"""Structured mission logging: JSONL (everything) + CSV (spray events).

Matches the project's existing flight-log spirit (GPS / hover / spray events
to CSV). Every detection, computed offset, depth estimate, command, and fire
is logged BEFORE it is acted on, so bench-mode logs are a full preview of
what live mode would do.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path


class MissionLog:
    def __init__(self, log_dir: str | Path, run_name: str | None = None,
                 echo: bool = False):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = run_name or f"run_{stamp}"
        d = Path(log_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = d / f"{name}.jsonl"
        self.csv_path = d / f"{name}_events.csv"
        self._jsonl = open(self.jsonl_path, "a", buffering=1)
        self._csvf = open(self.csv_path, "a", newline="", buffering=1)
        self._csv = csv.writer(self._csvf)
        if self._csvf.tell() == 0:
            self._csv.writerow(["utc", "monotonic", "event", "detail"])
        self.echo = echo

    def event(self, kind: str, **fields):
        rec = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "t": time.monotonic(),
            "event": kind,
            **fields,
        }
        self._jsonl.write(json.dumps(rec) + "\n")
        self._csv.writerow([rec["utc"], f"{rec['t']:.3f}", kind,
                            json.dumps(fields)])
        if self.echo:
            print(f"[{kind}] " + " ".join(f"{k}={v}" for k, v in fields.items()))

    def close(self):
        self._jsonl.close()
        self._csvf.close()


class NullLog:
    """Log sink for tests."""

    def __init__(self):
        self.records: list[tuple[str, dict]] = []

    def event(self, kind: str, **fields):
        self.records.append((kind, fields))

    def close(self):
        pass
