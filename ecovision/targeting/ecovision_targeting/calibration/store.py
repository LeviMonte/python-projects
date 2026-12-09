# MIT License -- see LICENSE file.
"""Calibration store: resumable, versioned, atomic, never clobbers silently."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .. import __version__
from ..config import (CALIBRATION_SCHEMA_VERSION, save_calibration_atomic,
                      validate_calibration_dict)


def _git_rev() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip() or None
    except Exception:
        return None


class CalibrationStore:
    """Owns calibration.yaml on behalf of the wizard.

    * Loads whatever exists (partial calibrations are fine mid-wizard).
    * Each completed step is written immediately (resumable).
    * Writing over an existing step requires explicit confirmation.
    * Every write is atomic and stamps timestamp + software version.
    """

    def __init__(self, path: str | Path, assume_yes: bool = False):
        self.path = Path(path)
        self.assume_yes = assume_yes
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            data = yaml.safe_load(self.path.read_text()) or {}
        else:
            data = {}
        data.setdefault("schema_version", CALIBRATION_SCHEMA_VERSION)
        data.setdefault("meta", {})
        data.setdefault("steps", {})
        return data

    def has_step(self, name: str) -> bool:
        return name in self.data["steps"]

    def get_step(self, name: str) -> dict | None:
        return self.data["steps"].get(name)

    def confirm_overwrite(self, name: str) -> bool:
        """Never overwrite a good calibration step without confirmation."""
        if not self.has_step(name):
            return True
        if self.assume_yes:
            return True
        old = self.data["steps"][name]
        stamp = old.get("completed", "unknown time")
        ans = input(f"  step '{name}' already calibrated ({stamp}). "
                    "Overwrite? [y/N] ").strip().lower()
        return ans in ("y", "yes")

    def save_step(self, name: str, values: dict):
        values = dict(values)
        values["completed"] = datetime.now(timezone.utc).isoformat()
        self.data["steps"][name] = values
        meta = self.data["meta"]
        meta.setdefault("created", datetime.now(timezone.utc).isoformat())
        meta["updated"] = datetime.now(timezone.utc).isoformat()
        meta["software_version"] = __version__
        rev = _git_rev()
        if rev:
            meta["git_rev"] = rev
        save_calibration_atomic(self.data, self.path)
        print(f"  saved step '{name}' -> {self.path}")

    def status(self) -> dict[str, str]:
        """Step name -> 'done <timestamp>' | 'MISSING'."""
        names = ["intrinsics", "nozzle_offset", "impact_map", "depth",
                 "latency", "validation"]
        out = {}
        for n in names:
            s = self.get_step(n)
            out[n] = f"done  ({s.get('completed', '?')})" if s else "MISSING"
        return out

    def validation_errors(self) -> list[str]:
        return validate_calibration_dict(self.data)
