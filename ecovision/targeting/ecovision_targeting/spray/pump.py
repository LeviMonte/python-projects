from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path


class PumpController:
    def __init__(self,
                 spray_duration_s: float,
                 cooldown_s: float,
                 max_sprays: int,
                 dry_fire: bool = True,
                 log=None):
        self.spray_duration_s = float(spray_duration_s)
        self.cooldown_s = float(cooldown_s)
        self.max_sprays = int(max_sprays)
        self.dry_fire = dry_fire
        self.log = log
        self.sprays_fired = 0
        self._last_fire_monotonic: float | None = None
        self._pump_module = None
        if not dry_fire:
            self._pump_module = self._import_pump_control()

    @staticmethod
    def _import_pump_control():
        try:
            return importlib.import_module("pump_control")
        except ImportError:
            candidate = Path(__file__).resolve().parents[3]
            if (candidate / "pump_control.py").exists():
                sys.path.insert(0, str(candidate))
                return importlib.import_module("pump_control")
            raise RuntimeError(
                "pump_control.py not importable -- put it on PYTHONPATH. "
                "Live pump firing is disabled without it.")

    @property
    def in_cooldown(self) -> bool:
        if self._last_fire_monotonic is None:
            return False
        return (time.monotonic() - self._last_fire_monotonic) < self.cooldown_s

    @property
    def session_exhausted(self) -> bool:
        return self.sprays_fired >= self.max_sprays

    def can_fire(self) -> tuple[bool, str]:
        if self.in_cooldown:
            return False, "cooldown active"
        if self.session_exhausted:
            return False, f"max sprays per session reached ({self.max_sprays})"
        if not (0 < self.spray_duration_s <= 5.0):
            return False, f"spray duration {self.spray_duration_s}s outside (0, 5]"
        return True, "ok"

    def fire(self) -> bool:
        ok, reason = self.can_fire()
        if not ok:
            if self.log:
                self.log.event("pump_blocked", reason=reason)
            return False
        if self.dry_fire:
            if self.log:
                self.log.event("pump_dry_fire", duration_s=self.spray_duration_s)
        else:
            if self.log:
                self.log.event("pump_fire", duration_s=self.spray_duration_s)
            self._pump_module.spray(self.spray_duration_s)
        self.sprays_fired += 1
        self._last_fire_monotonic = time.monotonic()
        return True

    def shutdown(self):
        if self._pump_module is not None:
            self._pump_module.pump.off()
