# MIT License -- see LICENSE file.
"""Pump firing with interlocks. Reuses the project's existing pump_control.py.

pump_control.py already provides the hard safety layer (5 s ceiling, signal
handlers that force the relay LOW on SIGINT/SIGTERM, GPIO17 relay drive).
This wrapper adds the mission-level interlocks on top:

* dry-fire (bench) mode -- default; logs instead of energizing the relay
* software cooldown between sprays
* max-sprays-per-session guard
* refuses to fire with no/invalid duration

Never reimplements relay control -- the actual GPIO write happens in
pump_control.spray().
"""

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
        """Import the project's pump_control.py (instantiates the GPIO
        device -- only call in live mode, on the Pi)."""
        try:
            return importlib.import_module("pump_control")
        except ImportError:
            # fall back to the project root (Drone/) two levels above the repo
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
        """Fire (or dry-fire) the pump. Returns True if a fire was counted."""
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
            # pump_control.spray() blocks for the duration and clamps to its
            # own MAX_SECONDS hard ceiling -- keep that as the last line of
            # defense; do not bypass it.
            self._pump_module.spray(self.spray_duration_s)
        self.sprays_fired += 1
        self._last_fire_monotonic = time.monotonic()
        return True

    def shutdown(self):
        """Force the relay off (no-op in dry-fire mode)."""
        if self._pump_module is not None:
            self._pump_module.pump.off()
