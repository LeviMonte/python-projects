#!/usr/bin/env python3
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

ABSOLUTE_MAX_SPRAY_S = 2.0


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


class Pump:

    def __init__(self, live: bool, spray_seconds: float, script_dir: Path | None = None):
        self.live = live
        self.spray_seconds = min(spray_seconds, ABSOLUTE_MAX_SPRAY_S)
        self._mod = None

        if spray_seconds > ABSOLUTE_MAX_SPRAY_S:
            log(f"!! spray duration {spray_seconds}s clamped to {ABSOLUTE_MAX_SPRAY_S}s")

        if live:
            sys.path.insert(0, str((script_dir or Path(__file__).resolve().parent)))
            try:
                import pump_control
            except ImportError as e:
                raise SystemExit(
                    "pump_control.py not found alongside this script. Both must "
                    "live in ~/ecovision/. Live firing refused.") from e
            self._mod = pump_control
            log(f"pump ARMED -- live firing, {self.spray_seconds}s bursts")
        else:
            log(f"pump in DRY RUN -- would fire {self.spray_seconds}s bursts. "
                f"Pass --live to actually spray.")

    def fire(self) -> None:
        if self.live:
            self._mod.spray(self.spray_seconds)
        else:
            log(f"   [dry run] would spray {self.spray_seconds}s")

    def click(self, seconds: float = 0.12) -> None:
        seconds = max(0.0, min(seconds, 0.25))
        if self.live:
            self._mod.spray(seconds)
        else:
            log(f"   [dry run] would click the relay for {seconds}s")

    def off(self) -> None:
        if self._mod is not None:
            try:
                self._mod.pump.off()
            except Exception:
                pass


class SprayGate:

    def __init__(self, confirm: int, clear_frames: int, cooldown: float,
                 max_sprays: int, startup_grace: float, require_clear: bool,
                 started: float | None = None):
        self.confirm = confirm
        self.clear_frames = clear_frames
        self.cooldown = cooldown
        self.max_sprays = max_sprays
        self.startup_grace = startup_grace
        self.require_clear = require_clear

        self.started = started if started is not None else time.monotonic()
        self.sprays = 0
        self.last_fire: float | None = None
        self._hits = 0
        self._clear = 0
        self._armed = True
        self._ceiling_logged = False

    def update(self, detected: bool, now: float) -> str:
        if not detected:
            self._clear += 1
            self._hits = 0
            if not self._armed and self._clear >= self.clear_frames:
                self._armed = True
                log("   re-armed (frame clear)")
            return "idle"

        self._hits += 1
        self._clear = 0

        if self._hits < self.confirm:
            return "waiting"
        if now - self.started < self.startup_grace:
            return "waiting"
        if self.sprays >= self.max_sprays:
            if not self._ceiling_logged:
                log(f"!! session ceiling reached ({self.max_sprays}) -- "
                    f"detection continues, firing disabled")
                self._ceiling_logged = True
            return "waiting"
        if self.last_fire is not None and (now - self.last_fire) < self.cooldown:
            return "waiting"
        if self.require_clear and not self._armed:
            return "waiting"

        return "fire"

    def note_fired(self, now: float) -> None:
        self.sprays += 1
        self.last_fire = now
        self._armed = False
        self._hits = 0
