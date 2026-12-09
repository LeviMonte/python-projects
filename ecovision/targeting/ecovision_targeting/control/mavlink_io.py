# MIT License -- see LICENSE file.
"""MAVLink I/O: GUIDED velocity setpoints, rangefinder read, heartbeat watch.

Two implementations behind one interface:

* MavlinkLink -- real pymavlink connection (Pi UART to Pixhawk, or SiK/UDP).
* BenchLink   -- bench/sim stub: logs every command it WOULD have sent.
                 This is the default; the real link requires --live.

This module NEVER arms, takes off, or changes flight mode. The operator
arms and positions the drone (per project safety rules); we only send small
GUIDED velocity corrections and read telemetry. If ArduCopter's own
failsafes (GCS-loss RTL, geofence, battery) take over, they win -- we detect
the mode change and stop commanding.
"""

from __future__ import annotations

import time


class LinkError(Exception):
    pass


# type_mask for SET_POSITION_TARGET_LOCAL_NED: use velocity only
# (ignore position, accel, yaw, yaw_rate) = 0b0000_1111_1100_0111 = 0x0FC7
_VELOCITY_ONLY_TYPE_MASK = 0x0FC7


class BenchLink:
    """Props-off bench stand-in. Logs intended commands, sends nothing."""

    def __init__(self, log=None):
        self.log = log
        self.sent: list[tuple[float, float, float]] = []  # for tests

    def connect(self):
        if self.log:
            self.log.event("link_connect", mode="bench")

    def heartbeat_ok(self, timeout_s: float) -> bool:
        return True

    def in_guided_mode(self) -> bool:
        return True

    def send_body_velocity(self, vx: float, vy: float, vz: float):
        self.sent.append((vx, vy, vz))
        if self.log:
            self.log.event("cmd_velocity_bench", vx=vx, vy=vy, vz=vz)

    def send_hold(self):
        self.send_body_velocity(0.0, 0.0, 0.0)

    def read_rangefinder_m(self) -> float | None:
        return None

    def close(self):
        pass


class MavlinkLink:
    """Real pymavlink link. Import happens here (and only here) so the rest
    of the package is testable without pymavlink installed."""

    def __init__(self, connection_string: str, baud: int = 57600, log=None):
        self.connection_string = connection_string
        self.baud = baud
        self.log = log
        self.master = None
        self._mavutil = None
        self._last_heartbeat_monotonic: float | None = None

    def connect(self):
        from pymavlink import mavutil  # lazy: only needed for live runs
        self._mavutil = mavutil
        if self.connection_string.startswith("/dev/"):
            self.master = mavutil.mavlink_connection(
                self.connection_string, baud=self.baud)
        else:
            self.master = mavutil.mavlink_connection(self.connection_string)
        if self.log:
            self.log.event("link_connect", mode="live",
                           conn=self.connection_string)
        hb = self.master.wait_heartbeat(timeout=10)
        if hb is None:
            raise LinkError("no MAVLink heartbeat within 10 s -- check wiring/"
                            "connection string")
        self._last_heartbeat_monotonic = time.monotonic()

    def _pump_messages(self):
        """Drain pending messages, tracking heartbeat time."""
        while True:
            msg = self.master.recv_match(blocking=False)
            if msg is None:
                return
            if msg.get_type() == "HEARTBEAT":
                self._last_heartbeat_monotonic = time.monotonic()

    def heartbeat_ok(self, timeout_s: float) -> bool:
        self._pump_messages()
        if self._last_heartbeat_monotonic is None:
            return False
        return (time.monotonic() - self._last_heartbeat_monotonic) < timeout_s

    def in_guided_mode(self) -> bool:
        """True if the FC reports GUIDED. If a failsafe (RTL/LAND) has taken
        over, this goes False and the caller must stop commanding."""
        self._pump_messages()
        hb = self.master.messages.get("HEARTBEAT")
        if hb is None:
            return False
        mode = self._mavutil.mode_string_v10(hb)
        return mode == "GUIDED"

    def send_body_velocity(self, vx: float, vy: float, vz: float):
        """Velocity setpoint in MAV_FRAME_BODY_OFFSET_NED (body FRD, m/s).
        Must be re-sent continuously (ArduCopter times out setpoints after
        ~3 s -- an additional safety net: if we crash, the drone stops)."""
        self.master.mav.set_position_target_local_ned_send(
            0,                        # time_boot_ms (0 = FC fills in)
            self.master.target_system,
            self.master.target_component,
            self._mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            _VELOCITY_ONLY_TYPE_MASK,
            0, 0, 0,                  # position (ignored)
            vx, vy, vz,               # velocity m/s
            0, 0, 0,                  # accel (ignored)
            0, 0)                     # yaw, yaw_rate (ignored)
        if self.log:
            self.log.event("cmd_velocity", vx=vx, vy=vy, vz=vz)

    def send_hold(self):
        self.send_body_velocity(0.0, 0.0, 0.0)

    def read_rangefinder_m(self) -> float | None:
        """Latest DISTANCE_SENSOR/RANGEFINDER reading (meters) if the FC has
        one; None otherwise. Drop-in better depth source when installed."""
        self._pump_messages()
        msg = self.master.messages.get("DISTANCE_SENSOR")
        if msg is not None:
            return msg.current_distance / 100.0  # cm -> m
        msg = self.master.messages.get("RANGEFINDER")
        if msg is not None:
            return float(msg.distance)
        return None

    def close(self):
        if self.master is not None:
            self.master.close()


def make_link(bench: bool, connection_string: str, baud: int, log=None):
    return BenchLink(log=log) if bench else MavlinkLink(
        connection_string, baud, log=log)
