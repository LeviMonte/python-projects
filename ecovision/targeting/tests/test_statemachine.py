# MIT License -- see LICENSE file.
"""State machine tests: full bench walk-through SEARCH -> ... -> SEARCH."""

import pytest

from ecovision_targeting.config import AppConfig, Calibration
from ecovision_targeting.control.mavlink_io import BenchLink
from ecovision_targeting.detection.obb import OBBDetection
from ecovision_targeting.logging_utils import NullLog
from ecovision_targeting.spray.pump import PumpController
from ecovision_targeting.statemachine import State, TargetingStateMachine

from test_config import valid_cal


def make_cfg(**over):
    cfg = AppConfig()
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def make_sm(cfg=None, link=None):
    cfg = cfg or make_cfg(stable_frames_required=3, spray_cooldown_s=5.0)
    cal = Calibration.from_dict(valid_cal())
    link = link or BenchLink()
    pump = PumpController(spray_duration_s=1.0, cooldown_s=0.0,
                          max_sprays=10, dry_fire=True, log=NullLog())
    return TargetingStateMachine(cfg, cal, link, pump, log=NullLog()), link, pump


def det_at_aim(conf=0.9):
    """Detection exactly on the 0.30 m aim point (900, 600) at 0.30 m depth:
    long side px = target_size * fx / z = 0.025 * 1000 / 0.3 = 83.33."""
    return OBBDetection(cx=900.0, cy=600.0, w=83.3333, h=20.0, angle=0.0,
                        confidence=conf, class_id=1)


def det_offset():
    """Same depth but 200 px away from the aim point -> out of tolerance."""
    return OBBDetection(cx=1100.0, cy=600.0, w=83.3333, h=20.0, angle=0.0,
                        confidence=0.9, class_id=1)


class TestHappyPath:
    def test_full_cycle_to_spray_and_back(self):
        sm, link, pump = make_sm()
        t = 100.0

        assert sm.state is State.SEARCH
        assert sm.step(det_at_aim(), now=t) is State.ACQUIRE
        assert sm.step(det_at_aim(), now=t + 0.2) is State.ALIGN

        # 3 in-tolerance frames -> STABLE then SPRAY hand-off
        assert sm.step(det_at_aim(), now=t + 0.4) is State.STABLE
        assert sm.step(det_at_aim(), now=t + 0.6) is State.STABLE
        assert sm.step(det_at_aim(), now=t + 0.8) is State.SPRAY

        # SPRAY frame fires the (dry) pump, enters COOLDOWN
        assert sm.step(det_at_aim(), now=t + 1.0) is State.COOLDOWN
        assert pump.sprays_fired == 1

        # cooldown holds, then releases back to SEARCH
        assert sm.step(None, now=t + 2.0) is State.COOLDOWN
        assert sm.step(None, now=t + 7.0) is State.SEARCH

    def test_velocity_commands_sent_during_align(self):
        sm, link, _ = make_sm()
        t = 0.0
        sm.step(det_offset(), now=t)          # -> ACQUIRE
        sm.step(det_offset(), now=t + 0.2)    # -> ALIGN
        sm.step(det_offset(), now=t + 0.4)    # align step, sends velocity
        assert len(link.sent) == 1
        vx, vy, vz = link.sent[0]
        # target is 200 px RIGHT of aim -> command must move right (+vy)
        assert vy > 0
        assert abs(vy) <= AppConfig().max_velocity_ms + 1e-9


class TestToleranceGates:
    def test_low_confidence_never_reaches_spray(self):
        sm, _, pump = make_sm()
        t = 0.0
        sm.step(det_at_aim(), now=t)
        sm.step(det_at_aim(), now=t + 0.2)
        for i in range(10):
            state = sm.step(det_at_aim(conf=0.5), now=t + 0.4 + i * 0.2)
        assert state in (State.ALIGN, State.STABLE)
        assert pump.sprays_fired == 0

    def test_out_of_tolerance_resets_stable_count(self):
        sm, _, pump = make_sm()
        t = 0.0
        sm.step(det_at_aim(), now=t)
        sm.step(det_at_aim(), now=t + 0.2)
        sm.step(det_at_aim(), now=t + 0.4)   # STABLE (1)
        sm.step(det_at_aim(), now=t + 0.6)   # STABLE (2)
        sm.step(det_offset(), now=t + 0.8)   # bounce out
        assert sm.state is State.ALIGN
        sm.step(det_at_aim(), now=t + 1.0)   # STABLE (1 again)
        sm.step(det_at_aim(), now=t + 1.2)   # STABLE (2)
        assert sm.state is State.STABLE
        assert pump.sprays_fired == 0        # never got 3 consecutive


class TestFailsafes:
    def test_target_lost_returns_to_search(self):
        sm, link, _ = make_sm()
        t = 0.0
        sm.step(det_at_aim(), now=t)
        sm.step(det_at_aim(), now=t + 0.2)
        assert sm.state is State.ALIGN
        # silence past the lost timeout (default 1.5 s)
        sm.step(None, now=t + 0.4)
        assert sm.state is State.ALIGN       # not lost yet
        sm.step(None, now=t + 2.0)
        assert sm.state is State.SEARCH
        assert link.sent[-1] == (0.0, 0.0, 0.0)  # hold sent

    def test_heartbeat_loss_holds_and_searches(self):
        class DeadLink(BenchLink):
            def heartbeat_ok(self, timeout_s):
                return False

        link = DeadLink()
        sm, link, pump = make_sm(link=link)
        sm.step(det_at_aim(), now=0.0)
        assert sm.state is State.SEARCH
        assert link.sent[-1] == (0.0, 0.0, 0.0)
        assert pump.sprays_fired == 0

    def test_fc_leaves_guided_stops_commanding(self):
        class RTLLink(BenchLink):
            def in_guided_mode(self):
                return False

        link = RTLLink()
        sm, link, _ = make_sm(link=link)
        sm.step(det_at_aim(), now=0.0)
        assert sm.state is State.SEARCH
        assert link.sent == []               # never fights the failsafe

    def test_displacement_budget_aborts(self):
        cfg = make_cfg(stable_frames_required=3,
                       max_total_displacement_m=0.05)
        sm, link, _ = make_sm(cfg=cfg)
        t = 0.0
        sm.step(det_offset(), now=t)
        sm.step(det_offset(), now=t + 0.2)
        state = None
        for i in range(40):
            state = sm.step(det_offset(), now=t + 0.4 + i * 0.2)
            if state is State.SEARCH:
                break
        assert state is State.SEARCH
        assert link.sent[-1] == (0.0, 0.0, 0.0)


class TestPumpInterlocks:
    def test_session_cap(self):
        pump = PumpController(1.0, 0.0, max_sprays=2, dry_fire=True,
                              log=NullLog())
        assert pump.fire() and pump.fire()
        assert not pump.fire()
        assert pump.sprays_fired == 2

    def test_cooldown_blocks(self):
        pump = PumpController(1.0, cooldown_s=60.0, max_sprays=10,
                              dry_fire=True, log=NullLog())
        assert pump.fire()
        ok, reason = pump.can_fire()
        assert not ok and "cooldown" in reason

    def test_duration_over_hard_ceiling_blocked(self):
        pump = PumpController(spray_duration_s=6.0, cooldown_s=0.0,
                              max_sprays=10, dry_fire=True, log=NullLog())
        ok, reason = pump.can_fire()
        assert not ok and "duration" in reason


class TestRangefinderPreference:
    def test_rangefinder_used_when_present(self):
        class RFLink(BenchLink):
            def read_rangefinder_m(self):
                return 0.42

        sm, _, _ = make_sm(link=RFLink())
        d = sm.depth_for(det_at_aim())
        assert d.source == "rangefinder"
        assert d.z_m == pytest.approx(0.42)

    def test_mono_fallback(self):
        sm, _, _ = make_sm()
        d = sm.depth_for(det_at_aim())
        assert d.source == "mono_size"
        assert d.z_m == pytest.approx(0.30, abs=1e-3)
