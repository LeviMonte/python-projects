# MIT License -- see LICENSE file.
"""Calibration schema / loader tests."""

import copy
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from ecovision_targeting.config import (
    Calibration,
    CalibrationError,
    load_calibration,
    save_calibration_atomic,
    validate_calibration_dict,
)


def valid_cal(created=None) -> dict:
    created = created or datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": 1,
        "meta": {"created": created},
        "steps": {
            "intrinsics": {
                "fx": 1000.0, "fy": 1000.0, "cx0": 960.0, "cy0": 540.0,
                "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                "reprojection_error_px": 0.4,
                "image_width": 1920, "image_height": 1080,
            },
            "nozzle_offset": {
                "offset_m": [0.03, 0.08, 0.02],
                "camera_mount_rpy_deg": [0.0, 0.0, 0.0],
            },
            "impact_map": {
                "points": [
                    {"distance_m": 0.9, "u": 960.0, "v": 540.0,
                     "dispersion_radius_px": 30.0},
                    {"distance_m": 0.3, "u": 900.0, "v": 600.0,
                     "dispersion_radius_px": 10.0},
                ],
            },
            "depth": {"target_size_m": 0.025, "size_scale": 1.0},
        },
    }


class TestValidation:
    def test_valid_passes(self):
        assert validate_calibration_dict(valid_cal()) == []

    def test_missing_step_reported(self):
        d = valid_cal()
        del d["steps"]["impact_map"]
        errs = validate_calibration_dict(d)
        assert any("impact_map" in e for e in errs)

    def test_high_reprojection_error_rejected(self):
        d = valid_cal()
        d["steps"]["intrinsics"]["reprojection_error_px"] = 2.5
        assert any("reprojection" in e for e in validate_calibration_dict(d))

    def test_single_impact_point_rejected(self):
        d = valid_cal()
        d["steps"]["impact_map"]["points"] = \
            d["steps"]["impact_map"]["points"][:1]
        assert any(">= 2" in e for e in validate_calibration_dict(d))

    def test_wrong_schema_version(self):
        d = valid_cal()
        d["schema_version"] = 99
        assert any("schema_version" in e for e in validate_calibration_dict(d))


class TestCalibrationObject:
    def test_impact_points_sorted(self):
        cal = Calibration.from_dict(valid_cal())
        dists = [p["distance_m"] for p in cal.impact_points]
        assert dists == sorted(dists) == [0.3, 0.9]
        assert cal.min_calibrated_distance_m == 0.3
        assert cal.max_calibrated_distance_m == 0.9

    def test_invalid_raises(self):
        d = valid_cal()
        del d["steps"]["depth"]
        with pytest.raises(CalibrationError):
            Calibration.from_dict(d)

    def test_optional_latency_default_zero(self):
        cal = Calibration.from_dict(valid_cal())
        assert cal.total_latency_s == 0.0


class TestLoader:
    def test_missing_file_refuses(self, tmp_path):
        with pytest.raises(CalibrationError, match="run 'ecovision-calibrate'"):
            load_calibration(tmp_path / "nope.yaml")

    def test_round_trip(self, tmp_path):
        p = tmp_path / "calibration.yaml"
        save_calibration_atomic(valid_cal(), p)
        cal = load_calibration(p)
        assert cal.fx == 1000.0
        assert cal.nozzle_offset_m == (0.03, 0.08, 0.02)

    def test_stale_calibration_refused(self, tmp_path):
        old = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
        p = tmp_path / "calibration.yaml"
        save_calibration_atomic(valid_cal(created=old), p)
        with pytest.raises(CalibrationError, match="days old"):
            load_calibration(p, max_age_days=90)

    def test_atomic_write_preserves_valid_yaml(self, tmp_path):
        p = tmp_path / "calibration.yaml"
        save_calibration_atomic(valid_cal(), p)
        save_calibration_atomic(valid_cal(), p)  # overwrite ok
        assert validate_calibration_dict(yaml.safe_load(p.read_text())) == []

    def test_corrupt_yaml_refused(self, tmp_path):
        p = tmp_path / "calibration.yaml"
        p.write_text("steps: [unclosed")
        with pytest.raises(CalibrationError):
            load_calibration(p)
