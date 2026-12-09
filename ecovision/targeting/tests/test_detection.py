# MIT License -- see LICENSE file.
"""OBB detection adapter tests."""

import math

from ecovision_targeting.detection.obb import OBBDetection, best_target


def d(conf=0.9, cls=1, w=80.0, h=20.0, angle=0.0):
    return OBBDetection(cx=100, cy=100, w=w, h=h, angle=angle,
                        confidence=conf, class_id=cls)


class TestOBB:
    def test_long_side(self):
        assert d(w=80, h=20).long_side_px == 80
        assert d(w=20, h=80).long_side_px == 80

    def test_long_axis_angle_follows_long_side(self):
        # w >= h: long axis IS the box angle
        assert d(w=80, h=20, angle=0.3).long_axis_angle == 0.3
        # h > w: long axis is perpendicular to the box angle
        assert d(w=20, h=80, angle=0.3).long_axis_angle == \
            0.3 + math.pi / 2


class TestBestTarget:
    def test_picks_highest_confidence_of_class(self):
        dets = [d(conf=0.85, cls=1), d(conf=0.95, cls=1), d(conf=0.99, cls=0)]
        best = best_target(dets, target_class_id=1, min_confidence=0.8)
        assert best.confidence == 0.95

    def test_threshold_filters(self):
        assert best_target([d(conf=0.79)], 1, 0.80) is None

    def test_wrong_class_filtered(self):
        assert best_target([d(cls=0)], 1, 0.5) is None

    def test_empty(self):
        assert best_target([], 1, 0.8) is None
