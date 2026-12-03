"""Behavioral checks for causal historical geometry comparison."""
import importlib.util
from pathlib import Path

import numpy as np


path = Path(__file__).resolve().parents[1] / "src/ma_slam/historical_consistency.py"
spec = importlib.util.spec_from_file_location("historical_consistency", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _plane():
    x, y = np.meshgrid(np.linspace(0.01, 0.29, 15), np.linspace(0.01, 0.29, 15))
    return np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=-1)


def _record(frame_id, points):
    return dict(frame_id=frame_id, points=points, pose=np.eye(4))


def test_pre_update_requires_a_distinct_earlier_frame():
    first = _record(0, _plane())
    assert module.historical_consistency(first, [], 0.1) == {}
    assert module.historical_consistency(first, [first], 0.1) == {}
    same = module.historical_consistency(_record(1, _plane()), [first], 0.1)
    assert len(same) == 9
    assert max(same.values()) < 1e-10


def test_signed_three_centimeter_shifts_have_the_same_score():
    ref = _record(0, _plane())
    for shift in (-0.03, 0.03):
        now = _record(1, _plane() + [0, 0, shift])
        values = list(module.historical_consistency(now, [ref], 0.1).values())
        assert len(values) == 9
        assert np.allclose(values, 0.6, atol=1e-9)


def test_distant_disjoint_or_occluded_geometry_is_unknown():
    ref = _record(0, _plane())
    for shift in ([0.5, 0, 0], [0, 0, 0.2]):
        now = _record(1, _plane() + shift)
        assert module.historical_consistency(now, [ref], 0.1) == {}


def test_insufficient_reference_support_is_unknown():
    ref = _record(0, _plane()[:4])
    assert module.historical_consistency(_record(1, _plane()), [ref], 0.1) == {}


def test_current_points_use_pose_in_world_coordinates():
    ref = _record(0, _plane())
    now = _record(1, _plane() - [0.2, 0, 0])
    now["pose"][0, 3] = 0.2
    values = list(module.historical_consistency(now, [ref], 0.1).values())
    assert len(values) == 9
    assert max(values) < 1e-10
