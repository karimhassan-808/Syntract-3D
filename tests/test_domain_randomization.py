"""Tests for the A2 seeded domain-randomization module."""

import json

import numpy as np
import pytest

from rendering.domain_randomization import (
    DEFAULT_RANGES,
    FIBER_CONTRAST_FLOORS,
    apply_overrides,
    load_ranges,
    sample_render_overrides,
)


def _sample_many(seed=0, n=200, strength=1.0, p_extreme=0.0):
    rng = np.random.default_rng(seed)
    return [sample_render_overrides(DEFAULT_RANGES, rng, strength, p_extreme) for _ in range(n)]


def test_deterministic_by_seed():
    a = sample_render_overrides(DEFAULT_RANGES, np.random.default_rng(7), 1.0, 0.2)
    b = sample_render_overrides(DEFAULT_RANGES, np.random.default_rng(7), 1.0, 0.2)
    assert a == b


def test_strength_zero_returns_empty():
    assert sample_render_overrides(DEFAULT_RANGES, np.random.default_rng(1), strength=0.0) == {}


def test_nominal_ranges_are_respected():
    for sample in _sample_many(strength=1.0, p_extreme=0.0):
        for name, pr in DEFAULT_RANGES.items():
            value = sample[name]
            assert pr.low <= value <= pr.high, (name, value, pr)


def test_integer_and_log_params():
    for sample in _sample_many(strength=1.0, p_extreme=0.0):
        assert isinstance(sample["cell_blob_count"], int)
        assert DEFAULT_RANGES["cell_blob_count"].low <= sample["cell_blob_count"]
        assert sample["cell_blob_count"] <= DEFAULT_RANGES["cell_blob_count"].high
        assert DEFAULT_RANGES["poisson_gain"].low <= sample["poisson_gain"]
        assert sample["poisson_gain"] <= DEFAULT_RANGES["poisson_gain"].high


def test_fiber_contrast_floor_never_violated():
    for sample in _sample_many(seed=3, strength=20.0, p_extreme=1.0):
        for name, floor in FIBER_CONTRAST_FLOORS.items():
            assert sample[name] >= floor, (name, sample[name], floor)


def test_p_extreme_never_exceeds_ceil_or_floor():
    for sample in _sample_many(seed=4, strength=20.0, p_extreme=1.0):
        for name, pr in DEFAULT_RANGES.items():
            if pr.floor is not None:
                assert sample[name] >= pr.floor, (name, sample[name], pr.floor)
            if pr.ceil is not None:
                assert sample[name] <= pr.ceil, (name, sample[name], pr.ceil)


def test_granular_noise_never_exceeds_learnability_ceiling():
    # Project notes: grain past ~2.5 hurt synthetic learnability. Even an
    # extreme draw must stay below that.
    for sample in _sample_many(seed=5, strength=20.0, p_extreme=1.0):
        assert sample["granular_noise_strength"] <= 2.3


def test_json_override_loads(tmp_path):
    path = tmp_path / "ranges.json"
    path.write_text(
        json.dumps(
            {
                "ranges": {
                    "banding_strength": {"low": 0.10, "high": 0.20},
                    "poisson_gain": {"low": 50.0, "high": 150.0, "log": True},
                }
            }
        ),
        encoding="utf-8",
    )
    ranges = load_ranges(str(path))
    assert ranges["banding_strength"].low == pytest.approx(0.10)
    assert ranges["banding_strength"].high == pytest.approx(0.20)
    assert ranges["poisson_gain"].low == pytest.approx(50.0)
    assert ranges["poisson_gain"].log is True
    # Untouched keys keep their defaults.
    assert ranges["gamma"] == DEFAULT_RANGES["gamma"]


def test_bad_key_raises(tmp_path):
    path = tmp_path / "bad_key.json"
    path.write_text(
        json.dumps({"ranges": {"not_a_real_knob": {"low": 1.0, "high": 2.0}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_ranges(str(path))


def test_low_greater_than_high_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"ranges": {"banding_strength": {"low": 0.5, "high": 0.1}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_ranges(str(path))


def test_nonpositive_log_range_raises(tmp_path):
    path = tmp_path / "bad_log.json"
    path.write_text(
        json.dumps({"ranges": {"poisson_gain": {"low": 0.0, "high": 10.0}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_ranges(str(path))


def test_fiber_contrast_override_below_default_raises(tmp_path):
    path = tmp_path / "dim.json"
    path.write_text(
        json.dumps({"ranges": {"fiber_intensity_min": {"low": 4.0, "high": 8.0}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_ranges(str(path))


def test_apply_overrides_does_not_mutate_input():
    kwargs = {
        "poisson_gain": 80.0,
        "cell_blob_radius_range": (1.5, 4.0),
        "nested": {"unchanged": True},
    }
    overrides = {
        "poisson_gain": 95.0,
        "cell_blob_radius_min": 2.0,
        "cell_blob_radius_max": 6.0,
    }
    result = apply_overrides(kwargs, overrides)
    assert kwargs["poisson_gain"] == 80.0
    assert kwargs["cell_blob_radius_range"] == (1.5, 4.0)
    assert kwargs["nested"] == {"unchanged": True}
    assert result is not kwargs
    assert result["poisson_gain"] == 95.0
    assert result["cell_blob_radius_range"] == (2.0, 6.0)
