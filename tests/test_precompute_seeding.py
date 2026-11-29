"""Tests for per-patch seeding and explicit-flag precedence (A2/A1/A3/A4)."""

import numpy as np

from rendering.domain_randomization import (
    DEFAULT_RANGES,
    apply_overrides,
    explicit_domain_keys,
    filter_protected_overrides,
    per_patch_seed,
    sample_render_overrides,
)


def test_explicit_domain_keys_detects_both_forms():
    argv = [
        "--randomize_domain",
        "--injection_blob_prob",
        "1.0",
        "--cell_blob_radius_min=2.0",
        "--unrelated_flag",
        "x",
    ]
    assert explicit_domain_keys(argv) == {
        "injection_blob_prob",
        "cell_blob_radius_min",
    }


def test_explicit_flag_wins_over_randomised_value():
    kwargs = {"injection_blob_prob": 1.0}
    sampled = sample_render_overrides(
        DEFAULT_RANGES, np.random.default_rng(0), strength=1.0, p_extreme=0.0
    )
    assert "injection_blob_prob" in sampled
    filtered = filter_protected_overrides(sampled, {"injection_blob_prob"})
    result = apply_overrides(kwargs, filtered)
    assert result["injection_blob_prob"] == 1.0


def test_filter_does_not_mutate_input():
    sampled = {"poisson_gain": 90.0, "injection_blob_prob": 0.4}
    filtered = filter_protected_overrides(sampled, {"injection_blob_prob"})
    assert "injection_blob_prob" in sampled
    assert filtered == {"poisson_gain": 90.0}


def test_filter_with_no_protected_keys_is_a_copy():
    sampled = {"poisson_gain": 90.0}
    filtered = filter_protected_overrides(sampled, set())
    assert filtered == sampled
    assert filtered is not sampled


def test_partial_cell_radius_override_keeps_explicit_end():
    # Only min is explicit; the sampled max should still apply.
    kwargs = {"cell_blob_radius_range": (1.5, 4.0)}
    sampled = {"cell_blob_radius_min": 2.5, "cell_blob_radius_max": 8.0}
    filtered = filter_protected_overrides(sampled, {"cell_blob_radius_min"})
    result = apply_overrides(kwargs, filtered)
    assert result["cell_blob_radius_range"] == (1.5, 8.0)


def test_partial_cell_radius_override_clamps_inverted_sampled_max():
    kwargs = {"cell_blob_radius_range": (5.0, 9.0)}
    result = apply_overrides(kwargs, {"cell_blob_radius_max": 3.0})
    assert result["cell_blob_radius_range"] == (5.0, 5.0)


def test_partial_cell_radius_override_clamps_inverted_sampled_min():
    kwargs = {"cell_blob_radius_range": (1.0, 3.0)}
    result = apply_overrides(kwargs, {"cell_blob_radius_min": 6.0})
    assert result["cell_blob_radius_range"] == (3.0, 3.0)


def test_per_patch_seed_is_stable_and_valid():
    a = per_patch_seed("aligned_wavy", 7)
    b = per_patch_seed("aligned_wavy", 7)
    assert a == b
    assert 0 <= a <= 2**32 - 1


def test_per_patch_seed_differs_across_trks_for_same_index():
    seeds = {per_patch_seed(stem, 0) for stem in ("trk_a", "trk_b", "trk_c")}
    assert len(seeds) == 3


def test_per_patch_seed_differs_across_patch_indices():
    seeds = {per_patch_seed("trk_a", idx) for idx in range(20)}
    assert len(seeds) == 20
