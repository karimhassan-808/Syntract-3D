"""Tests for A3 (variable fiber count) and A4 (sparse signal, full label).

These tests compare renders against a reference rendered in the same process,
never against the machine-specific golden file. That keeps them valid on
machines without Cornucopia, where the default render path differs.
"""

import numpy as np

from rendering.volume_renderer import (
    _sample_streamline_fraction,
    _subset_streamline_list,
)


def test_sampled_fraction_within_range():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        fraction = _sample_streamline_fraction(rng, (0.2, 0.6))
        assert 0.2 <= fraction <= 0.6


def test_at_least_one_streamline_kept():
    items = list(range(50))
    rng = np.random.default_rng(0)
    tiny = _sample_streamline_fraction(rng, (1e-9, 1e-9))
    assert len(_subset_streamline_list(items, tiny, rng)) == 1
    assert len(_subset_streamline_list(items, 0.0, rng)) == 0
    assert len(_subset_streamline_list([], 0.5, rng)) == 0
    assert len(_subset_streamline_list(items, 1.0, rng)) == 50


def test_same_subset_used_for_image_and_mask_under_a3():
    from tests.golden.make_baseline import render_case

    # A3 only.
    image_a3, mask_a3 = render_case(fiber_fraction_range=(0.4, 0.4))
    # A3 + A4 with a visible fraction of 1: the A4 full set is exactly the A3
    # subset, so image and mask must match A3 exactly.
    image_a3_a4, mask_a3_a4 = render_case(
        fiber_fraction_range=(0.4, 0.4),
        label_decoupling=True,
        visible_fiber_fraction_range=(1.0, 1.0),
    )
    np.testing.assert_array_equal(image_a3, image_a3_a4)
    np.testing.assert_array_equal(mask_a3, mask_a3_a4)


def test_a3_mask_is_a_subset_of_the_full_mask():
    from tests.golden.make_baseline import render_case

    _, full_mask = render_case()
    _, mask_a3 = render_case(fiber_fraction_range=(0.4, 0.4))
    assert np.count_nonzero(mask_a3) > 0
    assert np.all(mask_a3[full_mask == 0] == 0)


def test_a4_fraction_one_equals_a4_off():
    from tests.golden.make_baseline import render_case

    # Reference rendered in this process, not the golden file: without
    # Cornucopia the golden file is not comparable.
    image_off, mask_off = render_case()
    image, mask = render_case(
        label_decoupling=True,
        visible_fiber_fraction_range=(1.0, 1.0),
    )
    np.testing.assert_array_equal(image, image_off)
    np.testing.assert_array_equal(mask, mask_off)


def test_a4_sparse_image_keeps_full_mask():
    from tests.golden.make_baseline import render_case

    image_off, mask_off = render_case()
    image, mask = render_case(
        label_decoupling=True,
        visible_fiber_fraction_range=(0.5, 0.5),
    )
    np.testing.assert_array_equal(mask, mask_off)
    assert not np.array_equal(image, image_off)
    assert np.count_nonzero(image > 40.0) < np.count_nonzero(image_off > 40.0)


def test_deterministic_by_seed():
    from tests.golden.make_baseline import render_case

    kwargs = dict(
        fiber_fraction_range=(0.5, 0.5),
        label_decoupling=True,
        visible_fiber_fraction_range=(0.5, 0.5),
    )
    image_a, mask_a = render_case(**kwargs)
    image_b, mask_b = render_case(**kwargs)
    np.testing.assert_array_equal(image_a, image_b)
    np.testing.assert_array_equal(mask_a, mask_b)
