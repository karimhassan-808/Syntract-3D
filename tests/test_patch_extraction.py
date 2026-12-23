import numpy as np
import pytest

from preprocessing.patch_extraction import filter_streamlines_to_patch_ras


def _bbox(ras_max):
    return {
        'ras_min': np.zeros(3, dtype=float),
        'ras_max': np.asarray(ras_max, dtype=float),
    }


@pytest.mark.parametrize('densify_step', [None, 0.5])
def test_exits_and_reenters_patch_no_gap_bridge(densify_step):
    patch_size = (10, 10, 10)
    bbox = _bbox(patch_size)
    affine = np.eye(4)

    run_a = np.stack([
        np.arange(2.0, 9.0),
        np.full(7, 5.0),
        np.full(7, 5.0),
    ], axis=1)
    gap_outside = np.array([
        [10.0, 5.0, 5.0],
        [12.0, 5.0, 5.0],
        [12.0, 8.0, 5.0],
    ])
    run_b = np.stack([
        np.arange(8.0, 1.0, -1.0),
        np.full(7, 8.0),
        np.full(7, 5.0),
    ], axis=1)
    fiber = np.vstack([run_a, gap_outside, run_b]).astype(np.float32)

    out = filter_streamlines_to_patch_ras(
        [fiber], bbox, affine, patch_size, densify_step_mm=densify_step,
    )

    assert len(out) == 2
    for streamline in out:
        assert len(streamline) >= 2
        assert np.all(streamline >= 0)
        assert np.all(streamline < np.array(patch_size))
        # Consecutive points must stay locally connected; a false bridge across
        # the outside gap would have a step of at least 3 mm.
        steps = np.linalg.norm(np.diff(streamline, axis=0), axis=1)
        assert np.all(steps <= 1.1)


def _weaving_slab_fiber(with_inplane_excursion):
    t = np.linspace(0.0, 1.0, 200)
    x = 100.0 + 400.0 * t
    if with_inplane_excursion:
        # Smooth excursion past the x=600 patch boundary and back inside.
        x = x + 400.0 * np.exp(-((t - 0.5) / 0.05) ** 2)
    z = 300.0 + 100.0 * np.sin(2.0 * np.pi * t)
    y = 0.5 + 10.0 * np.sin(4.0 * np.pi * t)
    return np.stack([x, y, z], axis=1).astype(np.float32)


@pytest.mark.parametrize('densify_step', [None, 1.0])
def test_thin_slab_thin_axis_excursions_do_not_split(densify_step):
    patch_size = (600, 1, 600)
    bbox = _bbox(patch_size)
    affine = np.eye(4)
    fiber = _weaving_slab_fiber(with_inplane_excursion=False)

    out = filter_streamlines_to_patch_ras(
        [fiber], bbox, affine, patch_size, densify_step_mm=densify_step,
    )

    assert len(out) == 1
    assert np.all(out[0][:, 1] >= 0)
    assert np.all(out[0][:, 1] < 1)
    if densify_step is None:
        # Thin-axis excursions are preserved, not discarded.
        assert len(out[0]) == len(fiber)


@pytest.mark.parametrize('densify_step', [None, 1.0])
def test_thin_slab_inplane_excursion_splits_fiber(densify_step):
    patch_size = (600, 1, 600)
    bbox = _bbox(patch_size)
    affine = np.eye(4)
    fiber = _weaving_slab_fiber(with_inplane_excursion=True)

    out = filter_streamlines_to_patch_ras(
        [fiber], bbox, affine, patch_size, densify_step_mm=densify_step,
    )

    assert len(out) == 2
    for streamline in out:
        assert len(streamline) >= 2
        assert np.all(streamline[:, 0] >= 0)
        assert np.all(streamline[:, 0] < 600)
        assert np.all(streamline[:, 1] >= 0)
        assert np.all(streamline[:, 1] < 1)


def test_fully_inside_fiber_unchanged():
    patch_size = (10, 10, 10)
    bbox = _bbox(patch_size)
    affine = np.eye(4)
    fiber = np.array([
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 5.0],
        [5.0, 6.0, 7.0],
        [8.0, 7.0, 6.0],
    ], dtype=np.float32)

    out = filter_streamlines_to_patch_ras([fiber], bbox, affine, patch_size)

    assert len(out) == 1
    np.testing.assert_allclose(out[0], fiber, atol=1e-5)
