"""Tests for the A1 image-only injection-site blob augmentation."""

import numpy as np

from rendering.volume_artifact_augmentation import add_injection_site_blobs


def _tissue(shape=(24, 24, 24), seed=0):
    rng = np.random.default_rng(seed)
    vol = rng.uniform(0.05, 0.5, size=shape).astype(np.float32)
    vol += np.linspace(0.0, 0.3, shape[0], dtype=np.float32)[:, None, None]
    return vol


def test_probability_zero_returns_identical_volume():
    base = _tissue()
    out = add_injection_site_blobs(base, probability=0.0, random_state=0)
    np.testing.assert_array_equal(out, base)


def test_probability_one_raises_peak():
    base = _tissue()
    out = add_injection_site_blobs(
        base, probability=1.0, count_range=(1, 1), random_state=3
    )
    assert float(out.max()) > float(base.max())


def test_output_is_finite_float32_same_shape():
    base = _tissue((20, 24, 28))
    out = add_injection_site_blobs(base, probability=1.0, random_state=5)
    assert out.shape == base.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert float(out.min()) >= 0.0


def test_same_seed_same_output():
    base = _tissue()
    a = add_injection_site_blobs(base, probability=1.0, random_state=11)
    b = add_injection_site_blobs(base, probability=1.0, random_state=11)
    np.testing.assert_array_equal(a, b)


def test_small_volume_blob_near_edge_is_clipped_safely():
    base = _tissue((16, 16, 16))
    touched_border = False
    for seed in range(12):
        out = add_injection_site_blobs(
            base,
            probability=1.0,
            count_range=(1, 3),
            radius_range_frac=(0.30, 0.40),
            random_state=seed,
        )
        assert out.shape == base.shape
        assert np.all(np.isfinite(out))
        border = np.zeros(base.shape, dtype=bool)
        border[:2, :, :] = border[-2:, :, :] = True
        border[:, :2, :] = border[:, -2:, :] = True
        border[:, :, :2] = border[:, :, -2:] = True
        if float(out[border].max()) > float(base[border].max()) + 1e-6:
            touched_border = True
            break
    assert touched_border


def test_renderer_integration_image_changes_mask_is_exact():
    from tests.golden.make_baseline import render_case

    # Reference rendered in this process, not the golden file: without
    # Cornucopia the golden file is not comparable.
    image_off, mask_off = render_case()
    image, mask = render_case(
        enable_injection_blobs=True,
        injection_blob_prob=1.0,
        injection_blob_count_range=(1, 2),
    )
    assert not np.array_equal(image, image_off)
    np.testing.assert_array_equal(mask, mask_off)


def test_blob_respects_headroom_cap():
    # A bright tissue field plus a strong blob would otherwise exceed the 255
    # additive-fiber clamp; the blob must leave headroom for the fiber.
    base = np.full((24, 24, 24), 200.0, dtype=np.float32)
    out = add_injection_site_blobs(
        base,
        probability=1.0,
        count_range=(1, 2),
        radius_range_frac=(0.20, 0.30),
        intensity_range=(1.0, 1.0),
        random_state=0,
        max_value=250.0,
    )
    assert float(out.max()) <= 250.0 + 1e-4
    assert float(out.max()) > 200.0


def test_blob_never_dims_already_bright_voxels():
    base = np.full((16, 16, 16), 300.0, dtype=np.float32)
    out = add_injection_site_blobs(base, probability=1.0, random_state=1)
    assert float(out.min()) >= 300.0 - 1e-4
