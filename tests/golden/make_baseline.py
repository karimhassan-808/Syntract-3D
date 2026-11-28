"""Generate (and regenerate) the tiny deterministic golden rendering baseline.

The baseline pins the *current* default rendering behaviour so that the
default-off synthesis extensions can be verified to be byte-for-byte inert.

Run from the repository root::

    python tests/golden/make_baseline.py

Regenerating ``baseline_small.npz`` is ONLY legitimate when the change is an
intentional change to default rendering behaviour. A refactor or a new
default-off feature must never require regenerating it.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import nibabel as nib
from nibabel.streamlines import Tractogram, save as save_trk

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

BASELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_small.npz")
DEFAULT_SEED = 1234
DEFAULT_SHAPE = (40, 40, 40)


def _tissue_volume(shape=DEFAULT_SHAPE, seed=7):
    """Smooth deterministic tissue-like volume (no external data)."""
    rng = np.random.default_rng(seed)
    base = np.zeros(shape, dtype=np.float32)
    grid = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]].astype(np.float32)
    # A broad, smooth background gradient so CLAHE has structure to work on.
    base += 0.30 + 0.02 * grid[0] + 0.015 * grid[1] + 0.01 * grid[2]
    # A handful of smooth Gaussian tissue blobs.
    for _ in range(8):
        c = rng.uniform(0.2, 0.8, size=3) * np.asarray(shape)
        r = rng.uniform(4.0, 10.0)
        d2 = sum((grid[i] - c[i]) ** 2 for i in range(3))
        base += 0.35 * np.exp(-d2 / (2.0 * r * r)).astype(np.float32)
    return np.clip(base, 0.0, None).astype(np.float32)


def _streamlines(shape=DEFAULT_SHAPE):
    """A few short curved streamlines in voxel coordinates."""
    streamlines = []
    for k in range(5):
        t = np.linspace(0.0, 1.0, 14, dtype=np.float32)
        x = 8.0 + 24.0 * t
        y = 8.0 + 6.0 * k + 3.0 * np.sin(2.0 * np.pi * t)
        z = 10.0 + 4.0 * k + 3.0 * np.cos(2.0 * np.pi * t)
        streamlines.append(np.stack([x, y, z], axis=1).astype(np.float32))
    return streamlines


def build_inputs(work_dir, shape=DEFAULT_SHAPE):
    """Write a tiny NIfTI + TRK pair into ``work_dir`` and return their paths."""
    nifti_path = os.path.join(work_dir, "golden_tissue.nii.gz")
    trk_path = os.path.join(work_dir, "golden_fibers.trk")

    affine = np.eye(4, dtype=np.float64)
    nib.save(nib.Nifti1Image(_tissue_volume(shape), affine), nifti_path)

    streamlines = _streamlines(shape)
    tractogram = Tractogram(streamlines, affine_to_rasmm=affine)
    save_trk(tractogram, trk_path)
    return nifti_path, trk_path


def render_case(seed=DEFAULT_SEED, shape=DEFAULT_SHAPE, **overrides):
    """Render the tiny case with current defaults and return ``(image, mask)``."""
    from rendering.volume_renderer import create_3d_volume_with_streamlines

    kwargs = dict(
        output_file="golden_out.nii.gz",
        save_outputs=False,
        return_arrays=True,
        use_gpu=False,
        verbose=False,
        random_state=seed,
    )
    kwargs.update(overrides)

    with tempfile.TemporaryDirectory(prefix="syntract_golden_") as work_dir:
        nifti_path, trk_path = build_inputs(work_dir, shape=shape)
        image, mask = create_3d_volume_with_streamlines(
            nifti_file=nifti_path,
            trk_file=trk_path,
            **kwargs,
        )
    return np.asarray(image, dtype=np.float32), (
        None if mask is None else np.asarray(mask, dtype=np.float32)
    )


def main():
    image, mask = render_case()
    np.savez_compressed(BASELINE_PATH, image=image, mask=mask)
    print(f"Wrote {BASELINE_PATH}")
    print(f"  image: shape={image.shape} range=[{image.min():.4f}, {image.max():.4f}]")
    if mask is not None:
        print(f"  mask:  shape={mask.shape} nonzero={int(np.count_nonzero(mask))}")


if __name__ == "__main__":
    main()
