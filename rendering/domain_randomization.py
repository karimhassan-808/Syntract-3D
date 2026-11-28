"""Seeded per-patch randomisation of existing 3D render knobs.

This module is NumPy-only and has no GPU/torch dependency. It is opt-in: with
randomisation disabled the renderer call is byte-for-byte unchanged.

The guardrail for fiber brightness/contrast is deliberate: the project notes say
fibers must stay clearly separable (~3-4x contrast), and pushing grain too far
dropped synthetic val Dice from 0.853 to 0.746. Fiber brightness/contrast ranges
therefore never sample below the current production default (they vary upward
only, modestly). Every floor/ceil clamp is logged at debug level.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParamRange:
    """Inclusive sampling range for one render knob."""

    low: float
    high: float
    log: bool = False
    integer: bool = False
    floor: Optional[float] = None
    ceil: Optional[float] = None

    def validate(self, name: str) -> None:
        if self.high < self.low:
            raise ValueError(f"{name}: low ({self.low}) must be <= high ({self.high})")
        if self.log and (self.low <= 0.0 or self.high <= 0.0):
            raise ValueError(f"{name}: log ranges require positive low/high")
        if self.floor is not None and self.ceil is not None and self.ceil < self.floor:
            raise ValueError(f"{name}: ceil ({self.ceil}) must be >= floor ({self.floor})")


# Ranges are centred on the values used by training/precompute_patches.sh.
# Keys must be real keyword arguments of
# rendering.volume_renderer.create_3d_volume_with_streamlines, except the
# cell_blob_radius_min/max pair, which apply_overrides combines into the real
# cell_blob_radius_range tuple.
DEFAULT_RANGES: Dict[str, ParamRange] = {
    # Acquisition / noise.
    "poisson_gain": ParamRange(70.0, 110.0, log=True, floor=20.0, ceil=400.0),
    "banding_strength": ParamRange(0.25, 0.45, floor=0.0, ceil=1.0),
    "granular_noise_strength": ParamRange(1.1, 1.9, floor=0.0, ceil=3.0),
    # Tissue appearance.
    "gamma": ParamRange(2.0, 2.5, floor=1.0, ceil=4.0),
    "texture_intensity": ParamRange(0.012, 0.028, floor=0.0, ceil=0.1),
    "texture_sigma": ParamRange(6.0, 11.0, floor=1.0, ceil=30.0),
    # Cell-body distractors (size is split into the two ends of the tuple).
    "cell_blob_count": ParamRange(140, 260, integer=True, floor=0, ceil=600),
    "cell_blob_intensity": ParamRange(0.40, 0.65, floor=0.0, ceil=1.5),
    "cell_blob_radius_min": ParamRange(2.5, 3.5, floor=0.1, ceil=20.0),
    "cell_blob_radius_max": ParamRange(6.5, 9.5, floor=0.1, ceil=30.0),
    # Injection-site blobs (A1).
    "injection_blob_prob": ParamRange(0.20, 0.45, floor=0.0, ceil=1.0),
    # Fiber visibility. Floors are the current production values: never dimmer.
    "fiber_intensity_min": ParamRange(6.0, 7.5, floor=6.0, ceil=20.0),
    "fiber_intensity_max": ParamRange(9.0, 11.0, floor=9.0, ceil=30.0),
    "fiber_brightness_variation": ParamRange(0.40, 0.55, floor=0.40, ceil=1.0),
    "fiber_segment_brightness_variation": ParamRange(0.20, 0.30, floor=0.20, ceil=1.0),
    "fiber_opacity": ParamRange(0.72, 0.85, floor=0.72, ceil=1.0),
    "fiber_target_intensity": ParamRange(25.0, 32.0, floor=25.0, ceil=60.0),
}

# These keys must never be sampled below their production default.
FIBER_CONTRAST_FLOORS = {
    "fiber_intensity_min": 6.0,
    "fiber_intensity_max": 9.0,
    "fiber_brightness_variation": 0.40,
    "fiber_segment_brightness_variation": 0.20,
    "fiber_opacity": 0.72,
    "fiber_target_intensity": 25.0,
}

_CELL_RADIUS_KEYS = ("cell_blob_radius_min", "cell_blob_radius_max")


def _range_from_mapping(name: str, base: ParamRange, values: Mapping) -> ParamRange:
    allowed = {"low", "high", "log", "integer", "floor", "ceil"}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"{name}: unknown ParamRange fields {sorted(unknown)}")
    merged = replace(base, **{k: values[k] for k in values})
    merged.validate(name)
    return merged


def load_ranges(path_or_None: Optional[str]) -> Dict[str, ParamRange]:
    """Return default ranges, optionally overridden by a JSON file.

    The JSON may be a flat ``{name: {...}}`` mapping or wrap it in a top-level
    ``{"ranges": {...}}``. Unknown names, unknown fields, ``low > high`` and
    non-positive log bounds raise ``ValueError``.
    """
    ranges = dict(DEFAULT_RANGES)
    if path_or_None is None:
        return ranges

    with open(path_or_None, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("domain-randomization config must be a JSON object")
    overrides = payload.get("ranges", payload)
    if not isinstance(overrides, dict):
        raise ValueError("domain-randomization 'ranges' must be a JSON object")

    for name, values in overrides.items():
        if name not in DEFAULT_RANGES:
            raise ValueError(
                f"unknown domain-randomization key {name!r}; "
                f"valid keys: {sorted(DEFAULT_RANGES)}"
            )
        if not isinstance(values, dict):
            raise ValueError(f"{name}: override must be a JSON object")
        ranges[name] = _range_from_mapping(name, DEFAULT_RANGES[name], values)

    # Re-apply the guardrail after merging, even if a config tried to lower it.
    for name, floor in FIBER_CONTRAST_FLOORS.items():
        current = ranges[name]
        if current.low < floor:
            raise ValueError(
                f"{name}: low ({current.low}) must not go below the production "
                f"default ({floor}); fiber contrast may only vary upward"
            )
        if current.floor is not None and current.floor < floor:
            raise ValueError(
                f"{name}: floor ({current.floor}) must not go below the production "
                f"default ({floor}); fiber contrast may only vary upward"
            )
    return ranges


def _sample_one(name: str, pr: ParamRange, rng, strength: float, extreme: bool) -> float:
    multiplier = float(strength) * (2.0 if extreme else 1.0)

    if pr.log:
        center = math.sqrt(pr.low * pr.high)
        half_width = 0.5 * (math.log(pr.high) - math.log(pr.low))
        low = math.exp(math.log(center) - half_width * multiplier)
        high = math.exp(math.log(center) + half_width * multiplier)
    else:
        center = 0.5 * (pr.low + pr.high)
        half_width = 0.5 * (pr.high - pr.low)
        low = center - half_width * multiplier
        high = center + half_width * multiplier

    value = float(rng.uniform(low, high))

    if pr.floor is not None and value < pr.floor:
        logger.debug("%s: clamped %.6g up to floor %.6g", name, value, pr.floor)
        value = float(pr.floor)
    if pr.ceil is not None and value > pr.ceil:
        logger.debug("%s: clamped %.6g down to ceil %.6g", name, value, pr.ceil)
        value = float(pr.ceil)

    if pr.integer:
        value = int(round(value))
        if pr.floor is not None and value < pr.floor:
            value = int(math.ceil(pr.floor))
        if pr.ceil is not None and value > pr.ceil:
            value = int(math.floor(pr.ceil))
    return value


def sample_render_overrides(
    ranges: Mapping[str, ParamRange],
    rng,
    strength: float = 1.0,
    p_extreme: float = 0.1,
) -> Dict[str, float]:
    """Sample one override per knob.

    ``strength=0`` returns ``{}`` (no change). ``strength=1`` is the nominal
    range. Larger values widen the range around its centre. With probability
    ``p_extreme`` a knob is drawn from a 2x widened range, but never outside its
    floor/ceil.
    """
    strength = float(strength)
    if strength <= 0.0:
        return {}
    p_extreme = min(max(float(p_extreme), 0.0), 1.0)

    overrides: Dict[str, float] = {}
    for name, pr in ranges.items():
        extreme = bool(rng.random() < p_extreme)
        overrides[name] = _sample_one(name, pr, rng, strength, extreme)

    # Keep the radius pair ordered after independent sampling.
    if all(k in overrides for k in _CELL_RADIUS_KEYS):
        low = overrides["cell_blob_radius_min"]
        high = overrides["cell_blob_radius_max"]
        if high < low:
            logger.debug(
                "cell_blob_radius_max (%.6g) < min (%.6g); swapping", high, low
            )
            overrides["cell_blob_radius_min"], overrides["cell_blob_radius_max"] = high, low
    return overrides


def apply_overrides(kwargs: Mapping, overrides: Mapping) -> Dict:
    """Return a copy of ``kwargs`` with sampled overrides applied.

    The input mapping is never mutated. The synthetic ``cell_blob_radius_min`` /
    ``cell_blob_radius_max`` keys are combined into the renderer's real
    ``cell_blob_radius_range`` tuple.
    """
    result = dict(kwargs)
    radius_low = overrides.get("cell_blob_radius_min")
    radius_high = overrides.get("cell_blob_radius_max")

    for name, value in overrides.items():
        if name in _CELL_RADIUS_KEYS:
            continue
        result[name] = value

    if radius_low is not None or radius_high is not None:
        current = result.get("cell_blob_radius_range", (1.5, 4.0))
        low = float(radius_low) if radius_low is not None else float(current[0])
        high = float(radius_high) if radius_high is not None else float(current[1])
        result["cell_blob_radius_range"] = (low, high)
    return result
