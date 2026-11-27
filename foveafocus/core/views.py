"""Full-screen inputs, density deformation and inverse point mapping."""
from __future__ import annotations

from PIL import Image
from collections.abc import Mapping
from numbers import Integral, Real
import math
import numpy as np


KINDS = ("identity", "density_warp")

_FACTOR = 32
_KNOT_COUNT = 1025


def _integer(value, minimum):
    return (isinstance(value, Integral) and not isinstance(value, bool)
            and value >= minimum)

def _point(value):
    """Read a finite numeric pair without coercing strings or booleans."""
    try:
        if isinstance(value, (str, bytes, Mapping)) or len(value) != 2:
            return None
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in value):
            return None
        pair = tuple(float(v) for v in value)
        return pair if all(math.isfinite(v) for v in pair) else None
    except (TypeError, ValueError, OverflowError):
        return None

def _size(value):
    try:
        if (isinstance(value, (str, bytes, Mapping)) or len(value) != 2
                or not all(_integer(v, 1) and math.isfinite(v) for v in value)):
            return None
        return tuple(int(v) for v in value)
    except (TypeError, ValueError, OverflowError):
        return None

def _target_size(size, max_pixels):
    """Nearest factor-32 original aspect, downscaled only to meet the budget.

    Quantization can change the aspect by one block. Tiny/extreme aspect
    images still receive at least one block per axis, within the same cap.
    """
    width, height = size
    sent_w = max(_FACTOR, round(width / _FACTOR) * _FACTOR)
    sent_h = max(_FACTOR, round(height / _FACTOR) * _FACTOR)
    if sent_w * sent_h > max_pixels:
        scale = math.sqrt(max_pixels / (width * height))
        sent_w = max(_FACTOR, math.floor(width * scale / _FACTOR) * _FACTOR)
        sent_h = max(_FACTOR, math.floor(height * scale / _FACTOR) * _FACTOR)
        # Clamping a very short dimension to one block can exceed the cap.
        if sent_w * sent_h > max_pixels:
            if sent_w >= sent_h:
                sent_w = max_pixels // sent_h // _FACTOR * _FACTOR
            else:
                sent_h = max_pixels // sent_w // _FACTOR * _FACTOR
    return sent_w, sent_h

def _candidate_points(points_px, size):
    if points_px is None:
        return []
    if isinstance(points_px, (str, bytes, Mapping)):
        raise ValueError("points_px must contain only original pixel pairs")
    try:
        values = list(points_px)
    except TypeError as exc:
        raise ValueError("points_px must contain original pixel pairs") from exc
    points = []
    for value in values:
        point = _point(value)
        if point is None or not (0 <= point[0] < size[0] and 0 <= point[1] < size[1]):
            raise ValueError("Candidate centers must be finite and inside the original image")
        points.append(point)
    return points

def _density_cdf(centers, strength, bandwidth):
    knots = np.linspace(0.0, 1.0, _KNOT_COUNT, dtype=np.float64)
    if not centers:
        return knots, knots.copy()
    gaussian_sum = np.zeros_like(knots)
    # Sorting makes summation deterministic even when candidates are reordered.
    for center in sorted(centers):
        gaussian_sum += np.exp(-0.5 * ((knots - center) / bandwidth) ** 2)
    density = 1.0 + strength * gaussian_sum / len(centers)
    mass = (density[:-1] + density[1:]) * (0.5 / (_KNOT_COUNT - 1))
    cdf = np.concatenate(([0.0], np.cumsum(mass)))
    cdf /= cdf[-1]
    cdf[-1] = 1.0
    return knots, cdf

def _remap(source, size, x_knots, x_cdf, y_knots, y_cdf):
    import cv2

    # OpenCV remap uses signed short internal indices even for float maps.
    if max(*source.size, *size) >= 32767:
        raise ValueError("cv2.remap requires image dimensions below 32767")
    axes = []
    for sent_dim, original_dim, knots, cdf in (
            (size[0], source.width, x_knots, x_cdf),
            (size[1], source.height, y_knots, y_cdf)):
        fraction = np.arange(sent_dim, dtype=np.float64) / sent_dim
        # Keep the uniform control exactly affine, with no half-pixel shift.
        original = fraction if np.array_equal(knots, cdf) else np.interp(fraction, cdf, knots)
        axes.append((original * original_dim).astype(np.float32))
    map_x, map_y = np.meshgrid(*axes)
    pixels = cv2.remap(np.asarray(source), map_x, map_y,
                       interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(pixels)

def build_view(image, kind, index, sample_id, max_pixels=8388608, points_px=None,
               *, density_parameters=None):
    """Build an RGB input and the metadata used to map its click back."""
    if not isinstance(image, Image.Image) or _size(image.size) is None:
        raise ValueError("image must be a nonempty PIL screenshot")
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError("Unknown view kind")
    if not _integer(index, 0):
        raise ValueError("index must be a nonnegative integer")
    if not isinstance(sample_id, str):
        raise ValueError("sample_id must be a string")
    if not _integer(max_pixels, _FACTOR * _FACTOR):
        raise ValueError("max_pixels must be an integer of at least 1024")
    parameters = _point(density_parameters)
    if kind == "density_warp":
        if parameters is None or parameters[0] < 0 or parameters[1] <= 0:
            raise ValueError("Density warp requires finite strength >= 0 and bandwidth > 0")
    elif density_parameters is not None:
        raise ValueError("Density parameters are only valid for warped views")
    index, max_pixels = int(index), int(max_pixels)
    original_wh = image.size
    points = _candidate_points(points_px, original_wh)
    sent_wh = _target_size(original_wh, max_pixels)
    source = image.convert("RGB")
    sent_w, sent_h = sent_wh
    meta = {
        "version": 1, "kind": kind, "index": index, "sample_id": sample_id,
        "original_wh": list(original_wh), "sent_wh": list(sent_wh),
        "max_pixels": max_pixels, "content_xyxy": [0, 0, sent_w, sent_h],
        "coordinate_convention": "edge_half_open",
    }

    if kind == "density_warp":
        strength, bandwidth = parameters
        x_knots, x_cdf = _density_cdf([p[0] / source.width for p in points], strength, bandwidth)
        y_knots, y_cdf = _density_cdf([p[1] / source.height for p in points], strength, bandwidth)
        meta.update(x_knots=x_knots.tolist(), x_cdf=x_cdf.tolist(),
                    y_knots=y_knots.tolist(), y_cdf=y_cdf.tolist(),
                    resampler="cv2.INTER_LINEAR", border_mode="BORDER_REPLICATE",
                    preset_index=None, strength=strength, bandwidth=bandwidth,
                    point_count=len(points), no_focus=not points, parameter_source="explicit")
        shown = _remap(source, sent_wh, x_knots, x_cdf, y_knots, y_cdf)
    else:
        shown = source.resize(sent_wh, Image.Resampling.LANCZOS)
        meta["resampler"] = "PIL.LANCZOS"
    return shown, meta

def _curve(knots, cdf):
    knots, cdf = np.asarray(knots), np.asarray(cdf)
    if (knots.ndim != 1 or cdf.ndim != 1 or len(knots) < 257
            or knots.shape != cdf.shape or knots.dtype.kind not in "iuf"
            or cdf.dtype.kind not in "iuf"):
        raise ValueError("Invalid warp table shape or values")
    knots, cdf = knots.astype(np.float64), cdf.astype(np.float64)
    if (not np.all(np.isfinite(knots)) or not np.all(np.isfinite(cdf))
            or knots[0] != 0 or knots[-1] != 1 or cdf[0] != 0 or cdf[-1] != 1
            or not np.all(np.diff(knots) > 0) or not np.all(np.diff(cdf) > 0)):
        raise ValueError("Warp tables must be finite, strictly increasing CDFs on [0, 1]")
    return knots, cdf

def _geometry(meta):
    """Validate serialized metadata before using interpolation (which clamps)."""
    try:
        if not isinstance(meta, Mapping) or meta.get("kind") not in KINDS:
            return None
        original_wh, sent_wh = _size(meta["original_wh"]), _size(meta["sent_wh"])
        budget = meta["max_pixels"]
        if (original_wh is None or sent_wh is None or not _integer(budget, 1024)
                or any(v % _FACTOR for v in sent_wh) or math.prod(sent_wh) > budget):
            return None
        content = meta["content_xyxy"]
        if len(content) != 4:
            return None
        start, end = _point(content[:2]), _point(content[2:])
        if start is None or end is None:
            return None
        if (*start, *end) != (0, 0, *sent_wh):
            return None
        curves = None
        if meta["kind"] == "density_warp":
            curves = tuple(_curve(meta[f"{axis}_knots"], meta[f"{axis}_cdf"]) for axis in ("x", "y"))
        return original_wh, curves
    except (KeyError, TypeError, ValueError, OverflowError):
        return None

def inverse_point(norm1000, meta):
    """Map a normalized click to original pixels using the recorded view geometry."""
    point, geometry = _point(norm1000), _geometry(meta)
    if point is None or geometry is None or any(not 0 <= v < 1000 for v in point):
        return None
    original_wh, curves = geometry
    result = []
    for axis, (value, original_dim) in enumerate(zip(point, original_wh)):
        if curves is not None:
            knots, cdf = curves[axis]
            fraction = value / 1000
            original = (value * original_dim / 1000 if np.array_equal(knots, cdf)
                        else float(np.interp(fraction, cdf, knots)) * original_dim)
        else:
            original = value * original_dim / 1000
        if not 0 <= original < original_dim:
            return None
        result.append(original)
    return result
