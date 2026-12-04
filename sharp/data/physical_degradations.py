from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy.ndimage import convolve, gaussian_filter, gaussian_filter1d, zoom


COMPONENT_STAGES = {
    "haze": 0,
    "motion_blur": 1,
    "optical_blur": 1,
    "spatial_sampling": 2,
    "multiplicative_stripe": 3,
    "deadline": 3,
    "spectral_crosstalk": 3,
    "gaussian_poisson": 4,
    "additive_stripe": 4,
    "impulse": 4,
    "pixel_missing": 7,
    "band_missing": 7,
}


@dataclass(frozen=True)
class DegradationResult:
    image: np.ndarray
    metadata: dict[str, Any]
    masks: dict[str, np.ndarray]


def _validate(cube: np.ndarray) -> np.ndarray:
    value = np.asarray(cube, dtype=np.float32)
    if value.ndim != 3 or min(value.shape) < 2:
        raise ValueError("expected an HxWxB hyperspectral cube")
    if not np.isfinite(value).all():
        raise ValueError("input contains non-finite values")
    return np.clip(value, 0.0, 1.0)


def _seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{name}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


def _smooth_curve(rng: np.random.Generator, bands: int, low: float, high: float) -> np.ndarray:
    curve = gaussian_filter1d(rng.normal(size=bands), sigma=max(1.0, bands / 14.0), mode="reflect")
    span = float(np.ptp(curve))
    curve = np.zeros_like(curve) if span < 1e-8 else (curve - curve.min()) / span
    return (low + (high - low) * curve).astype(np.float32)


def _normalized_field(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    field = gaussian_filter(rng.normal(size=shape), sigma=max(1.0, sigma), mode="reflect")
    span = float(np.ptp(field))
    return np.zeros(shape, np.float32) if span < 1e-8 else ((field - field.min()) / span).astype(np.float32)


def _component_map(components: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    for raw in components:
        item = dict(raw)
        if "type" not in item:
            raise ValueError("each degradation requires a type")
        name = str(item.pop("type"))
        if name not in COMPONENT_STAGES:
            raise ValueError(f"unsupported degradation: {name}")
        if name in mapped:
            raise ValueError(f"duplicate degradation: {name}")
        mapped[name] = item
    return mapped


def _legal_order(names: Iterable[str], seed: int) -> list[str]:
    grouped: dict[int, list[str]] = {}
    for name in sorted(names):
        grouped.setdefault(COMPONENT_STAGES[name], []).append(name)
    order_rng = np.random.default_rng(_seed(seed, "legal_order"))
    ordered: list[str] = []
    for stage in sorted(grouped):
        values = grouped[stage]
        if "motion_blur" in values:
            ordered.append("motion_blur")
            values.remove("motion_blur")
        if len(values) > 1:
            values = [values[index] for index in order_rng.permutation(len(values))]
        ordered.extend(values)
    return ordered


def _motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    size = max(3, int(size) | 1)
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[:size, :size]
    angle = np.deg2rad(angle_deg)
    along = (xx - center) * np.cos(angle) + (yy - center) * np.sin(angle)
    across = -(xx - center) * np.sin(angle) + (yy - center) * np.cos(angle)
    kernel = ((np.abs(along) <= center) & (np.abs(across) <= 0.55)).astype(np.float32)
    kernel /= max(float(kernel.sum()), 1.0)
    return kernel


def _validate_explicit_order(names: Iterable[str], explicit_order: Iterable[str]) -> list[str]:
    requested = set(names)
    ordered = [str(name) for name in explicit_order]
    if len(ordered) != len(set(ordered)) or set(ordered) != requested:
        raise ValueError("explicit order must contain every requested degradation exactly once")
    if {"motion_blur", "optical_blur"} <= requested:
        if ordered.index("motion_blur") > ordered.index("optical_blur"):
            raise ValueError("motion_blur must precede optical_blur")
    stages = [COMPONENT_STAGES[name] for name in ordered]
    if any(left > right for left, right in zip(stages, stages[1:])):
        raise ValueError("explicit order must be nondecreasing in physical acquisition stage")
    return ordered


def apply_compound(
    cube: np.ndarray,
    components: Iterable[dict[str, Any]],
    seed: int,
    explicit_order: Iterable[str] | None = None,
) -> DegradationResult:
    """Apply one deterministic topological sample from the frozen physical DAG."""
    image = _validate(cube).copy()
    height, width, bands = image.shape
    requested = _component_map(components)
    applied_order = (_legal_order(requested, seed) if explicit_order is None
                     else _validate_explicit_order(requested, explicit_order))
    records: list[dict[str, Any]] = []
    masks: dict[str, np.ndarray] = {}

    for name in applied_order:
        params = requested[name]
        rng = np.random.default_rng(_seed(seed, name))
        record: dict[str, Any] = {"type": name, "stage": COMPONENT_STAGES[name]}

        if name == "haze":
            low = float(params.get("transmission_min", 0.48))
            high = float(params.get("transmission_max", 0.99))
            spatial_variation = float(params.get("spatial_variation", 0.20))
            spectral = _smooth_curve(rng, bands, low, high)
            spatial = _normalized_field(rng, (height, width), min(height, width) / 6.0) - 0.5
            transmission = np.clip(
                spectral[None, None, :] + spatial_variation * spatial[..., None], 0.05, 1.0
            )
            airlight_mode = str(params.get("airlight_mode", "scene_percentile"))
            if airlight_mode != "scene_percentile":
                raise ValueError(f"unsupported haze airlight_mode: {airlight_mode}")
            percentile = float(params.get("airlight_percentile", 99.5))
            if not 50.0 <= percentile <= 100.0:
                raise ValueError("airlight_percentile must be in [50, 100]")
            scale = float(params.get("airlight_scale", 1.05))
            airlight = np.percentile(image.reshape(-1, bands), percentile, axis=0).astype(np.float32)
            airlight = gaussian_filter1d(airlight, sigma=max(1.0, bands / 80.0), mode="reflect")
            airlight = np.clip(airlight * scale, 0.0, 1.0).astype(np.float32)
            image = image * transmission + airlight[None, None, :] * (1.0 - transmission)
            record.update(
                transmission_min=float(transmission.min()),
                transmission_max=float(transmission.max()),
                spatial_variation=spatial_variation,
                airlight_mode=airlight_mode,
                airlight_min=float(airlight.min()),
                airlight_max=float(airlight.max()),
            )

        elif name == "motion_blur":
            angles = np.random.default_rng(int(params.get("seed", seed))).uniform(0, 180, bands)
            for band, angle in enumerate(angles):
                image[..., band] = convolve(image[..., band], _motion_kernel(7, angle), mode="reflect")
            record.update(length=7, angles_deg=angles.tolist())

        elif name == "spectral_crosstalk":
            source = image
            image = 0.6 * source
            image[..., 1:] += 0.2 * source[..., :-1]
            image[..., :-1] += 0.2 * source[..., 1:]
            # Keep the same total response at the two spectral boundaries.
            image[..., 0] += 0.2 * source[..., 0]
            image[..., -1] += 0.2 * source[..., -1]
            record.update(neighbor_weight=0.2)

        elif name == "optical_blur":
            mode = str(params.get("mode", "gaussian_mtf"))
            if mode != "gaussian_mtf":
                raise ValueError(f"unsupported optical blur mode: {mode}")
            sigma_min = float(params.get("sigma_min", 0.6))
            sigma_max = float(params.get("sigma_max", 1.8))
            sigmas = _smooth_curve(rng, bands, sigma_min, sigma_max)
            image = np.stack(
                [gaussian_filter(image[..., band], float(sigmas[band]), mode="reflect") for band in range(bands)],
                axis=2,
            )
            record.update(mode=mode, sigma_min=sigma_min, sigma_max=sigma_max)

        elif name == "spatial_sampling":
            scale = int(params.get("scale", 2))
            if scale < 2:
                raise ValueError("spatial sampling scale must be >= 2")
            low = zoom(image, (1.0 / scale, 1.0 / scale, 1.0), order=1, mode="reflect", prefilter=False)
            restored = zoom(low, (height / low.shape[0], width / low.shape[1], 1.0), order=3, mode="reflect")
            image = restored[:height, :width, :bands]
            if image.shape != (height, width, bands):
                padded = np.empty((height, width, bands), np.float32)
                padded[:image.shape[0], :image.shape[1]] = image
                padded[image.shape[0]:] = image[-1:]
                padded[:, image.shape[1]:] = padded[:, image.shape[1] - 1:image.shape[1]]
                image = padded
            record.update(scale=scale, observation_shape=list(low.shape))

        elif name in {"multiplicative_stripe", "additive_stripe"}:
            fraction = float(params.get("column_fraction", 0.08))
            count = max(1, min(width, int(round(width * fraction))))
            columns = np.sort(rng.choice(width, size=count, replace=False))
            amplitude = float(params.get("amplitude", 0.12))
            curves = np.stack([_smooth_curve(rng, bands, -amplitude, amplitude) for _ in columns])
            for index, column in enumerate(columns):
                if name == "multiplicative_stripe":
                    image[:, column, :] *= 1.0 + curves[index][None, :]
                else:
                    image[:, column, :] += curves[index][None, :]
            mask = np.zeros((height, width, bands), dtype=bool)
            mask[:, columns, :] = True
            masks[name] = mask
            record.update(columns=columns.tolist(), amplitude=amplitude)

        elif name == "deadline":
            band_fraction = float(params.get("band_fraction", 0.35))
            column_fraction = float(params.get("column_fraction", 0.03))
            band_count = max(1, min(bands, int(round(bands * band_fraction))))
            column_count = max(1, min(width, int(round(width * column_fraction))))
            selected_bands = np.sort(rng.choice(bands, size=band_count, replace=False))
            selected_columns = np.sort(rng.choice(width, size=column_count, replace=False))
            mask = np.zeros((height, width, bands), dtype=bool)
            mask[:, selected_columns[:, None], selected_bands] = True
            image[mask] = float(params.get("response", 0.0))
            masks[name] = mask
            record.update(bands=selected_bands.tolist(), columns=selected_columns.tolist())

        elif name == "gaussian_poisson":
            sigma = _smooth_curve(
                rng,
                bands,
                float(params.get("sigma_min", 0.005)),
                float(params.get("sigma_max", 0.05)),
            )
            peak = float(params.get("poisson_peak", 500.0))
            if peak <= 0:
                raise ValueError("poisson_peak must be positive")
            shot = rng.poisson(np.clip(image, 0.0, 1.0) * peak).astype(np.float32) / peak
            image = shot + rng.normal(size=image.shape).astype(np.float32) * sigma[None, None, :]
            record.update(sigma_per_band=sigma.tolist(), poisson_peak=peak)

        elif name == "impulse":
            fraction = float(params.get("fraction", 0.02))
            mask = rng.random(image.shape) < fraction
            salt = rng.random(image.shape) < 0.5
            image[mask & salt] = 1.0
            image[mask & ~salt] = 0.0
            masks[name] = mask
            record.update(fraction=fraction, affected=int(mask.sum()))

        elif name == "pixel_missing":
            # Sample missing elements independently across space and bands.
            fraction = float(params.get("fraction", 0.15))
            if not 0.0 <= fraction < 1.0:
                raise ValueError("pixel missing fraction must be in [0, 1)")
            mask = rng.random(image.shape) < fraction
            image[mask] = float(params.get("response", 0.0))
            masks[name] = mask
            record.update(actual_fraction=float(mask.mean()),
                          response=float(params.get("response", 0.0)))

        elif name == "band_missing":
            fraction = float(params.get("fraction", 0.15))
            count = max(1, min(bands - 1, int(round(bands * fraction))))
            mode = str(params.get("mode", "contiguous"))
            if mode != "contiguous":
                raise ValueError(f"unsupported band missing mode: {mode}")
            start = int(rng.integers(0, bands - count + 1))
            selected = np.arange(start, start + count)
            mask = np.zeros((height, width, bands), dtype=bool)
            mask[..., selected] = True
            response = float(params.get("response", 0.0))
            image[..., selected] *= response
            masks[name] = mask
            record.update(bands=selected.tolist(), mode=mode, response=response)

        records.append(record)
        image = np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)

    metadata = {
        "version": "2.0",
        "seed": int(seed),
        "shape": [height, width, bands],
        "applied_order": applied_order,
        "stage_order": [COMPONENT_STAGES[name] for name in applied_order],
        "components": records,
        "clean_visible_to_agent": False,
    }
    return DegradationResult(image=image, metadata=metadata, masks=masks)
