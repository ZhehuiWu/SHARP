"""Source-aligned QSFL port; MATLAB/Octave numerical parity is not certified.

Reference: Yang et al., Remote Sensing 9(4):305 (2017), author's QSFL code.
Keep the original per-band normalization and AVIRIS template unchanged.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage, signal, special
from scipy.io import loadmat


ALPHA = np.arange(200, 10001, dtype=np.float64) / 1000
RATIO = np.exp(2 * special.gammaln(2 / ALPHA)
               - special.gammaln(1 / ALPHA) - special.gammaln(3 / ALPHA))


def gaussian(shape, sigma):
    axes = [np.arange(n, dtype=np.float64) - (n - 1) / 2 for n in shape]
    yy, xx = np.meshgrid(*axes, indexing="ij")
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel[kernel < np.finfo(float).eps * kernel.max()] = 0
    return kernel / kernel.sum()


def imfilter(image, kernel):
    # MATLAB anchors an even kernel at its upper/left central element.
    origin = tuple(-1 if n % 2 == 0 else 0 for n in kernel.shape)
    return ndimage.correlate(image, kernel, mode="nearest", origin=origin)


def aggd(values):
    values = np.asarray(values, np.float64).reshape(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        left = np.sqrt(np.mean(values[values < 0] ** 2)) if np.any(values < 0) else np.nan
        right = np.sqrt(np.mean(values[values > 0] ** 2)) if np.any(values > 0) else np.nan
        ratio = left / right
        rhat = np.mean(np.abs(values)) ** 2 / np.mean(values ** 2)
        normalized = rhat * (ratio ** 3 + 1) * (ratio + 1) / (ratio ** 2 + 1) ** 2
    alpha = ALPHA[np.argmin((RATIO - normalized) ** 2)]
    multiplier = np.exp(.5 * (special.gammaln(1 / alpha) - special.gammaln(3 / alpha)))
    return np.array([alpha, left * multiplier, right * multiplier])


def weibull(values):
    """Two-parameter positive-support Weibull MLE, MATLAB wblfit ordering."""
    values = np.asarray(values, np.float64).reshape(-1)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Weibull samples must be finite and positive")
    logx = np.log(values)
    spread = logx.std()
    if spread < 1e-12:
        raise ValueError("Degenerate Weibull sample")
    shape = 1.2 / spread
    center = logx.max()
    shifted = logx - center
    for _ in range(100):
        weights = np.exp(shape * shifted)
        weights /= weights.sum()
        weighted = np.sum(weights * logx)
        variance = np.sum(weights * (logx - weighted) ** 2)
        equation = 1 / shape + logx.mean() - weighted
        derivative = -1 / shape ** 2 - variance
        update = shape - equation / derivative
        if update <= 0:
            update = shape / 2
        if abs(update - shape) <= 1e-10 * max(1., shape):
            shape = update
            break
        shape = update
    scale = np.exp(center + (special.logsumexp(shape * shifted) - np.log(len(values))) / shape)
    return np.array([scale, shape])


def derivative(sigma):
    half = int(np.ceil(3 * sigma))
    axis = np.arange(-half, half + 1)
    x, y = np.meshgrid(axis, axis)
    base = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    return x * base, y * base


def log_gabors(rows, cols, minimum, sigma=.55, mult=1.31, angular=1.10):
    def coordinate(n):
        return (np.arange(-(n // 2), n // 2 + 1) / (n - 1) if n % 2
                else np.arange(-n // 2, n // 2) / n)
    x, y = np.meshgrid(coordinate(cols), coordinate(rows))
    radius = np.fft.ifftshift(np.sqrt(x * x + y * y))
    theta = np.fft.ifftshift(np.arctan2(-y, x))
    radius[0, 0] = 1
    filters = []
    for scale in range(3):
        radial = np.exp(-np.log(radius * minimum * mult ** scale) ** 2 / (2 * np.log(sigma) ** 2))
        radial[0, 0] = 0
        for orientation in range(4):
            angle = orientation * np.pi / 4
            distance = np.abs(np.arctan2(np.sin(theta - angle), np.cos(theta - angle)))
            filters.append(radial * np.exp(-distance ** 2 / (2 * (np.pi / 4 / angular) ** 2)))
    return filters


def block_feature(block):
    features = []
    alpha, left, right = aggd(block[..., 0])
    features.extend((alpha, (left + right) / 2))
    for shift in ((0, 1), (1, 0), (1, 1), (1, -1)):
        alpha, left, right = aggd(block[..., 0] * np.roll(block[..., 0], shift, axis=(0, 1)))
        mean = (right - left) * np.exp(special.gammaln(2 / alpha) - special.gammaln(1 / alpha))
        features.extend((alpha, mean, left, right))
    for channel in range(1, 4):
        features.extend(weibull(block[..., channel]))
    for channel in range(4, 7):
        features.extend((block[..., channel].mean(), block[..., channel].var(ddof=1)))
    for channel in range(7, 85):
        alpha, left, right = aggd(block[..., channel])
        features.extend((alpha, (left + right) / 2))
    for channel in range(85, 109):
        features.extend(weibull(block[..., channel]))
    return np.asarray(features)


def spectral_feature(block):
    window = gaussian((7, 1), 11 / 6)[:, 0]
    mean = ndimage.correlate1d(block, window, axis=-1, mode="nearest")
    variance = np.abs(ndimage.correlate1d(block * block, window, axis=-1, mode="nearest") - mean * mean)
    return aggd((block - mean) / (np.sqrt(variance) + .02))


def features(cube):
    """HWC cube, already normalized as in testing/main.m."""
    height, width, bands = cube.shape
    height, width = height // 64 * 64, width // 64 * 64
    if min(height, width) < 64 or bands < 30:
        raise ValueError("Author example requires >=64x64 and >=30 valid ordered bands")
    cube = cube[:height, :width].astype(np.float64)
    rgb = cube[..., [29, 19, 9]]
    transform = np.array([[.3, .04, -.35], [.34, -.6, .17], [.06, .63, .27]])
    opponent = rgb @ transform.T
    spatial = []
    blocks = [(r, c) for c in range(width // 64) for r in range(height // 64)]
    for level in (1, 2):
        kernel = gaussian((5, 5), 5 / 6)
        intensity = opponent[..., 2]
        mean = imfilter(intensity, kernel)
        variance = np.abs(imfilter(intensity ** 2, kernel) - mean ** 2)
        dx, dy = derivative(1.66 / level ** .28)
        differentiator = dx + 1j * dy
        partials = [signal.convolve2d(opponent[..., j], differentiator, mode="same") for j in range(3)]
        eps = np.finfo(float).eps
        logs = np.log(rgb + .00001)
        logs -= logs.mean(axis=(0, 1), keepdims=True)
        channels = [(intensity - mean) / (np.sqrt(variance) + 1)]
        channels += [np.abs(x) + eps for x in partials]
        channels += [logs.sum(-1) / np.sqrt(3),
                     (logs[..., 0] + logs[..., 1] - 2 * logs[..., 2]) / np.sqrt(6),
                     (logs[..., 0] - logs[..., 1]) / np.sqrt(2)]
        for partial in partials:
            channels.extend((partial.real, partial.imag))
        spectrum = np.fft.fft2(intensity)
        responses, gradients, magnitudes = [], [], []
        for filt in log_gabors(*intensity.shape, 2.4 / level ** .87):
            response = np.fft.ifft2(filt * spectrum)
            for value in (response.real, response.imag):
                responses.append(value)
                gradient = signal.convolve2d(value, differentiator, mode="same")
                gradients.extend((gradient.real, gradient.imag))
                magnitudes.append(np.abs(gradient) + eps)
        channels += responses + gradients + magnitudes
        composite = np.stack(channels, axis=-1)
        size = 64 // level
        spatial.append(np.stack([block_feature(composite[r * size:(r + 1) * size,
                                                          c * size:(c + 1) * size]) for r, c in blocks]))
        down = gaussian((6, 6), .9)
        opponent = np.stack([imfilter(opponent[..., j], down)[::2, ::2] for j in range(3)], -1)
        rgb = np.stack([imfilter(rgb[..., j], down)[::2, ::2] for j in range(3)], -1)
    spectral = np.stack([spectral_feature(cube[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64])
                         for r, c in blocks])
    combined = np.concatenate(spatial + [spectral], axis=1)
    # Author removes MATLAB columns 237:276 and 3:42, in that order.
    keep = np.ones(471, bool)
    keep[236:276] = False
    keep[2:42] = False
    return combined[:, keep]


class QSFL:
    def __init__(self, template):
        path = Path(template)
        self.mean, self.covariance, self.center, self.projection = loadmat(path)["templateModel"].ravel()
        self.mean = self.mean.reshape(-1)
        self.center = self.center.reshape(-1)

    def score(self, chw, return_details=False, constant_band="error"):
        image = np.asarray(chw, np.float32)
        if image.ndim != 3 or not np.isfinite(image).all():
            raise ValueError("Expected finite CHW")
        if constant_band not in ("error", "zero"):
            raise ValueError("constant_band must be 'error' or 'zero'")
        low = image.min(axis=(1, 2), keepdims=True)
        span = image.max(axis=(1, 2), keepdims=True) - low
        constant = span == 0
        if np.any(constant) and constant_band == "error":
            raise ValueError("Author normalization undefined on constant bands")
        span = np.where(constant, 1., span)
        # main.m normalizes first, then explicitly casts to single for computequality.
        normalized = ((image - low) / span).astype(np.float32).transpose(1, 2, 0)
        raw = features(normalized)
        raw[np.isinf(raw)] = 10000
        projected = (raw - self.center) @ self.projection
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(projected, axis=0)
        mean = np.nan_to_num(mean, nan=2000.)
        # Covariance requires at least two finite feature blocks.
        if len(projected) < 2 or not np.isfinite(projected).all():
            raise ValueError("Insufficient blocks or nonfinite PCA; source path requires inspection")
        covariance = np.cov(projected, rowvar=False, ddof=1)
        inverse = np.linalg.pinv((self.covariance + covariance) / 2)
        error = projected - self.mean
        quadratic = np.einsum("ni,ij,nj->n", error, inverse, error)
        if quadratic.min() < -1e-6:
            raise ValueError("Invalid template distance")
        value = float(np.sqrt(np.maximum(quadratic, 0)).mean())
        if return_details:
            return value, dict(blocks=len(raw), raw_features=raw.shape[1],
                               pca_features=projected.shape[1], spectral_features=raw[:, -3:].mean(0).tolist(),
                               constant_band_count=int(constant.sum()))
        return value
