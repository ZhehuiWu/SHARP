"""VCA, fully constrained least squares, and matched Samson metrics."""
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


def vca(pixels, count, seed):
    """Extract endmembers from columns of a B-by-N pixel matrix."""
    centered = pixels - pixels.mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(centered @ centered.T / pixels.shape[1])
    projection = vectors[:, -(count - 1):].T @ centered
    scale = np.linalg.norm(projection, axis=0).max()
    if scale <= 1e-12:
        raise ValueError("VCA needs spectrally distinct pixels")
    projection = np.vstack((projection, np.full(pixels.shape[1], scale)))
    rng = np.random.default_rng(seed)
    selected = []
    for _ in range(count):
        direction = rng.standard_normal(count)
        if selected:
            q, _ = np.linalg.qr(projection[:, selected], mode="reduced")
            direction -= q @ (q.T @ direction)
        scores = np.abs(direction @ projection)
        scores[selected] = -np.inf
        selected.append(int(np.argmax(scores)))
    return pixels[:, selected]


def fcls(endmembers, pixels):
    """Solve the small-K simplex problem by checking all active supports."""
    count = endmembers.shape[1]
    gram = endmembers.T @ endmembers
    cross = endmembers.T @ pixels
    best = np.full(pixels.shape[1], np.inf)
    abundance = np.zeros((count, pixels.shape[1]))
    for size in range(1, count + 1):
        for support in combinations(range(count), size):
            active = list(support)
            block = gram[np.ix_(active, active)]
            kkt = np.ones((size + 1, size + 1))
            kkt[:-1, :-1], kkt[-1, -1] = block, 0
            rhs = np.vstack((cross[active], np.ones(pixels.shape[1])))
            weights = np.linalg.lstsq(kkt, rhs, rcond=1e-12)[0][:-1]
            eligible = np.flatnonzero(np.all(weights >= -1e-9, axis=0))
            weights = np.maximum(weights[:, eligible], 0)
            weights /= weights.sum(axis=0)
            loss = np.sum(weights * (block @ weights - 2 * cross[np.ix_(active, eligible)]), axis=0)
            improved = loss < best[eligible]
            columns = eligible[improved]
            best[columns] = loss[improved]
            abundance[:, columns] = 0
            abundance[np.ix_(active, columns)] = weights[:, improved]
    return abundance


def score(image, endmembers, abundance, valid, spatial, seed):
    count = endmembers.shape[1] if endmembers.ndim == 2 else 0
    if count != 3 or endmembers.shape != (image.shape[0], count):
        raise ValueError("Samson endmembers must have shape [B,3]")
    if abundance.shape != (count, *image.shape[1:]):
        raise ValueError("Samson abundances must have shape [3,H,W]")
    if valid.sum() < count or spatial.sum() < count:
        raise ValueError("VCA needs at least three valid bands and pixels")
    reference = np.asarray(endmembers[valid], dtype=np.float64)
    reference_abundance = np.asarray(abundance[:, spatial], dtype=np.float64)
    if (not np.isfinite(reference).all() or np.any(np.linalg.norm(reference, axis=0) <= 1e-12)
            or not np.isfinite(reference_abundance).all()
            or not np.allclose(reference_abundance.sum(axis=0), 1, atol=1e-4)
            or np.min(reference_abundance) < -1e-6):
        raise ValueError("Invalid Samson reference spectra or abundance maps")
    pixels = np.asarray(image[valid][:, spatial], dtype=np.float64)
    estimated = vca(pixels, count, seed)
    estimated_abundance = fcls(estimated, pixels)
    norms = np.linalg.norm(reference, axis=0)[:, None] * np.linalg.norm(estimated, axis=0)
    angles = np.degrees(np.arccos(np.clip(reference.T @ estimated / np.maximum(norms, 1e-15), -1, 1)))
    reference_ids, estimated_ids = linear_sum_assignment(angles)
    aligned = np.empty_like(estimated_abundance)
    aligned[reference_ids] = estimated_abundance[estimated_ids]
    maps = np.zeros_like(abundance, dtype=np.float32)
    maps[:, spatial] = aligned
    metrics = dict(sad_deg=float(angles[reference_ids, estimated_ids].mean()),
                   rmse=float(np.sqrt(np.mean((aligned - reference_abundance) ** 2))))
    return metrics, maps
