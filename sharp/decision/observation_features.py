"""Statistics expected by the paper's frozen checkpoint."""
import numpy as np


def feature_vector(image, wave, valid, spatial):
    """Observed spatial/spectral statistics; unknown wavelengths stay nonphysical."""
    x = np.nan_to_num(np.asarray(image, np.float32))
    valid, spatial = np.asarray(valid, bool), np.asarray(spatial, bool)
    x = x[valid]

    wavelength_known = wave is not None
    if wavelength_known:
        w = np.asarray(wave, np.float32)[valid]
        order = np.argsort(w)
        x, w = x[order], w[order]
        coordinate = w
        wavelength_features = w / 2500
        endpoints = (w[0] / 2500, w[-1] / 2500)
    else:
        # Relative channel positions preserve order without inventing nm values.
        coordinate = np.linspace(0., 1., len(x), dtype=np.float32)
        wavelength_features = np.zeros(len(x), dtype=np.float32)
        endpoints = (0., 0.)

    values = x[:, spatial]
    mean, std = values.mean(1), values.std(1)
    zero = (np.abs(values) < 1e-6).mean(1)
    gx = np.abs(np.diff(x, axis=-1)).mean((1, 2))
    gy = np.abs(np.diff(x, axis=-2)).mean((1, 2))
    delta = np.r_[0., np.abs(np.diff(mean))]
    stats = np.stack((mean, std, zero, gx, gy, delta, wavelength_features), 1)
    grid = np.linspace(coordinate[0], coordinate[-1], 32)
    spectrum = np.stack(
        [np.interp(grid, coordinate, stats[:, i]) for i in range(7)], 1
    ).reshape(-1)

    maps = np.stack((x.mean(0), x.std(0), (np.abs(x) < 1e-6).mean(0)))
    rows, cols = np.linspace(0, x.shape[1]-1, 8).astype(int), np.linspace(0, x.shape[2]-1, 8).astype(int)
    layout = maps[:, rows][:, :, cols].reshape(-1)

    extra = [endpoints[0], endpoints[1], len(x)/400, float(spatial.mean())]
    return np.nan_to_num(np.r_[spectrum, layout, extra]).astype(np.float32)
