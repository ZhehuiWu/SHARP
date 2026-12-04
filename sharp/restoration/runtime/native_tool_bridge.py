"""Versioned, label-free native-band execution for legacy 60-band tools."""
from functools import lru_cache
import numpy as np


VERSION = 'LEGACY60_FULL_SPAN_OVERLAP_SPATIAL128_V1'


@lru_cache(maxsize=64)
def spectral_views(bands, width=60):
    """Cover every native band without interpolating away narrow features."""
    if bands < width:
        raise ValueError('Legacy bridge requires at least 60 valid bands')
    if bands == width:
        return (tuple(range(bands)),)
    phases = int(np.ceil(2 * bands / (width-2)))
    residue = np.arange(bands) % phases
    views = []
    for phase in range(phases):
        selected = set(np.flatnonzero((residue == phase) |
                                     (residue == (phase + 1) % phases)).tolist())
        # Keep the full wavelength span in every view; fill to exactly 60.
        selected.update((0, bands - 1))
        remaining = np.array(sorted(set(range(bands)) - selected), int)
        missing = width - len(selected)
        if missing < 0:
            raise ValueError('Spectral view exceeds the fixed tool width')
        if missing:
            selected.update(remaining[np.rint(np.linspace(0, len(remaining)-1,
                                                         missing)).astype(int)].tolist())
        if len(selected) != width:
            raise ValueError('Invalid spectral view width')
        views.append(tuple(sorted(selected)))
    coverage = np.bincount(np.concatenate(views), minlength=bands)
    if np.any(coverage < 2):
        raise ValueError('Native spectral coverage must be at least two')
    return tuple(views)


def starts(length, core=128, stride=96):
    if length <= core:
        return [0]
    return sorted(set(range(0, length-core+1, stride)) | {length-core})


def restore_tensor(restore, image, wavelengths, valid, spatial, core=128):
    """Run a frozen tool on exact observed bands, preserving invalid entries."""
    import torch
    if image.ndim != 4 or len(image) != 1:
        raise ValueError('Bridge expects one NCHW observation')
    bands, height, width = image.shape[1:]
    wave = wavelengths.reshape(1, bands)
    mask = valid.reshape(1, bands).bool()
    spatial = spatial.reshape(1, height, width).bool()
    if not torch.isfinite(wave).all() or not torch.all(wave[:, 1:] > wave[:, :-1]):
        raise ValueError('Physical wavelengths must be finite and increasing')
    if not bool(mask.all()):
        # Reviewed native views must remove entire invalid bands upstream.
        raise ValueError('Bridge requires a reviewed valid-band view')
    if bands == 60:
        return restore(image, wave, mask, spatial)
    output = torch.zeros_like(image)
    count = torch.zeros_like(image)
    ch, cw = min(core, height), min(core, width)
    taper_y = torch.minimum(torch.arange(1, ch+1, device=image.device),
                            torch.arange(ch, 0, -1, device=image.device)).to(image.dtype)
    taper_x = torch.minimum(torch.arange(1, cw+1, device=image.device),
                            torch.arange(cw, 0, -1, device=image.device)).to(image.dtype)
    taper = taper_y[:, None] * taper_x[None, :]
    for selected in spectral_views(bands):
        indices = torch.as_tensor(selected, device=image.device)
        for y in starts(height, core, max(1, core*3//4)):
            for x in starts(width, core, max(1, core*3//4)):
                tile = image[:, indices, y:y+ch, x:x+cw].contiguous()
                area = spatial[:, y:y+ch, x:x+cw].contiguous()
                result = restore(tile, wave[:, indices], mask[:, indices], area)
                if result.shape != tile.shape or not torch.isfinite(result).all():
                    raise ValueError('Legacy tool returned an invalid bridge result')
                output[:, indices, y:y+ch, x:x+cw] += result * taper
                count[:, indices, y:y+ch, x:x+cw] += taper
    if not bool(torch.all(count > 0)):
        raise ValueError('Incomplete spectral/spatial coverage')
    result = output / count
    return torch.where(mask[:, :, None, None] & spatial[:, None], result, image)


def restore_numpy(restore, image, wave):
    """Adapt the original transfer pool; each original tool still sees 64x64x60."""
    image = np.asarray(image, np.float32)
    bands = image.shape[-1]
    if image.shape[:2] != (64, 64) or np.shape(wave) != (bands,):
        raise ValueError('Transfer bridge requires a 64x64 native tile')
    if bands == 60:
        return restore(image, wave)
    result, count = np.zeros_like(image), np.zeros(bands, np.float32)
    for selected in spectral_views(bands):
        indices = np.asarray(selected, int)
        value = restore(np.ascontiguousarray(image[..., indices]), wave[indices])
        if value.shape != (64, 64, 60) or not np.isfinite(value).all():
            raise ValueError('Invalid original transfer tool output')
        result[..., indices] += value
        count[indices] += 1
    return result / count[None, None]


def load_tool(checkpoint_path, device):
    """Sandbox entry: load the sealed original tool, then wrap its public API."""
    import importlib.util
    import json
    from pathlib import Path
    import sys
    spec = json.loads(Path('/work/bridge_spec.json').read_text())
    path = Path(spec['original_module'])
    sys.path.insert(0, str(path.parent))
    module_spec = importlib.util.spec_from_file_location('legacy_native_bridge_tool', path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    restore = module.load_tool(checkpoint_path, device)
    return lambda image, wave, valid, spatial: restore_tensor(
        restore, image, wave, valid, spatial, core=spec['spatial_core'])
