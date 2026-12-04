"""Native bridge with the same leaf-mask compatibility as the factory runtime."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def compact_views(bands, width=60):
    if bands < width:
        raise ValueError('At least 60 native bands required')
    if bands == width:
        return (tuple(range(bands)),)

    phases = int(np.ceil(bands / (width - 2)))
    result = []
    for phase in range(phases):
        selected = set(range(phase, bands, phases))
        selected.update((0, bands - 1))
        remaining = np.array(sorted(set(range(bands)) - selected), int)
        missing = width - len(selected)
        if missing < 0:
            raise ValueError('Compact view exceeds tool width')
        if missing:
            selected.update(remaining[np.rint(np.linspace(0, len(remaining) - 1, missing)).astype(int)])
        if len(selected) != width:
            raise ValueError('Wrong fixed tool width')
        result.append(tuple(sorted(selected)))

    if np.any(np.bincount(np.concatenate(result), minlength=bands) == 0):
        raise ValueError('Uncovered native bands')
    return tuple(result)


def fast_parent_forward(self, x, w, v, s):
    """Exact head bypass without computing unused quantiles and head features."""
    import torch
    mask=v.bool()[:,:,None,None]&s.bool()[:,None]
    base = self.parent(x, w, v, s)
    missing=(torch.where(mask,x,0).abs().flatten(2).amax(2)<1e-8)&v
    # Match the frozen top-level prepare()'s band fill and operation order.
    for i in range(len(x)):
        good = torch.where(v[i] & ~missing[i])[0]
        good = good[torch.argsort(w[i, good])]
        if not len(good):
            continue
        for j in torch.where(missing[i])[0]:
            pos=torch.searchsorted(w[i,good].contiguous(),w[i,j])
            left = good[(pos - 1).clamp(0, len(good) - 1)]
            right = good[pos.clamp(0, len(good) - 1)]
            ratio=((w[i,j]-w[i,left])/(w[i,right]-w[i,left]).clamp_min(1e-6)).clamp(0,1)
            base[i,j]=base[i,left]*(1-ratio)+base[i,right]*ratio
    return torch.where(mask,base,x)


def _linear_weights(source, target):
    """Build the same endpoint-clamped linear map used by the 160-anchor baselines."""
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if source.ndim != 1 or len(source) < 2 or np.any(np.diff(source) <= 0):
        raise ValueError('Spectral coordinates must be strictly increasing')
    right = np.searchsorted(source, target, side='right').clip(1, len(source)-1)
    left = right - 1
    fraction = ((target-source[left]) /
                np.maximum(source[right]-source[left], 1e-12)).clip(0, 1)
    result = np.zeros((len(target), len(source)), np.float32)
    rows = np.arange(len(target))
    result[rows, left] = 1.0-fraction
    result[rows, right] += fraction
    return result


def anchor_phase_restore(call, image, wave, valid, spatial, anchor_count=160):
    """Run a fixed-width tool on 160-anchor phases and return native bands."""
    import torch
    from native_tool_bridge import spectral_views
    bands = image.shape[1]
    wave = wave.reshape(-1)
    valid = valid.reshape(-1).bool()
    if bands != len(wave) or not bool(valid.all()):
        raise ValueError('Anchor phase mapping requires reviewed valid native bands')
    native_wave = wave.detach().float().cpu().numpy()
    anchors = np.linspace(float(native_wave[0]), float(native_wave[-1]),
                          anchor_count, dtype=np.float32)
    to_anchor = torch.as_tensor(_linear_weights(native_wave, anchors),
                                device=image.device, dtype=image.dtype)
    to_native = torch.as_tensor(_linear_weights(anchors, native_wave),
                                device=image.device, dtype=image.dtype)
    anchor = (to_anchor @ image.flatten(2)).reshape(1, anchor_count,
                                                      image.shape[-2], image.shape[-1])
    anchor_wave = torch.as_tensor(anchors, device=image.device,
                                  dtype=wave.dtype)
    output = torch.zeros_like(anchor)
    count = torch.zeros((1, anchor_count, 1, 1), device=image.device,
                        dtype=image.dtype)
    for view in spectral_views(anchor_count):
        index = torch.as_tensor(view, device=image.device)
        part = call(anchor[:, index].contiguous(),
                    anchor_wave[index][None],
                    torch.ones((1, len(view)), device=image.device, dtype=torch.bool),
                    spatial)
        if part.shape != anchor[:, index].shape or not torch.isfinite(part).all():
            raise ValueError('Invalid fixed-width anchor phase output')
        output[:, index] += part
        count[:, index] += 1
    if not bool(torch.all(count > 0)):
        raise ValueError('Incomplete anchor phase coverage')
    restored = output/count
    return (to_native @ restored.flatten(2)).reshape_as(image)


def load_tool(checkpoint_path,device):
    import torch
    from native_tool_bridge import spectral_views
    spec=json.loads(Path('/work/bridge_spec.json').read_text())
    source = Path(spec['original_module'])
    sys.path.insert(0, str(source.parent))
    definition=importlib.util.spec_from_file_location('frozen_compact_candidate',source)
    module = importlib.util.module_from_spec(definition)
    sys.modules[definition.name] = module
    definition.loader.exec_module(module)
    variant=spec.get('variant','original')
    if variant=='parent_fast':module.Adapter.forward=fast_parent_forward
    elif variant=='haze_raw':module.Specialist.forward=lambda self,x,w,v,s:self.base(x,w,v,s)
    elif variant!='original':raise ValueError('Unknown execution variant')
    original=module.load_tool(checkpoint_path,device)
    counts={'tool_calls':0}
    def call(x,w,v,s):
        from runtime import restore_with_band_mask_compat
        counts['tool_calls']+=1
        return restore_with_band_mask_compat(original,x,w,v,s)
    def restore(image,wave,valid,spatial):
        counts['tool_calls']=0
        if spec.get('spectral') == 'anchor_phases160':
            output = anchor_phase_restore(call, image, wave, valid, spatial)
            restore.last_tool_calls=counts['tool_calls']
            return output
        if spec['spatial'] != 'full':
            raise ValueError('Full-frame input is required for this spectral mapping')
        bands = image.shape[1]
        wave = wave.reshape(1, bands)
        valid = valid.reshape(1, bands).bool()
        if not bool(valid.all()):
            raise ValueError('Reviewed valid bands required')
        views = compact_views(bands) if spec.get('spectral') == 'compact60' else spectral_views(bands)
        output = torch.zeros_like(image)
        count = torch.zeros((1, bands, 1, 1), device=image.device, dtype=image.dtype)
        for view in views:
            index = torch.as_tensor(view, device=image.device)
            output[:, index] += call(image[:, index].contiguous(), wave[:, index], valid[:, index], spatial)
            count[:, index] += 1
        restore.last_tool_calls = counts['tool_calls']
        return output / count
    restore.last_tool_calls=0
    return restore
