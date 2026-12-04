"""Original full-image metrics with bounded temporary spectral arrays."""
import numpy as np
from skimage.metrics import structural_similarity


def cube(value, bands):
    tensor = hasattr(value, 'detach')
    if tensor:
        value = value.detach().float().cpu().numpy()
    value = np.asarray(value)
    if value.ndim == 4:
        if value.shape[0] != 1:
            raise ValueError('Expected one cube')
        value = value[0]
    if value.ndim != 3:
        raise ValueError('Expected CHW or HWC')
    if value.shape[0] == bands and (value.shape[2] != bands or tensor):
        value = value.transpose(1, 2, 0)
    if value.shape[2] != bands:
        raise ValueError('Spectral mask and cube differ')
    return value


def evaluate_original_pair(reference, prediction, valid_band_mask, spatial_valid_mask):
    spectral = np.asarray(valid_band_mask, bool)
    spatial = np.asarray(spatial_valid_mask, bool)
    if spectral.ndim != 1 or not spectral.any() or spatial.ndim != 2 or not spatial.any():
        raise ValueError('Expected nonempty spectral and spatial support')
    reference, prediction = cube(reference, len(spectral)), cube(prediction, len(spectral))
    if reference.shape != prediction.shape or reference.shape[:2] != spatial.shape:
        raise ValueError('Cube/support shapes differ')
    yy, xx = np.nonzero(spatial)
    top, left, bottom, right = yy.min(), xx.min(), yy.max()+1, xx.max()+1
    local = spatial[top:bottom, left:right]
    mse, ssim = [], []
    # Each band remains a full image, including the original SSIM boundary rule.
    for band in np.flatnonzero(spectral):
        r = np.clip(np.asarray(reference[..., band], np.float64), 0, 1)
        p = np.clip(np.asarray(prediction[..., band], np.float64), 0, 1)
        mse.append(float(((r-p)**2)[spatial].mean()))
        _, image = structural_similarity(r[top:bottom, left:right], p[top:bottom, left:right],
                                         data_range=1., full=True)
        ssim.append(float(image[local].mean()))
    sam, sid = [], []
    # SAM and SID use every valid pixel and band; this is not patch averaging.
    for begin in range(0, len(yy), 2048):
        y, x = yy[begin:begin+2048], xx[begin:begin+2048]
        r = np.clip(reference[y, x][:, spectral].astype(np.float64), 0, 1)
        p = np.clip(prediction[y, x][:, spectral].astype(np.float64), 0, 1)
        denominator = np.maximum(np.linalg.norm(r, axis=1)*np.linalg.norm(p, axis=1), 1e-12)
        cosine = np.sum(r*p, axis=1)/denominator
        sam.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        rd = (r+1e-8)/np.maximum(r.sum(1, keepdims=True), 1e-8)
        pd = (p+1e-8)/np.maximum(p.sum(1, keepdims=True), 1e-8)
        sid.append(np.sum(rd*np.log(rd/pd)+pd*np.log(pd/rd), axis=1))
    mse = np.asarray(mse)
    psnr = -10*np.log10(np.maximum(mse, 1e-12))
    return dict(cube_psnr_db=float(-10*np.log10(max(float(mse.mean()), 1e-12))),
        mpsnr_db=float(psnr.mean()), mssim=float(np.mean(ssim)),
        sam_deg=float(np.concatenate(sam).mean()), sid=float(np.concatenate(sid).mean()),
        worst_decile_psnr_db=float(np.quantile(psnr, .1)), evaluated_bands=int(spectral.sum()),
        evaluated_pixels=len(yy), full_height=spatial.shape[0], full_width=spatial.shape[1])


def restoration_from_pairs(before, after):
    severe = (after['cube_psnr_db'] < before['cube_psnr_db']-.5
        or after['sam_deg'] > before['sam_deg']+2.
        or (after['worst_decile_psnr_db'] < before['worst_decile_psnr_db']-1.
            and after['cube_psnr_db'] < before['cube_psnr_db']+.5))
    return dict(after, input_mpsnr_db=before['mpsnr_db'],
        mpsnr_gain_db=after['mpsnr_db']-before['mpsnr_db'], severe_harm=bool(severe))


def evaluate_original_restoration(reference, degraded, prediction, valid_band_mask, spatial_valid_mask):
    before = evaluate_original_pair(reference, degraded, valid_band_mask, spatial_valid_mask)
    after = evaluate_original_pair(reference, prediction, valid_band_mask, spatial_valid_mask)
    return restoration_from_pairs(before, after)
