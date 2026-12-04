"""Preserve observable missing-band support across a sequence of restoration tools."""
import numpy as np


def original_missing_bands(source):
    image=np.asarray(source['image']);valid=np.asarray(source['valid'],bool)
    spatial=np.asarray(source['spatial_valid'],bool)
    if image.ndim!=3 or valid.shape!=(image.shape[0],) or spatial.shape!=image.shape[1:]:
        raise ValueError('Source support shapes do not match the HSI')
    if not spatial.any():return np.zeros_like(valid)
    missing=(np.max(np.abs(image[:,spatial]),axis=1)<1e-7)&valid
    if missing.sum()==valid.sum():return np.zeros_like(valid)
    return missing


def band_request(source,current):
    if source['image'].shape!=current['image'].shape:raise ValueError('Source/current band grid differs')
    missing=original_missing_bands(source)
    image=np.asarray(current['image']).copy();image[missing]=0
    return dict(current,image=image),missing


def merge_missing_only(current,prediction,missing):
    image=np.asarray(current['image']);prediction=np.asarray(prediction)
    if prediction.shape!=image.shape or not np.isfinite(prediction).all():
        raise ValueError('Invalid band-completion result')
    support=np.asarray(missing,bool)[:,None,None]&np.asarray(current['spatial_valid'],bool)[None]
    return np.where(support,np.clip(prediction,0,1),image).astype(np.float32)
