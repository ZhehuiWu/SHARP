"""Paper thresholds for tool admission and selection regret."""
from math import isfinite

import numpy as np


EPSILON = (0.05, 0.0005, 0.05)
XI = EPSILON
THETA = (0.5, 0.005, 0.5)
ETA = 0.05
REGRET_MULTIPLIER = 1.2
PREFERENCES = ("fidelity_first", "spectral_fidelity", "fast", "low_memory")


def severe_harm(gain, theta=THETA):
    """Gain components are MPSNR, MSSIM, and negative SAM."""
    return bool(np.any(np.asarray(gain) < -np.asarray(theta)))


def tool_admission(rows, settings, *, input_gains=None):
    """Evaluate lower confidence bounds by bootstrapping whole scenes."""
    scenes = {}
    for row in rows:
        scene = row["dataset"], row["scene_id"]
        scenes.setdefault(scene, []).append(
            (row["mpsnr_gain_db"], row["mssim_change"], -row["sam_change_deg"]))
    if len(scenes) < 2:
        return dict(passed=False, reason="Insufficient independent validation scenes")
    scene_arrays = [np.asarray(values, dtype=np.float64) for values in scenes.values()]
    gain = np.concatenate(scene_arrays)
    if not np.isfinite(gain).all():
        raise ValueError("Tool admission needs all three validation metrics")
    harm_gains = gain if input_gains is None else np.asarray(input_gains, dtype=np.float64)
    if harm_gains.shape != gain.shape or not np.isfinite(harm_gains).all():
        raise ValueError("Severe-harm measurement needs all three metrics for every input")
    sums = np.stack([array.sum(axis=0) for array in scene_arrays])
    counts = np.array([len(array) for array in scene_arrays])
    rng = np.random.default_rng(0)
    indices = rng.integers(len(scenes), size=(settings["bootstrap_replicates"], len(scenes)))
    samples = sums[indices].sum(axis=1) / counts[indices].sum(axis=1, keepdims=True)
    lower = np.percentile(samples, settings["lower_percentile"], axis=0)
    harm = np.any(harm_gains < -np.asarray(settings["theta"]), axis=1).mean()
    passed = (np.any(lower >= settings["epsilon"]) and np.all(lower >= -np.asarray(settings["xi"]))
              and harm <= settings["eta"])
    return dict(passed=bool(passed), scenes=len(scenes), lower_bound=lower.tolist(),
                severe_harm_rate=float(harm), reason=None if passed else "Gain, tolerance or harm-rate gate failed")


def regret_thresholds(current, after_retraining, multiplier=REGRET_MULTIPLIER):
    """Compare per-preference calibration regret with its value after the last retraining."""
    if set(current) != set(PREFERENCES) or set(after_retraining) != set(PREFERENCES):
        raise ValueError("Selection regret needs calibration evidence for all four preferences")
    thresholds = {}
    for preference in PREFERENCES:
        measured, reference = current[preference], after_retraining[preference]
        if not all(isfinite(value) and value >= 0 for value in (measured, reference)):
            raise ValueError("Selection regret must be finite and nonnegative")
        thresholds[preference] = multiplier * reference
    return thresholds, [preference for preference in PREFERENCES if current[preference] > thresholds[preference]]
