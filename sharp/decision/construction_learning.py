"""Fit and calibrate the shared decision model from measured tool responses."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .calibrated_shared_quality import CalibratedPolicy, CONSTRUCTION_VERSION
from .construction import ETA, PREFERENCES, severe_harm
from .shared_decision import SCALES, SharedDecision
from ..restoration.sequential_execution import PROFILES


@dataclass
class Response:
    source: np.ndarray
    before: np.ndarray
    after: np.ndarray
    domain: str
    action: int
    gain: np.ndarray


class ConstructionPolicy(CalibratedPolicy):
    """Use the same prediction and assessment path as the packaged policy."""
    def __init__(self, model, mean, scale):
        self.model, self.mean, self.scale = model, mean, scale
        self.risk_logit_offset, self.scales = 0., SCALES
        self.model.eval()


def selection_regret(measurements):
    """Compute Eq. (5) using the actual choice at each eligible state."""
    result = {}
    for preference in PREFERENCES:
        weights = np.asarray(PROFILES[preference])
        gaps = []
        for actions, chosen in measurements[preference]:
            utilities = {action: float(weights @ gain) for action, gain in actions.items()}
            gaps.append(max(utilities.values()) - utilities[chosen])
        result[preference] = float(np.mean(gaps)) if gaps else 0.
    return result


def tensors(rows, mean, scale):
    if not rows:
        raise ValueError("Decision training requires measured tool responses")
    return (
        *(torch.as_tensor((np.stack([getattr(row, field) for row in rows]) - mean) / scale,
                          dtype=torch.float32) for field in ("source", "before", "after")),
        torch.tensor([row.action for row in rows], dtype=torch.long),
        torch.tensor([("S1", "S2").index(row.domain) for row in rows], dtype=torch.long),
        torch.as_tensor(np.stack([row.gain for row in rows]) / SCALES, dtype=torch.float32),
        torch.tensor([severe_harm(row.gain * np.array([1., 1., -1.])) for row in rows],
                     dtype=torch.float32),
    )


def calibrated_risk(policy, rows, settings):
    """Choose the widest observed risk cutoff meeting the calibration harm bound."""
    data = tensors(rows, policy.mean, policy.scale)
    with torch.inference_mode():
        outputs = [policy.model(*(value[i:i + 512] for value in data[:5]))
                   for i in range(0, len(rows), 512)]
    pre, post, risk_pre, risk_post = [torch.cat([part[i] for part in outputs]).numpy() for i in range(4)]
    pre, post = pre * SCALES, post * SCALES
    predicted_risk = torch.from_numpy(np.maximum(risk_pre, risk_post)).sigmoid().numpy()
    harmed = data[6].numpy().astype(bool)
    bounds = np.array([.05, .0005, .1])
    signs = np.array([1., 1., -1.])
    calibrated = {}
    for preference, limits in settings.items():
        weights = np.asarray(PROFILES[preference])
        others_pass = (
            (pre @ weights > 0)
            & (post @ weights > 0)
            & np.all(pre * signs >= -bounds, axis=1)
            & np.all(post * signs >= -bounds, axis=1)
        )
        risk = predicted_risk[others_pass]
        labels = harmed[others_pass]
        order = np.argsort(risk)
        risk, labels = risk[order], labels[order]
        ends = np.r_[np.flatnonzero(risk[:-1] != risk[1:]), len(risk) - 1] if len(risk) else []
        cutoff = 0.
        if len(risk):
            eligible = ends[labels.cumsum()[ends] / (ends + 1) <= ETA]
            if len(eligible):
                cutoff = 1. if eligible[-1] == len(risk) - 1 else float(risk[eligible[-1]])
        calibrated[preference] = dict(limits, risk=cutoff)
    return calibrated


def fit(
    train_rows, calibration_rows, actions, initial=None, old_actions=None, steps=6000,
    check_live=lambda: None,
):
    """Update only on training responses and select the checkpoint on calibration."""
    torch.manual_seed(0)
    features = np.stack([row.before for row in train_rows])
    mean = features.mean(axis=0, dtype=np.float32)
    scale = np.maximum(features.std(axis=0, dtype=np.float32), 1e-3)
    model = SharedDecision(features.shape[1], actions)
    if initial is not None:
        mean, scale = initial.mean, initial.scale
        state = {key: value.clone() for key, value in initial.model.state_dict().items()}
        embeddings = model.tools.weight.detach().clone()
        embeddings[0] = state["tools.weight"][0]
        for current, previous in old_actions.items():
            embeddings[current] = state["tools.weight"][previous]
        state["tools.weight"] = embeddings
        model.load_state_dict(state)
    train = tensors(train_rows, mean, scale)
    calibration = tensors(calibration_rows, mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    rng = np.random.default_rng(0)

    def loss(batch):
        pre, post, pre_risk, post_risk, latent, target = model(*batch[:5])
        quality = F.smooth_l1_loss(pre, batch[5]) + F.smooth_l1_loss(post, batch[5])
        risk = sum(F.binary_cross_entropy_with_logits(value, batch[6]) for value in (pre_risk, post_risk))
        return quality + .1 * risk + .05 * F.mse_loss(latent, target.detach())

    best_loss, best_step, best = float("inf"), 0, None
    for step in range(1, steps + 1):
        if step % 16 == 1:
            check_live()
        index = rng.integers(len(train_rows), size=128)
        optimizer.zero_grad()
        loss([value[index] for value in train]).backward()
        optimizer.step()

        if step == 1 or step % 200 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                scores = [(end - begin, float(loss([value[begin:end] for value in calibration])))
                          for begin in range(0, len(calibration_rows), 512)
                          for end in [min(begin + 512, len(calibration_rows))]]
            score = sum(count * value for count, value in scores) / len(calibration_rows)
            if score < best_loss:
                best_loss, best_step = score, step
                best = {name: value.detach().clone() for name, value in model.state_dict().items()}
            model.train()

    if best is None:
        raise ValueError("Decision training did not produce a finite calibration checkpoint")
    model.load_state_dict(best)
    return ConstructionPolicy(model, mean, scale), dict(
        model=best, mean=mean, scale=scale, actions=actions, step=best_step,
        decision_architecture=CONSTRUCTION_VERSION, calibration_loss=best_loss)
