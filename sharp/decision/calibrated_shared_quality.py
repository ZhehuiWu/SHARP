"""Fold a validated response calibration into an unfrozen shared quality network."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ..restoration.sequential_execution import Limits
from .observation_features import feature_vector
from .shared_action_quality import ActionPairDecision
from .shared_decision import SCALES, SharedDecision


VERSION = 'TRAINABLE_CALIBRATED_ACTION_PAIR_V1'
CONSTRUCTION_VERSION = 'SHARED_DECISION'


class CalibratedDecision(ActionPairDecision):
    def __init__(self, width, actions):
        super().__init__(width, actions)
        self.context_bias = nn.Parameter(torch.zeros(2, 2, 2, actions, 3))

    def forward(self, source, before, after, action, domain):
        result = list(super().forward(source, before, after, action, domain))
        context = (~(source == before).all(-1)).long()

        for branch in (0, 1):
            value = result[branch] + self.context_bias[domain, context, branch, action]
            value = torch.where((action == 0)[:, None], torch.zeros_like(value), value)
            if branch == 1:
                value = torch.where(
                    (before == after).all(-1)[:, None], torch.zeros_like(value), value
                )
            result[branch] = value
        return tuple(result)


class CalibratedPolicy:
    def __init__(self, config, profile):
        architecture = config.get("calibrated_shared_architecture")
        if architecture not in (VERSION, CONSTRUCTION_VERSION):
            raise ValueError("Unsupported SHARP checkpoint architecture")
        if config.get('final_test_used_for_selection') is not False or config.get('quality_calibration'):
            raise ValueError('Test selection or double application of response calibration')

        payload = torch.load(config['checkpoint'], map_location='cpu', weights_only=False)
        if payload.get('decision_architecture') != architecture:
            raise ValueError('Wrong shared architecture')
        self.mean = np.asarray(payload['mean'], np.float32)
        self.scale = np.asarray(payload['scale'], np.float32)
        if (
            not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or not (self.scale > 0).all()
        ):
            raise ValueError('Invalid feature normalization')
        model_type = CalibratedDecision if architecture == VERSION else SharedDecision
        self.model = model_type(len(self.mean), payload['actions'])
        self.model.load_state_dict(payload['model'], strict=True)
        self.model.eval()

        self.registry = json.loads(Path(config['registry']).read_text())
        self.tools = self.registry['tools']
        self.risk_logit_offset = float(config.get('risk_logit_offset', 0.))
        self.scales = SCALES

        values = dict(config['profiles'][profile])
        allowed = values.pop('allowed_actions', None)
        if allowed is not None:
            self.tools = [t for t in self.tools if t['action'] in allowed]
        self.post_minimums = {
            str(k): float(v)
            for k, v in values.pop('minimum_observed_utility_by_action', {}).items()
        }
        if any(not np.isfinite(v) or v < 0 for v in self.post_minimums.values()):
            raise ValueError('Invalid post-action utility constraint')
        self.allocator_budget_mib = values.pop('allocator_budget_mib', None)
        self.limits = Limits(**values)
        self.goals = config.get('goals', ())
        self.config = config

    @staticmethod
    def encode(row):
        wave = row['wavelengths_nm'] if row.get('wavelengths_known', True) else None
        return feature_vector(row['image'], wave, row['valid'], row['spatial_valid'])

    def _predict(self, source, before, actions, domain, after=None):
        n = len(actions)

        def tensor(value):
            return torch.as_tensor(
                np.tile((value - self.mean) / self.scale, (n, 1)), dtype=torch.float32
            )

        x, y = tensor(source), tensor(before)
        z = y if after is None else tensor(after)
        with torch.inference_mode():
            outputs = self.model(
                x,
                y,
                z,
                torch.tensor(actions, dtype=torch.long),
                torch.full((n,), ('S1', 'S2').index(domain), dtype=torch.long),
            )
            return outputs

    def predict(self, source, before, actions, domain):
        out = self._predict(source, before, actions, domain)
        return out[0].numpy() * self.scales, (out[2] - self.risk_logit_offset).sigmoid().numpy()

    def assess(self, source, before, after, action, domain):
        out = self._predict(source, before, [action], domain, after)
        return out[1][0].numpy() * self.scales, float((out[3][0] - self.risk_logit_offset).sigmoid())
