"""One shared encoder with explicit action-value and observed-pair corrections."""
import torch
from torch import nn

from .shared_decision import SharedDecision


VERSION = 'SHARED_ACTION_PAIR_RESIDUAL_V1'


class ActionPairDecision(SharedDecision):
    def __init__(self, width, actions):
        super().__init__(width, actions)
        self.action_delta = nn.Sequential(nn.Linear(216, 128), nn.GELU(), nn.Linear(128, 3))
        self.observed_delta = nn.Sequential(nn.Linear(392, 128), nn.GELU(), nn.Linear(128, 3))

        for head in (self.action_delta, self.observed_delta):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, source, before, after, action, domain):
        z0, zb, za = [self.encoder(x) for x in (source, before, after)]
        d = self.domains(domain)
        a = self.tools(action)
        zp = zb + self.transition(torch.cat((zb, a, d), -1))
        zp = torch.where((action == 0)[:, None], zb, zp)

        def potential(z):
            return self.quality(torch.cat((z0, z, d), -1))

        baseline = potential(zb)
        pre = potential(zp) - baseline + self.action_delta(torch.cat((z0, zb, a, d), -1))
        post = potential(za) - baseline + self.observed_delta(
            torch.cat((z0, zb, za, za - zb, d), -1)
        )
        pre = torch.where((action == 0)[:, None], torch.zeros_like(pre), pre)
        identical = (before == after).all(-1)
        post = torch.where(identical[:, None], torch.zeros_like(post), post)

        pre_harm = self.harm(torch.cat((zb, zp, d), -1)).squeeze(-1)
        post_harm = self.harm(torch.cat((zb, za, d), -1)).squeeze(-1)
        pre_harm = torch.where(action == 0, torch.full_like(pre_harm, -30), pre_harm)
        post_harm = torch.where(identical, torch.full_like(post_harm, -30), post_harm)
        return pre, post, pre_harm, post_harm, zp, za
