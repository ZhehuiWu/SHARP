"""Architecture of the paper's frozen decision model."""
import numpy as np
import torch
from torch import nn


SCALES = np.array([3., .05, 5.], np.float32)


class SharedDecision(nn.Module):
    """One quality function evaluates predicted and actually observed next states."""

    def __init__(self, width, actions):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(width, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 96),
            nn.GELU(),
        )
        self.tools = nn.Embedding(actions, 16)
        self.domains = nn.Embedding(2, 8)

        self.transition = nn.Sequential(nn.Linear(120, 128), nn.GELU(), nn.Linear(128, 96))
        self.quality = nn.Sequential(nn.Linear(200, 128), nn.GELU(), nn.Linear(128, 3))
        self.harm = nn.Sequential(nn.Linear(200, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, source, before, after, action, domain):
        z0, zb, za = [self.encoder(x) for x in (source, before, after)]
        d = self.domains(domain)
        zp = zb + self.transition(torch.cat((zb, self.tools(action), d), -1))
        zp = torch.where((action == 0)[:, None], zb, zp)

        def potential(z):
            return self.quality(torch.cat((z0, z, d), -1))

        baseline = potential(zb)
        pre = potential(zp) - baseline
        post = potential(za) - baseline

        pre_harm = self.harm(torch.cat((zb, zp, d), -1)).squeeze(-1)
        post_harm = self.harm(torch.cat((zb, za, d), -1)).squeeze(-1)
        pre_harm = torch.where(action == 0, torch.full_like(pre_harm, -30), pre_harm)
        identical = (before == after).all(-1)
        post_harm = torch.where(identical, torch.full_like(post_harm, -30), post_harm)
        return pre, post, pre_harm, post_harm, zp, za
