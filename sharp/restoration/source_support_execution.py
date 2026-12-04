"""Original-observation support for explicitly registered band-completion adapters."""
import numpy as np

from . import sequential_execution as execution
from .source_missing_support import band_request, merge_missing_only, original_missing_bands


VERSION = 'ORIGINAL_BAND_SUPPORT_FEEDBACK_V1'
base_run = execution.run


def predict_adapter(predict, tool, source, current, *args):
    if not tool.get('source_support_adapter'):
        return predict(tool, current, *args)
    request, missing = band_request(source, current)
    if not missing.any():
        return np.asarray(current['image']).copy(), dict(
            inference_s=0., peak_allocated_mib=0., reason='NO_ORIGINAL_BAND_GAPS')
    prediction, cost = predict(tool, request, *args)
    return merge_missing_only(current, prediction, missing), cost


def run(row, domain, tools, policy, execute, limits, profile='fidelity_first', goals=(), **kwargs):
    config = policy.config.get('execution_variant', {})
    if config.get('name') != VERSION:
        raise ValueError('Missing explicit original-band-support execution contract')
    source = kwargs.get('source_row') or row
    public = {k:v for k,v in source.items() if k not in ('clean', 'metadata')}
    if not original_missing_bands(public).any():
        tools = [t for t in tools if not t.get('source_support_adapter')]
    def adapted(tool, current, attempt):
        return predict_adapter(execute, tool, public, current, attempt)
    original = execution.utility
    weights = config.get('s2_profile_weights', {}) if domain == 'S2' else {}
    def utility(gain, mode):
        return float(np.asarray(gain) @ np.asarray(weights[mode])) if mode in weights else original(gain, mode)
    execution.utility = utility
    try:
        return base_run(row, domain, tools, policy, adapted, limits, profile, goals, **kwargs)
    finally:
        execution.utility = original
