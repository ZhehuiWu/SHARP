"""Label-free sequential restoration with measured budgets and post-action rollback."""
from dataclasses import dataclass
import subprocess
import time

import numpy as np


VERSION = 'SHARED_SEQUENTIAL_FEEDBACK_3_ACCEPTED_STEPS_V1'
PROFILES = {
    'fidelity_first': (1., 10., -.1),
    'spectral_fidelity': (.25, 10., -1.),
    'fast': (1., 10., -.1),
    'low_memory': (1., 10., -.1),
}


def gpu_assignment(index, memory_mib):
    """Resolve the physical UUID required by the existing inference sandbox."""
    value=subprocess.check_output(['nvidia-smi','--id='+str(index),
        '--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if not value.startswith('GPU-') or '\n' in value:
        raise ValueError('Cannot identify the assigned physical GPU')
    return dict(index=int(index),uuid=value,memory_budget_mib=int(memory_mib))


@dataclass(frozen=True)
class Limits:
    risk: float
    time_s: float = float('inf')
    max_action_time_s: float = float('inf')
    memory_mib: float = float('inf')
    max_steps: int = 5
    max_attempts: int = 12
    minimum_utility: float = 0.
    minimum_continuation_utility: float = 0.
    max_mpsnr_drop: float = .05
    max_mssim_drop: float = .0005
    max_sam_rise: float = .1
    max_change_rmse: float = float('inf')
    time_penalty: float = 0.
    memory_penalty: float = 0.
    native_costs_only: bool = False
    safety_mode: str = 'strict'
    minimum_change_rmse: float = 0.

    def __post_init__(self):
        if not 0 <= self.risk <= 1 or not 1 <= self.max_steps <= 5 or self.max_attempts < 1:
            raise ValueError('Invalid risk calibration or accepted-step limit')
        if self.time_s < 0 or self.max_action_time_s < 0 or self.memory_mib < 0:
            raise ValueError('Negative resource budget')
        if self.max_change_rmse < 0:
            raise ValueError('Negative output-change budget')
        if self.minimum_utility < 0 or self.minimum_continuation_utility < 0:
            raise ValueError('Negative utility threshold')
        if self.safety_mode not in ('strict', 'quality_utility') or self.minimum_change_rmse < 0:
            raise ValueError('Invalid experimental safety mode or minimum change')
        if (self.max_mpsnr_drop > .5 or self.max_mssim_drop > .005 or
                self.max_sam_rise > .5):
            raise ValueError('Acceptance tolerances exceed the frozen harm definition')


def compatible(tool, row, domain, goals):
    if tool.get('candidate_eligible') is False:
        return False
    if tool.get('domain') not in (domain, 'both'):
        return False
    if goals and not set(tool.get('goals') or ()).intersection(goals):
        return False
    scope = tool.get('scope', {})
    bands = row['image'].shape[0]
    if not scope.get('min_bands', 1) <= bands <= scope.get('max_bands', float('inf')):
        return False
    known = row.get('wavelengths_known', True)
    bounds = scope.get('wavelength_range_nm')
    if not known:
        return scope.get('unknown_wavelengths', not bounds)
    wave = np.asarray(row['wavelengths_nm'])
    return not (bounds and (wave.min() < bounds[0] or wave.max() > bounds[1]))


def safe(gain, risk, limits):
    q = np.asarray(gain)
    if limits.safety_mode == 'quality_utility':
        # The paper checkpoint uses risk for diagnostics. Utility and resource
        # limits are applied separately by the decision loop.
        return bool(q.shape == (3,) and np.isfinite(q).all() and np.isfinite(risk))
    return bool(
        q.shape == (3,)
        and np.isfinite(q).all()
        and np.isfinite(risk)
        and risk <= limits.risk
        and q[0] >= -limits.max_mpsnr_drop
        and q[1] >= -limits.max_mssim_drop
        and q[2] <= limits.max_sam_rise
    )


def utility(gain, profile):
    return float(np.dot(np.asarray(gain), PROFILES[profile]))


def run(
    row, domain, tools, policy, execute, limits, profile='fidelity_first',
    goals=(), clock=time.monotonic, record_step=None, check_live=lambda: None,
    record_state=None, source_row=None, cache_observations=False,
    forced_actions=(), forced_action_goals=None, record_selection=None,
):
    """Reencode the accepted state; rejected attempts never overwrite it.

    ``policy`` only sees public observations. Its prediction order is explicit;
    action 0 is STOP with zero utility and is never an expensive tool call.
    """
    if profile not in PROFILES:
        raise ValueError('Unknown user profile')
    public = {k:v for k,v in row.items() if k not in ('clean', 'metadata')}
    source_public = public if source_row is None else {
        k:v for k,v in source_row.items() if k not in ('clean', 'metadata')}
    started = clock()
    source = policy.encode(source_public)
    current = dict(public, image=np.asarray(public['image']).copy())
    before = (source if cache_observations and (source_row is None or source_row is row)
              else None)
    used, trace, accepted = set(), [], 0
    forced_pending = [dict(item) for item in forced_actions]
    prompt_mode = bool(forced_pending)
    forced_action_goals = dict(forced_action_goals or {})
    if len(forced_pending) > limits.max_attempts or len(forced_pending) > limits.max_steps:
        raise ValueError('Prompt requires more forced tools than the configured action limit')
    peak, reason = 0., 'MAX_STEPS'
    selection_diagnostics = []
    while (bool(forced_pending) if prompt_mode else accepted < limits.max_steps):
        check_live()
        if not cache_observations or before is None:
            before = policy.encode(current)
        rejected = set()
        state_recorded = False
        while True:
            elapsed = clock() - started
            if len(trace) >= limits.max_attempts:
                reason = 'ACTION_CALL_BUDGET'
                break
            if elapsed >= limits.time_s:
                reason = 'TIME_BUDGET'
                break
            candidates = []
            excluded = {}
            for tool in tools:
                action = tool['action']
                if action <= 0 or action in rejected or action in used:
                    continue
                if not compatible(tool, current, domain, goals):
                    excluded[str(action)] = 'INCOMPATIBLE'
                    continue
                cost = tool.get('cost', {})
                if limits.native_costs_only and cost.get('measurement_scope') != 'LIVE_HOLDOUT_RESIDENT_PATCH':
                    excluded[str(action)] = 'NO_LIVE_RESOURCE_MEASUREMENT'
                    continue
                seconds = cost.get('time_s')
                memory = cost.get('memory_mib')
                # Missing costs are not safe production candidates. Treating
                # them as infinity would accidentally pass an unbounded
                # budget because ``inf > inf`` is false, while the policy has
                # no calibrated post-action state for that tool.
                if seconds is None or memory is None:
                    excluded[str(action)] = 'UNMEASURED_COST'
                    continue
                seconds = float(seconds)
                memory = float(memory)
                if not np.isfinite(seconds) or not np.isfinite(memory):
                    excluded[str(action)] = 'NONFINITE_COST'
                    continue
                if seconds > limits.max_action_time_s:
                    excluded[str(action)] = 'ACTION_TIME_BUDGET'
                    continue
                if elapsed+seconds > limits.time_s:
                    excluded[str(action)] = 'TIME_BUDGET'
                    continue
                if memory > limits.memory_mib:
                    excluded[str(action)] = 'MEMORY_BUDGET'
                    continue
                candidates.append(tool)
            diagnostic = dict(accepted_step=accepted, excluded_actions=excluded,
                              predicted_rejections={}, below_utility=[])
            selection_diagnostics.append(diagnostic)
            if not candidates:
                if record_selection:
                    record_selection(current, (), 0, limits.time_s - elapsed)
                reason = 'FORCED_ACTION_UNAVAILABLE' if forced_pending else 'NO_ELIGIBLE_ACTION'
                diagnostic['forced_action_pending'] = forced_pending[0] if forced_pending else None
                break
            # Ask the grouped collector to materialize this state only when
            # at least one real candidate can be measured. This avoids
            # recording a terminal no-candidate state as a new training edge.
            if record_state and not state_recorded:
                state_recorded = True
                record_state(current, before, accepted)
            actions = [t['action'] for t in candidates]
            forced = forced_pending[0] if forced_pending else None
            if forced is not None:
                matches = [tool for tool in candidates if tool['action'] == int(forced['action'])]
                if not matches:
                    diagnostic['forced_action_pending'] = forced
                    diagnostic['forced_action_unavailable_reason'] = excluded.get(
                        str(forced['action']), 'NOT_IN_COMPATIBLE_CANDIDATES')
                    reason = 'FORCED_ACTION_UNAVAILABLE'
                    break
                tool = matches[0]
                gain, risk = np.zeros(3, dtype=np.float32), float('nan')
                score = float('nan')
                ranked = [(score, tool, gain, risk)]
            else:
                gains, risks = policy.predict(source, before, actions, domain)
                if len(gains) != len(actions) or len(risks) != len(actions):
                    raise ValueError('Policy changed the candidate batch size')
                ranked = []
                for tool, gain, risk in zip(candidates, gains, risks):
                    if not safe(gain, risk, limits):
                        q = np.asarray(gain)
                        labels = []
                        if not np.isfinite(risk) or risk > limits.risk:
                            labels.append('PREDICTED_RISK_LIMIT')
                        if q.shape != (3,) or not np.isfinite(q).all():
                            labels.append('INVALID_PREDICTION')
                        elif q[0] < -limits.max_mpsnr_drop or q[1] < -limits.max_mssim_drop or q[2] > limits.max_sam_rise:
                            labels.append('PREDICTED_QUALITY_LIMIT')
                        diagnostic['predicted_rejections'][str(tool['action'])] = labels
                        continue
                    cost = tool.get('cost', {})
                    score = utility(gain, profile)
                    if limits.time_penalty:
                        score -= limits.time_penalty*(cost.get('time_s') or float('inf'))
                    if limits.memory_penalty:
                        score -= limits.memory_penalty*(cost.get('memory_mib') or float('inf'))
                    minimum_score = (limits.minimum_continuation_utility if accepted
                                     else limits.minimum_utility)
                    if score > minimum_score:
                        ranked.append((score, tool, np.asarray(gain), float(risk)))
                    else:
                        diagnostic['below_utility'].append(str(tool['action']))
            if not ranked:
                if record_selection:
                    record_selection(current, tuple(actions), 0, limits.time_s - elapsed)
                reason = 'STOP'
                break
            score, tool, predicted, pre_risk = max(ranked, key=lambda item:(item[0], -item[1]['action']))
            action = tool['action']
            if record_selection:
                record_selection(current, tuple(actions), action, limits.time_s - elapsed)
            check_live()
            item = dict(step=accepted+1, attempt=len(trace)+1, action=action,
                tool=tool['task_id'], predicted_gain=predicted.tolist(), predicted_risk=pre_risk,
                predicted_utility=score, accepted=False,
                forced_by_prompt=forced is not None,
                prompted_degradation=forced.get('goal') if forced is not None else None)
            forced_executed = forced is not None
            try:
                # A tool receives a copy: failed in-place inference cannot corrupt rollback.
                request = dict(current, image=current['image'].copy())
                result, resources = execute(tool, request, len(trace))
                result = np.asarray(result, np.float32)
                if result.shape != current['image'].shape or not np.isfinite(result).all():
                    raise ValueError('Invalid tool output shape or values')
                result = np.clip(result, 0., 1.)
                result = np.where(current['spatial_valid'][None], result, current['image'])
                preserve_observed = (forced_executed and forced.get('goal') == 'band_missing'
                                     and 'source_valid' in current)
                if forced_executed and forced.get('goal') == 'band_missing' and not preserve_observed:
                    raise ValueError('Band-missing prompt requires source_valid mask')
                if preserve_observed:
                    observed_bands = np.asarray(current['source_valid'], dtype=bool)
                    if observed_bands.shape != (result.shape[0],) or not observed_bands.any():
                        raise ValueError('Invalid observed-band mask for forced completion')
                    result[observed_bands] = current['image'][observed_bands]
                proposed = dict(current, image=result)
                assessment_error = None
                try:
                    after = policy.encode(proposed)
                    gain, risk = policy.assess(source, before, after, action, domain)
                except (OSError, ValueError, RuntimeError) as error:
                    if not forced_executed:
                        raise
                    assessment_error = str(error)
                    gain, risk = np.full(3, np.nan), float('nan')
                change_rmse = float(np.sqrt(np.mean(
                    (result-current['image'])[:, current['spatial_valid']]**2)))
                actual_memory = float(resources.get('peak_allocated_mib', 0.))
                peak = max(peak, actual_memory)
                within = clock()-started <= limits.time_s and actual_memory <= limits.memory_mib
                minimum_observed=max(limits.minimum_utility,float(
                    getattr(policy,'post_minimums',{}).get(str(action),limits.minimum_utility)))
                observed_utility=utility(gain,profile)
                passed = (within if forced_executed else (safe(gain, risk, limits)
                          and observed_utility > minimum_observed
                          and change_rmse <= limits.max_change_rmse
                          and (limits.minimum_change_rmse == 0 or
                               change_rmse > limits.minimum_change_rmse)))
                rejection_reasons = []
                if not np.isfinite(risk) or (limits.safety_mode == 'strict' and risk > limits.risk):
                    rejection_reasons.append('OBSERVED_RISK_LIMIT')
                if not np.isfinite(gain).all():
                    rejection_reasons.append('INVALID_OBSERVED_GAIN')
                elif limits.safety_mode == 'strict' and (gain[0] < -limits.max_mpsnr_drop or
                      gain[1] < -limits.max_mssim_drop or
                      gain[2] > limits.max_sam_rise):
                    rejection_reasons.append('OBSERVED_QUALITY_LIMIT')
                if observed_utility <= minimum_observed:
                    rejection_reasons.append('OBSERVED_UTILITY_BELOW_CALIBRATED_MINIMUM'
                        if minimum_observed>limits.minimum_utility else 'NONPOSITIVE_OBSERVED_UTILITY')
                if change_rmse > limits.max_change_rmse:
                    rejection_reasons.append('OUTPUT_CHANGE_LIMIT')
                if limits.minimum_change_rmse > 0 and change_rmse <= limits.minimum_change_rmse:
                    rejection_reasons.append('NO_MEANINGFUL_IMAGE_CHANGE')
                if clock()-started > limits.time_s:
                    rejection_reasons.append('TIME_BUDGET')
                if actual_memory > limits.memory_mib:
                    rejection_reasons.append('MEMORY_BUDGET')
                item.update(observed_gain=np.asarray(gain).tolist(), observed_risk=float(risk),
                            observed_utility=observed_utility,minimum_observed_utility=minimum_observed,
                            resources=resources, change_rmse=change_rmse,
                            within_budget=within,
                            accepted=bool(passed and within),
                            rejection_reasons=[] if passed and within else rejection_reasons,
                            post_assessment_error=assessment_error,
                            acceptance_rule=('FORCED_PROMPT_VALID_OUTPUT_AND_BUDGET' if forced_executed
                                             else 'SHARED_POLICY_AND_SAFETY_GATES'))
                if item['accepted']:
                    current = proposed
                    if cache_observations:
                        before = after
                    accepted += 1
                    used.add(action)
            except (OSError, ValueError, RuntimeError) as error:
                item['error'] = str(error)
                item['rejection_reasons'] = ['INFERENCE_OR_ASSESSMENT_ERROR']
            item['elapsed_s'] = clock()-started
            trace.append(item)
            if record_step:
                record_step(item)
            if forced_executed:
                forced_pending.pop(0)
                used.add(action)
                reason = 'PROMPT_ACTIONS_COMPLETE' if not forced_pending else 'PROMPT_ACTION_COMPLETE'
                break
            if item['accepted']:
                break
            rejected.add(action)
        if prompt_mode:
            if forced_pending:
                if reason == 'PROMPT_ACTION_COMPLETE':
                    continue
                if reason not in ('TIME_BUDGET', 'ACTION_CALL_BUDGET', 'FORCED_ACTION_UNAVAILABLE'):
                    reason = 'FORCED_ACTION_UNAVAILABLE'
                break
            reason = 'PROMPT_ACTIONS_COMPLETE'
            break
        if not trace or not trace[-1]['accepted'] or reason in ('TIME_BUDGET','ACTION_CALL_BUDGET'):
            break
        # STOP after a prior accepted step must also terminate the outer loop.
        if reason in ('STOP', 'NO_ELIGIBLE_ACTION'):
            break
    return current['image'], dict(version=VERSION, accepted_steps=accepted, attempts=len(trace),
        stop_reason=reason, elapsed_s=clock()-started, peak_allocated_mib=peak,
        trace=trace, selection_diagnostics=selection_diagnostics,
        rollback='LAST_ACCEPTED_STATE', gt_used_for_decision=False,
        observation_cache_enabled=cache_observations,
        repeated_accepted_actions=False, profile=profile, maximum_tool_attempts=limits.max_attempts)
