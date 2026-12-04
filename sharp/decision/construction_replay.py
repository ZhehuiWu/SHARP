"""Measure tool chains and replay full systems on construction data."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .construction import PREFERENCES, severe_harm, tool_admission
from .construction_learning import Response
from .observation_features import feature_vector
from ..restoration.bounded_original_metrics import evaluate_original_pair
from ..restoration.sequential_execution import Limits, PROFILES, compatible, run


@dataclass
class Case:
    key: str
    domain: str
    dataset: str
    scene: str
    public: dict
    clean: np.ndarray


def quality(case, value):
    result = evaluate_original_pair(case.clean.transpose(1, 2, 0), value.transpose(1, 2, 0),
                                    case.public["valid"], case.public["spatial_valid"])
    return np.array([result["mpsnr_db"], result["mssim"], result["sam_deg"]])


def profiles(tools):
    seconds = [tool["cost"]["time_s"] for tool in tools]
    memory = [tool["cost"]["memory_mib"] for tool in tools]
    # Derive the two tight budgets from the lower half of the measured cost ranking.
    return {name: dict(risk=1., max_steps=5, max_attempts=10, safety_mode="strict",
                       **({"time_s": max(1., 5 * float(np.median(seconds)))} if seconds and name == "fast"
                          else {"memory_mib": max(1., float(np.median(memory)))} if memory and name == "low_memory"
                          else {}))
            for name in PREFERENCES}


def measure_tool(execute, tool, row):
    values, resources = execute(tool, dict(row, image=row["image"].copy()), 0)
    if values.shape != row["image"].shape or not np.isfinite(values).all():
        raise ValueError("Invalid restoration during construction")
    support = row["valid"][:, None, None] & row["spatial_valid"][None]
    return np.where(support, np.clip(values, 0, 1), row["image"]), resources


def stage_one_and_two(
    cases, candidate, parents, execute, settings, preference, *, existing_tools, limits,
):
    """Compare on paired target cases, then check all declared parent orders."""
    if not cases:
        return tool_admission([], settings), None
    if not all(active_candidates([candidate], case.public, case.domain, limits) for case in cases):
        return dict(passed=False, reason="Candidate is incompatible or exceeds the resource budget"), None

    weights = np.asarray(PROFILES[preference])
    target = set(candidate["goals"])
    eligible = [
        tool for tool in existing_tools
        if tool["action"] != candidate["action"]
        and set(tool["goals"]) == target
        and all(active_candidates([tool], case.public, case.domain, limits) for case in cases)
    ]
    observations = []
    for case in cases:
        before = quality(case, case.public["image"])
        value, _ = measure_tool(execute, candidate, case.public)
        observations.append((case, before, quality(case, value) - before))

    best_tool, best_utility = None, -np.inf
    baseline_gains = np.zeros((len(cases), 3))
    for tool in eligible:
        gains = np.array([
            quality(case, measure_tool(execute, tool, case.public)[0]) - before
            for case, before, _ in observations
        ])
        score = float(np.mean(gains @ weights))
        if not np.isfinite(score):
            raise ValueError("Invalid validation score for an existing tool")
        if score > best_utility:
            best_tool, best_utility, baseline_gains = tool, score, gains

    rows = []
    input_gains = []
    for (case, _, candidate_gain), baseline_gain in zip(observations, baseline_gains):
        psnr, ssim, sam = candidate_gain - baseline_gain
        rows.append(dict(dataset=case.dataset, scene_id=case.scene,
                         mpsnr_gain_db=psnr, mssim_change=ssim, sam_change_deg=sam))
        input_gains.append(candidate_gain * np.array([1., 1., -1.]))
    first = tool_admission(rows, settings, input_gains=input_gains)
    first["baseline"] = (
        dict(kind="input") if best_tool is None
        else dict(kind="existing_tool", task_id=best_tool["task_id"],
                  action=best_tool["action"], utility=best_utility)
    )
    if not first["passed"]:
        return first, None
    if not parents:
        return first, None
    scores = []
    for order in permutations(parents):
        current = [case.public for case, _, _ in observations]
        for parent in order:
            for index, (case, _, _) in enumerate(observations):
                row = current[index]
                if not compatible(parent, row, case.domain, ()):
                    raise ValueError("A declared parent cannot execute on the matched calibration input")
                value, _ = measure_tool(execute, parent, row)
                current[index] = dict(row, image=value)
        paired = [
            float(weights @ (quality(case, row["image"]) - before))
            for row, (case, before, _) in zip(current, observations)
        ]
        scores.append(dict(order=[tool["task_id"] for tool in order], utility=float(np.mean(paired))))

    best = max(scores, key=lambda item: item["utility"])
    proposed = float(np.mean([weights @ delta for _, _, delta in observations]))
    return first, dict(passed=proposed > best["utility"], candidate_utility=proposed,
                       best_sequence=best, measured_sequences=scores, cases=len(cases))


def encode(row):
    wave = row["wavelengths_nm"] if row.get("wavelengths_known", True) else None
    return feature_vector(row["image"], wave, row["valid"], row["spatial_valid"])


def active_candidates(tools, row, domain, limits):
    return [tool for tool in tools if compatible(tool, row, domain, ())
            and tool["cost"]["time_s"] <= min(limits.time_s, limits.max_action_time_s)
            and tool["cost"]["memory_mib"] <= limits.memory_mib]


def replay(case, tools, policy, settings, preference, execute, check_live, recorder=None):
    if policy is None:
        if recorder:
            eligible = active_candidates(tools, case.public, case.domain, Limits(**settings))
            recorder(case.public, tuple(tool["action"] for tool in eligible), 0, settings.get("time_s", np.inf))
        return case.public["image"], {"accepted_steps": 0, "attempts": 0}
    return run(case.public, case.domain, tools, policy, execute, Limits(**settings), preference,
               check_live=check_live, cache_observations=True, record_selection=recorder)


def measure_states(
    cases, tools, policy, settings, execute, check_live, extra_tools=(),
    training=False, state_limits=None,
):
    """Measure every eligible action at each visited state outside the timed trajectory."""
    by_action = {tool["action"]: tool for tool in [*tools, *extra_tools]}
    measurements = {preference: [] for preference in PREFERENCES}
    rows, sampled, batch = [], {}, []

    def flush():
        by_tool = {}
        for case, row, source, eligible, chosen, preference in batch:
            gains = {0: np.zeros(3)}
            before = quality(case, row["image"])
            before_features = encode(row)
            for action in eligible:
                by_tool.setdefault(action, []).append((case, row, source, gains, before, before_features))
            measurements[preference].append((gains, chosen))
        for action, requests in by_tool.items():
            for case, row, source, gains, before, before_features in requests:
                check_live()
                value, _ = measure_tool(execute, by_action[action], row)
                delta = quality(case, value) - before
                gains[action] = delta
                rows.append(Response(source, before_features, encode(dict(row, image=value)),
                                     case.domain, action, delta))
        batch.clear()

    for index, case in enumerate(cases):
        check_live()
        if training and state_limits and all(sampled.get(domain, 0) >= count
                                             for domain, count in state_limits.items()):
            break
        if training and state_limits and sampled.get(case.domain, 0) >= state_limits[case.domain]:
            continue
        request_profiles = [PREFERENCES[index % len(PREFERENCES)]] if training else PREFERENCES
        for preference in request_profiles:
            states = []
            limits = Limits(**settings[preference])

            def record(row, eligible, choice, remaining):
                # Include newly measured tools in the oracle on the incumbent's states.
                additions = [tool["action"] for tool in active_candidates(extra_tools, row, case.domain, limits)
                             if tool["cost"]["time_s"] <= remaining]
                states.append((row, (*eligible, *additions), choice))

            replay(case, tools, policy, settings[preference], preference, execute, check_live, record)
            if not states and training:
                eligible = active_candidates(tools, case.public, case.domain, limits)
                states.append((case.public, tuple(tool["action"] for tool in eligible), 0))
            source = encode(case.public)
            for row, eligible, chosen in states:
                if state_limits and sampled.get(case.domain, 0) >= state_limits[case.domain]:
                    break
                sampled[case.domain] = sampled.get(case.domain, 0) + 1
                batch.append((case, row, source, eligible, chosen, preference))
                if len(batch) == 24:
                    flush()
    if batch:
        flush()
    return rows, measurements, sampled


def system_comparison(
    cases, before_tools, before_policy, after_tools, after_policy,
    settings, execute, check_live, before_settings=None,
):
    records = []
    preference = "fidelity_first"
    for case in cases:
        check_live()
        degraded = quality(case, case.public["image"])
        previous, previous_trace = replay(
            case, before_tools, before_policy, (before_settings or settings)[preference],
            preference, execute, check_live,
        )
        current, current_trace = replay(
            case, after_tools, after_policy, settings[preference],
            preference, execute, check_live,
        )
        previous, current = quality(case, previous), quality(case, current)
        signs = np.array([1., 1., -1.])
        records.append(dict(case=case.key, domain=case.domain, previous=previous.tolist(),
                            current=current.tolist(), previous_steps=previous_trace["accepted_steps"],
                            current_steps=current_trace["accepted_steps"],
                            previous_harm=severe_harm(signs * (previous - degraded)),
                            current_harm=severe_harm(signs * (current - degraded))))

    before = np.asarray([row["previous"] for row in records])
    after = np.asarray([row["current"] for row in records])
    delta = (after - before).mean(axis=0) * signs
    harm_before = float(np.mean([row["previous_harm"] for row in records]))
    harm_after = float(np.mean([row["current_harm"] for row in records]))
    return dict(passed=bool(np.all(delta >= 0) and np.any(delta > 0) and harm_after <= harm_before),
                mpsnr_gain_db=float(delta[0]), mssim_gain=float(delta[1]), sam_reduction_deg=float(delta[2]),
                previous_harm_rate=harm_before, current_harm_rate=harm_after, cases=records)
