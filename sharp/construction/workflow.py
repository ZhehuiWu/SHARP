"""Measure coverage gaps, construct new tools, and publish admitted systems."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from ..data.io import write_json
from ..data.training import DOMAINS, TrainingSource
from ..decision.calibrated_shared_quality import CONSTRUCTION_VERSION
from ..decision.construction import EPSILON, ETA, THETA, XI, regret_thresholds
from ..decision.construction_learning import calibrated_risk, fit, selection_regret
from ..decision.construction_replay import (
    Case, active_candidates, measure_states, measure_tool, profiles, quality,
    stage_one_and_two, system_comparison,
)
from ..restoration.runtime.tool_mounts import check_live
from ..restoration.sequential_execution import Limits, PROFILES
from ..restoration.source_support_execution import VERSION as EXECUTION_VERSION
from .tools import ToolExecutor, codex_request, measure_cost, shape_schema, train_candidate


TRAINING_STATES = {"S1": 640, "S2": 512}
GATE = dict(epsilon=EPSILON, xi=XI, theta=THETA, eta=ETA,
            bootstrap_replicates=512, lower_percentile=5)
PLAN_SCHEMA = shape_schema({
    "targets": {"type": "array", "items": shape_schema({
        "id": {"type": "string"},
        "kind": {"type": "string", "enum": ["base tool", "coordinator", "serial adapter"]},
        "reason": {"type": "string"},
    })},
    "stop_reason": {"type": "string"},
})


def case_from(row, domain):
    public = {key: row[key] for key in ("image", "wavelengths_nm", "valid", "spatial_valid")}
    return Case(row["key"], domain, row["dataset"], row["scene_id"], public, row["clean"])


def candidate_targets(sources, tools):
    targets = {}
    for domain, source in sources.items():
        by_goal = {tuple(tool["goals"]): tool for tool in tools if tool["domain"] == domain}
        atoms = [(name,) for name in source.strengths["medium"]]
        combinations = set(recipe for recipes in source.dev_recipes.values() for recipe in recipes)
        for goals in atoms + sorted(combinations):
            parents = [by_goal[(name,)] for name in goals if (name,) in by_goal]
            if len(goals) > 1 and len(parents) != len(goals):
                continue
            name = domain + "/" + "+".join(goals)
            targets[name] = dict(id=name, domain=domain, goals=list(goals),
                                 parents=parents if len(goals) > 1 else [],
                                 existing=by_goal.get(goals))
    return targets


def missing_base_tools(sources, tools):
    covered = {
        (tool["domain"], tool["goals"][0]) for tool in tools
        if tool["kind"] == "base tool" and tool.get("candidate_eligible", True)
        and len(tool["goals"]) == 1
    }
    return [
        f"{domain}/{goal}" for domain, source in sources.items()
        for goal in source.strengths["medium"] if (domain, goal) not in covered
    ]


def target_cases(source, scenes, goals):
    return [case_from(source.validation_patch(scene, "target", tuple(goals)), source.domain)
            for scene in scenes]


def coverage(target, cases, execute, limit):
    """Measure the best eligible parent ordering or direct tool on paired validation data."""
    parents, direct = target["parents"], target["existing"]
    chains = [(direct,)] if direct is not None else []
    if parents and len(parents) <= limit.max_steps:
        chains.extend(permutations(parents))
    best = 0.
    weights = np.abs(np.asarray(PROFILES["fidelity_first"]))
    weights /= weights.sum()
    inputs = [quality(case, case.public["image"]) for case in cases]
    for chain in chains:
        if sum(tool["cost"]["time_s"] for tool in chain) > limit.time_s:
            continue
        rows = [case.public for case in cases]
        for tool in chain:
            if not all(active_candidates([tool], row, case.domain, limit) for row, case in zip(rows, cases)):
                break
            rows = [dict(row, image=measure_tool(execute, tool, row)[0]) for row in rows]
        else:
            relative = []
            for case, row, before in zip(cases, rows, inputs):
                clean = quality(case, case.clean)
                after = quality(case, row["image"])
                possible = clean-before
                gain = np.divide(after-before, possible, out=np.zeros_like(before),
                                 where=np.abs(possible) > 1e-8)
                relative.append(float(weights @ gain))
            best = max(best, float(np.mean(relative)))
    return best


def choose_targets(root, round_dir, targets, scores, tools, feedback, count, binary, model, auth):
    text = [
        dict(id=key, domain=value["domain"], goals=value["goals"], coverage=scores[key],
             parents=[tool["action"] for tool in value["parents"]])
        for key, value in sorted(targets.items(), key=lambda item: (scores[item[0]], len(item[1]["goals"]), item[0]))
    ]
    records = [{key: tool[key] for key in ("action", "domain", "goals", "scope", "cost", "gain",
                                          "harm_rate", "diagnostics")} for tool in tools]
    prompt = f"""Choose up to {count} distinct SHARP construction targets from the listed measured gaps.
Prioritize gaps with low coverage. Choose a base tool for a single degradation, and a spatial-spectral
coordinator or serial adapter for a composite gap with admitted parents. Use failure feedback to
vary repeated attempts. Return an empty list only when further construction is unnecessary.
Coverage gaps: {text}
Tool records: {records}
Recent feedback: {feedback[-12:]}
"""
    plan = codex_request(root, round_dir, prompt, PLAN_SCHEMA, binary, model, auth)
    chosen = []
    for item in plan["targets"]:
        key, kind = item["id"], item["kind"]
        if key not in targets or any(value["id"] == key for value in chosen) or len(chosen) >= count:
            raise ValueError("Codex selected an unavailable or duplicate construction target")
        target = targets[key]
        if (kind == "base tool") != (len(target["goals"]) == 1):
            raise ValueError("Codex selected a tool type inconsistent with the target")
        chosen.append(dict(target, kind=kind))
    return chosen, plan["stop_reason"]


def decision_cases(sources, check):
    for domain, source in sources.items():
        for index in source.sampled_indices(TRAINING_STATES[domain]):
            check()
            yield case_from(source.patch(index), domain)


def fit_decision(sources, tools, policy, settings, calibration, proposed, execute, check,
                 extra_tools=()):
    active_ids = {tool["action"] for tool in proposed}
    training, _, counts = measure_states(
        decision_cases(sources, check), tools, policy, settings, execute, check,
        extra_tools=extra_tools, training=True, state_limits=TRAINING_STATES,
    )
    training = [row for row in training if row.action in active_ids]
    remap = {tool["action"]: tool["action"] for tool in tools if tool["action"] in active_ids}
    model, payload = fit(training, calibration, max(active_ids) + 1, policy, remap, check_live=check)
    return model, payload, counts


def retrain_on_regret(paired, sources, tools, policy, settings, reference_regret, execute, check):
    calibration, measured, _ = measure_states(paired, tools, policy, settings, execute, check)
    current = selection_regret(measured)
    thresholds, triggers = regret_thresholds(current, reference_regret)
    report = dict(regret=current, regret_thresholds=thresholds, retraining_preferences=triggers)
    if not triggers:
        return None, report

    model, payload, counts = fit_decision(
        sources, tools, policy, settings, calibration, tools, execute, check,
    )
    calibrated = calibrated_risk(model, calibration, settings)
    _, measured, _ = measure_states(paired, tools, model, calibrated, execute, check)
    updated_regret = selection_regret(measured)
    report.update(regret_after_retraining=updated_regret, training_states=counts)
    return (model, payload, calibrated, updated_regret), report


def evaluate_candidate(candidate, target, target_dev, paired, holdout, sources, tools, policy,
                       previous_profiles, previous_regret, execute, check):
    candidate["cost"] = measure_cost(target_dev, candidate, execute)
    proposed = [tool for tool in tools if tool["task_id"] != candidate["task_id"]] + [candidate]
    settings = profiles(proposed)
    first, second = stage_one_and_two(
        target_dev, candidate, target["parents"], execute, GATE, "fidelity_first",
        existing_tools=tools, limits=Limits(**settings["fidelity_first"]),
    )
    report = dict(stage1=first, stage2=second)
    if not first["passed"] or (second is not None and not second["passed"]):
        return None, report

    candidate.update(gain=first["lower_bound"], harm_rate=first["severe_harm_rate"])
    if policy is None:
        missing = missing_base_tools(sources, proposed)
        if missing:
            report["missing_base_tools"] = missing
            return (proposed, None, None, None, None), report

    active_ids = {tool["action"] for tool in proposed}
    before_settings = previous_profiles if policy is not None else settings
    if policy is None:
        calibration, _, _ = measure_states(paired, proposed, None, settings, execute, check)
    else:
        calibration, measured, _ = measure_states(
            paired, tools, policy, before_settings, execute, check, extra_tools=[candidate],
        )
        before_regret = selection_regret(measured)
        thresholds, triggers = regret_thresholds(before_regret, previous_regret)
        report.update(regret=before_regret, regret_thresholds=thresholds, retraining_preferences=triggers)
    calibration = [row for row in calibration if row.action in active_ids]
    if not calibration:
        calibration, _, _ = measure_states(paired, proposed, None, settings, execute, check)
    model, payload, counts = fit_decision(
        sources, tools if policy is not None else proposed, policy, before_settings,
        calibration, proposed, execute, check, extra_tools=[candidate] if policy is not None else (),
    )
    if policy is None:
        model, payload, counts = fit_decision(
            sources, proposed, model, settings, calibration, proposed, execute, check,
        )
    settings = calibrated_risk(model, calibration, settings)
    result = system_comparison(holdout, tools, policy, proposed, model, settings, execute, check, before_settings)
    report.update(stage3=result, training_states=counts)
    if not result["passed"]:
        return None, report

    _, measurements, _ = measure_states(paired, proposed, model, settings, execute, check)
    regret = selection_regret(measurements)
    return (proposed, model, payload, settings, regret), report


def publish(root, version, tools, payload, settings, regret):
    output = root / "systems" / str(version)
    output.mkdir(parents=True)
    torch.save(payload, output / "decision_model.pth")
    records = []
    for tool in tools:
        record = dict(tool["tool"])
        for field in ("workspace", "checkpoint"):
            record[field] = Path(record[field]).relative_to(root).as_posix()
        records.append(dict(tool, tool=record))
    write_json(output / "tool_registry.json", dict(tools=records))
    write_json(output / "package.json", dict(
        checkpoint="decision_model.pth", registry="tool_registry.json", tool_root="../..",
        calibrated_shared_architecture=CONSTRUCTION_VERSION, final_test_used_for_selection=False,
        execution_variant={"name": EXECUTION_VERSION}, profiles=settings, regret_after_retraining=regret))
    write_json(root / "current_system.json", dict(package=(output / "package.json").relative_to(root).as_posix()))


@contextmanager
def candidate_workers(root, parallel):
    workers = ThreadPoolExecutor(max_workers=parallel)
    try:
        yield workers
    except BaseException:
        (root / "STOP").touch()
        raise
    finally:
        workers.shutdown(wait=True)


def run_construction(root, data, priors, gpus, model, binary, auth, hours, parallel):
    start = time.time()
    write_json(root / "run_control.json", dict(status="RUNNING", deadline_epoch=start+hours*3600))

    def check():
        check_live(root)

    tools, policy, settings, regret, feedback = [], None, None, None, []
    round_number, ordinal, successes, version = 0, 0, 0, 0
    status = "FAILED"
    try:
        sources = {domain: TrainingSource(data, domain) for domain in DOMAINS}
        partitions = {domain: source.validation_scenes() for domain, source in sources.items()}
        write_json(root / "validation_split.json", {
            domain: {role: [scene["scene_id"] for scene in scenes]
                     for role, scenes in zip(("calibration", "holdout"), split)}
            for domain, split in partitions.items()
        })
        paired, holdout = [], []
        for domain, source in sources.items():
            for destination, scenes in zip((paired, holdout), partitions[domain]):
                for scene in scenes:
                    for group in "ABC":
                        check()
                        destination.append(case_from(source.validation_patch(scene, group), domain))
        scores = {}
        while True:
            check()
            round_number += 1
            round_dir = root / "rounds" / str(round_number)
            round_dir.mkdir(parents=True)
            if policy is not None:
                with TemporaryDirectory(prefix="regret-", dir=root) as scratch:
                    executor = ToolExecutor(root, Path(scratch), gpus[0], check)
                    try:
                        updated, report = retrain_on_regret(
                            paired, sources, tools, policy, settings, regret, executor, check,
                        )
                    finally:
                        executor.close()
                if updated is not None:
                    policy, payload, settings, regret = updated
                    version += 1
                    publish(root, version, tools, payload, settings, regret)
                    report["system_version"] = version
                write_json(round_dir / "decision_regret.json", report)

            targets = candidate_targets(sources, tools)
            if policy is None:
                targets = {key: target for key, target in targets.items() if len(target["goals"]) == 1}
            # Reuse coverage measurements while the tools are unchanged.
            with TemporaryDirectory(prefix="coverage-", dir=root) as scratch:
                executor = ToolExecutor(root, Path(scratch), gpus[0], check)
                limit = Limits(**profiles(tools)["fidelity_first"])
                try:
                    for key, target in targets.items():
                        if key not in scores:
                            scores[key] = (coverage(target, target_cases(sources[target["domain"]],
                                                   partitions[target["domain"]][0], target["goals"]),
                                                    executor, limit)
                                           if target["parents"] or target["existing"] else 0.)
                finally:
                    executor.close()
            write_json(round_dir / "coverage.json", scores)
            for attempt in range(2):
                check()
                planner = round_dir / f"planning_{attempt+1}"
                planner.mkdir()
                try:
                    selected, stop_reason = choose_targets(root, planner, targets, scores, tools, feedback,
                                                           parallel, binary, model, auth)
                    break
                except (RuntimeError, ValueError) as error:
                    check()
                    write_json(planner / "error.json", dict(error=str(error)))
                    if attempt == 1:
                        raise
            if not selected:
                status = "PLANNER_STOPPED"
                write_json(round_dir / "stop.json", dict(reason=stop_reason))
                break
            jobs = []
            with candidate_workers(root, parallel) as workers:
                for target, gpu in zip(selected, gpus):
                    ordinal += 1
                    work = root / "candidates" / str(ordinal)
                    future = workers.submit(train_candidate, root, work, data, priors, target,
                                            target["parents"], gpu, binary, model, auth, ordinal, check)
                    jobs.append((future, target, work, gpu))
                for future, target, work, gpu in jobs:
                    check()
                    try:
                        candidate = future.result()
                    except (RuntimeError, ValueError, OSError) as error:
                        check()
                        work.mkdir(parents=True, exist_ok=True)
                        report = dict(target=target["id"], status="TRAINING_FAILED", error=str(error))
                        write_json(work / "admission.json", report)
                        feedback.append(report)
                        continue
                    domain = candidate["domain"]
                    # Admission compares against the pool at the time of the check, with pinned parents.
                    dev = target_cases(sources[domain], partitions[domain][0], candidate["goals"])
                    with TemporaryDirectory(prefix="admission-", dir=root) as scratch:
                        executor = ToolExecutor(root, Path(scratch), gpu, check)
                        try:
                            result, report = evaluate_candidate(
                                candidate, target, dev, paired, holdout, sources, tools, policy,
                                settings, regret, executor, check,
                            )
                        except (RuntimeError, ValueError, OSError) as error:
                            check()
                            result, report = None, dict(error=str(error))
                        finally:
                            executor.close()
                    if result is None:
                        status_name = "REJECTED"
                    elif result[1] is None:
                        status_name = "AWAITING_BASE_COVERAGE"
                    else:
                        status_name = "ADMITTED"
                    report.update(target=target["id"], status=status_name, action=candidate["action"])
                    write_json(work / "admission.json", report)
                    feedback.append(dict(target=target["id"], status=status_name, stage1=report.get("stage1"),
                                         stage2=report.get("stage2"), error=report.get("error")))
                    if result is not None:
                        first_system = policy is None
                        tools, policy, payload, settings, regret = result
                        scores.clear()
                        if policy is not None:
                            check()
                            successes += len(tools) if first_system else 1
                            version += 1
                            publish(root, version, tools, payload, settings, regret)
    except InterruptedError:
        status = "STOPPED" if time.time() < start+hours*3600 else "BUDGET_EXHAUSTED"
    except KeyboardInterrupt:
        status = "STOPPED"
    finally:
        write_json(root / "run_control.json", dict(status=status, started_epoch=start,
                   elapsed_hours=(time.time()-start)/3600, candidates=ordinal, admitted=successes))
    return successes
