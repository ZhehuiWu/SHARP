"""Run SHARP on one image or on the paper’s test sets."""
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..data.assets import Assets
from ..data.io import read_json, write_json


RUNTIME_DIR = Path(__file__).with_name("runtime")
METRICS = ("mpsnr_db", "mssim", "sam_deg")
DIGITS = (2, 3, 2)
CASE_TOLERANCE = (1e-4, 1e-6, 1e-4)


def open_agent(assets, domain, gpu, memory_mib, work, profile="fidelity_first"):
    from .frozen_agent import FrozenAgent
    from .sequential_execution import gpu_assignment

    config = read_json(assets.file("package"))
    for name in ("checkpoint", "registry"):
        config[name] = str(assets.file(name))
    work.mkdir(parents=True, exist_ok=True)
    control = work / "run_control.json"
    if not control.exists():
        write_json(control, {"status": "RUNNING"})
    return FrozenAgent(work, config, domain, gpu_assignment(gpu, memory_mib), assets, profile)


def load_public(path):
    import h5py

    with h5py.File(path) as stream:
        return {key: stream[key][0] for key in
                ("image", "wavelengths_nm", "valid", "spatial_valid")}


def restore(assets, domain, observed, output, gpu, memory_mib=8000):
    import h5py
    import torch
    from tempfile import TemporaryDirectory

    torch.set_num_threads(2)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="sharp-restore-", dir=output.parent) as temporary:
        work = Path(temporary)
        model = open_agent(assets, domain, gpu, memory_mib, work)
        try:
            start = time.perf_counter()
            prediction, trace = model.restore(load_public(observed), work / "image")
            elapsed = time.perf_counter() - start
        finally:
            model.shutdown()
    partial = output.with_suffix(".partial.h5")
    with h5py.File(partial, "w") as stream:
        stream.create_dataset("image", data=prediction, compression="lzf")
    partial.replace(output)
    return trace, elapsed


def cases(assets, domain):
    from ..data.online_final import cases as online_cases

    return online_cases(assets, domain)


def run_shard(assets, domain, directory, gpu, shard=0, shards=8, limit=None, memory_mib=8000):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".shard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_shard(assets, domain, directory, gpu, shard, shards, limit, memory_mib)


def _run_shard(assets, domain, directory, gpu, shard, shards, limit, memory_mib):
    import h5py
    import numpy as np
    import torch

    torch.set_num_threads(2)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(domain=domain, gpu_memory_budget_mib=memory_mib,
                    shard=shard, shards=shards, limit=limit,
                    platform=dict(torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__),
                    fresh_inference=True, gt_used_for_decision=False)
    marker = directory / "contract.json"
    if marker.exists():
        previous = read_json(marker)
        if any(previous.get(name) != value for name, value in metadata.items()):
            raise ValueError(f"Run settings changed for {directory}")
    write_json(marker, metadata)
    target = cases(assets, domain)[shard::shards]
    if limit is not None:
        target = target[:limit]
    rows_dir = directory / "rows"
    rows_dir.mkdir(exist_ok=True)
    model = open_agent(assets, domain, gpu, memory_mib, directory)
    from .bounded_original_metrics import evaluate_original_restoration

    try:
        for key, group, observed, labels in target:
            record = rows_dir / (key + ".json")
            if record.exists():
                resume = read_json(record)
                if (directory / resume["restored_file"]).is_file():
                    continue
            public = observed.load()
            start = time.perf_counter()
            prediction, execution = model.restore(public, directory / "work" / key)
            elapsed = time.perf_counter() - start
            model.close()
            if prediction.shape != public["image"].shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid output for {key}")
            restored = directory / "restored" / (key + ".h5")
            restored.parent.mkdir(exist_ok=True)
            temporary = restored.with_suffix(".partial.h5")
            with h5py.File(temporary, "w") as stream:
                stream.create_dataset("image", data=prediction, compression="lzf")
            temporary.replace(restored)
            with h5py.File(labels) as stream:
                metrics = evaluate_original_restoration(
                    stream["clean"][:], public["image"], prediction, public["valid"], public["spatial_valid"])
            write_json(record, dict(id=key, group=group, restored_file=str(restored.relative_to(directory)),
                                    metrics=metrics, execution=execution, inference_s=elapsed,
                                    minimum_continuation_utility=model.sequential.limits.minimum_continuation_utility))
            print(f"{key} {metrics['mpsnr_db']:.4f} dB ({elapsed:.1f} s)", flush=True)
    finally:
        model.shutdown()
    if {p.stem for p in rows_dir.glob("*.json")} != {case[0] for case in target}:
        raise ValueError("Unexpected shard coverage")
    write_json(directory / "complete.json", {"cases": len(target), "contract": metadata})


def trajectory(row):
    execution = row["execution"]
    return {
        "accepted_steps": execution["accepted_steps"],
        "attempts": execution["attempts"],
        "stop_reason": execution["stop_reason"],
        "actions": [(step.get("action"), step.get("accepted")) for step in execution["trace"]],
    }


def compare(assets, directory, partial=False):
    import numpy as np

    result = {}
    for domain in ("S1", "S2"):
        original = assets.original_rows(domain)
        shards = sorted((directory / domain).glob("shard_*"))
        new = {}
        for shard in shards:
            metadata = read_json(shard / "contract.json")
            if not partial and (metadata["limit"] is not None or not (shard / "complete.json").exists()):
                raise ValueError(f"Shard is incomplete: {shard}")
            for path in sorted((shard / "rows").glob("*.json")):
                row = read_json(path)
                if row["id"] in new or row["id"] not in original:
                    raise ValueError(f"Duplicate or unexpected ID {row['id']}")
                new[row["id"]] = row
        if not partial and new.keys() != original.keys():
            raise ValueError(f"Incomplete {domain} coverage: {len(new)}/{len(original)}")
        groups = defaultdict(list)
        differences = {}
        for key, row in new.items():
            ref = original[key]
            if row["group"] != ref["job"]["group"]:
                raise ValueError(f"Group mismatch: {key}")
            diff = [row["metrics"][metric] - ref["metrics"][metric] for metric in METRICS]
            actual_trace, original_trace = trajectory(row), trajectory(ref)
            actual_accepted = [action for action, accepted in actual_trace["actions"] if accepted]
            original_accepted = [action for action, accepted in original_trace["actions"] if accepted]
            differences[key] = dict(metrics=diff,
                                    matches=all(abs(d) <= t for d, t in zip(diff, CASE_TOLERANCE)),
                                    same_trajectory=actual_trace == original_trace,
                                    same_accepted_actions=actual_accepted == original_accepted)
            if not differences[key]["same_trajectory"]:
                differences[key]["trace_difference"] = dict(fresh=actual_trace, archive=original_trace)
            groups[row["group"]].append(key)
            groups["Overall"].append(key)
        summary = {}
        for name, keys in groups.items():
            actual, expected = ([float(np.mean([rows[key]["metrics"][metric] for key in sorted(keys)]))
                                 for metric in METRICS] for rows in (new, original))
            visible = 3 if name == "Overall" else 1
            summary[name] = dict(new=actual, expected=expected, count=len(keys), matches=all(
                f"{a:.{digits}f}" == f"{b:.{digits}f}" for a, b, digits
                in zip(actual[:visible], expected[:visible], DIGITS)))
        result[domain] = dict(
            total=len(original), count=len(new), summary=summary, differences=differences,
            seconds_per_image=float(np.mean([row["inference_s"] for row in new.values()])) if new else None,
            original_seconds_per_image=float(np.mean([row["inference_s"] for row in original.values()])),
            peak_allocated_mib=max((row["execution"]["peak_allocated_mib"] or 0. for row in new.values()),
                                   default=None))
    result["exact_at_paper_precision"] = bool(not partial and all(
        item["matches"] for domain in ("S1", "S2") for item in result[domain]["summary"].values()))
    result["all_cases_match_tolerance"] = all(
        row["matches"] for domain in ("S1", "S2") for row in result[domain]["differences"].values())
    result["all_trajectories_match"] = all(
        row["same_trajectory"] for domain in ("S1", "S2") for row in result[domain]["differences"].values())
    result["all_accepted_actions_match"] = all(
        row["same_accepted_actions"] for domain in ("S1", "S2") for row in result[domain]["differences"].values())
    return result


def run_final(output, gpus, max_workers, reserve_mib, asset_config=None, asset_root=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_final(output, gpus, max_workers, reserve_mib, asset_config, asset_root)


def _run_final(output, gpus, max_workers, reserve_mib, asset_config, asset_root=None):
    command = [sys.executable, "-m", "sharp"]
    if asset_config:
        command.extend(["--assets", str(Path(asset_config).resolve())])
    if asset_root is not None:
        command.extend(["--asset-root", str(Path(asset_root).expanduser().resolve())])
    tasks = []
    for shard in range(8):
        for domain in ("S1", "S2"):
            index = f"{shard:02d}"
            if (output / domain / f"shard_{index}" / "complete.json").exists():
                continue
            tasks.append(dict(id=f"sharp_{domain}_{index}", cwd=os.getcwd(), peak_memory_mib=8000,
                              command=command + ["evaluate", "--domain", domain, "--shards", "8", "--shard", str(shard),
                                                 "--gpu", "{gpu}", "--output", str(output)]))
    if tasks:
        manifest = output / "tasks.jsonl"
        manifest.write_text("".join(json.dumps(task) + "\n" for task in tasks))
        subprocess.run([sys.executable, str(RUNTIME_DIR / "gpu_task_queue.py"), "--tasks", str(manifest),
                        "--output", str(output / "queue"), "--gpus", *map(str, gpus),
                        "--max-workers", str(max_workers), "--reserve-mib", str(reserve_mib)], check=True)
    result = compare(Assets(asset_config, root=asset_root), output)
    write_json(output / "parity.json", result)
    if not (result["exact_at_paper_precision"] and result["all_cases_match_tolerance"]
            and result["all_accepted_actions_match"]):
        raise ValueError(f"Metric parity failed. See {output / 'parity.json'}")
