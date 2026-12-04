"""Generate, train, and verify candidate restoration tools in separate sandboxes."""
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from ..data.assets import sha256
from ..data.io import read_json, write_json
from ..decision.construction_replay import measure_tool
from ..restoration.runtime.native_resident_runtime_compat import ResidentTool
from ..restoration.runtime.tool_factory_runtime import execute, sandbox
from ..restoration.runtime.tool_mounts import safe_artifact


class ToolExecutor:
    def __init__(self, root, work, gpu, check_live):
        self.root, self.work, self.gpu, self.check_live = root, work, gpu, check_live
        self.worker, self.action = None, None
        self.sequence = 0

    def close(self):
        if self.worker is not None:
            self.worker.close()
            if self.worker.thread.is_alive():
                raise RuntimeError("Tool subprocess did not stop")
            self.worker, self.action = None, None

    def __call__(self, tool, row, attempt=0):
        self.check_live()
        if self.action != tool["action"]:
            self.close()
            self.sequence += 1
            self.worker = ResidentTool(self.root, tool["tool"], self.work / str(self.sequence),
                                       self.gpu, **tool["execution"])
            self.action = tool["action"]
        height, width = row["image"].shape[-2:]
        ph, pw = (-height) % 32, (-width) % 32
        if ph or pw:
            row = dict(row, image=np.pad(row["image"], ((0, 0), (0, ph), (0, pw)), mode="reflect"),
                       spatial_valid=np.pad(row["spatial_valid"], ((0, ph), (0, pw)), mode="reflect"))
        restored, measured = self.worker.predict(row)
        return restored[:, :height, :width], measured


def codex_request(root, workspace, prompt, schema, binary, model, auth, inputs=(), timeout=240):
    write_json(workspace / "schema.json", schema)
    (workspace / ".codex-runtime").mkdir()
    mounts = [(binary.parent, "/opt/codex"), *inputs]
    for name in ("config.toml", "auth.json"):
        if (auth / name).is_file():
            mounts.append((auth / name, "/work/.codex-runtime/" + name))
    command = ["/opt/codex/" + binary.name, "-a", "never", "exec", "--sandbox", "danger-full-access",
               "--skip-git-repo-check", "--ephemeral", "--json",
               "--output-schema", "/work/schema.json", "-o", "/work/result.json"]
    if model:
        command += ["--model", model]
    result = execute(sandbox(workspace, mounts, command + ["-"], codex=True),
                     workspace, workspace / "codex.jsonl", None, root / "STOP", prompt,
                     phase_timeout=timeout)
    if result["returncode"] or result["reason"] or not (workspace / "result.json").is_file():
        raise RuntimeError(f"Codex request failed ({result['reason'] or result['returncode']}). "
                           f"See {workspace / 'codex.jsonl'}")
    return read_json(workspace / "result.json")


def shape_schema(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


PROPOSAL_SCHEMA = shape_schema({
    "steps": {"type": "integer"},
    "files": {"type": "array", "items": {"type": "string"}},
    "diagnostics": {"type": "string"},
})


def train_candidate(root, work, data, priors, target, parents, gpu, binary, model, auth, ordinal, check_live):
    """The coding session produces source. A network-free worker executes that source."""
    domain, goals, kind = target["domain"], target["goals"], target["kind"]
    work.mkdir(parents=True)
    coding, tool_dir = work / "coding", work / "tool"
    coding.mkdir()
    tool_dir.mkdir()
    parent_paths = []
    dependencies = [(priors / "code", "/priors/code")]
    if (priors / "weights").is_dir():
        dependencies.append((priors / "weights", "/priors/weights"))
    for parent in parents:
        record = parent["tool"]
        workspace = Path(record["workspace"])
        name = f"/tools/action_{parent['action']}"
        dependencies.append((workspace, name))
        parent_paths.append(dict(module=name+"/inference.py",
                                 checkpoint=name+"/"+Path(record["checkpoint"]).relative_to(workspace).as_posix()))
    prior_names = ", ".join(sorted(item.name for item in (priors / "code").iterdir()))
    prompt = f"""Write an HSI restoration {kind} for {domain}, targeting {goals}.
Inspect the applicable design priors in /priors/code. Available projects: {prior_names}.
Pretrained weights from those projects may be available in /priors/weights.
The training worker will mount the published SHARP package and the indexed training split.
Use from sharp.data.training import TrainingSource. Use
TrainingSource('/data', '{domain}'), source.count(), and
source.patch(index, epoch=epoch, target={tuple(goals)!r}). The patch dictionary includes
image (degraded BHW float32), clean (supervision), wavelengths_nm, valid, and spatial_valid.
Use the train split for fitting. For validation and checkpoint selection, use
source.count('inner_validation') and source.patch(index, split='inner_validation').
Native band counts can vary. Support variable bands for S2.
Design and write train.py taking --steps N; save a real learned checkpoint at checkpoint.pth.
Train using cuda:0. The budget may end the job before all steps run.
Write inference.py defining load_tool(checkpoint, device), returning a callable
restore(image, wavelengths_nm, valid, spatial_valid) that returns a tensor of the input shape.
The image is NCHW. Only source files, the weights checkpoint, and explicitly mounted prior
and parent files will be available at inference. Use simple package imports.
Here are admitted parent interfaces, mounted during training and inference:
{json.dumps(parent_paths)}.
A coordinator fuses parent results using learned spatial and spectral weights.
A serial adapter adjusts the input, intermediate, or output of a chain of parents.
Select a training step budget and return all Python source filenames in the files array.
The response is JSON; write the actual Python files in the current workspace.
"""
    proposal = codex_request(root, coding, prompt, PROPOSAL_SCHEMA, binary, model, auth,
                             dependencies, timeout=1800)
    steps, files = proposal["steps"], set(proposal["files"])
    if type(steps) is not int or steps < 1 or not {"train.py", "inference.py"} <= files:
        raise ValueError("Candidate must provide train.py, inference.py, and a positive training schedule")
    for name in sorted(files):
        if Path(name).name != name or Path(name).suffix != ".py":
            raise ValueError("Candidate source files must be Python files at the workspace root")
        shutil.copy2(safe_artifact(coding, name), tool_dir / name)
    source_hashes = {name: sha256(tool_dir / name) for name in sorted(files)}

    package = Path(__file__).resolve().parents[1]
    mounts = [(package, "/harness/sharp"), (data / "protocol", "/data/protocol")]
    for split in ("train", "inner_validation"):
        mounts.append((data / "scenes" / domain / split, f"/data/scenes/{domain}/{split}"))
    check_live()
    command = [sys.executable, "/work/train.py", "--steps", str(steps)]
    result = execute(sandbox(tool_dir, mounts + dependencies, command, gpu=gpu),
                     tool_dir, tool_dir / "training.log", None, root / "STOP")
    check_live()
    if result["returncode"]:
        raise RuntimeError(f"Candidate training failed. See {tool_dir / 'training.log'}")
    if any(sha256(safe_artifact(tool_dir, name)) != digest for name, digest in source_hashes.items()):
        raise ValueError("Candidate training modified its source")
    checkpoint = safe_artifact(tool_dir, "checkpoint.pth")
    if checkpoint.stat().st_size == 0:
        raise ValueError("Candidate checkpoint is empty")

    # Keep parent versions pinned. Nested dependencies get independent aliases.
    pinned = [(str(source), mount) for source, mount in dependencies]
    record = dict(workspace=str(tool_dir), checkpoint=str(checkpoint), code_sha256=source_hashes,
                  checkpoint_sha256=sha256(checkpoint))
    write_json(tool_dir / "proposal.json", dict(inference_module="inference.py", train_argv=["train.py"]))
    write_json(tool_dir / "sealed_candidate.json", dict(
        code_sha256=source_hashes, proposal=read_json(tool_dir / "proposal.json"), mounts=pinned))
    return dict(action=ordinal, task_id=target["id"], domain=domain, goals=goals, tool=record,
                kind=kind, parents=[item["action"] for item in parents], diagnostics=proposal["diagnostics"],
                scope={"min_bands": 31, "max_bands": 31} if domain == "S1" else {"min_bands": 2},
                execution=dict(variant="original", spatial="native", spectral="overlap60"), candidate_eligible=True)


def measure_cost(cases, candidate, execute_tool):
    measurements = []
    for case in cases:
        _, result = measure_tool(execute_tool, candidate, case.public)
        measurements.append((result["inference_s"], result["peak_allocated_mib"]))
    seconds, memory = np.asarray(measurements).T
    return dict(time_s=float(np.quantile(seconds, .95)), memory_mib=float(memory.max()),
                measurement_scope="CALIBRATION")
