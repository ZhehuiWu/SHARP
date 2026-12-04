"""Run the paper's sequential policy with one resident GPU tool at a time."""
import atexit
from dataclasses import replace
import json
import time

import numpy as np

from ..decision.calibrated_shared_quality import CalibratedPolicy
from .runtime.native_resident_runtime_compat import ResidentTool
from .runtime.tool_mounts import check_live
from .source_support_execution import run


def linear_bands(image, source, target):
    from scipy.interpolate import interp1d

    mapped = interp1d(source, image, axis=0, bounds_error=False,
                      fill_value=(image[0], image[-1]), assume_sorted=True)(target)
    return np.ascontiguousarray(mapped, dtype=np.float32)


class FrozenAgent:
    def __init__(self, work, config, domain, gpu, assets, profile="fidelity_first"):
        self.work, self.domain, self.gpu = work, domain, gpu
        self.profile = profile
        self.sequential = CalibratedPolicy(config, profile)
        self.tools = [assets.relocate_tool(tool) for tool in self.sequential.registry["tools"]]
        self.sequential.tools = [assets.relocate_tool(tool) for tool in self.sequential.tools]
        if "minimum_continuation_utility" not in config["profiles"][profile]:
            limits = self.sequential.limits
            self.sequential.limits = replace(limits, minimum_continuation_utility=limits.minimum_utility)
        self.assets = assets
        self.resident = self.action = None
        atexit.register(self.close)

    def close(self):
        if self.resident is not None:
            self.resident.close()
            if self.resident.thread.is_alive():
                raise RuntimeError("Previous tool worker did not stop")
            self.resident = self.action = None

    def shutdown(self):
        self.close()
        atexit.unregister(self.close)

    def execute(self, tool, observed, attempt):
        check_live(self.work)
        execution = tool["execution"]
        if tool["action"] != self.action:
            self.close()
            directory = self.work / "resident" / str(tool["action"])
            if self.sequential.config.get("fresh_resident_lifetimes"):
                directory /= str(time.time_ns())
            gpu = self.gpu
            budget = self.sequential.allocator_budget_mib
            if budget is not None:
                gpu = dict(gpu, memory_budget_mib=min(gpu["memory_budget_mib"], int(budget)))
            self.resident = ResidentTool(
                self.work, tool["tool"], directory, gpu,
                variant=execution["variant"], spatial=execution["spatial"],
                spectral=execution.get("spectral", "overlap60"),
                resolve_path=self.assets.resolve_frozen_path,
            )
            self.action = tool["action"]

        height, width = observed["image"].shape[-2:]
        original = observed
        bridge_bands = observed.get("fixed_tool_bands")
        bridge_wave = None
        if bridge_bands and bridge_bands != observed["image"].shape[0]:
            wave = observed["wavelengths_nm"]
            valid = observed["valid"]
            if valid.sum() < 2:
                raise ValueError("Spectral mapping requires at least two valid bands")
            bridge_wave = np.linspace(wave[0], wave[-1], bridge_bands, dtype=np.float32)
            observed = dict(observed, image=linear_bands(observed["image"][valid], wave[valid], bridge_wave),
                            wavelengths_nm=bridge_wave, valid=np.ones(bridge_bands, dtype=bool))
        ph, pw = (-height) % 32, (-width) % 32
        if ph or pw:
            observed = dict(
                observed,
                image=np.pad(observed["image"], ((0, 0), (0, ph), (0, pw)), mode="reflect"),
                spatial_valid=np.pad(observed["spatial_valid"], ((0, ph), (0, pw)), mode="reflect"),
            )
        value, resources = self.resident.predict(observed)
        resources["native_spatial_pad"] = [ph, pw]
        value = value[:, :height, :width]
        if bridge_wave is not None:
            value = linear_bands(value, bridge_wave, original["wavelengths_nm"])
            value[~original["valid"]] = original["image"][~original["valid"]]
            resources["tool_bands"] = bridge_bands
        return value, resources

    def restore(self, row, work):
        work.mkdir(parents=True, exist_ok=True)

        def record_step(item):
            with (work / "execution.jsonl").open("a") as stream:
                stream.write(json.dumps(item) + "\n")

        policy = self.sequential
        return run(
            row, self.domain, policy.tools, policy, self.execute,
            policy.limits, self.profile, policy.goals, record_step=record_step,
            check_live=lambda: check_live(self.work), source_row=row,
            cache_observations=policy.config.get("cache_observations", False),
        )
