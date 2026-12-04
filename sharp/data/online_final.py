"""Replay the frozen A/B/C degradations from the published clean cubes."""
from dataclasses import dataclass
from pathlib import Path

from .assets import asset_path
from .io import read_json


@dataclass(frozen=True)
class OnlineObservation:
    key: str
    clean: Path
    metadata: Path
    recipe: dict

    def load(self):
        import h5py
        import numpy as np
        from .physical_degradations import apply_compound

        with h5py.File(self.clean, "r") as stream:
            clean = stream["clean"][:]
        with np.load(self.metadata, allow_pickle=False) as stream:
            public = {name: stream[name] for name in ("wavelengths_nm", "valid", "spatial_valid")}
        recipe = self.recipe
        image = apply_compound(clean.transpose(1, 2, 0), recipe["parameters"], recipe["seed"],
                               explicit_order=recipe["order"]).image
        image = np.ascontiguousarray(np.clip(np.nan_to_num(image), 0, 1).transpose(2, 0, 1),
                                     dtype=np.float32)
        return dict(public, image=image)


def cases(assets, domain):
    root = assets.test_data
    release = read_json(root / "manifest.json")
    source = read_json(assets.file("source_contract"))
    selected = set(read_json(assets.file("manifest"))[domain])
    units = release["domains"][domain]
    expected_units = [unit["id"] for unit in source["observations"]["units"]
                      if unit["domain"] == domain]
    if [unit["id"] for unit in units] != expected_units:
        raise ValueError(f"Unexpected clean region coverage: {domain}")
    result = []
    for unit in units:
        clean = asset_path(root, unit["clean"])
        metadata = asset_path(root, unit["metadata"])
        groups = unit["recipes"]
        if set(groups) != set("ABC"):
            raise ValueError(f"Expected three frozen recipes: {unit['id']}")
        for group in "ABC":
            key = unit["id"] + "_" + group
            observed = OnlineObservation(key, clean, metadata, groups[group])
            result.append((key, group, observed, clean))
    if len(result) != len(selected) or {item[0] for item in result} != selected:
        raise ValueError("Frozen source and online final manifest differ")
    return result
