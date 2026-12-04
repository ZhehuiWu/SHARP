"""Read the released training split and generate degradations from its recipes."""
from functools import lru_cache
import hashlib
from pathlib import Path
import re
from xml.etree import ElementTree

import h5py
import numpy as np

from .assets import asset_path
from .io import read_json
from .physical_degradations import COMPONENT_STAGES, apply_compound


DOMAINS = ("S1", "S2")
STRENGTHS = ("light", "medium", "heavy")


def stable_seed(*parts):
    key = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def scene_key(row):
    return row["dataset"], str(row["scene_id"])


@lru_cache(maxsize=1)
def arad_cube(path):
    from scipy.io import loadmat

    return np.asarray(loadmat(path)["data"], dtype=np.float32)


def offsets(row, height, width, size, seed, position):
    if min(height, width) < size:
        raise ValueError(f"Scene is smaller than the requested patch: {scene_key(row)}")
    if position is not None:
        top, left = position
        return [(max(0, min(top, height-size)), max(0, min(left, width-size)))]
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(height-size+1)), int(rng.integers(width-size+1))) for _ in range(9)]


def read_patch(root, row, size, seed, position=None):
    dataset = row["dataset"]
    if dataset == "ARAD1K":
        cube = arad_cube(asset_path(root, row["path"]))
        top, left = offsets(row, *cube.shape[:2], size, seed, position)[0]
        value = cube[top:top+size, left:left+size].transpose(2, 0, 1)
        wave = np.linspace(400, 700, len(value), dtype=np.float32)
        finite = np.isfinite(value)
        good = np.ones(len(value), bool)
    elif dataset == "ICVL":
        with h5py.File(asset_path(root, row["path"])) as stream:
            cube = stream["rad"]
            top, left = offsets(row, *cube.shape[1:], size, seed, position)[0]
            value = cube[:, top:top+size, left:left+size].astype(np.float32) / 4095.
        wave = np.linspace(400, 700, len(value), dtype=np.float32)
        finite = np.isfinite(value)
        good = np.ones(len(value), bool)
    elif dataset == "EMIT":
        with h5py.File(asset_path(root, row["image_path"])) as stream:
            cube = stream["reflectance"]
            wave = stream["sensor_band_parameters/wavelengths"][:]
            good = stream["sensor_band_parameters/good_wavelengths"][:].astype(bool)
            best = -1.
            for top, left in offsets(row, *cube.shape[:2], size, seed, position):
                item = cube[top:top+size, left:left+size].transpose(2, 0, 1)
                mask = np.isfinite(item) & (item > -9990)
                score = mask[good].mean()
                if score > best:
                    value, finite, best = item, mask, score
                if best == 1.:
                    break
    else:
        import rasterio
        from rasterio.windows import Window

        if dataset not in ("ENMAP", "AVIRIS_NG"):
            raise ValueError(f"Unsupported training dataset: {dataset}")
        with rasterio.open(asset_path(root, row["image_path"])) as stream:
            if dataset == "ENMAP":
                metadata = ElementTree.parse(asset_path(root, row["metadata_path"]))
                wave = [float(item.text) for item in metadata.iter()
                        if item.tag.split("}")[-1] == "wavelengthCenterOfBand" and item.text]
                good = np.ones(stream.count, bool)
            else:
                tags = stream.tags(ns="ENVI")
                wave = [float(item) for item in re.sub(r"[{}]", "", tags["wavelength"]).split(",")]
                good = (np.asarray([int(item) for item in re.sub(r"[{}]", "", tags["bbl"]).split(",")], bool)
                        if "bbl" in tags else np.ones(stream.count, bool))
            best = -1.
            for top, left in offsets(row, stream.height, stream.width, size, seed, position):
                patch = stream.read(window=Window(left, top, size, size), masked=True)
                item = np.asarray(patch.data, dtype=np.float32)
                mask = np.isfinite(item) & ~np.ma.getmaskarray(patch)
                score = mask[good].mean()
                if score > best:
                    value, finite, best = item, mask, score
                if best == 1.:
                    break
        if dataset == "ENMAP":
            value /= 10000.

    wave = np.asarray(wave, dtype=np.float32)
    if wave.shape != (len(value),) or len(good) != len(value):
        raise ValueError(f"Wavelength metadata does not match {scene_key(row)}")
    valid = np.flatnonzero(good & np.isfinite(wave) & (finite.mean(axis=(1, 2)) >= .95))
    valid = valid[np.argsort(wave[valid], kind="stable")]
    valid = valid[np.r_[True, np.diff(wave[valid]) > 0]] if len(valid) else valid
    if len(valid) < 2:
        raise ValueError(f"No valid spectral support for {scene_key(row)}")
    spatial = finite[valid].mean(axis=0) >= .95
    if not spatial.any():
        raise ValueError(f"No valid spatial support for {scene_key(row)}")
    clean = np.clip(np.where(finite[valid], value[valid], 0), 0, 1).astype(np.float32)
    return clean, wave[valid], spatial


def components_for(definitions, order, rng, quantile=None):
    components = []
    for name in order:
        item = {"type": name}
        for parameter, spec in definitions[name].items():
            if not isinstance(spec, dict):
                value = spec
            elif "range" in spec or spec.get("kind") == "range":
                lo, hi = spec.get("range", spec.get("values"))
                value = float(lo + (hi-lo) * (rng.random() if quantile is None else quantile))
            elif "choices" in spec or spec.get("kind") == "choice":
                choices = spec.get("choices", spec.get("values"))
                value = choices[int(rng.choice(len(choices), p=spec.get("probabilities")))]
            elif spec.get("kind") == "constant":
                value = spec["value"]
            else:
                raise ValueError(f"Unsupported degradation parameter: {name}/{parameter}")
            item[parameter] = value
        components.append(item)
    return components


def ordered(names):
    return tuple(sorted(dict.fromkeys(names), key=COMPONENT_STAGES.__getitem__))


def recipes(path):
    return tuple(dict.fromkeys(ordered(row["components"]) for row in read_json(path)["recipes"]))


def observation(clean, wave, spatial, components, order, seed):
    image = apply_compound(clean.transpose(1, 2, 0), components, seed, explicit_order=order).image
    return dict(image=np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32),
                wavelengths_nm=wave, valid=np.ones(len(wave), bool), spatial_valid=spatial)


class TrainingSource:
    """Sample the saved spatial split with online degradation and S2 augmentation."""
    def __init__(self, root, domain):
        self.root, self.domain = Path(root), domain
        protocol = self.root / "protocol"
        self.contract = read_json(protocol / "data_contract.json")
        if self.contract.get("final_test_accessed") is not False:
            raise ValueError("The training contract must exclude the final test sets")
        self.rows = read_json(protocol / f"{domain}_manifest.json")["rows"]
        allowed = {"train", "inner_validation", "outer_validation"}
        if any(row.get("release_split") not in allowed for row in self.rows):
            raise ValueError("Unexpected scene split in the training bundle")
        self.by_scene = {scene_key(row): row for row in self.rows}
        if len(self.by_scene) != len(self.rows):
            raise ValueError("A scene is assigned to more than one split")
        self.patches = read_json(protocol / f"{domain}_registry.json")["candidates"]
        with np.load(protocol / "indices.npz", allow_pickle=False) as index:
            self.indices = {split: index[f"{domain}_{split}"].copy()
                            for split in ("train", "inner_validation")}
        raw = read_json(protocol / f"{domain}_protocol.json")["strengths"]
        self.strengths = {
            level: {key: value for key, value in group.items() if key in COMPONENT_STAGES}
            for level, group in raw.items()
        }
        self.train_recipes = recipes(protocol / f"{domain}_recipes.json")
        self.dev_recipes = {group: recipes(protocol / f"{domain}_dev_{group}_recipes.json") for group in "ABC"}

    def count(self, split="train"):
        return len(self.indices[split]) * (30 if self.domain == "S2" else 1)

    def patch(self, index, split="train", epoch=0, target=None):
        indices = self.indices[split]
        if not 0 <= index < self.count(split):
            raise IndexError(index)
        record = self.patches[int(indices[index % len(indices)])]
        row = self.by_scene[scene_key(record)]
        if row["release_split"] != split:
            raise ValueError("Patch index escaped its declared scene split")
        seed = stable_seed(self.contract["seed"], self.domain, split, index, epoch)
        rng = np.random.default_rng(seed)
        augmentation = index // len(indices) % 10
        size = 64 if augmentation < 8 else (80, 96)[augmentation-8]
        position = (record["top"] + (64-size)//2, record["left"] + (64-size)//2)
        clean, wave, spatial = read_patch(self.root, row, size, seed, position)
        if size > 64:
            from scipy.ndimage import zoom

            clean = zoom(clean, (1, 64/size, 64/size), order=1)
            spatial = zoom(spatial, (64/size, 64/size), order=0)
        elif augmentation:
            clean = np.rot90(clean, augmentation % 4, axes=(1, 2))
            spatial = np.rot90(spatial, augmentation % 4)
            if augmentation >= 4:
                clean, spatial = clean[:, :, ::-1], spatial[:, ::-1]
        if self.domain == "S2":
            mode = (index // (10 * len(indices)) + epoch) % 4
            counts = [n for n in self.contract["spectral_sampling"]["candidate_counts"] if n <= len(wave)]
            if mode and counts:
                bands = int(rng.choice(counts))
                if mode == 1:
                    start = int(rng.integers(len(wave)-bands+1))
                    choice = np.arange(start, start+bands)
                elif mode == 2:
                    choice = np.linspace(0, len(wave)-1, bands).round().astype(int)
                else:
                    choice = np.sort(rng.choice(len(wave), bands, replace=False))
                clean, wave = clean[choice], wave[choice]
        strength = self.strengths[STRENGTHS[int(rng.integers(3))]]
        if target is None:
            options = self.train_recipes + tuple((name,) for name in strength)
            target = options[int(rng.integers(len(options)))]
        public = observation(clean, wave, spatial, components_for(strength, target, rng), target, seed)
        return dict(public, clean=np.ascontiguousarray(clean), dataset=row["dataset"],
                    scene_id=str(row["scene_id"]), key=f"{self.domain}/{split}/{index}")

    def sampled_indices(self, count):
        rng = np.random.default_rng(stable_seed(self.domain, "decision"))
        selected = rng.choice(self.count(), size=min(self.count(), count), replace=False)
        base = self.indices["train"]
        return sorted(map(int, selected), key=lambda index: scene_key(self.patches[int(base[index % len(base)])]))

    def validation_scenes(self):
        outer = [row for row in self.rows if row["release_split"] == "outer_validation"]
        calibration, holdout = [], []
        for dataset in sorted({row["dataset"] for row in outer}):
            scenes = sorted((row for row in outer if row["dataset"] == dataset),
                            key=lambda row: stable_seed(dataset, row["scene_id"]))
            boundary = (len(scenes)+1)//2
            calibration.extend(scenes[:boundary])
            holdout.extend(scenes[boundary:])
        if not calibration or not holdout:
            raise ValueError(f"{self.domain} needs disjoint outer calibration and holdout scenes")
        return calibration, holdout

    def validation_patch(self, row, group, target=None):
        seed = stable_seed(self.domain, *scene_key(row))
        clean, wave, spatial = read_patch(self.root, row, 64, seed)
        recipe_seed = stable_seed(seed, group, target)
        rng = np.random.default_rng(recipe_seed)
        strength = self.strengths[STRENGTHS[recipe_seed % 3]]
        if target is None:
            options = self.dev_recipes[group]
            target = options[int(rng.integers(len(options)))]
        components = components_for(strength, target, rng, quantile=.5)
        public = observation(clean, wave, spatial, components, target, recipe_seed)
        return dict(public, clean=clean, dataset=row["dataset"], scene_id=str(row["scene_id"]),
                    key=f"{self.domain}/{row['dataset']}/{row['scene_id']}/{group}")
