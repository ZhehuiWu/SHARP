"""Run the sensor, unseen-degradation, real EnMAP, and Samson experiments."""
import re
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from ..data.assets import Assets, asset_path
from ..data.io import read_json
from ..data.physical_degradations import COMPONENT_STAGES, apply_compound
from . import evaluation, unmixing
from .bounded_original_metrics import evaluate_original_pair


PROFILES = ("fidelity_first", "spectral_fidelity", "fast", "low_memory")
SENSORS = {"KAIST": ("S1", 28), "DESIS": ("S2", 60)}
IMAGE_SUFFIXES = {".npz", ".h5", ".hdf5"}


@dataclass(frozen=True)
class ExperimentCase:
    key: str
    dataset: str
    domain: str
    cube: Path
    expected_bands: int = None
    group: str = None
    recipe: dict = None
    metadata: Path = None
    vca_seed: int = 2026


def random_components(domain, rng):
    """Draw two to five degradation families using the ranges in Supplement S2."""
    natural = domain == "S1"
    ranges = {
        "gaussian_poisson": {
            "poisson_peak": (140, 1400) if natural else (220, 1600),
        },
        "stripe": {
            "column_fraction": (0.02, 0.18) if natural else (0.015, 0.13),
        },
        "deadline": {
            "column_fraction": (0.008, 0.075) if natural else (0.005, 0.05),
            "band_fraction": (0.08, 0.55) if natural else (0.04, 0.42),
        },
        "impulse": {"fraction": (0.001, 0.04) if natural else (0.0005, 0.022)},
        "pixel_missing": {"fraction": (0.05, 0.45)},
        "band_missing": {"fraction": (0.03, 0.32) if natural else (0.015, 0.22)},
        "optical_blur": {},
        "spatial_sampling": {},
    }
    if not natural:
        ranges["haze"] = {"spatial_variation": (0.03, 0.27)}

    families = rng.choice(list(ranges), size=int(rng.integers(2, 6)), replace=False)
    components = []
    for family in families:
        component = {name: float(rng.uniform(*bounds)) for name, bounds in ranges[family].items()}
        if family == "stripe":
            if rng.integers(2):
                family = "multiplicative_stripe"
                amplitude = (0.03, 0.29) if natural else (0.02, 0.22)
            else:
                family = "additive_stripe"
                amplitude = (0.02, 0.25) if natural else (0.015, 0.19)
            component["amplitude"] = float(rng.uniform(*amplitude))
        elif family == "gaussian_poisson":
            component.update(sigma_min=0.003 if natural else 0.001,
                             sigma_max=0.09 if natural else 0.075)
        elif family == "optical_blur":
            component.update(sigma_min=0.3 if natural else 0.2,
                             sigma_max=3.0 if natural else 2.2)
        elif family == "spatial_sampling":
            component["scale"] = int(rng.integers(2, 5))
        components.append(dict(type=str(family), **component))
    return components


def add_unseen(recipe, degradation):
    order = list(recipe["order"])
    stage = COMPONENT_STAGES[degradation]
    position = next((i for i, name in enumerate(order) if COMPONENT_STAGES[name] >= stage), len(order))
    order.insert(position, degradation)
    extra = {"type": degradation, "seed": recipe.get("unseen_seed", recipe["seed"])}
    return dict(seed=recipe["seed"], order=order, parameters=[*recipe["parameters"], extra])


def generate(clean, recipe):
    if len(recipe["order"]) < 2:
        raise ValueError("Expected a composite degradation recipe")
    return np.ascontiguousarray(apply_compound(
        clean.transpose(1, 2, 0), recipe["parameters"], recipe["seed"],
        explicit_order=recipe["order"]).image.transpose(2, 0, 1))


def load_cube(data, field):
    cube = np.asarray(data[field], dtype=np.float32)
    if cube.ndim == 4 and cube.shape[0] == 1:
        cube = cube[0]
    if (cube.ndim != 3 or min(cube.shape) < 2 or not np.isfinite(cube).all()
            or cube.min() < -1e-5 or cube.max() > 1 + 1e-5):
        raise ValueError(f"{field} must be a finite [B,H,W] cube scaled to [0,1]")
    return np.ascontiguousarray(np.clip(cube, 0, 1))


def observation(data, image):
    bands, height, width = image.shape
    known = "wavelengths_nm" in data
    wave = (np.asarray(data["wavelengths_nm"], dtype=np.float32).reshape(-1) if known
            else np.linspace(0, 1, bands, dtype=np.float32))
    valid = (np.asarray(data["valid"], dtype=bool).reshape(-1) if "valid" in data
             else np.ones(bands, dtype=bool))
    spatial = np.asarray(data["spatial_valid"], dtype=bool) if "spatial_valid" in data else np.ones((height, width), bool)
    if spatial.ndim == 3 and spatial.shape[0] == 1:
        spatial = spatial[0]
    if (wave.shape != (bands,) or not np.isfinite(wave).all() or not np.all(np.diff(wave) > 0)
            or valid.shape != (bands,) or not valid.any()
            or spatial.shape != (height, width) or not spatial.any()):
        raise ValueError("Invalid wavelengths or spatial/spectral support")
    return dict(image=image, wavelengths_nm=wave, wavelengths_known=known, valid=valid, spatial_valid=spatial)


def manifest_cases(path, experiment):
    document = read_json(path)
    seen = set()
    for case in document["cases"]:
        key = case["id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key) or key in seen:
            raise ValueError(f"Invalid or duplicate case ID {key}")
        seen.add(key)
        if experiment == "cross-dataset":
            dataset = case["dataset"]
            domain, expected_bands = SENSORS[dataset]
        elif experiment == "real":
            dataset, domain, expected_bands = "EnMAP", "S2", 224
        elif experiment == "unmix":
            dataset, domain, expected_bands = "Samson", "S2", 156
        else:
            domain = dataset = case["domain"]
            expected_bands = None
        if domain not in ("S1", "S2"):
            raise ValueError(f"Unknown domain {domain}")
        recipe = case.get("recipe")
        yield ExperimentCase(
            key, dataset, domain, asset_path(path.parent, case["cube"]),
            expected_bands=expected_bands, group=case.get("group") if recipe else None,
            recipe=recipe, vca_seed=int(case.get("vca_seed", 2026)),
        )


def input_cases(path, dataset, domain, expected_bands=None):
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        paths = [path]
    else:
        raise ValueError("Expected an NPZ or HDF5 file or a directory containing those files")
    keys = set()
    for cube in paths:
        if cube.stem in ("", ".", ".."):
            raise ValueError(f"Invalid input filename stem: {cube.name}")
        if cube.stem in keys:
            raise ValueError(f"Duplicate input filename stem: {cube.stem}")
        keys.add(cube.stem)
        yield ExperimentCase(cube.stem, dataset, domain, cube, expected_bands=expected_bands)


def clean_table1_cases(assets, domain):
    root = assets.test_data
    for row in read_json(root / "manifest.json")["domains"][domain]:
        yield ExperimentCase(
            row["id"], domain, domain, asset_path(root, row["clean"]),
            metadata=asset_path(root, row["metadata"]),
        )


def load_case(experiment, case, degradation, rng):
    field = "image" if experiment == "real" else "clean"
    with ExitStack() as stack:
        path = case.cube
        data = stack.enter_context(
            np.load(path, allow_pickle=False) if path.suffix.lower() == ".npz" else h5py.File(path, "r"))
        support = data if case.metadata is None else stack.enter_context(
            np.load(case.metadata, allow_pickle=False))
        anchor = load_cube(data, field)
        if experiment == "real":
            image = anchor
        elif case.recipe is not None:
            recipe = add_unseen(case.recipe, degradation) if experiment == "unseen" else case.recipe
            image = generate(anchor, recipe)
        else:
            components = random_components(case.domain, rng)
            if experiment == "unseen":
                components.append({"type": degradation})
            seed = int(rng.integers(2**63))
            result = apply_compound(anchor.transpose(1, 2, 0), components, seed)
            image = np.ascontiguousarray(result.image.transpose(2, 0, 1))
        public = observation(support, image)
        refs = {name: np.asarray(data[name]) for name in ("endmembers", "abundance")} if experiment == "unmix" else {}
    return public, None if experiment == "real" else anchor, refs


def saved_prediction(root, variant, key):
    path = root / variant / (key + ".h5")
    with h5py.File(path) as stream:
        image = load_cube(stream, "image")
    record = path.with_suffix(".json")
    resources = {}
    if record.is_file():
        values = read_json(record)
        for name in ("inference_s", "peak_allocated_mib"):
            if name in values:
                resources[name] = values[name]
    return image, resources


def score_pair(clean, image, public):
    # Pass HWC explicitly to avoid ambiguity when spatial width equals band count.
    result = evaluate_original_pair(clean.transpose(1, 2, 0), image.transpose(1, 2, 0),
                                    public["valid"], public["spatial_valid"])
    return {name: result[name] for name in evaluation.METRICS}


def summarize(rows):
    groups = {}
    for row in rows:
        for group in ("Overall", row["group"]):
            if group:
                groups.setdefault((row["dataset"], row["variant"], group), []).append(row["metrics"])
    summary = {}
    for (dataset, variant, group), entries in groups.items():
        names = set.intersection(*(set(record) for record in entries))
        averages = {name: float(np.mean([record[name] for record in entries])) for name in sorted(names)}
        summary.setdefault(dataset, {}).setdefault(variant, {})[group] = dict(cases=len(entries), **averages)
    return summary


def run(args, assets):
    experiment = args.command
    both_domains = experiment == "unseen" and args.domain == "both"
    if args.manifest:
        cases = list(manifest_cases(args.manifest, experiment))
    elif args.input:
        if experiment == "cross-dataset":
            domain, bands = SENSORS[args.dataset]
            cases = list(input_cases(args.input, args.dataset, domain, bands))
        elif experiment == "unseen":
            cases = list(input_cases(args.input, args.domain, args.domain))
        else:
            dataset, bands = ("EnMAP", 224) if experiment == "real" else ("Samson", 156)
            cases = list(input_cases(args.input, dataset, "S2", bands))
    elif both_domains:
        cases = []
        for domain in ("S1", "S2"):
            domain_cases = list(clean_table1_cases(assets, domain))
            cases.extend(domain_cases[:args.limit])
    else:
        cases = list(clean_table1_cases(assets, args.domain))
    if experiment == "unmix":
        cases = [
            replace(case, key=f"{case.key}_{draw:02d}")
            for case in cases if case.recipe is None
            for draw in range(1, 51)
        ] + [case for case in cases if case.recipe is not None]
    if args.limit is not None and not both_domains:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("The experiment has no cases")
    if len({case.key for case in cases}) != len(cases):
        raise ValueError("Experiment case names must be unique")

    variants = {"restored": (assets, PROFILES[0])}
    predictions = {"restored": args.predictions}
    if experiment == "unseen":
        variants = {"direct": (assets, PROFILES[0])}
        predictions = {"direct": args.predictions}
        if args.adapted_asset_root or args.adapted_predictions:
            adapted = Assets(root=args.adapted_asset_root) if args.adapted_asset_root else assets
            variants["adapted"] = (adapted, PROFILES[0])
            predictions["adapted"] = args.adapted_predictions
    elif experiment == "unmix":
        variants = {profile: (assets, profile) for profile in PROFILES}
        predictions = dict.fromkeys(PROFILES, args.predictions)

    if experiment != "real" and any(predictions.values()) and any(case.recipe is None for case in cases):
        raise ValueError("Scoring saved predictions requires their original input recipes")

    scorer = None
    if experiment == "real":
        from .no_reference import NoReference
        scorer = NoReference(args.metric_weights, args.metric_device)

    if any(root is None for root in predictions.values()):
        if args.gpu is None:
            raise ValueError("Provide --gpu for restoration or --predictions to score saved outputs")
        import torch
        torch.set_num_threads(1)

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    rng = np.random.default_rng(getattr(args, "seed", None))
    with TemporaryDirectory(prefix="sharp-experiment-", dir=output) as scratch:
        for case in cases:
            key, dataset, domain, group = case.key, case.dataset, case.domain, case.group
            public, clean, refs = load_case(experiment, case, getattr(args, "degradation", None), rng)
            image = public["image"]
            expected_bands = case.expected_bands
            if expected_bands is not None and image.shape[0] != expected_bands:
                raise ValueError(f"{dataset} must retain all {expected_bands} native bands")
            if dataset == "KAIST":
                public["fixed_tool_bands"] = 31

            def measure(value):
                if scorer is not None:
                    return scorer.score(value)
                return score_pair(clean, value, public)

            inputs = measure(image)
            rows.append(dict(dataset=dataset, group=group, variant="input", metrics=inputs))
            for variant, (bundle, profile) in variants.items():
                if predictions[variant] is not None:
                    value, resources = saved_prediction(predictions[variant], variant, key)
                else:
                    work = Path(scratch) / key / variant
                    agent = evaluation.open_agent(bundle, domain, args.gpu, args.memory_mib, work, profile)
                    try:
                        started = perf_counter()
                        value, trace = agent.restore(public, work / "image")
                        resources = dict(inference_s=perf_counter() - started,
                                         peak_allocated_mib=trace["peak_allocated_mib"])
                    finally:
                        agent.shutdown()
                if value.shape != image.shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid restored cube for {key}/{variant}")
                metrics = dict(measure(value), **resources)
                destination = output / variant
                destination.mkdir(exist_ok=True)
                if experiment == "unmix":
                    quality, maps = unmixing.score(value, refs["endmembers"], refs["abundance"],
                                                    public["valid"], public["spatial_valid"], case.vca_seed)
                    metrics.update(quality)
                    np.savez_compressed(destination / (key + "_abundance.npz"), abundance=maps)
                restored = destination / (key + ".h5")
                with h5py.File(restored, "w") as stream:
                    stream.create_dataset("image", data=value, compression="lzf")
                rows.append(dict(dataset=dataset, group=group, variant=variant, metrics=metrics))

    return summarize(rows)
