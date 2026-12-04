"""No-reference metrics for native-band EnMAP without paired clean labels."""
from pathlib import Path

import numpy as np

from .qsfl import QSFL


class NoReference:
    def __init__(self, weights, device):
        if weights is None:
            weights = Path(__file__).with_name("metric_weights")
        for name in ("templateModel_AVIRIS.mat", "niqe_modelparameters.mat", "brisque_svm_weights.pth"):
            if not (weights / name).is_file():
                raise FileNotFoundError(f"Missing metric model: {weights / name}")
        try:
            import pyiqa
        except ImportError as error:
            raise ValueError("Install SHARP's dependencies with python -m pip install -e .") from error

        self.qsfl = QSFL(weights / "templateModel_AVIRIS.mat")
        self.niqe = pyiqa.create_metric(
            "niqe", device=device, pretrained_model_path=str(weights / "niqe_modelparameters.mat"))
        self.brisque = pyiqa.create_metric(
            "brisque", device=device, pretrained_model_path=str(weights / "brisque_svm_weights.pth"))
        self.brisque.net.gamma = 0.05
        self.brisque.net.rho = -153.591
        self.brisque.net.scale = 1
        self.brisque.net.version = "original"

    def score(self, cube):
        import torch

        scores = {"niqe": [], "brisque": []}
        with torch.inference_mode():
            for name, model in (("niqe", self.niqe), ("brisque", self.brisque)):
                for band in cube:
                    value = torch.as_tensor(np.ascontiguousarray(band)[None, None],
                                            dtype=torch.float32, device=model.device)
                    # pyIQA 0.1.13 transposes its support vectors in place
                    # when the weights and input are already on the same device.
                    support_vectors = model.net.sv if name == "brisque" else None
                    if support_vectors is not None:
                        model.net.sv = support_vectors.clone()
                    try:
                        result = float(model(value).item())
                    except (RuntimeError, ValueError, AssertionError):
                        if np.ptp(band) != 0:
                            raise
                        continue
                    finally:
                        if support_vectors is not None:
                            model.net.sv = support_vectors
                    if np.isfinite(result):
                        scores[name].append(result)
        if any(not values for values in scores.values()):
            raise ValueError("NIQE or BRISQUE has no finite per-band score")
        result = {name: float(np.mean(values)) for name, values in scores.items()}
        result.update({name + "_scored_bands": len(values) for name, values in scores.items()})
        result["qsfl"] = self.qsfl.score(cube, constant_band="zero")
        return result
