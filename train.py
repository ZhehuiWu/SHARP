"""Run the SHARP tool-construction and decision-training loop."""
import argparse
import math
import os
from pathlib import Path
import shutil

from sharp.data.training import DOMAINS, TrainingSource


DEFAULT_MODEL = "gpt-6.2-sol"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--priors", type=Path, default=Path("priors"),
                        help="Directory with prior tool source in code/ and optional weights in weights/")
    parser.add_argument("--output", type=Path, help="New construction run directory")
    parser.add_argument("--run-hours", type=float, default=72)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--parallel", type=int, help="Maximum concurrently trained candidates")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Codex model (default: {DEFAULT_MODEL})")
    parser.add_argument("--codex-bin", type=Path, help="Path to the Codex CLI (default: codex on PATH)")
    parser.add_argument("--codex-home", type=Path, help="Use a separate Codex configuration directory")
    parser.add_argument("--check", action="store_true", help="Check the data layout without Codex or GPUs")
    args = parser.parse_args(argv)

    if not math.isfinite(args.run_hours) or args.run_hours <= 0:
        parser.error("--run-hours must be finite and positive")
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("--gpus must contain distinct, non-negative GPU indices")
    parallel = len(args.gpus) if args.parallel is None else args.parallel
    if not 1 <= parallel <= len(args.gpus):
        parser.error("--parallel must be between one and the number of GPUs")
    data = args.training_data.expanduser().resolve()
    if args.check:
        try:
            for domain in DOMAINS:
                source = TrainingSource(data, domain)
                calibration, holdout = source.validation_scenes()
                print(f"{domain}: {source.count()} training entries; "
                      f"{len(calibration)} calibration and {len(holdout)} holdout scenes")
        except (FileNotFoundError, KeyError, ValueError) as error:
            parser.error(str(error))
        return
    if args.output is None:
        parser.error("--output is required to start training")

    priors = args.priors.expanduser().resolve()
    if not (priors / "code").is_dir() or not any((priors / "code").iterdir()):
        parser.error("Place the design-prior repositories in the code/ subdirectory of --priors")
    binary = args.codex_bin or shutil.which("codex")
    if binary is None:
        parser.error("Install the Codex CLI or provide --codex-bin")
    binary = Path(binary).expanduser().resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error("--codex-bin must point to an executable")
    if shutil.which("bwrap") is None:
        parser.error("Install Bubblewrap before starting construction")
    auth = (args.codex_home or Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))).expanduser().resolve()
    if not (auth / "auth.json").is_file() and not (auth / "config.toml").is_file():
        parser.error("Sign in to Codex or specify its configuration directory with --codex-home")

    import torch

    from sharp.construction.workflow import run_construction
    from sharp.restoration.sequential_execution import gpu_assignment

    torch.set_num_threads(2)
    output = args.output.expanduser().resolve()
    try:
        gpus = [gpu_assignment(index, 8192) for index in args.gpus]
        output.mkdir(parents=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    admitted = run_construction(output, data, priors, gpus, args.model, binary, auth,
                                args.run_hours, parallel)
    print(f"Admitted tool updates: {admitted}. Run records are in {output}")


if __name__ == "__main__":
    main()
