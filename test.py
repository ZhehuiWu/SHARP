"""Restore images and run the paper's evaluation experiments."""
import argparse
import json
from pathlib import Path

from sharp.data.assets import Assets
from sharp.data.io import write_json
from sharp.restoration import evaluation


def add_experiments(commands):
    cross = commands.add_parser("cross-dataset", help="Run KAIST and DESIS sensor generalization")
    unseen = commands.add_parser("unseen", help="Add motion blur or crosstalk to a composite degradation")
    real = commands.add_parser("real", help="Run real EnMAP with no-reference metrics")
    unmix = commands.add_parser("unmix", help="Run Samson restoration and VCA/FCLS")
    for command in (cross, unseen, real, unmix):
        source = command.add_mutually_exclusive_group(required=command is not unseen)
        source.add_argument("--input", type=Path, help="Image file or directory of image files")
        source.add_argument("--manifest", type=Path, help="Optional JSON list of input images")
        command.add_argument("--predictions", type=Path, help="Score saved cubes instead of running SHARP")
        command.add_argument("--gpu", type=int, help="GPU for SHARP restoration")
        command.add_argument("--memory-mib", type=int, default=8000)
        command.add_argument("--output", type=Path, required=True, help="New output directory")
        command.add_argument("--limit", type=int)
        if command is not real:
            command.add_argument("--seed", type=int, help="Seed for random synthetic degradations")
    cross.add_argument("--dataset", choices=("KAIST", "DESIS"), help="Dataset for --input")
    unseen.add_argument("--domain", choices=("S1", "S2", "both"),
                        help="Use the clean Table 1 images from one or both domains")
    unseen.add_argument("--degradation", choices=("motion_blur", "spectral_crosstalk"), required=True)
    adapted = unseen.add_mutually_exclusive_group()
    adapted.add_argument("--adapted-asset-root", type=Path, help="Asset bundle trained for this degradation")
    adapted.add_argument("--adapted-predictions", type=Path, help="Score previously restored adapted outputs")
    real.add_argument("--metric-weights", type=Path,
                      help="Use a different directory for the score models (defaults to the bundled files)")
    real.add_argument("--metric-device", default="cpu")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    asset_options = parser.add_mutually_exclusive_group()
    asset_options.add_argument("--assets", type=Path, help="Use a different asset catalog")
    asset_options.add_argument("--asset-root", type=Path, help="Directory containing test_data and checkpoints")
    commands = parser.add_subparsers(dest="command", required=True)

    restore = commands.add_parser("restore", help="Restore one observation")
    restore.add_argument("--input", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate S1 or S2")
    evaluate.add_argument("--shard", type=int, default=0)
    evaluate.add_argument("--shards", type=int, default=1)
    evaluate.add_argument("--limit", type=int)
    for command in (restore, evaluate):
        command.add_argument("--domain", choices=("S1", "S2"), required=True)
        command.add_argument("--gpu", type=int, required=True)
        command.add_argument("--memory-mib", type=int, default=8000)
        command.add_argument("--output", type=Path, required=True)

    final = commands.add_parser("final", help="Run both full test sets")
    final.add_argument("--output", type=Path, required=True)
    final.add_argument("--gpus", nargs="+", type=int, required=True)
    final.add_argument("--max-workers", default=8, type=int, choices=range(1, 9))
    final.add_argument("--reserve-mib", default=4096, type=int)
    compare = commands.add_parser("compare", help="Compare test metrics with the paper's records")
    compare.add_argument("--run", type=Path, required=True)
    compare.add_argument("--partial", action="store_true")
    add_experiments(commands)

    args = parser.parse_args(argv)
    assets = Assets(args.assets, root=args.asset_root)
    if args.command == "restore":
        trace, elapsed = evaluation.restore(
            assets, args.domain, args.input, args.output, args.gpu, args.memory_mib)
        print(json.dumps(dict(execution=trace, inference_s=elapsed)))
    elif args.command == "evaluate":
        if not 0 <= args.shard < args.shards or (args.limit is not None and args.limit < 1):
            parser.error("Invalid shard or limit")
        run = args.output / args.domain / f"shard_{args.shard:02d}"
        evaluation.run_shard(assets, args.domain, run, args.gpu, args.shard, args.shards,
                             args.limit, args.memory_mib)
    elif args.command == "final":
        evaluation.run_final(args.output, args.gpus, args.max_workers, args.reserve_mib,
                             args.assets, asset_root=args.asset_root)
    elif args.command == "compare":
        result = evaluation.compare(assets, args.run, args.partial)
        write_json(args.run / "comparison.json", result)
        print(json.dumps({domain: result[domain]["summary"] for domain in ("S1", "S2")}, indent=2))
    else:
        from sharp.restoration.experiments import run

        if args.command == "cross-dataset" and bool(args.input) != bool(args.dataset):
            parser.error("Use --input with --dataset, or use --manifest")
        if args.command == "unseen" and bool(args.manifest) == bool(args.domain):
            parser.error("Use --domain with optional --input, or use --manifest")
        if args.command == "unseen" and args.domain == "both" and args.input is not None:
            parser.error("Use --domain both for the bundled images or --manifest for custom images from both domains")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        seed = getattr(args, "seed", None)
        if seed is not None and seed < 0:
            parser.error("--seed must be non-negative")
        if args.memory_mib <= 0 or args.gpu is not None and args.gpu < 0:
            parser.error("Invalid GPU or memory budget")
        try:
            result = run(args, assets)
        except (KeyError, ValueError, OSError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
