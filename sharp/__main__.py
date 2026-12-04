"""Run the same entry points available as scripts in the repository root."""
import argparse
from pathlib import Path
import runpy


TEST_COMMANDS = ("restore", "evaluate", "final", "compare", "cross-dataset", "unseen", "real", "unmix")
TRAINING_COMMANDS = ("train",)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    asset_options = parser.add_mutually_exclusive_group()
    asset_options.add_argument("--assets", type=Path, help="Use a different asset catalog")
    asset_options.add_argument("--asset-root", type=Path, help="Directory containing test_data and checkpoints")
    parser.add_argument("command", choices=(*TEST_COMMANDS, *TRAINING_COMMANDS))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    flags = []
    script = args.command + ".py"
    if args.command in TEST_COMMANDS:
        script = "test.py"
        if args.assets is not None:
            flags.extend(["--assets", str(args.assets)])
        if args.asset_root is not None:
            flags.extend(["--asset-root", str(args.asset_root)])
        flags.append(args.command)
    elif args.assets is not None or args.asset_root is not None:
        parser.error("Asset options apply to evaluation commands")
    entry = Path(__file__).resolve().parents[1] / script
    runpy.run_path(str(entry))["main"](flags + args.arguments)


if __name__ == "__main__":
    main()
