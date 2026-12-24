"""Small explicit command-line entry points."""

import argparse
import json

from recoflow.config import load_config


def main():
    parser = argparse.ArgumentParser(description="RecoFlow reproducible experiments")
    parser.add_argument(
        "command", choices=["acquire", "prepare", "validate", "test", "seed", "consume"]
    )
    parser.add_argument("--config", default="configs/dev.yaml")
    parser.add_argument("--run", help="Frozen validation run directory for final testing")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command in {"acquire", "prepare"}:
        from recoflow.data import acquire, prepare

        result = acquire(config) if args.command == "acquire" else prepare(config)
        print(json.dumps(result, indent=2))
    elif args.command in {"validate", "test"}:
        from recoflow.experiment import run_test, run_validation

        if args.command == "test" and not args.run:
            parser.error("test requires --run pointing to a frozen validation run")
        result = run_validation(config) if args.command == "validate" else run_test(args.run)
        print(json.dumps(result, indent=2))
    elif args.command == "seed":
        from recoflow.api.seed import seed_database

        seed_database(config.data.output_dir)
    else:
        from recoflow.api.events import consume

        consume()


if __name__ == "__main__":
    main()
