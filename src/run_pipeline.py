from __future__ import annotations

import argparse
import json

from freshmart import FreshMartPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FreshMart data pipeline."
    )
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "profile",
            "preprocess",
            "merge",
            "join",
            "validate",
            "analyze",
            "visualize",
        ],
        default="all",
        help="Pipeline stage to execute.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = FreshMartPipeline()

    stage_map = {
        "profile": pipeline.profile,
        "preprocess": pipeline.preprocess,
        "merge": pipeline.merge_sales,
        "join": pipeline.join_datasets,
        "validate": pipeline.validate,
        "analyze": pipeline.analyze,
        "visualize": pipeline.visualize,
        "all": pipeline.run_all,
    }

    result = stage_map[args.stage]()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
