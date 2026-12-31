#!/usr/bin/env python3
"""CLI entrypoint for the Aozora Bunko stylometry & diachronic analysis pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running from either repository root or inside aozora_stylometry/
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, setup_logging

ALL_STEPS = ["fetch", "clean", "metadata", "analyze", "visualize"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aozora Bunko Diachronic Stylometry Analysis Pipeline"
    )
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        help=(
            "Pipeline step(s) to run: 'all' or comma-separated subset of "
            "[fetch, clean, metadata, analyze, visualize]. Default: all"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of works to sample & fetch (omit for full corpus).",
    )
    parser.add_argument(
        "--sampling-mode",
        type=str,
        choices=["known_authors", "balanced", "head", "random"],
        default=None,
        help="Sampling strategy when --limit is set (overrides config.yaml).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel worker processes for morphological analysis (0=auto, 1=sequential).",
    )
    parser.add_argument(
        "--era-mode",
        type=str,
        choices=["historical", "decade"],
        default=None,
        help="Override metadata.era_mode in config.yaml.",
    )
    parser.add_argument(
        "--unknown-gender",
        type=str,
        choices=["exclude", "separate"],
        default=None,
        help="Override metadata.unknown_gender_policy in config.yaml.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-downloading / re-cleaning cached files.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser.parse_args()


def resolve_steps(step_arg: str) -> list[str]:
    raw = [s.strip().lower() for s in step_arg.split(",") if s.strip()]
    if not raw or "all" in raw:
        return list(ALL_STEPS)
    invalid = [s for s in raw if s not in ALL_STEPS]
    if invalid:
        raise ValueError(f"Unknown pipeline step(s): {invalid}. Choose from {ALL_STEPS} or 'all'.")
    # Preserve canonical pipeline order
    return [s for s in ALL_STEPS if s in raw]


def main() -> None:
    args = parse_args()
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger("pipeline")

    config = load_config(args.config)
    if args.era_mode:
        config.setdefault("metadata", {})["era_mode"] = args.era_mode
    if args.unknown_gender:
        config.setdefault("metadata", {})["unknown_gender_policy"] = args.unknown_gender

    steps = resolve_steps(args.step)
    logger.info("Running pipeline steps: %s (limit=%s)", steps, args.limit)

    catalog_df = None
    features_df = None

    if "fetch" in steps:
        from src.fetch import run_fetch

        logger.info("=== [1/5] FETCH ===")
        catalog_df = run_fetch(
            config,
            limit=args.limit,
            sampling_mode=args.sampling_mode,
            force_catalog=args.force,
            force_texts=args.force,
        )

    if "clean" in steps:
        from src.cleaner import run_clean

        logger.info("=== [2/5] CLEAN ===")
        catalog_df = run_clean(config, catalog_df=catalog_df, force=args.force)

    if "metadata" in steps:
        from src.metadata import run_metadata

        logger.info("=== [3/5] METADATA ===")
        catalog_df = run_metadata(config, catalog_df=catalog_df)

    if "analyze" in steps:
        from src.analyzer import run_analyze

        logger.info("=== [4/5] ANALYZE ===")
        features_df = run_analyze(
            config,
            catalog_df=catalog_df,
            workers=args.workers,
        )

    if "visualize" in steps:
        from src.visualize import run_visualize

        logger.info("=== [5/5] VISUALIZE ===")
        run_visualize(config, features_df=features_df)

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
