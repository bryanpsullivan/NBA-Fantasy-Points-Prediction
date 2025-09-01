#!/usr/bin/env python3
"""
NBA ML Training Script - Clean command line interface
"""

import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, src_path)


# NOW import your actual training functions
from nba_ml.core.general_model import run_specific_target_multi_model, DATASET_CONFIGS_2
import traceback
import logging


# Initialize logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)


# Execute ML Training
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run NBA model pipeline")
    parser.add_argument("--skip_training", action="store_true", help="Skip model training step")
    parser.add_argument("--load_from_parquet", action="store_true", help="Load pre-fetched datasets from parquet files")
    parser.add_argument("--fetch_only", action="store_true", help="Only fetch and save datasets to parquet, skip training")
    parser.add_argument("--seasons", type=str, default="2024-25", help="Comma-separated list of seasons to use")
    parser.add_argument("--datasets", type=str, help="Comma-separated list of datasets to run (overrides hardcoded list)")
    parser.add_argument("--parquet_dir", type=str, default="saved_datasets_parquet", help="Directory to save/load parquet files")

    args = parser.parse_args()

    # Parse seasons from command line or use hardcoded default
    if args.seasons:
        seasons_to_use = [s.strip() for s in args.seasons.split(",")]
    else:
        seasons_to_use = ["2021-22", "2022-23", "2023-24", "2024-25"]

    # Parse datasets from command line or use hardcoded default
    if args.datasets:
        datasets_to_run = [d.strip() for d in args.datasets.split(",")]
        logger.info(f"Using datasets from command line: {datasets_to_run}")
    else:
        datasets_to_run = [
        "fantasywidget_fantasywidgetresult",
        "boxscoretraditionalv2_playerstats",
        "boxscoreadvancedv2_playerstats", # ADDED net_rating
        "boxscorefourfactorsv2_playerstats",
        "boxscorehustlev2_playerstats",
        "boxscoremiscv2_playerstats",
        "boxscoreplayertrackv2_playerstats",
        "boxscorescoringv2_playerstats",
        "boxscoreusagev2_playerstats", 
        "boxscoredefensivestatsv2_playerstats",

    ]
        logger.info(f"Using hardcoded datasets: {datasets_to_run}")

    # Validate datasets exist in config
    invalid_datasets = [d for d in datasets_to_run if d not in DATASET_CONFIGS_2]
    if invalid_datasets:
        logger.error(f"❌ Invalid datasets specified: {invalid_datasets}")
        logger.error(f"Available datasets: {list(DATASET_CONFIGS_2.keys())}")
        exit(1)

    logger.info(f"🗓️ Using seasons: {seasons_to_use}")
    logger.info(f"📊 Using datasets: {datasets_to_run}")
    logger.info(f"📁 Parquet directory: {args.parquet_dir}")

    if len(datasets_to_run) > 1:
        logger.info("🔀 Running MULTI-BRANCH model")
        try:
            success = run_specific_target_multi_model(
                datasets=datasets_to_run,
                column_mappings={k: DATASET_CONFIGS_2[k]["column_mappings"] for k in datasets_to_run},
                feature_columns={k: DATASET_CONFIGS_2[k]["feature_columns"] for k in datasets_to_run},
                target_dataset_keys=DATASET_CONFIGS_2[datasets_to_run[0]]["target_dataset_keys"],
                target_variable_config=DATASET_CONFIGS_2[datasets_to_run[0]]["target_variable_config"],
                model_type=DATASET_CONFIGS_2[datasets_to_run[0]]["target_variable_config"]["type"],
                model_params={
                    **DATASET_CONFIGS_2[datasets_to_run[0]]["model_params"],
                    "datasets_to_run": datasets_to_run
                },
                fetch_params=DATASET_CONFIGS_2[datasets_to_run[0]]["fetch_params"],
                preprocess_params=DATASET_CONFIGS_2[datasets_to_run[0]]["preprocess_params"],
                merge_config={k: DATASET_CONFIGS_2[k]["merge_config"] for k in datasets_to_run},
                dataset_parameter_map={k: DATASET_CONFIGS_2[k] for k in datasets_to_run},
                target_encoders=None,
                frequency_maps=None,
                skip_training=args.skip_training or args.fetch_only,
                load_from_parquet=args.load_from_parquet,
                parquet_dir=args.parquet_dir,
                seasons=seasons_to_use
            )
            
            if success:
                logger.info("✅ Pipeline completed successfully!")
            else:
                logger.error("❌ Pipeline failed!")
                exit(1)
                
        except Exception as e:
            logger.error("❌ Error during multi-branch training:")
            logger.error(traceback.format_exc())
            exit(1)
            
    elif len(datasets_to_run) == 1:
        logger.info("🔷 Running SINGLE dataset model")
        # You might want to add single dataset handling here
        logger.warning("⚠️ Single dataset training not implemented in this version")
        
    else:
        logger.error("❌ No datasets specified!")
        exit(1)