from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import pandas as pd
from typing import Union, List
import re
import time
import random
import logging
from functools import reduce
import matplotlib.pyplot as plt
import seaborn as sns 
from datetime import date




# Initialize a logger for logging information and errors throughout the data processing workflow
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # Set logging level to DEBUG for detailed log messages
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)


 

# MAIN PREPROCESS CODE


def preprocess_general_dataset_fpwl(
    df,
    column_mapping=None,
    numeric_columns=None,
    id_columns=None,
    custom_converters=None,
    handle_missing="fill",
    fill_value=0,
    preprocess_func=None,
    gp_column=None,
    min_column=None,
    columns_to_average=None,
    columns_to_minute_average=None,
    non_numeric_features=None,
    split_columns=["div_special", "conf_special", "home_special", "away_special"],
    apply_target_encoding=False,
    apply_frequency_encoding=False,
    convert_height_weight=False,
    **kwargs
):
    """Combined preprocessing function with both general and sports-specific logic."""
    logger.debug("Starting preprocess general dataset fpwl")

    if df is None or df.empty:
        logger.error("Input DataFrame is empty or None.")
        return pd.DataFrame()

    try:
        # Custom conversions
        if custom_converters:
            for col, func in custom_converters.items():
                if col in df.columns:
                    df[col] = df[col].apply(func)

        # Handle missing values
        if handle_missing == "fill":
            df.fillna(fill_value, inplace=True)
            df = df.infer_objects(copy=False)
        elif handle_missing == "drop":
            df.dropna(inplace=True)

        # Ensure numeric columns
        if numeric_columns:
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(fill_value)

        if kwargs.get("dataset_key") == "nba_player_statlines_max_stats":
            logger.info("🛠️ Aggregating player max statline values")

            try:
                # Pivot from long format to wide format
                pivot_df = (
                    df.pivot_table(index="PLAYER_ID", columns="STAT", values="STAT_VALUE", aggfunc="max")
                    .reset_index()
                    .rename(columns=lambda c: f"stat_{c.lower()}_max" if c != "PLAYER_ID" else "standard_player_id")
                )

                logger.info(f"✅ Aggregated player statlines to shape: {pivot_df.shape}")
                return pivot_df

            except Exception as e:
                logger.error(f"❌ Error during statline pivot: {e}")
                return df.iloc[0:0]

        # Define season-wide anchors
        SEASON_START = date(2024, 10, 24).toordinal()   # Example: Opening night
        SEASON_END   = date(2025, 6, 30).toordinal()    # Example: Finals window

        # Normalize game dates
        for date_col in ["standard_game_date", "standard_last_game_date"]:
            if date_col in df.columns:
                try:
                    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                    null_mask = df[date_col].isnull()
                    if null_mask.any():
                        df.loc[null_mask, date_col] = pd.to_datetime(
                            df.loc[null_mask, date_col].astype(str), format="%Y%m%d", errors="coerce"
                        )

                    base = date_col
                    ordinal_col = f"{base}_ordinal"
                    df[ordinal_col] = df[date_col].map(lambda x: x.toordinal() if pd.notnull(x) else None)

                    # 🔄 Season-wide normalization
                    df[ordinal_col] = df[ordinal_col].apply(
                        lambda x: (x - SEASON_START) / (SEASON_END - SEASON_START)
                        if pd.notnull(x) else 0.0
                    )

                    # Clip to ensure within [0,1]
                    df[ordinal_col] = df[ordinal_col].clip(0, 1)

                    # Expand categorical calendar features
                    df[f"{base}_month_num"] = df[date_col].dt.month
                    df[f"{base}_day"] = df[date_col].dt.day
                    df[f"{base}_dayofweek_num"] = df[date_col].dt.dayofweek
                    df[f"{base}_dayofyear"] = df[date_col].dt.dayofyear
                    df[f"{base}_is_weekend"] = df[date_col].dt.dayofweek.isin([5, 6]).astype(int)

                except Exception as e:
                    logger.warning(f"Date normalization failed for {date_col}: {e}")

        if {"standard_home_team_id", "standard_team_id"}.issubset(df.columns):
            df["is_home_game"] = (df["standard_team_id"] == df["standard_home_team_id"]).astype(int)

        # Detect home/away
        if "standard_matchup" in df.columns:
            df["is_home_game"] = df["standard_matchup"].apply(
                lambda x: 1 if isinstance(x, str) and "vs." in x else 0
            )
        # Do not add else: df["is_home_game"] = None

        # Convert standard_game_time
        if "standard_game_time" in df.columns:
            def convert_time_to_seconds_2(time_str):
                try:
                    if isinstance(time_str, str) and ":" in time_str:
                        minutes, seconds = map(int, time_str.split(":"))
                        return minutes * 60 + seconds
                    return np.nan
                except:
                    return np.nan
            df["standard_game_time"] = df["standard_game_time"].apply(convert_time_to_seconds_2)

        # Safe per-game stat calculation
        if gp_column and columns_to_average:
            if gp_column in df.columns:
                df[gp_column] = pd.to_numeric(df[gp_column], errors="coerce").replace(0, np.nan)
                for col in columns_to_average:
                    if col in df.columns:
                        col_numeric = pd.to_numeric(df[col], errors="coerce")
                        df[f"{col}_per_game"] = col_numeric / df[gp_column]

        # Combine ACTUAL_MINUTES and ACTUAL_SECONDS if both exist
        if "actual_minutes" in df.columns and "actual_seconds" in df.columns:
            logger.debug("Calculating 'actual_duration_seconds' from actual_minutes and actual_seconds")
            df["actual_minutes"] = pd.to_numeric(df["actual_minutes"], errors="coerce").fillna(0)
            df["actual_seconds"] = pd.to_numeric(df["actual_seconds"], errors="coerce").fillna(0)
            df["actual_duration_seconds"] = df["actual_minutes"] * 60 + df["actual_seconds"]

        # Safe per-minute stat calculation (prefers actual_duration_seconds if available)
        if columns_to_minute_average:
            if "actual_duration_seconds" in df.columns:
                df["actual_duration_minutes"] = pd.to_numeric(df["actual_duration_seconds"], errors="coerce") / 60
                duration_col = "actual_duration_minutes"
            elif min_column and min_column in df.columns:
                df[min_column] = pd.to_numeric(df[min_column], errors="coerce").replace(0, np.nan)
                duration_col = min_column
            else:
                duration_col = None

            if duration_col:
                for col in columns_to_minute_average:
                    if col in df.columns:
                        col_numeric = pd.to_numeric(df[col], errors="coerce")
                        df[f"{col}_per_min"] = col_numeric / df[duration_col]

            # df.drop(columns=["actual_minutes", "actual_seconds"], inplace=True)

        if "standard_game_date" in df.columns:
            add_date_features = any(
                col not in df.columns for col in [
                    "standard_game_day_bucket",
                    "standard_game_date_dayofweek",
                    "standard_game_date_month"
                ]
            )

            if add_date_features:
                # === Convert to datetime safely
                df["standard_game_date_dt"] = pd.to_datetime(df["standard_game_date"], errors="coerce")

                # === Add context-friendly string features
                if "standard_game_date_dayofweek" not in df.columns:
                    df["standard_game_date_dayofweek"] = df["standard_game_date_dt"].dt.day_name()

                if "standard_game_date_month" not in df.columns:
                    df["standard_game_date_month"] = df["standard_game_date_dt"].dt.month_name()

                # === Add dayofyear + bucket (used internally only)
                df["standard_game_dayofyear"] = df["standard_game_date_dt"].dt.dayofyear

                def bucket_game_day(day_of_year):
                    if pd.isna(day_of_year):
                        return "unknown"

                    # NBA calendar-based buckets
                    if 275 <= day_of_year < 305:
                        return "pre_season"
                    elif 305 <= day_of_year <= 365 or 1 <= day_of_year < 30:
                        return "early_regular"
                    elif 30 <= day_of_year < 60:
                        return "mid_regular"
                    elif 60 <= day_of_year < 110:
                        return "late_regular"
                    elif 110 <= day_of_year < 130:
                        return "early_playoffs"
                    elif 130 <= day_of_year < 180:
                        return "late_playoffs"
                    else:
                        return "offseason"

                if "standard_game_day_bucket" not in df.columns:
                    df["standard_game_day_bucket"] = df["standard_game_dayofyear"].apply(bucket_game_day)

                # === Clean up temporary datetime column
                df.drop(columns=["standard_game_date_dt"], inplace=True)

        # Shift duration
        if "in_time_real" in df.columns and "out_time_real" in df.columns:
            df["shift_duration"] = df["out_time_real"] - df["in_time_real"]

        # Non-numeric processing
        #if non_numeric_features:
        #    df = preprocess_non_numeric_features(df, non_numeric_features)

        # Split wins/losses
        if split_columns:
            for col in split_columns:
                if col in df.columns:
                    df[f"{col}_wins"] = df[col].apply(lambda x: int(x.split("-")[0]) if "-" in str(x) else None)
                    df[f"{col}_losses"] = df[col].apply(lambda x: int(x.split("-")[1]) if "-" in str(x) else None)

        # Convert height if present
        if "height" in df.columns:
            df["height"] = df["height"].apply(
                lambda x: int(x.split("-")[0]) * 12 + int(x.split("-")[1])
                if "-" in str(x)
                else int(float(x)) if str(x).replace('.', '', 1).isdigit()
                else None
            )

        # Convert weight if present
        if "weight" in df.columns:
            df["weight"] = pd.to_numeric(df["weight"], errors="coerce")

        # Handle custom conversions
        if custom_converters:
            for col, func in custom_converters.items():
                if col in df.columns:
                    df[col] = df[col].apply(func)

        record_columns = [
            "conference_record", "division_record", "record", "home", "road", "l10",
            "last10home", "last10road", "ot", "threeptsorless", "tenptsormore",
            "aheadathalf", "behindathalf", "tiedathalf", "aheadatthird", "behindatthird", "tiedatthird",
            "score100pts", "oppscore100pts", "oppover500", "leadinfgpct", "leadinreb", "fewerturnovers",
            "vseast", "vsatlantic", "vscentral", "vssoutheast",
            "vswest", "vsnorthwest", "vspacific", "vssouthwest",
            "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
            "preas", "postas",
            "score_80_plus", "opp_score_80_plus", "score_below_80", "opp_score_below_80",
            "totalpoints", "opptotalpoints", "difftotalpoints"
        ]

        # Only run split logic if at least one matching column exists
        record_columns_present = [col for col in record_columns if col in df.columns]
        if record_columns_present:
            logger.debug(f"🧩 Running record column parsing on: {record_columns_present}")
            for col in record_columns_present:
                try:
                    split_result = df[col].astype(str).str.strip().str.split("-", expand=True)
                    if split_result.shape[1] == 2:
                        df[[f"{col}_wins", f"{col}_losses"]] = split_result.astype(float)
                        df[f"{col}_win_ratio"] = df[f"{col}_wins"] / (df[f"{col}_wins"] + df[f"{col}_losses"])
                    else:
                        logger.warning(f"⚠️ Record column '{col}' could not be split into two parts: {split_result.head()}")
                except Exception as e:
                    logger.warning(f"⚠️ Could not convert record column '{col}' to win ratio: {e}")

        # Aggregation for ShotChartDetail
        '''if kwargs.get("dataset_key") == "shotchartdetail_shotchartdetail":
            logger.info("🛠️ Applying aggregation for ShotChartDetail")
            try:
                # Normalize fields
                df["shot_made_flag"] = pd.to_numeric(df["shot_made_flag"] if "shot_made_flag" in df else pd.Series(0, index=df.index), errors="coerce").fillna(0).astype(int)
                df["shot_distance"] = pd.to_numeric(df.get("shot_distance", 0), errors="coerce").fillna(0)
                df["loc_x"] = pd.to_numeric(df.get("loc_x", 0), errors="coerce").fillna(0)
                df["loc_y"] = pd.to_numeric(df.get("loc_y", 0), errors="coerce").fillna(0)
                df["period"] = pd.to_numeric(df.get("period", 0), errors="coerce").fillna(0)

                # Contextual opponent info
                if {"standard_team_abb", "standard_home_team", "standard_visitor_team"}.issubset(df.columns):
                    df["is_home_game"] = df["standard_team_abb"] == df["standard_home_team"]
                    df["standard_opp_team_abb"] = df.apply(
                        lambda row: row["standard_visitor_team"] if row["standard_team_abb"] == row["standard_home_team"]
                        else row["standard_home_team"],
                        axis=1
                    )

                # Aggregate by player
                agg_df = df.groupby("standard_player_id").agg({
                    "standard_event_id": "count",
                    "shot_distance": ["mean", "std"],
                    "loc_x": "mean",
                    "loc_y": "mean",
                    "period": "nunique"
                })

                agg_df.columns = [
                    "num_total_shots",
                    "avg_shot_distance", "std_shot_distance",
                    "loc_x_mean", "loc_y_mean",
                    "num_periods_played"
                ]
                agg_df = agg_df.reset_index()

                # Merge date-derived context values (ordinal, month_num, etc.)
                date_features = [
                    "standard_game_date_ordinal", "standard_game_date_month_num",
                    "standard_game_date_dayofweek_num", "standard_game_date_dayofyear",
                    "standard_game_date_day", "standard_game_date_is_weekend"
                ]
                for date_col in date_features:
                    if date_col in df.columns:
                        merged = df.groupby("standard_player_id")[date_col].first().reset_index()
                        agg_df = agg_df.merge(merged, on="standard_player_id", how="left")

                # Merge context ID features
                context_cols = [
                    "standard_player_id", "standard_team_id", "standard_season", "standard_game_id",
                    "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
                ]
                for ctx_col in context_cols:
                    if ctx_col in df.columns and ctx_col not in agg_df.columns:
                        merged = df.groupby("standard_player_id")[ctx_col].first().reset_index()
                        agg_df = agg_df.merge(merged, on="standard_player_id", how="left")

                # Merge branch categorical features
                branch_cat_cols = [
                    "standard_player_name", "standard_team_full_name", "standard_action_type",
                    "standard_shot_type", "standard_shot_zone_basic",
                    "standard_shot_zone_area", "standard_shot_zone_range"
                ]
                for cat_col in branch_cat_cols:
                    if cat_col in df.columns:
                        merged = df.groupby("standard_player_id")[cat_col].first().reset_index()
                        agg_df = agg_df.merge(merged, on="standard_player_id", how="left")

                logger.info(f"✅ Aggregated ShotChartDetail dataset. Resulting shape: {agg_df.shape}")
                return agg_df

            except Exception as e:
                logger.error(f"❌ Error during ShotChartDetail aggregation: {e}")
                return df.iloc[0:0]'''

        # Draft columns
        '''for col in ["draft_year", "draft_round", "draft_number"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)'''

        # Standardize IDs
        '''if id_columns is None:
            id_columns = ["PLAYER_ID", "TEAM_ID"]

        if column_mapping:
            if any(col in df.columns for col in column_mapping.get("standard_player_id", [])):
                df = standardize_player_id_columns(df, column_mapping)

            if any(col in df.columns for col in column_mapping.get("standard_team_id", [])):
                df = standardize_team_id_columns(df, column_mapping)'''
        
        '''# Apply Target Encoding
        if apply_target_encoding and "target_encoders" in kwargs:
            for col, encoder in kwargs["target_encoders"].items():
                if col in df.columns:
                    df[col] = encoder.transform(df[col]).astype(float).values.flatten()

        # Apply Frequency Encoding
        if apply_frequency_encoding and "frequency_maps" in kwargs:
            for col, freq_map in kwargs["frequency_maps"].items():
                if col in df.columns:
                    df[col + "_freq"] = df[col].map(freq_map).fillna(0).astype(float).to_numpy()'''

        logger.info(f"Preprocessed dataset shape: {df.shape}")

    except Exception as e:
        logger.error(f"Error during preprocessing: {e}")
        raise

    logger.debug("Finished preprocess general dataset fpwl")
    return df


def dynamic_merge_general(
    dataset_df,
    target_df,
    target_variable,
    dataset_type=None,  # e.g., "player" or "team"
    custom_merge_keys=None,  # Optional explicit merge keys
    merge_config=None,  # Pull merge keys from dataset config
    merge_type="inner"  # Merge strategy: 'inner', 'left', 'right', 'outer'
):
    """
    Dynamically determines merge keys and performs the merge operation.

    Args:
        dataset_df (pd.DataFrame): The main dataset to merge.
        target_df (pd.DataFrame): The target dataset containing the target variable.
        target_variable (str): The target variable to merge into the dataset.
        dataset_type (str): Type of dataset (e.g., "player", "team"). Defaults to None.
        custom_merge_keys (list): Explicit keys for merging. If None, keys are inferred.
        merge_config (dict): Configuration for merge keys from dataset settings.
        merge_type (str): Merge type. Defaults to 'inner' to include only matching rows.

    Returns:
        pd.DataFrame: The merged DataFrame.
    """
    logger.debug("Starting dynamic_merge_general")

    # Step 1: Define default merge keys for each dataset type
    merge_key_rules = {
        "player": ["standard_game_id", "standard_player_id"],
        "team": ["standard_game_id", "standard_team_id"],
        "default": ["standard_game_id"],  # Fallback if type is unknown
    }

    # Step 2: Determine merge keys
    if custom_merge_keys:
        merge_keys = custom_merge_keys  # Explicit keys passed to the function
    elif merge_config and "custom_merge_keys" in merge_config:
        merge_keys = merge_config["custom_merge_keys"]  # Keys from dataset configuration
        logger.debug(f"Using custom merge keys from merge_config: {merge_keys}")
    elif dataset_type and dataset_type in merge_key_rules:
        merge_keys = merge_key_rules[dataset_type]  # Keys based on dataset type
    else:
        # Infer dynamically based on available columns
        merge_keys = ["standard_game_id"]  # Always include standard_game_id
        if "standard_player_id" in target_df.columns and "standard_player_id" in dataset_df.columns:
            merge_keys.append("standard_player_id")
        if "standard_team_id" in target_df.columns and "standard_team_id" in dataset_df.columns:
            merge_keys.append("standard_team_id")

    # Log the selected keys
    logger.debug(f"Merging on keys: {merge_keys}")

    # Step 3: Validate Merge Keys
    missing_keys = [key for key in merge_keys if key not in dataset_df.columns or key not in target_df.columns]
    if missing_keys:
        raise ValueError(f" Cannot merge: merge keys {missing_keys} missing in one or both DataFrames for dynamic_merge_general.")

    # Step 4: Handle Empty DataFrames
    if dataset_df.empty or target_df.empty:
        logger.warning("One of the DataFrames is empty. Returning an empty DataFrame.")
        return pd.DataFrame(columns=dataset_df.columns.tolist() + [target_variable])

    # Step 5: Perform the Merge
    try:
        merged_df = dataset_df.merge(
            target_df[merge_keys + [target_variable]],
            on=merge_keys,
            how=merge_type
        )
        logger.info(f"Merged DataFrame shape: {merged_df.shape}")

        # Log row count before and after merge
        logger.info(f"Dataset shape before merge: {dataset_df.shape}, after merge: {merged_df.shape}")

        # Handle duplicate columns for the target variable
        duplicate_cols = [f"{target_variable}_x", f"{target_variable}_y"]
        if all(col in merged_df.columns for col in duplicate_cols):
            logger.warning(f"Duplicate columns detected for '{target_variable}'. Keeping '_y' column.")
            merged_df[target_variable] = merged_df[f"{target_variable}_y"]
            merged_df.drop(duplicate_cols, axis=1, inplace=True)

        # Fill missing target variable values with NaN
        if target_variable in merged_df.columns:
            merged_df[target_variable] = merged_df[target_variable].fillna(value=pd.NA)
            logger.debug(f"Filled missing values in target variable '{target_variable}' with NaN-equivalent.")

        return merged_df

    except Exception as e:
        logger.error(f"Error during merge: {e}")
        raise


def preprocess_non_numeric_features(df, non_numeric_features):
    """
    Preprocess non-numeric features by encoding them.

    Args:
        df (pd.DataFrame): The dataset.
        non_numeric_features (list): List of non-numeric columns to encode.

    Returns:
        pd.DataFrame: The dataset with encoded non-numeric features.
    """
    for feature in non_numeric_features:
        if feature in df.columns:
            logger.info(f"Encoding non-numeric feature: {feature}")
            # Convert to category codes
            df[feature] = df[feature].astype("category").cat.codes
            logger.debug(f"Encoded feature '{feature}' sample:\n{df[[feature]].head()}")

    return df


def drop_columns(df, columns_to_drop):
    """
    Drops specified columns from a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame.
        columns_to_drop (list): List of column names to drop.

    Returns:
        pd.DataFrame: DataFrame with specified columns removed.
    """
    for col in columns_to_drop:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            logger.info(f"Dropped column: {col}")
        else:
            logger.warning(f"Column '{col}' not found in DataFrame. Skipping.")
    return df


def preprocess_playbyplayv3(df):
    """
    Preprocesses the Play-by-Play v3 dataset by converting necessary columns.

    Args:
        df (pd.DataFrame): Play-by-play v3 dataset.

    Returns:
        pd.DataFrame: Processed dataset with cleaned columns.
    """
    logger.info("Preprocessing playbyplayv3 dataset...")

    # **Convert ISO 8601 Clock Time to Seconds if Enabled**
    if "seconds_remaining" in df.columns:
        df["seconds_remaining"] = df["seconds_remaining"].apply(convert_iso8601_time_to_seconds)

    # Convert `shot_result` column
    if "shot_result" in df.columns:
        df["shot_result"] = df["shot_result"].map({"Made": 1, "Missed": 2}).fillna(0).astype(int)

    # Convert `home_score` and `away_score` to integers, filling missing values with 0
    for col in ["home_score", "away_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    logger.info("Completed playbyplayv3 preprocessing.")
    return df


def convert_iso8601_time_to_seconds(time_str):
    """
    Converts ISO 8601 formatted basketball clock time (PTMMSS.SS) to seconds remaining.
    
    Args:
        time_str (str): The clock time in ISO 8601 format (e.g., "PT11M53.00S").
    
    Returns:
        int: Total seconds remaining in the period.
    """
    if not isinstance(time_str, str):
        return None  # Handle empty/malformed values

    # Extract minutes and seconds using regex
    match = re.match(r"PT(\d+)M(\d+\.\d+)S", time_str)
    
    if match:
        minutes = int(match.group(1))
        seconds = float(match.group(2))  # Keep float precision if needed
        
        total_seconds = (minutes * 60) + round(seconds)  # Convert to total seconds
        return total_seconds

    return None  # Return None for unrecognized formats




# STANDARDIZE CODE


def standardize_column_mappings(df, column_mapping):
    """
    Standardizes player ID columns in a dataset to 'standard_player_id'.
    
    Args:
        df (pd.DataFrame): The dataset to standardize.
        column_mapping (dict): The dictionary mapping standard column names to a list of possible column names.
    
    Returns:
        pd.DataFrame: The dataset with standardized player ID columns.
    """
    logger.info("Starting to standardize player column names")

    # Ensure column_mapping is a dictionary
    if not isinstance(column_mapping, dict):
        logger.error(f"column_mapping should be a dictionary, but got {type(column_mapping)}")
        return df

    # Optionally handle case-insensitive column matching
    df.columns = df.columns.str.lower()  # Convert columns to lowercase

    # Iterate through the column mappings and rename matching columns in the DataFrame
    for standard_col, possible_cols in column_mapping.items():
        possible_cols_lower = [col.lower() for col in possible_cols]  # Handle variations in case
        for col in possible_cols_lower:
            if col in df.columns:
                df.rename(columns={col: standard_col}, inplace=True)
                logger.debug(f"Renamed column {col} to {standard_col}")
                break  # Stop renaming once the first match is found

    logger.debug(f"Updated columns: {df.columns}")

    return df


def standardize_player_id_columns(df, column_mapping):
    """
    Standardizes player ID columns in a dataset to 'standard_player_id'.
    
    Args:
        df (pd.DataFrame): The dataset to standardize.
        column_mapping (dict): The dictionary mapping standard column names to a list of possible column names.
    
    Returns:
        pd.DataFrame: The dataset with standardized player ID columns.
    """
    logger.info("Starting to standardize player column names")

    # Ensure column_mapping is a dictionary
    if not isinstance(column_mapping, dict):
        logger.error(f"column_mapping should be a dictionary, but got {type(column_mapping)}")
        return df

    # Optionally handle case-insensitive column matching
    df.columns = df.columns.str.lower()  # Convert columns to lowercase

    # Iterate through the column mappings and rename matching columns in the DataFrame
    for standard_col, possible_cols in column_mapping.items():
        possible_cols_lower = [col.lower() for col in possible_cols]  # Handle variations in case
        for col in possible_cols_lower:
            if col in df.columns:
                df.rename(columns={col: standard_col}, inplace=True)
                logger.debug(f"Renamed column {col} to {standard_col}")
                break  # Stop renaming once the first match is found

    logger.debug(f"Updated columns: {df.columns}")

    return df


def standardize_vs_player_id_columns(df, column_mapping):
    """
    Standardizes player ID columns in a dataset to 'standard_player_id'.
    
    Args:
        df (pd.DataFrame): The dataset to standardize.
        column_mapping (dict): The dictionary mapping standard column names to a list of possible column names.
    
    Returns:
        pd.DataFrame: The dataset with standardized player ID columns.
    """
    logger.info("Starting to standardize column names")

    # Ensure column_mapping is a dictionary
    if not isinstance(column_mapping, dict):
        logger.error(f"column_mapping should be a dictionary, but got {type(column_mapping)}")
        return df

    # Optionally handle case-insensitive column matching
    df.columns = df.columns.str.lower()  # Convert columns to lowercase

    # Iterate through the column mappings and rename matching columns in the DataFrame
    for standard_col, possible_cols in column_mapping.items():
        possible_cols_lower = [col.lower() for col in possible_cols]  # Handle variations in case
        for col in possible_cols_lower:
            if col in df.columns:
                df.rename(columns={col: standard_col}, inplace=True)
                logger.debug(f"Renamed column {col} to {standard_col}")
                break  # Stop renaming once the first match is found

    logger.debug(f"Updated columns: {df.columns}")

    return df


def standardize_multiple_player_ids(playbyplay_df, column_mapping):
    """
    Standardize multiple player ID columns in the play-by-play dataset.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset with PLAYER1_ID, PLAYER2_ID, PLAYER3_ID.
        column_mapping (dict): The mapping for standardizing player ID columns.

    Returns:
        pd.DataFrame: Updated play-by-play DataFrame with standardized player ID columns.
    """
    # Rename player ID columns to reflect their role
    playbyplay_df = playbyplay_df.rename(columns={
        'player1_id': 'standard_player1_id',
        'player2_id': 'standard_player2_id',
        'player3_id': 'standard_player3_id'
    })

    # Standardize each player ID column using the provided column mapping
    for col, mapped_cols in zip(
        ['standard_player1_id', 'standard_player2_id', 'standard_player3_id'],
        column_mapping.get('standard_player_id', [])
    ):
        playbyplay_df[col] = playbyplay_df[col].replace(mapped_cols, 'standard_player_id')
    
    return playbyplay_df


def standardize_min_column(df, column_mapping):
    """
    Standardizes minute columns in a dataset to 'standard_min' and converts 'MM:SS' format to float.

    Args:
        df (pd.DataFrame): The dataset to standardize.
        column_mapping (dict): The dictionary mapping 'standard_min' to a list of possible column names.

    Returns:
        pd.DataFrame: The dataset with standardized 'min' column and converted minute values.
    """
    logger.info("Starting to standardize 'min' column.")

    # Ensure column_mapping is a dictionary
    if not isinstance(column_mapping, dict):
        logger.error(f"column_mapping should be a dictionary, but got {type(column_mapping)}")
        return df

    # Convert column names to lowercase for case-insensitive matching
    df.columns = df.columns.str.lower()

    # Iterate through the column mappings to rename matching columns
    for standard_col, possible_cols in column_mapping.items():
        if standard_col == "min":  # Check if the mapping is for 'min'
            possible_cols_lower = [col.lower() for col in possible_cols]
            for col in possible_cols_lower:
                if col in df.columns:
                    # Rename the column
                    df.rename(columns={col: standard_col}, inplace=True)
                    logger.debug(f"Renamed column {col} to {standard_col}")

                    # Convert 'MM:SS' format or numeric values to float
                    df[standard_col] = df[standard_col].apply(
                        lambda x: float(x.split(":")[0]) + float(x.split(":")[1]) / 60
                        if isinstance(x, str) and ":" in x
                        else pd.to_numeric(x, errors="coerce")
                    )
                    logger.debug(f"Converted '{standard_col}' column to numeric minute values.")
                    break  # Stop renaming once the first match is found

    logger.debug(f"Updated columns: {df.columns}")

    return df


def standardize_team_id_columns(df, column_mapping):
    """
    Standardizes team ID columns in a dataset to 'standard_team_id'.
    
    Args:
        df (pd.DataFrame): The dataset to standardize.
        column_mapping (dict): The dictionary mapping standard column names to a list of possible column names.
    
    Returns:
        pd.DataFrame: The dataset with standardized team ID columns.
    """
    logger.info("Starting to standardize team ID columns")

    # Ensure column_mapping is a dictionary
    if not isinstance(column_mapping, dict):
        logger.error(f"column_mapping should be a dictionary, but got {type(column_mapping)}")
        return df

    # Optionally handle case-insensitive column matching
    df.columns = df.columns.str.lower()  # Convert columns to lowercase

    # Iterate through the column mappings and rename matching columns in the DataFrame
    for standard_col, possible_cols in column_mapping.items():
        possible_cols_lower = [col.lower() for col in possible_cols]  # Handle variations in case
        for col in possible_cols_lower:
            if col in df.columns:
                df.rename(columns={col: standard_col}, inplace=True)
                logger.debug(f"Renamed column {col} to {standard_col}")
                break  # Stop renaming once the first match is found

    logger.debug(f"Updated columns: {df.columns}")
    return df


def standardize_game_id_columns(df, column_mapping):
    """
    Standardizes game ID columns in a dataset to 'standard_game_id'.

    Args:
        df (pd.DataFrame): The dataset to standardize.
        column_mapping (dict): The dictionary mapping 'standard_game_id' to a list of possible column names.

    Returns:
        pd.DataFrame: The dataset with standardized game ID columns.
    """
    logger.info("Starting to standardize game ID columns")

    # Ensure column_mapping is a dictionary
    if not isinstance(column_mapping, dict):
        logger.error(f"column_mapping should be a dictionary, but got {type(column_mapping)}")
        return df

    # Convert column names to lowercase for case-insensitive matching
    df.columns = df.columns.str.lower()

    # **Check if 'standard_game_id' already exists**
    if "standard_game_id" in df.columns:
        logger.warning("'standard_game_id' already exists. Skipping renaming.")
        return df  # Return early to prevent duplicate renaming

    # Iterate through the column mappings and rename matching columns in the DataFrame
    for standard_col, possible_cols in column_mapping.items():
        if standard_col == "standard_game_id":  # Only apply to game ID mappings
            possible_cols_lower = [col.lower() for col in possible_cols]  # Handle variations in case
            for col in possible_cols_lower:
                if col in df.columns:
                    df.rename(columns={col: standard_col}, inplace=True)
                    logger.debug(f"Renamed column {col} to {standard_col}")
                    break  # Stop renaming once the first match is found

    logger.debug(f"Updated columns: {df.columns}")
    return df




# INJECT CODE


def inject_standard_player_id_column(df, **params):
    """
    Injects `standard_player_id` dynamically based on `player_id`, `player_id_list`, 
    and `vs_player_id_list`. Also injects `standard_vs_player_id` and `comparison_id` 
    for `playercompare_overallcompare`.

    Args:
        df (pd.DataFrame): The dataset to modify.
        **params: Parameters containing `player_id`, `player_id_list`, and `vs_player_id_list`.

    Returns:
        pd.DataFrame: Modified dataset with injected IDs.
    """
    logger.debug("Starting standard_player_id injection process.")

    dataset_key = params.get("dataset_key", None)
    player_id = params.get("player_id", None)
    player_id_list = params.get("player_id_list", [])
    vs_player_id_list = params.get("vs_player_id_list", [])

    # Ensure lists
    if not isinstance(player_id_list, list):
        player_id_list = [player_id_list]
    if not isinstance(vs_player_id_list, list):
        vs_player_id_list = [vs_player_id_list]

    # Skip if no relevant info provided
    if not player_id and not player_id_list and not vs_player_id_list:
        logger.info("Skipping `standard_player_id` injection – no player info provided (likely team dataset).")
        return df

    logger.debug(f"Player List: {player_id_list}, VS Player List: {vs_player_id_list}")

    # Main player_id injection logic
    if player_id is not None:
        if isinstance(player_id, list):
            if len(player_id) == 0:
                logger.warning("Empty player_id list provided. Skipping injection.")
                return df
            elif len(player_id) == 1:
                player_id = player_id[0]
            elif len(df) % len(player_id) == 0:
                repeats = len(df) // len(player_id)
                df["standard_player_id"] = player_id * repeats
                logger.debug(f"Injected 'standard_player_id' column for evenly matched rows:\n{df[['standard_player_id']].head()}")
                return df
            else:
                # Fallback: uneven player list
                repeated_ids = []
                for pid in player_id:
                    rows_left = len(df) - len(repeated_ids)
                    next_rows = min(rows_left, len(df) // len(player_id))
                    repeated_ids.extend([pid] * next_rows)

                if not df.empty and len(repeated_ids) < len(df):
                    repeated_ids.extend([player_id[-1]] * (len(df) - len(repeated_ids)))

                df["standard_player_id"] = repeated_ids
                logger.debug(f"Injected 'standard_player_id' dynamically (uneven row match). Used fallback padding:\n{df[['standard_player_id']].head()}")
                return df
        elif isinstance(player_id, int):
            df["standard_player_id"] = player_id
            logger.debug(f"Injected 'standard_player_id' using single player_id: {player_id}")
            return df
        else:
            logger.error(f"Invalid player_id type: {type(player_id)}. Expected int or list.")
            raise ValueError("player_id must be an integer or a list.")

    # Static content-based matching (e.g., OVERALL)
    if not df.empty:
        overall_rows = df.apply(lambda row: "OVERALL" in row.values, axis=1)
        if overall_rows.any() and player_id_list:
            df.loc[overall_rows, "standard_player_id"] = player_id_list[0]
            logger.debug(f"Injected 'standard_player_id' for 'OVERALL' rows:\n{df.loc[overall_rows, ['standard_player_id']]}")

        vs_overall_rows = df.apply(lambda row: "VS OVERALL" in row.values, axis=1)
        if vs_overall_rows.any() and vs_player_id_list:
            df.loc[vs_overall_rows, "standard_player_id"] = vs_player_id_list[0]
            logger.debug(f"Injected 'standard_player_id' for 'VS OVERALL' rows:\n{df.loc[vs_overall_rows, ['standard_player_id']]}")

    # Special logic for playercompare_overallcompare
    if dataset_key == "playercompare_overallcompare":
        logger.info("Detected `playercompare_overallcompare`, injecting `standard_vs_player_id`.")

        if "standard_vs_player_id" not in df.columns:
            df["standard_vs_player_id"] = pd.NA

        if vs_overall_rows.any() and vs_player_id_list:
            df.loc[vs_overall_rows, "standard_vs_player_id"] = vs_player_id_list[0]
            logger.debug(f"Injected `standard_vs_player_id` for VS OVERALL rows:\n{df.loc[vs_overall_rows, ['standard_vs_player_id']]}")

        # Drop self-comparison rows
        df = df[df["standard_player_id"] != df["standard_vs_player_id"]]
        logger.info(f"Dropped {len(df[df['standard_player_id'] == df['standard_vs_player_id']])} self-comparison rows.")

    # Final dtype enforcement
    df["standard_player_id"] = pd.to_numeric(df["standard_player_id"], errors="coerce")
    if dataset_key == "playercompare_overallcompare":
        df["standard_vs_player_id"] = pd.to_numeric(df["standard_vs_player_id"], errors="coerce")

    return df


def inject_standard_team_id_column(df, **params):
    """
    Injects a standard_team_id column dynamically based on team_id.

    Args:
        df (pd.DataFrame): The dataset to modify.
        **params: Parameters containing team_id.

    Returns:
        pd.DataFrame: The modified dataset with the standard_team_id column added.
    """
    logger.debug("Starting standard_team_id injection process.")

    # Extract team_id from parameters
    team_id = params.get("team_id", None)
    logger.debug(f"Received parameters - team_id: {team_id}")

    # Validate and inject team_id
    if team_id is not None:
        if isinstance(team_id, list):
            if len(team_id) == 0:
                logger.warning("Empty team_id list. Skipping standard_team_id injection.")
                return df  # Prevent division by zero

            num_rows = len(df)
            num_ids = len(team_id)

            if num_ids == 1:  # Single team_id for all rows
                df["standard_team_id"] = team_id[0]
                logger.debug(f"Injected 'standard_team_id' column with single team_id: {team_id[0]}")
            elif num_ids <= num_rows:
                # Distribute team_ids across rows
                repeated_ids = []
                full_repeats, remainder = divmod(num_rows, num_ids)

                for i, tid in enumerate(team_id):
                    repeat_count = full_repeats + (1 if i < remainder else 0)
                    repeated_ids.extend([tid] * repeat_count)

                if len(repeated_ids) != num_rows:
                    logger.warning(f"Adjusting length of team_id injection to {num_rows} rows.")
                    repeated_ids = repeated_ids[:num_rows]

                df["standard_team_id"] = repeated_ids
                logger.debug(f"Injected 'standard_team_id' dynamically:\n{df[['standard_team_id']].head()}")
            else:
                logger.error(f"Too many team IDs ({num_ids}) for {num_rows} rows.")
                raise ValueError("Mismatch: More team IDs than rows in the dataset.")
        elif isinstance(team_id, int):
            df["standard_team_id"] = team_id
            logger.debug(f"Injected 'standard_team_id' column using single team_id: {team_id}")
        else:
            logger.error(f"Invalid team_id type: {type(team_id)}. Expected int or list.")
            raise ValueError("team_id must be an integer or a list.")
    else:
        logger.warning("No valid team_id provided. Skipping injection.")

    return df


def inject_standard_game_id_column(df, **params):
    """
    Injects a standard_game_id column dynamically based on game_id or game_ids.

    Args:
        df (pd.DataFrame): The dataset to modify.
        **params: Parameters containing game_id(s).

    Returns:
        pd.DataFrame: The modified dataset with the standard_game_id column added.
    """
    logger.debug("Starting standard_game_id injection process.")

    # Accept either 'game_id' or 'game_ids'
    game_id = params.get("game_id") or params.get("game_ids")
    logger.debug(f"Received parameters - game_id(s): {game_id}")

    if game_id is not None:
        if isinstance(game_id, list):
            if len(game_id) == 0:
                logger.warning("Empty game_id list provided. Skipping injection.")
                return df

            num_rows = len(df)
            num_ids = len(game_id)

            if num_ids == 1:
                df["standard_game_id"] = game_id[0]
                logger.debug(f"Injected 'standard_game_id' with single game_id: {game_id[0]}")
            elif num_ids <= num_rows:
                repeated_ids = []
                full_repeats, remainder = divmod(num_rows, num_ids)

                for i, gid in enumerate(game_id):
                    repeat_count = full_repeats + (1 if i < remainder else 0)
                    repeated_ids.extend([gid] * repeat_count)

                if not df.empty and len(repeated_ids) != num_rows:
                    logger.warning(f"Adjusting length of game_id injection to {num_rows} rows.")
                    repeated_ids = repeated_ids[:num_rows]

                df["standard_game_id"] = repeated_ids
                logger.debug(f"Injected 'standard_game_id' dynamically across rows:\n{df[['standard_game_id']].head()}")
            else:
                logger.error(f"Too many game IDs ({num_ids}) for {num_rows} rows.")
                raise ValueError("Mismatch: More game IDs than rows in the dataset.")
        elif isinstance(game_id, str):
            df["standard_game_id"] = game_id
            logger.debug(f"Injected 'standard_game_id' using single game_id: {game_id}")
        else:
            logger.error(f"Invalid game_id type: {type(game_id)}. Expected str or list.")
            raise ValueError("game_id must be a string or a list.")
    else:
        logger.warning("No valid game_id or game_ids provided. Skipping injection.")

    return df



def inject_standard_season_column(df, **params):
    """
    Injects a standard_season column dynamically based on season.

    Args:
        df (pd.DataFrame): The dataset to modify.
        **params: Parameters containing season.

    Returns:
        pd.DataFrame: The modified dataset with the standard_season column added.
    """
    logger.debug("Starting standard_season injection process.")

    # Extract from various common keys
    season = params.get("season", params.get("season_nullable", params.get("season_id", None)))
    logger.debug(f"Received parameters - season: {season}")

    if season is not None:
        if isinstance(season, list):
            if len(season) == 0:
                logger.warning("Empty season list provided. Skipping injection.")
                return df

            num_rows = len(df)
            num_ids = len(season)

            if num_ids == 1:
                df["standard_season"] = season[0]
                logger.debug(f"Injected 'standard_season' with single season: {season[0]}")
            elif num_ids <= num_rows:
                repeated_ids = []
                full_repeats, remainder = divmod(num_rows, num_ids)

                for i, sid in enumerate(season):
                    repeat_count = full_repeats + (1 if i < remainder else 0)
                    repeated_ids.extend([sid] * repeat_count)

                if not df.empty and len(repeated_ids) != num_rows:
                    logger.warning(f"Adjusting length of season injection to {num_rows} rows.")
                    repeated_ids = repeated_ids[:num_rows]

                df["standard_season"] = repeated_ids
                logger.debug(f"Injected 'standard_season' dynamically across rows:\n{df[['standard_season']].head()}")
            else:
                logger.error(f"Too many seasons ({num_ids}) for {num_rows} rows.")
                raise ValueError("Mismatch: More seasons than rows in the dataset.")
        elif isinstance(season, str):
            df["standard_season"] = season
            logger.debug(f"Injected 'standard_season' using single season: {season}")
        else:
            logger.error(f"Invalid season type: {type(season)}. Expected str or list.")
            raise ValueError("season must be a string or a list.")
    else:
        logger.warning("No valid season provided. Skipping injection.")

    return df




# PLAY BY PLAY CODE


def convert_time_to_seconds(playbyplay_df):
    """
    Converts period time string to seconds remaining in the period, handling empty or malformed values.
    
    Args:
        playbyplay_df (pd.DataFrame): Play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with 'seconds_remaining' column.
    """
    # Convert column names to lowercase for consistency
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    def safe_convert_time(time_str):
        """Safely convert PCTIMESTRING to seconds remaining."""
        try:
            if isinstance(time_str, str) and ":" in time_str and time_str.strip():
                minutes, seconds = time_str.strip().split(":")
                return int(minutes) * 60 + int(seconds)
            return None  # Return None for empty or malformed values
        except (ValueError, AttributeError):
            return None

    # Apply safe conversion function
    playbyplay_df['seconds_remaining'] = playbyplay_df['pctimestring'].apply(safe_convert_time)

    return playbyplay_df


def get_stat_mappings():
    """
    Returns a dictionary mapping play descriptions to statistical categories.
    
    Returns:
        dict: A dictionary of stat mappings.
    """
    return {
        'assists': {'description_keywords': ["AST"]},
        'rebounds': {'description_keywords': ["REBOUND"]},
        'steals': {'description_keywords': ["STEAL"]},
        'blocks': {'description_keywords': ["BLOCK"]},
        'turnovers': {'description_keywords': ["Turnover"]},
        'fouls': {'description_keywords': ["FOUL", "Foul"]}
    }


def assign_correct_team_ids(playbyplay_df):
    """
    Assigns correct team IDs for each row based on person1type.
    
    - If person1type is 2, player1_id represents the home team ID.
    - If person1type is 3, player1_id represents the away team ID.
    - If person1type is 4 (home player), assign the home team ID.
    - If person1type is 5 (away player), assign the away team ID.
    - Set player1_id to 0 where person1type is 2 or 3 (since it's storing team ID).
    
    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.
        
    Returns:
        pd.DataFrame: Updated DataFrame with correct team IDs.
    """
    logger.info("Assigning correct team IDs based on person1type.")

    # Convert column names to lowercase for consistency
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Identify home and away team IDs from rows where person1type is 2 or 3
    home_team_ids = playbyplay_df.loc[playbyplay_df['person1type'] == 2, ['standard_game_id', 'standard_player1_id']].drop_duplicates()
    away_team_ids = playbyplay_df.loc[playbyplay_df['person1type'] == 3, ['standard_game_id', 'standard_player1_id']].drop_duplicates()

    # Rename columns for merging
    home_team_ids.rename(columns={'standard_player1_id': 'home_team_id'}, inplace=True)
    away_team_ids.rename(columns={'standard_player1_id': 'away_team_id'}, inplace=True)

    # Merge home and away team IDs back into the main DataFrame
    playbyplay_df = playbyplay_df.merge(home_team_ids, on='standard_game_id', how='left')
    playbyplay_df = playbyplay_df.merge(away_team_ids, on='standard_game_id', how='left')

    # Ensure home_team_id and away_team_id are proper integers
    playbyplay_df["home_team_id"] = pd.to_numeric(playbyplay_df["home_team_id"], errors="coerce").fillna(0).astype(int)
    playbyplay_df["away_team_id"] = pd.to_numeric(playbyplay_df["away_team_id"], errors="coerce").fillna(0).astype(int)

    # Now, assign these properly formatted values
    playbyplay_df.loc[playbyplay_df['person1type'] == 4, 'standard_player1_team_id'] = playbyplay_df['home_team_id']
    playbyplay_df.loc[playbyplay_df['person2type'] == 4, 'standard_player2_team_id'] = playbyplay_df['home_team_id']
    playbyplay_df.loc[playbyplay_df['person3type'] == 4, 'standard_player3_team_id'] = playbyplay_df['home_team_id']

    playbyplay_df.loc[playbyplay_df['person1type'] == 5, 'standard_player1_team_id'] = playbyplay_df['away_team_id']
    playbyplay_df.loc[playbyplay_df['person2type'] == 5, 'standard_player2_team_id'] = playbyplay_df['away_team_id']
    playbyplay_df.loc[playbyplay_df['person3type'] == 5, 'standard_player3_team_id'] = playbyplay_df['away_team_id']

    # Ensure standard_player1_id is an integer before assignment
    playbyplay_df["standard_player1_id"] = (
        pd.to_numeric(playbyplay_df["standard_player1_id"], errors="coerce").fillna(0).astype(int)
    )

    # Instead of overwriting standard_player1_id, just set standard_player1_team_id
    playbyplay_df.loc[playbyplay_df['person1type'].isin([2, 3]), 'standard_player1_team_id'] = playbyplay_df['standard_player1_id']

    # Drop temporary columns (home_team_id, away_team_id) if not needed
    playbyplay_df.drop(columns=['home_team_id', 'away_team_id'], inplace=True)

    # Convert to int to avoid dtype errors
    for col in ['standard_player1_team_id', 'standard_player2_team_id', 'standard_player3_team_id']:
        playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    # Log sample output without home_team_id and away_team_id (since they were dropped)
    logger.info(f"Assigned team IDs. Sample output:\n{playbyplay_df[['standard_game_id', 'standard_player1_team_id', 'standard_player2_team_id', 'standard_player3_team_id']].head(5)}")

    return playbyplay_df




def order_team_stat_columns(playbyplay_df):
    """
    Ensures team stat columns are ordered correctly, prioritizing home team stats.

    Args:
        playbyplay_df (pd.DataFrame): The dataset containing accumulated team stats.
        home_team_id (int): The home team ID for prioritization.

    Returns:
        pd.DataFrame: DataFrame with ordered columns.
    """
    logger.info("Ordering team stat columns with home team prioritized.")

    # Extract team stat columns
    team_stat_columns = [col for col in playbyplay_df.columns if col.startswith("team_")]

    # Extract unique team IDs, prioritizing home team
    team_ids = sorted(set(col.split("_")[1] for col in team_stat_columns), key=int)

    # Define stat order
    stat_order = ["points", "assists", "rebounds", "steals", "blocks", "turnovers", "fouls"]

    # Generate the correct order
    ordered_columns = [f"team_{team_id}_{stat}" for team_id in team_ids for stat in stat_order]

    # Ensure non-team columns stay in the dataset
    non_team_columns = [col for col in playbyplay_df.columns if not col.startswith("team_")]

    # Reorder DataFrame columns
    return playbyplay_df[non_team_columns + ordered_columns]


def order_player_stat_columns(playbyplay_df, first_seen):
    """
    Ensures player stat columns are ordered correctly based on first appearance.

    Args:
        playbyplay_df (pd.DataFrame): The dataset containing accumulated player stats.
        first_seen (dict): Dictionary storing the first appearance index of each player.

    Returns:
        pd.DataFrame: DataFrame with ordered columns.
    """
    logger.info("Ordering player stat columns based on first appearance.")

    # Extract player stat columns
    player_stat_columns = [col for col in playbyplay_df.columns if col.startswith("player_")]

    # Sort player IDs based on first appearance in dataset
    sorted_players = sorted(first_seen.keys(), key=lambda pid: first_seen[pid])

    # Define stat order
    stat_order = ["points", "assists", "rebounds", "off_rebounds", "def_rebounds", "steals", "blocks", "turnovers", "fouls"]

    # Generate the correct order: player_id_points, player_id_assists, player_id_rebounds, etc.
    ordered_columns = [f"player_{player_id}_{stat}" for player_id in sorted_players for stat in stat_order]

    # Ensure non-player columns stay in the dataset
    non_player_columns = [col for col in playbyplay_df.columns if not col.startswith("player_")]

    # Reorder DataFrame columns
    return playbyplay_df[non_player_columns + ordered_columns]


def order_team_shot_type_columns(playbyplay_df):
    """
    Ensures team shot type columns are ordered correctly, keeping makes next to attempts.

    Args:
        playbyplay_df (pd.DataFrame): The dataset containing accumulated team shot type stats.

    Returns:
        pd.DataFrame: DataFrame with ordered columns.
    """
    logger.info("Ordering team shot type columns with makes next to attempts.")

    # Extract team shot type stat columns
    team_stat_columns = [col for col in playbyplay_df.columns if col.startswith("team_")]

    # Extract team IDs
    team_ids = sorted(set(col.split("_")[1] for col in team_stat_columns), key=int)

    # Define shot type order
    shot_order = ["layup", "dunk", "3PT", "hook_shot", "jump_shot", "free_throw"]

    # Generate the correct order: team_id_layup_makes, team_id_layup_attempts, team_id_dunk_makes, etc.
    ordered_columns = [
        f"team_{team_id}_{shot_type}_{suffix}"
        for team_id in team_ids
        for shot_type in shot_order
        for suffix in ["makes", "attempts"]
    ]

    # Ensure non-team columns stay in the dataset
    non_team_columns = [col for col in playbyplay_df.columns if not col.startswith("team_")]

    # Reorder DataFrame columns
    return playbyplay_df[non_team_columns + ordered_columns]


def order_player_shot_type_columns(playbyplay_df, first_seen):
    """
    Ensures player shot type columns are ordered correctly based on first appearance.

    Args:
        playbyplay_df (pd.DataFrame): The dataset containing accumulated player shot type stats.
        first_seen (dict): Dictionary storing the first appearance index of each player.

    Returns:
        pd.DataFrame: DataFrame with ordered columns.
    """
    logger.info("Ordering player shot type columns based on first appearance.")

    # Extract player shot type stat columns
    player_stat_columns = [col for col in playbyplay_df.columns if col.startswith("player_")]

    # Sort player IDs based on first appearance in dataset
    sorted_players = sorted(first_seen.keys(), key=lambda pid: first_seen[pid])

    # Define shot type order
    shot_order = ["layup", "dunk", "3PT", "hook_shot", "jump_shot", "free_throw"]

    # Generate the correct order: player_id_layup_makes, player_id_layup_attempts, etc.
    ordered_columns = [
        f"player_{player_id}_{shot_type}_{suffix}"
        for player_id in sorted_players
        for shot_type in shot_order
        for suffix in ["makes", "attempts"]
    ]

    # Ensure non-player columns stay in the dataset
    non_player_columns = [col for col in playbyplay_df.columns if not col.startswith("player_")]

    # Reorder DataFrame columns
    return playbyplay_df[non_player_columns + ordered_columns]




def accumulate_team_game_stats(playbyplay_df):
    """
    Accumulates team stats over time using player1_team_id for general stats,
    player2_team_id for steals, player3_team_id for blocks, and score column for points.

    Ensures values persist over time and accumulate correctly.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with accumulated team stats.
    """
    logger.info("Accumulating team stats using the score column and team IDs.")

    # Convert all column names to lowercase
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Ensure team ID columns are integers
    for col in ["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]:
        playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    # Sort DataFrame to ensure chronological accumulation
    playbyplay_df.sort_values(by=['standard_game_id', 'period', 'eventnum'], inplace=True)

    # Identify home and away teams **once per game**
    home_team_mapping = playbyplay_df.loc[playbyplay_df["person1type"] == 4, ["standard_game_id", "standard_player1_team_id"]].dropna().drop_duplicates()
    away_team_mapping = playbyplay_df.loc[playbyplay_df["person1type"] == 5, ["standard_game_id", "standard_player1_team_id"]].dropna().drop_duplicates()

    home_team_mapping.rename(columns={"standard_player1_team_id": "home_team_id"}, inplace=True)
    away_team_mapping.rename(columns={"standard_player1_team_id": "away_team_id"}, inplace=True)

    # Merge mappings to identify home and away teams
    playbyplay_df = playbyplay_df.merge(home_team_mapping, on="standard_game_id", how="left")
    playbyplay_df = playbyplay_df.merge(away_team_mapping, on="standard_game_id", how="left")

    # Ensure home_team_id and away_team_id are integers
    for col in ["home_team_id", "away_team_id"]:
        playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    # **Initialize cumulative stat tracking**
    prev_team_stats = {}  # Track last known values for each team
    stat_columns = ["points", "assists", "rebounds", "steals", "blocks", "turnovers", "fouls"]

    # **Iterate over each row to update stats**
    for index, row in playbyplay_df.iterrows():
        game_id = row["standard_game_id"]
        team_id = row.get("standard_player1_team_id", 0)  # Main team making the play
        opp_team_id = row.get("standard_player2_team_id", 0)  # Opponent team (for steals)
        block_team_id = row.get("standard_player3_team_id", 0)  # Blocking team
        score = str(row.get("score", ""))  # Ensure score is a string

        # Get home and away team IDs
        home_team_id = row.get("home_team_id", 0)
        away_team_id = row.get("away_team_id", 0)

        # **LOGGING: Check team IDs before processing**
        # logger.debug(f"Processing row {index} | Game ID: {game_id} | Team ID: {team_id} | Opponent ID: {opp_team_id} | Block Team ID: {block_team_id} | Home Team ID: {home_team_id} | Away Team ID: {away_team_id}")

        # **Ensure valid teams exist in tracking dictionaries**
        for team in [home_team_id, away_team_id]:
            if team not in prev_team_stats:
                prev_team_stats[team] = {stat: 0 for stat in stat_columns}

        # **Accumulate points from score column**
        if "-" in score:
            try:
                away_score, home_score = map(int, score.split("-"))
            except ValueError:
                away_score = prev_team_stats[away_team_id]["points"]
                home_score = prev_team_stats[home_team_id]["points"]
        else:
            away_score = prev_team_stats[away_team_id]["points"]
            home_score = prev_team_stats[home_team_id]["points"]

        # **Update tracking dictionaries**
        prev_team_stats[away_team_id]["points"] = away_score
        prev_team_stats[home_team_id]["points"] = home_score

        playbyplay_df.at[index, f"team_{home_team_id}_points"] = home_score
        playbyplay_df.at[index, f"team_{away_team_id}_points"] = away_score

        # **Ensure `team_id` is valid before processing stats**
        if team_id == 0:
            logger.warning(f"Skipping row {index} due to invalid team_id (0).")
            continue  # Skip this row if `team_id` is not valid

        # **Accumulate other stats**
        description_text = f"{row.get('standard_home_description', '')} {row.get('standard_visitor_description', '')}".strip()

        for stat, mapping in get_stat_mappings().items():
            if stat == "steals" and opp_team_id in prev_team_stats and opp_team_id != 0:
                if any(keyword in description_text for keyword in mapping["description_keywords"]):
                    prev_team_stats[opp_team_id][stat] += 1
            elif stat == "blocks" and block_team_id in prev_team_stats and block_team_id != 0:
                if any(keyword in description_text for keyword in mapping["description_keywords"]):
                    prev_team_stats[block_team_id][stat] += 1
            elif stat in prev_team_stats[team_id]:
                if any(keyword in description_text for keyword in mapping["description_keywords"]):
                    prev_team_stats[team_id][stat] += 1

        # **Assign accumulated stats to DataFrame**
        for team, stats in prev_team_stats.items():
            for stat, value in stats.items():
                col_name = f"team_{team}_{stat}"
                playbyplay_df.at[index, col_name] = value

    # **Fill missing values using forward fill to ensure no resets to 0**
    stat_fill_cols = [col for col in playbyplay_df.columns if col.startswith("team_")]
    playbyplay_df[stat_fill_cols] = playbyplay_df[stat_fill_cols].fillna(method="ffill")

    # **Use the ordering function**
    playbyplay_df = order_team_stat_columns(playbyplay_df)

    logger.info("Successfully accumulated team stats.")

    return playbyplay_df



def accumulate_player_game_stats(playbyplay_df):
    """
    Accumulates player stats over time dynamically for each player ID.
    Ensures values persist and accumulate properly.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with accumulated player stats.
    """
    logger.info("Accumulating player stats dynamically for each player.")

    # Convert all column names to lowercase
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Ensure IDs are integers and handle NaN
    for col in ["standard_player1_id", "standard_player2_id", "standard_player3_id"]:
        playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    # Sort DataFrame to ensure chronological accumulation
    playbyplay_df.sort_values(by=['standard_game_id', 'period', 'eventnum'], inplace=True)

    # Dictionary to track cumulative stats per player
    prev_player_stats = {}

    # **Dictionary to track the first occurrence of each player**
    first_seen = {}

    # **Define tracked stats**
    stat_columns = ["points", "assists", "rebounds", "off_rebounds", "def_rebounds", "steals", "blocks", "turnovers", "fouls"]

    # **Log first few rows for debugging**
    logger.debug(f"First rows before processing: \n{playbyplay_df.head()}")

    # **Iterate over each row**
    for index, row in playbyplay_df.iterrows():
        game_id = row["standard_game_id"]
        description_text = f"{row.get('standard_home_description', '')} {row.get('standard_visitor_description', '')}".strip()

        # Extract player IDs
        player1_id = row.get("standard_player1_id", 0)  # Main player
        player2_id = row.get("standard_player2_id", 0)  # Assists & steals
        player3_id = row.get("standard_player3_id", 0)  # Blocks

        # **Debugging Logs**
        if index < 5:  # Log first few rows for debugging
            logger.debug(f"Processing row {index}: Player1={player1_id}, Player2={player2_id}, Player3={player3_id}, Description={description_text}")

        # **Ensure valid players exist in tracking dictionary**
        for player_id in [player1_id, player2_id, player3_id]:
            if player_id > 1000:
                if player_id not in prev_player_stats:
                    prev_player_stats[player_id] = {stat: 0 for stat in stat_columns}
                
                # **Track first appearance of the player**
                if player_id not in first_seen:
                    first_seen[player_id] = index

        # **Track Points**
        if "PTS" in description_text:
            prev_player_stats[player1_id]["points"] += 2  # Default to 2 points
            if "3PT" in description_text:
                prev_player_stats[player1_id]["points"] += 1  # Extra point for 3PT
            elif "Free Throw" in description_text:
                prev_player_stats[player1_id]["points"] -= 1  # Free throw is 1 point only

        # **Track Rebounds (Using Regex)**
        if "REBOUND" in description_text:
            off_reb_match = re.search(r"Off:(\d+)", description_text)
            def_reb_match = re.search(r"Def:(\d+)", description_text)

            # Convert extracted values to integers if found
            off_reb = int(off_reb_match.group(1)) if off_reb_match else 0
            def_reb = int(def_reb_match.group(1)) if def_reb_match else 0

            # Update player stats
            prev_player_stats[player1_id]["off_rebounds"] = off_reb
            prev_player_stats[player1_id]["def_rebounds"] = def_reb
            prev_player_stats[player1_id]["rebounds"] = off_reb + def_reb  # Total rebounds

        # **Track Assists (belong to player2_id)**
        if any(keyword in description_text for keyword in get_stat_mappings()["assists"]["description_keywords"]):
            prev_player_stats[player2_id]["assists"] += 1

        # **Track Steals (belong to player2_id)**
        if any(keyword in description_text for keyword in get_stat_mappings()["steals"]["description_keywords"]):
            prev_player_stats[player2_id]["steals"] += 1

        # **Track Blocks (belong to player3_id)**
        if any(keyword in description_text for keyword in get_stat_mappings()["blocks"]["description_keywords"]):
            prev_player_stats[player3_id]["blocks"] += 1

        # **Track Turnovers (belong to player1_id)**
        if "Turnover" in description_text:
            prev_player_stats[player1_id]["turnovers"] += 1

        # **Track Fouls**
        if "FOUL" in description_text or "Foul" in description_text:
            prev_player_stats[player1_id]["fouls"] += 1

        # **Ensure values persist over time**
        for player_id, stats in prev_player_stats.items():
            for stat, value in stats.items():
                col_name = f"player_{player_id}_{stat}"
                playbyplay_df.at[index, col_name] = value

    # **Fill missing values using forward fill to ensure no resets to 0**
    stat_fill_cols = [col for col in playbyplay_df.columns if col.startswith("player_")]
    playbyplay_df[stat_fill_cols] = playbyplay_df[stat_fill_cols].fillna(method="ffill")  # Use obj.ffill() or obj.bfill() instead.

    # **Use ordering function with `first_seen`**
    playbyplay_df = order_player_stat_columns(playbyplay_df, first_seen)

    logger.info("Successfully accumulated player stats.")

    return playbyplay_df


def accumulate_team_shot_types(playbyplay_df):
    """
    Accumulates shot types over time dynamically for each team using team IDs.

    Ensures that values persist and accumulate over time without resetting.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with accumulated team shot type stats.
    """
    logger.info("Accumulating team shot types dynamically using team IDs.")

    # Convert all column names to lowercase
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Dictionary to track cumulative shot types per team
    prev_team_shots = {}

    # Define shot type keywords (with regex for 3PT)
    shot_types = {
        "layup": ["Layup"],
        "dunk": ["Dunk"],
        "3PT": re.compile(r"\b3PT\b", re.IGNORECASE),  # Regex for 3PT detection
        "jump_shot": ["Jump Shot", "Turnaround Fadeaway", "Fadeaway Jumper",
                      "Jump Bank Shot", "Fadeaway Bank Shot", "Turnaround Bank Shot"],
        "hook_shot": ["Hook Shot"],
        "free_throw": ["Free Throw"]
    }

    # **Sort DataFrame to ensure accumulation works chronologically**
    playbyplay_df.sort_values(by=['standard_game_id', 'period', 'eventnum'], inplace=True)

    # **Initialize tracking for each team**
    unique_team_ids = set(playbyplay_df["standard_player1_team_id"].dropna().astype(int).unique()) - {0}
    for team_id in unique_team_ids:
        prev_team_shots[team_id] = {f"{shot_type}_makes": 0 for shot_type in shot_types}
        prev_team_shots[team_id].update({f"{shot_type}_attempts": 0 for shot_type in shot_types})

    # **Iterate over each row**
    for index, row in playbyplay_df.iterrows():
        game_id = row["standard_game_id"]
        team_id = row.get("standard_player1_team_id", 0)  # Use team ID instead of abbreviation

        # **Ensure valid team_id (skip team_id == 0)**
        if pd.isna(team_id) or team_id == 0:
            continue  

        team_id = int(team_id)  # Convert to int to remove .0

        # Extract event descriptions
        home_desc = str(row.get("standard_home_description", ""))
        visitor_desc = str(row.get("standard_visitor_description", ""))
        description_text = home_desc + " " + visitor_desc

        # Determine if this was a **missed shot**
        is_missed = "MISS" in description_text

        # **Track shot types (both makes and attempts)**
        for shot_type, keywords in shot_types.items():
            if shot_type == "3PT":  # Use regex for 3PT
                if shot_types["3PT"].search(description_text):  # Check regex match
                    prev_team_shots[team_id][f"{shot_type}_attempts"] += 1  # Every match is an attempt
                    if not is_missed:
                        prev_team_shots[team_id][f"{shot_type}_makes"] += 1  # Count as make only if not missed
            else:  # Use standard keyword matching for other shot types
                if any(keyword in description_text for keyword in keywords):
                    # Special handling: If it's a "Jump Shot" but also includes "3PT", don't count it as Jump Shot
                    if shot_type == "jump_shot" and "3PT" in description_text:
                        continue  # Skip this iteration for Jump Shot

                    prev_team_shots[team_id][f"{shot_type}_attempts"] += 1  # Every match is an attempt
                    if not is_missed:
                        prev_team_shots[team_id][f"{shot_type}_makes"] += 1  # Count as make only if not missed

        # **Assign cumulative shot type stats to the DataFrame**
        for team, stats in prev_team_shots.items():
            if team == 0:
                continue  # **Skip invalid team ID 0**
            
            for shot_type in shot_types.keys():
                make_col = f"team_{team}_{shot_type}_makes"
                attempt_col = f"team_{team}_{shot_type}_attempts"
                playbyplay_df.at[index, make_col] = stats[f"{shot_type}_makes"]
                playbyplay_df.at[index, attempt_col] = stats[f"{shot_type}_attempts"]

    # **Fill missing values using forward fill to ensure stats accumulate**
    stat_fill_cols = [col for col in playbyplay_df.columns if col.startswith("team_")]
    playbyplay_df[stat_fill_cols] = playbyplay_df[stat_fill_cols].fillna(method="ffill") # Use obj.ffill() or obj.bfill() instead.

    # **Use the new ordering function**
    team_shot_types_df = order_team_shot_type_columns(playbyplay_df)

    return team_shot_types_df


def accumulate_player_shot_types(playbyplay_df):
    """
    Accumulates shot types over time dynamically for each player ID.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with accumulated shot type stats.
    """
    logger.info("Accumulating player shot types dynamically for each player.")

    # Process player stats
    player_shot_types_df = playbyplay_df.copy()

    # Convert all column names to lowercase
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Dictionary to track cumulative shot types per player
    prev_player_shots = {}

    # Dictionary to track **first occurrence** of each player
    first_seen = {}

    # Define shot type keywords (with regex for 3PT)
    shot_types = {
        "layup": ["Layup"],
        "dunk": ["Dunk"],
        "3PT": re.compile(r"\b3PT\b", re.IGNORECASE),  # Regex for 3PT detection
        "hook_shot": ["Hook Shot"],
        "jump_shot": ["Jump Shot", "Turnaround Fadeaway", "Fadeaway Jumper",
                      "Jump Bank Shot", "Fadeaway Bank Shot", "Turnaround Bank Shot"],
        "free_throw": ["Free Throw"]  # Added Free Throws
    }

    # Iterate over each row
    for index, row in playbyplay_df.iterrows():
        game_id = row["standard_game_id"]
        player_ids = [row.get("standard_player1_id"), row.get("standard_player2_id"), row.get("standard_player3_id")]

        # Extract event descriptions
        home_desc = str(row.get("standard_home_description", ""))
        visitor_desc = str(row.get("standard_visitor_description", ""))
        description_text = home_desc + " " + visitor_desc

        # Ensure valid player IDs and track their first appearance
        for player_id in player_ids:
            if pd.notna(player_id) and player_id >= 1000:
                player_id = int(player_id)  # Convert to int to remove .0
                if player_id not in first_seen:
                    first_seen[player_id] = index  # Store when this player first appears

                if player_id not in prev_player_shots:
                    prev_player_shots[player_id] = {f"{shot_type}_makes": 0 for shot_type in shot_types}
                    prev_player_shots[player_id].update({f"{shot_type}_attempts": 0 for shot_type in shot_types})

        # Determine if this was a **missed shot**
        is_missed = "MISS" in description_text

        # Track shot types (both makes and attempts)
        for shot_type, keywords in shot_types.items():
            for player_id in player_ids:
                if pd.notna(player_id) and player_id >= 1000:
                    player_id = int(player_id)  # Convert to int to remove .0

                    if shot_type == "3PT":  # Use regex for 3PT
                        if shot_types["3PT"].search(description_text):  # Check regex match
                            prev_player_shots[player_id][f"{shot_type}_attempts"] += 1  # Every match is an attempt
                            if not is_missed:
                                prev_player_shots[player_id][f"{shot_type}_makes"] += 1  # Count as make only if not missed
                    else:  # Use standard keyword matching for other shot types
                        if any(keyword in description_text for keyword in keywords):
                            # Special handling: If it's a "Jump Shot" but also includes "3PT", don't count it as Jump Shot
                            if shot_type == "jump_shot" and "3PT" in description_text:
                                continue  # Skip this iteration for Jump Shot

                            prev_player_shots[player_id][f"{shot_type}_attempts"] += 1  # Every match is an attempt
                            if not is_missed:
                                prev_player_shots[player_id][f"{shot_type}_makes"] += 1  # Count as make only if not missed

        # Assign cumulative shot type stats to the DataFrame
        for player, stats in prev_player_shots.items():
            for shot_type in shot_types.keys():
                make_col = f"player_{player}_{shot_type}_makes"
                attempt_col = f"player_{player}_{shot_type}_attempts"
                playbyplay_df.at[index, make_col] = stats[f"{shot_type}_makes"]
                playbyplay_df.at[index, attempt_col] = stats[f"{shot_type}_attempts"]

    # Use the new ordering function
    player_shot_types_df = order_player_shot_type_columns(playbyplay_df, first_seen)

    return player_shot_types_df




def track_game_events(playbyplay_df):
    """
    Tracks key game events such as substitutions, violations, and timeouts dynamically for each team.
    Also tracks the number of unique players per team throughout the game, ensuring accumulation.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with accumulated event stats.
    """
    logger.info("Tracking game events: Substitutions, Violations, Timeouts, and Unique Players Per Team.")

    # Convert all column names to lowercase
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # **Ensure IDs are integers and handle NaN values**
    id_columns = [
        "standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id",
        "standard_player1_id", "standard_player2_id", "standard_player3_id"
    ]
    playbyplay_df[id_columns] = playbyplay_df[id_columns].fillna(0).astype(int)

    # **Filter out rows where ALL team IDs are 0 (Invalid Events)**
    valid_team_rows = (playbyplay_df[["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]] != 0).any(axis=1)
    playbyplay_df = playbyplay_df[valid_team_rows].copy()
    logger.info(f"Rows remaining after filtering invalid team IDs: {len(playbyplay_df)}")

    # **Tracking dictionaries**
    prev_team_events = {}
    team_unique_players = {}
    prev_unique_count = {}

    # **Sort DataFrame for correct accumulation order**
    playbyplay_df.sort_values(by=['standard_game_id', 'period', 'eventnum'], inplace=True)

    # **Ensure all required columns exist before iteration**
    event_columns = ["substitutions", "violations", "timeouts"]
    for col in event_columns:
        for team_id in playbyplay_df["standard_player1_team_id"].unique():
            if team_id > 0:
                col_name = f"team_{team_id}_{col}"
                if col_name not in playbyplay_df.columns:
                    playbyplay_df[col_name] = 0

    # **Iterate over each row**
    for index, row in playbyplay_df.iterrows():
        try:
            game_id = row.get("standard_game_id", 0)
            eventnum = row.get("eventnum", 0)

            # **DEBUG: Log Row 232 or Any Other Problematic Row**
            if index == 232:
                logger.debug(f"Row 232 Debug - Player1_ID: {row['standard_player1_id']}, "
                             f"Player1_Team_ID: {row['standard_player1_team_id']}, Description: {row.get('standard_home_description', '')} {row.get('standard_visitor_description', '')}")

            # **Ensure valid team IDs**
            team1_id = row["standard_player1_team_id"] if row["standard_player1_team_id"] > 0 else None
            team2_id = row["standard_player2_team_id"] if row["standard_player2_team_id"] > 0 else None
            team3_id = row["standard_player3_team_id"] if row["standard_player3_team_id"] > 0 else None

            # **Ensure valid player IDs**
            player1_id = row["standard_player1_id"] if row["standard_player1_id"] > 1000 else None
            player2_id = row["standard_player2_id"] if row["standard_player2_id"] > 1000 else None
            player3_id = row["standard_player3_id"] if row["standard_player3_id"] > 1000 else None

            # **Skip row if ALL team IDs are missing**
            if not any([team1_id, team2_id, team3_id]):
                continue

            # **Extract event descriptions**
            home_desc = str(row.get("standard_home_description", ""))
            visitor_desc = str(row.get("standard_visitor_description", ""))
            neutral_desc = str(row.get("standard_neutral_description", ""))
            description_text = f"{home_desc} {visitor_desc} {neutral_desc}".strip()

            # **Initialize team tracking if not present**
            for team_id in [team1_id, team2_id, team3_id]:
                if team_id is None:
                    continue  
                if team_id not in prev_team_events:
                    prev_team_events[team_id] = {"substitutions": 0, "violations": 0, "timeouts": 0}
                if team_id not in team_unique_players:
                    team_unique_players[team_id] = set()
                    prev_unique_count[team_id] = 0

            # **Track Unique Players**
            updated_teams = set()
            if team1_id and player1_id:
                team_unique_players[team1_id].add(player1_id)
                prev_unique_count[team1_id] = len(team_unique_players[team1_id])
                updated_teams.add(team1_id)
            if team2_id and player2_id:
                team_unique_players[team2_id].add(player2_id)
                prev_unique_count[team2_id] = len(team_unique_players[team2_id])
                updated_teams.add(team2_id)
            if team3_id and player3_id:
                team_unique_players[team3_id].add(player3_id)
                prev_unique_count[team3_id] = len(team_unique_players[team3_id])
                updated_teams.add(team3_id)

            # **Ensure Accumulation Over Time**
            for team_id in prev_unique_count.keys():
                if team_id is None:
                    continue
                col_name = f"team_{int(team_id)}_unique_players"
                if col_name not in playbyplay_df.columns:
                    playbyplay_df[col_name] = 0  
                if team_id in updated_teams:
                    playbyplay_df.at[index, col_name] = prev_unique_count[team_id]
                else:
                    if index > 0:
                        playbyplay_df.at[index, col_name] = playbyplay_df.at[index - 1, col_name]

            # **Track Events (Substitutions, Violations, Timeouts)**
            if "SUB:" in description_text and player1_id and player2_id:
                prev_team_events[team1_id]["substitutions"] += 1
                playbyplay_df.at[index, "substitution_team_id"] = team1_id
                playbyplay_df.at[index, "subbed_out_player_id"] = player1_id
                playbyplay_df.at[index, "subbed_in_player_id"] = player2_id
            if "Violation" in description_text and team1_id:
                prev_team_events[team1_id]["violations"] += 1
            if "Timeout" in description_text and team1_id:
                prev_team_events[team1_id]["timeouts"] += 1

            # **Assign accumulated team stats**
            for team, stats in prev_team_events.items():
                if team is None:
                    continue
                for event, value in stats.items():
                    col_name = f"team_{int(team)}_{event}"
                    if col_name not in playbyplay_df.columns:
                        playbyplay_df[col_name] = 0  
                    playbyplay_df.at[index, col_name] = value

        except Exception as e:
            logger.error(f"Error at row {index} (game_id: {game_id}, eventnum: {eventnum}): {e}")
            continue  # Skip problematic rows and proceed

    logger.info(f"Rows remaining at the end of tracked game events: {len(playbyplay_df)}")
    logger.info("Successfully tracked game events.")
    return playbyplay_df





def accumulate_team_rebounds_from_players(playbyplay_df):
    """
    Accumulates team offensive and defensive rebounds dynamically by tracking increases in player rebounds.

    Ensures values persist over time and only adds to team totals when a player's rebounds increase.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset with player rebound data.

    Returns:
        pd.DataFrame: Updated DataFrame with accumulated team-level offensive and defensive rebounds.
    """
    logger.info("Accumulating team rebounds dynamically from player data.")

    # Ensure column names are lowercase for consistency
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Identify all player rebound columns
    off_reb_cols = [col for col in playbyplay_df.columns if "_off_rebounds" in col]
    def_reb_cols = [col for col in playbyplay_df.columns if "_def_rebounds" in col]

    # Extract player IDs dynamically
    player_ids = set()
    for col in off_reb_cols + def_reb_cols:
        parts = col.split("_")
        if len(parts) > 1 and parts[1].isdigit():  # Ensures it's a valid player ID
            player_ids.add(parts[1])

    # Sort DataFrame to ensure chronological accumulation
    playbyplay_df.sort_values(by=["standard_game_id", "period", "eventnum"], inplace=True)

    # Initialize cumulative tracking per team
    prev_player_rebounds = {}  # Track each player's last recorded rebounds
    team_rebounds = {}  # Track cumulative team rebounds

    # Iterate over each row
    for index, row in playbyplay_df.iterrows():
        game_id = row["standard_game_id"]
        home_team_id = int(row.get("home_team_id", 0))  # Ensure team IDs are integers
        away_team_id = int(row.get("away_team_id", 0))

        # Ensure team tracking exists
        if home_team_id not in team_rebounds:
            team_rebounds[home_team_id] = {"off_rebounds": 0, "def_rebounds": 0}
        if away_team_id not in team_rebounds:
            team_rebounds[away_team_id] = {"off_rebounds": 0, "def_rebounds": 0}

        # Track rebounds for each team
        for player_id in player_ids:
            player_off_col = f"player_{player_id}_off_rebounds"
            player_def_col = f"player_{player_id}_def_rebounds"

            # Determine team from player1_team_id (who the player belongs to)
            team_id = int(row.get("standard_player1_team_id", 0))  # Ensure int
            if team_id == 0:
                continue  # Skip if no valid team

            # Initialize player rebound tracking if not exists
            if player_id not in prev_player_rebounds:
                prev_player_rebounds[player_id] = {"off_rebounds": 0, "def_rebounds": 0}

            # Accumulate only when rebounds increase
            if player_off_col in row and pd.notna(row[player_off_col]):
                if row[player_off_col] > prev_player_rebounds[player_id]["off_rebounds"]:
                    team_rebounds[team_id]["off_rebounds"] += 1  # Only add 1 for increase
                prev_player_rebounds[player_id]["off_rebounds"] = row[player_off_col]  # Update tracked value

            if player_def_col in row and pd.notna(row[player_def_col]):
                if row[player_def_col] > prev_player_rebounds[player_id]["def_rebounds"]:
                    team_rebounds[team_id]["def_rebounds"] += 1  # Only add 1 for increase
                prev_player_rebounds[player_id]["def_rebounds"] = row[player_def_col]  # Update tracked value

        # Assign accumulated values to DataFrame
        for team_id, stats in team_rebounds.items():
            if team_id != 0:
                off_reb_col = f"team_{int(team_id)}_off_rebounds"  # Ensure no float in column name
                def_reb_col = f"team_{int(team_id)}_def_rebounds"
                playbyplay_df.at[index, off_reb_col] = int(stats["off_rebounds"])
                playbyplay_df.at[index, def_reb_col] = int(stats["def_rebounds"])

    # Ensure missing values are forward-filled
    stat_fill_cols = [col for col in playbyplay_df.columns if col.startswith("team_") and ("off_rebounds" in col or "def_rebounds" in col)]
    playbyplay_df[stat_fill_cols] = playbyplay_df[stat_fill_cols].fillna(method="ffill")

    logger.info("Successfully accumulated team rebounds from player data.")
    return playbyplay_df


def drop_zero_stat_columns(playbyplay_df):
    """
    Drops:
    - Player columns only if ALL stats for that player are 0 across all rows.
    - Team columns where all values are 0.
    - All 'team_0_*' columns.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        pd.DataFrame: Updated DataFrame with unnecessary columns dropped.
    """
    logger.info("Dropping player and team columns where all values are 0.")

    # **Identify all columns that should be evaluated**
    player_columns = [col for col in playbyplay_df.columns if col.startswith("player_")]
    team_columns = [col for col in playbyplay_df.columns if col.startswith("team_")]

    # **Group player stats by player ID**
    player_id_to_columns = {}
    for col in player_columns:
        parts = col.split("_")
        if len(parts) > 1 and parts[1].isdigit():  # Ensure it's a valid player ID
            player_id = parts[1]
            if player_id not in player_id_to_columns:
                player_id_to_columns[player_id] = []
            player_id_to_columns[player_id].append(col)

    # **Identify player columns where ALL stats are 0 for that player**
    columns_to_drop = set()
    for player_id, cols in player_id_to_columns.items():
        if (playbyplay_df[cols].sum(axis=0) == 0).all():  # If all values for this player are 0
            columns_to_drop.update(cols)  # Mark for removal

    # **Identify and drop team columns where ALL values are 0 or are 'team_0_*'**
    for col in team_columns:
        if col.startswith("team_0_") or (playbyplay_df[col] == 0).all():  # Drop team_0 or fully zeroed-out team columns
            columns_to_drop.add(col)

    # **Drop marked columns**
    if columns_to_drop:
        logger.info(f"Dropping {len(columns_to_drop)} unnecessary columns.")
        playbyplay_df.drop(columns=columns_to_drop, inplace=True)

    logger.info(f"Remaining columns after drop: {len(playbyplay_df.columns)}")
    return playbyplay_df




def preprocess_playbyplay_data(playbyplay_df):
    """
    Master function to preprocess play-by-play data.
    """
    logger.info("Preprocessing play-by-play data.")

    # **Convert all column names to lowercase**
    playbyplay_df.columns = playbyplay_df.columns.str.lower()

    # Ensure team IDs are properly formatted as integers
    for col in ["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]:
        if col in playbyplay_df.columns:
            playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    playbyplay_df[["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]] = (
    playbyplay_df[["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]]
    .fillna(0)
    .astype(int)
    )

    logger.info(f"Checking for NaNs before processing: {playbyplay_df.isna().sum()}")
    playbyplay_df.fillna(0, inplace=True)

    playbyplay_df = assign_correct_team_ids(playbyplay_df)

    # **Ensure all ID columns are numeric and valid**
    id_columns = ["standard_player1_id", "standard_player2_id", "standard_player3_id", 
                  "standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id",
                  "standard_player1_id", "standard_player2_id", "standard_player3_id"]

    for col in id_columns:
        if col in playbyplay_df.columns:
            playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    # **Skip rows where all player IDs are 0**
    playbyplay_df = playbyplay_df[
        ~( (playbyplay_df["standard_player1_id"] == 0) & 
           (playbyplay_df["standard_player2_id"] == 0) & 
           (playbyplay_df["standard_player3_id"] == 0) )
    ]

    # **Skip rows where all team IDs are 0**
    playbyplay_df = playbyplay_df[
        ~( (playbyplay_df["standard_player1_team_id"] == 0) & 
           (playbyplay_df["standard_player2_team_id"] == 0) & 
           (playbyplay_df["standard_player3_team_id"] == 0) )
    ]

    # Ensure team IDs are properly formatted as integers
    for col in ["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]:
        if col in playbyplay_df.columns:
            playbyplay_df[col] = pd.to_numeric(playbyplay_df[col], errors="coerce").fillna(0).astype(int)

    playbyplay_df[["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]] = (
    playbyplay_df[["standard_player1_team_id", "standard_player2_team_id", "standard_player3_team_id"]]
    .fillna(0)
    .astype(int)
    )

    logger.debug(f"Current DataFrame snapshot before error:\n{playbyplay_df.head(10)}")
    logger.info(f"Rows remaining after filtering invalid IDs: {len(playbyplay_df)}")

    playbyplay_df['scoremargin'] = pd.to_numeric(playbyplay_df['scoremargin'].replace({'tie': 0}), errors='coerce')

    playbyplay_df = track_game_events(playbyplay_df)

    team_game_stats_df = accumulate_team_game_stats(playbyplay_df)
    player_game_stats_df = accumulate_player_game_stats(playbyplay_df)

    team_shot_types_df = accumulate_team_shot_types(playbyplay_df)
    player_shot_types_df = accumulate_player_shot_types(playbyplay_df)

    # Step 3: Merge ALL datasets onto `playbyplay_df`
    merged_df = playbyplay_df.copy()  # Keep original data

    # Merge each dataset progressively to avoid overwriting previous merges
    merged_df = merged_df.merge(team_game_stats_df, on=["standard_game_id", "period", "eventnum"], how="left", suffixes=("", "_dup"))
    merged_df = merged_df.merge(player_game_stats_df, on=["standard_game_id", "period", "eventnum"], how="left", suffixes=("", "_dup"))
    merged_df = merged_df.merge(team_shot_types_df, on=["standard_game_id", "period", "eventnum"], how="left", suffixes=("", "_dup"))
    merged_df = merged_df.merge(player_shot_types_df, on=["standard_game_id", "period", "eventnum"], how="left", suffixes=("", "_dup"))

    # Drop duplicated columns (keep original)
    duplicate_cols = [col for col in merged_df.columns if col.endswith("_dup")]
    merged_df.drop(columns=duplicate_cols, inplace=True)

    # **Drop rows where ALL numeric values (except `video_available_flag`) are 0 or NaN**
    exclude_cols = ["video_available_flag"]
    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

    # Convert 0s to NaN and drop rows where all numeric values are NaN
    merged_df[numeric_cols] = merged_df[numeric_cols].replace(0, np.nan)
    merged_df.dropna(subset=numeric_cols, how="all", inplace=True)

    # Fill missing values with 0
    merged_df.fillna(0, inplace=True)

    # Drop columns where all values are 0
    merged_df = drop_zero_stat_columns(merged_df)

    merged_df.columns = merged_df.columns.str.lower()

    # Drop duplicate columns before merging
    merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()]

    # Accumulate team rebounds after preprocessing steps
    merged_df = accumulate_team_rebounds_from_players(merged_df)

    # Drop duplicates again to ensure uniqueness
    merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()]

    merged_df = convert_time_to_seconds(merged_df)

    # Split score into home and away scores and ensure accumulation
    if "score" in merged_df.columns:
        # Split score column
        merged_df[["home_score", "away_score"]] = (
            merged_df["score"].str.split("-", expand=True)
        )

        # Convert to numeric
        merged_df["home_score"] = pd.to_numeric(merged_df["home_score"], errors="coerce").fillna(0).astype(int)
        merged_df["away_score"] = pd.to_numeric(merged_df["away_score"], errors="coerce").fillna(0).astype(int)

        # Ensure scores accumulate over time
        merged_df["home_score"] = merged_df["home_score"].replace(0, np.nan).ffill().fillna(0).astype(int)
        merged_df["away_score"] = merged_df["away_score"].replace(0, np.nan).ffill().fillna(0).astype(int)

    logger.info(f"Dropped duplicated columns: {duplicate_cols}")
    logger.info(f"Remaining rows after dropping empty ones: {len(merged_df)}")
    logger.info("Successfully merged team and player data.")

    return merged_df


def get_dynamic_feature_columns(playbyplay_df):
    """
    Generates a dynamic list of feature columns based on unique player and team IDs in the dataset.

    Args:
        playbyplay_df (pd.DataFrame): The play-by-play dataset.

    Returns:
        list: A list of dynamically generated feature columns.
    """
    logger.info("Generating Dynamic Feature Columns")

    # **Step 1: Define Static Feature Columns**
    static_columns = [
        'eventnum', 'eventmsgtype', 'eventmsgactiontype', 'period', 'scoremargin',
        'person1type', 'person2type', 'person3type', 'seconds_remaining',
        'home_score', 'away_score'

        #'home_team_id', 'away_team_id',

        #'pctimestring', 'wctimestring', 'score', 
        #'player1_team_nickname', 'player2_team_nickname', 'player3_team_nickname'
        #'video_available_flag',
    ]

    # **Step 2: Extract Unique Player and Team IDs**
    unique_player_ids = set(playbyplay_df['standard_player1_id']).union(
        set(playbyplay_df['standard_player2_id']), set(playbyplay_df['standard_player3_id'])
    )
    unique_team_ids = set(playbyplay_df['home_team_id']).union(
        set(playbyplay_df['away_team_id'])
    )

    # Remove invalid IDs (0 or NaN)
    unique_player_ids = {pid for pid in unique_player_ids if pid > 1000}  # Players typically have ID > 1000
    unique_team_ids = {tid for tid in unique_team_ids if tid > 0}  # Team IDs should be > 0

    logger.info(f"Unique Player IDs: {unique_player_ids}")
    logger.info(f"Unique Team IDs: {unique_team_ids}")

    # **Step 3: Define Player Feature Categories**
    player_stat_categories = [
        'points', 'assists', 'rebounds', 'off_rebounds', 'def_rebounds',
        'steals', 'blocks', 'turnovers', 'fouls',
        'layup_makes', 'layup_attempts', 'dunk_makes', 'dunk_attempts',
        '3pt_makes', '3pt_attempts', 'hook_shot_makes', 'hook_shot_attempts',
        'jump_shot_makes', 'jump_shot_attempts', 'free_throw_makes', 'free_throw_attempts'
    ]

    # **Step 4: Generate Player Feature Columns (ONLY for actual players)**
    player_feature_columns = [
        f"player_{player_id}_{stat}" for player_id in unique_player_ids for stat in player_stat_categories
    ]

    # **Step 5: Define Team Feature Categories**
    team_stat_categories = [
        'points', 'assists', 'rebounds', 'steals', 'blocks', 'turnovers', 'fouls',
        'off_rebounds', 'def_rebounds', 'unique_players', 'substitutions', 'violations', 'timeouts',
        'layup_makes', 'layup_attempts', 'dunk_makes', 'dunk_attempts',
        '3pt_makes', '3pt_attempts', 'jump_shot_makes', 'jump_shot_attempts',
        'hook_shot_makes', 'hook_shot_attempts', 'free_throw_makes', 'free_throw_attempts'
    ]

    # **Step 6: Generate Team Feature Columns**
    team_feature_columns = [
        f"team_{team_id}_{stat}" for team_id in unique_team_ids for stat in team_stat_categories
    ]

    # **Step 7: Combine All Feature Columns**
    feature_columns = static_columns + team_feature_columns + player_feature_columns

    logger.info(f"Final Dynamic Feature Columns Count: {len(feature_columns)}")
    logger.debug(f"Final Feature Columns:\n{feature_columns}")

    return feature_columns




# ALIGN CODE


def align_fantasy_points_to_lineup(lineup_df, fantasy_df, season_param):
    """
    Aligns and aggregates NBA fantasy points from individual players to lineup groups based on player IDs.

    Args:
        lineup_df (pd.DataFrame): Lineup dataset with standard_group_id containing concatenated player IDs.
        fantasy_df (pd.DataFrame): Fantasy dataset with individual player stats.
        season_param (list): List of seasons to filter the fantasy dataset.

    Returns:
        pd.DataFrame: Lineup dataset with aggregated NBA fantasy points for each group.
    """
    logger.info("Starting alignment of fantasy points with lineup data")

    # Step 1: Filter Fantasy Dataset by Season
    fantasy_df = fantasy_df[fantasy_df["standard_season"].isin(season_param)]
    logger.info(f"Filtered fantasy dataset for season(s): {season_param}")

    # Step 2: Extract Player IDs from standard_group_id
    lineup_df["player_ids"] = lineup_df["standard_group_id"].apply(lambda x: re.findall(r'\d+', str(x)))
    logger.debug("Extracted player IDs from standard_group_id column")

    # Step 3: Explode player IDs into separate rows
    exploded_df = lineup_df.explode("player_ids")
    exploded_df["player_ids"] = pd.to_numeric(exploded_df["player_ids"], errors="coerce")
    logger.debug("Exploded player IDs into separate rows")

    # Step 4: Merge with Fantasy Dataset to Get Player Fantasy Points
    merged_df = exploded_df.merge(
        fantasy_df[["player_id", "nba_fantasy_pts", "standard_season"]],
        left_on=["player_ids", "standard_season"],
        right_on=["player_id", "standard_season"],
        how="left"
    )
    logger.debug("Merged player IDs with fantasy dataset to get nba_fantasy_pts")

    # Step 5: Group by standard_group_id and Sum nba_fantasy_pts
    aggregated_df = merged_df.groupby(["standard_group_id", "standard_season"]).agg(
        group_nba_fantasy_pts=pd.NamedAgg(column="nba_fantasy_pts", aggfunc="sum")
    ).reset_index()
    logger.info("Aggregated fantasy points per player group")

    # Step 6: Merge Back Into the Original Lineup DataFrame
    lineup_df = lineup_df.drop(columns=["player_ids"], errors="ignore")
    lineup_df = lineup_df.merge(aggregated_df, on=["standard_group_id", "standard_season"], how="left")
    logger.info("Merged aggregated fantasy points into lineup dataset")

    logger.debug(f"Final aligned DataFrame preview:\n{lineup_df.head()}")
    logger.info("Alignment complete")

    return lineup_df




# ANALYZE TOP MADE SHOTS CODE - For shotchartdetail. haven't used yet. may or may not keep.


def analyze_top_made_shots(shot_chart_df):
    """
    Analyze the most common made shots for a player based on shot chart data.

    Args:
        shot_chart_df (pd.DataFrame): The dataset containing shot chart details.

    Returns:
        pd.DataFrame: Aggregated and ranked data of the most common made shots.
    """
    try:
        logger.info("Starting analysis of top made shots.")

        # Check initial data structure
        logger.debug(f"Initial dataset shape: {shot_chart_df.shape}")
        logger.debug(f"Dataset columns: {list(shot_chart_df.columns)}")

        # Filter for made shots
        made_shots = shot_chart_df[shot_chart_df["shot_made_flag"] == 1]
        logger.info(f"Filtered made shots. Remaining rows: {made_shots.shape[0]}")

        # Group by relevant attributes and count occurrences
        top_shots = (
            made_shots.groupby([
                "standard_player_id", "period", "action_type", "shot_type", "shot_zone_basic",
                "shot_zone_area", "shot_zone_range", "shot_distance", "loc_x", "loc_y"
            ])
            .size()  # Count occurrences
            .reset_index(name="made_shot_count")  # Reset index and name the count column
        )
        logger.info(f"Grouped made shots by attributes. Resulting dataset shape: {top_shots.shape}")
        logger.debug(f"Grouped data sample:\n{top_shots.head()}")

        # Sort by the number of made shots
        top_shots = top_shots.sort_values(by="made_shot_count", ascending=False)
        logger.info(f"Sorted top shots by 'made_shot_count'. Top entry:\n{top_shots.head(1)}")

        return top_shots

    except KeyError as e:
        logger.error(f"Key error during analysis: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during top made shots analysis: {e}")
        raise




# ADD COLUMNS TO DATASET


def add_opponent_team_id(df):
    """Adds opponent and team ID mappings from full name, abbreviation, or matchup."""

    team_name_to_id = {
        "Atlanta Hawks": 1610612737, "Boston Celtics": 1610612738, "Brooklyn Nets": 1610612751,
        "Charlotte Hornets": 1610612766, "Chicago Bulls": 1610612741, "Cleveland Cavaliers": 1610612739,
        "Dallas Mavericks": 1610612742, "Denver Nuggets": 1610612743, "Detroit Pistons": 1610612765,
        "Golden State Warriors": 1610612744, "Houston Rockets": 1610612745, "Indiana Pacers": 1610612754,
        "Los Angeles Lakers": 1610612747, "LA Clippers": 1610612746, "Memphis Grizzlies": 1610612763,
        "Miami Heat": 1610612748, "Milwaukee Bucks": 1610612749, "Minnesota Timberwolves": 1610612750,
        "New Orleans Pelicans": 1610612740, "New York Knicks": 1610612752, "Oklahoma City Thunder": 1610612760,
        "Orlando Magic": 1610612753, "Philadelphia 76ers": 1610612755, "Phoenix Suns": 1610612756,
        "Portland Trail Blazers": 1610612757, "Sacramento Kings": 1610612758, "San Antonio Spurs": 1610612759,
        "Toronto Raptors": 1610612761, "Utah Jazz": 1610612762, "Washington Wizards": 1610612764
    }

    short_to_full = {
        "Hawks": "Atlanta Hawks", "Celtics": "Boston Celtics", "Nets": "Brooklyn Nets",
        "Hornets": "Charlotte Hornets", "Bulls": "Chicago Bulls", "Cavaliers": "Cleveland Cavaliers",
        "Mavericks": "Dallas Mavericks", "Nuggets": "Denver Nuggets", "Pistons": "Detroit Pistons",
        "Warriors": "Golden State Warriors", "Rockets": "Houston Rockets", "Pacers": "Indiana Pacers",
        "Lakers": "Los Angeles Lakers", "Clippers": "LA Clippers", "Grizzlies": "Memphis Grizzlies",
        "Heat": "Miami Heat", "Bucks": "Milwaukee Bucks", "Timberwolves": "Minnesota Timberwolves",
        "Pelicans": "New Orleans Pelicans", "Knicks": "New York Knicks", "Thunder": "Oklahoma City Thunder",
        "Magic": "Orlando Magic", "76ers": "Philadelphia 76ers", "Suns": "Phoenix Suns",
        "Trail Blazers": "Portland Trail Blazers", "Kings": "Sacramento Kings", "Spurs": "San Antonio Spurs",
        "Raptors": "Toronto Raptors", "Jazz": "Utah Jazz", "Wizards": "Washington Wizards"
    }

    team_city_to_full_name = {
        "Atlanta": "Atlanta Hawks", "Boston": "Boston Celtics", "Brooklyn": "Brooklyn Nets", "Charlotte": "Charlotte Hornets",
        "Chicago": "Chicago Bulls", "Cleveland": "Cleveland Cavaliers", "Dallas": "Dallas Mavericks", "Denver": "Denver Nuggets",
        "Detroit": "Detroit Pistons", "Golden State": "Golden State Warriors", "Houston": "Houston Rockets", "Indiana": "Indiana Pacers",
        "Los Angeles": "Los Angeles Lakers", "LA": "LA Clippers", "Memphis": "Memphis Grizzlies", "Miami": "Miami Heat",
        "Milwaukee": "Milwaukee Bucks", "Minnesota": "Minnesota Timberwolves", "New Orleans": "New Orleans Pelicans",
        "New York": "New York Knicks", "Oklahoma City": "Oklahoma City Thunder", "Orlando": "Orlando Magic",
        "Philadelphia": "Philadelphia 76ers", "Phoenix": "Phoenix Suns", "Portland": "Portland Trail Blazers",
        "Sacramento": "Sacramento Kings", "San Antonio": "San Antonio Spurs", "Toronto": "Toronto Raptors",
        "Utah": "Utah Jazz", "Washington": "Washington Wizards"
    }

    team_abb_to_id = {
        "ATL": 1610612737, "BOS": 1610612738, "BKN": 1610612751, "CHA": 1610612766,
        "CHI": 1610612741, "CLE": 1610612739, "DAL": 1610612742, "DEN": 1610612743,
        "DET": 1610612765, "GSW": 1610612744, "HOU": 1610612745, "IND": 1610612754,
        "LAL": 1610612747, "LAC": 1610612746, "MEM": 1610612763, "MIA": 1610612748,
        "MIL": 1610612749, "MIN": 1610612750, "NOP": 1610612740, "NYK": 1610612752,
        "OKC": 1610612760, "ORL": 1610612753, "PHI": 1610612755, "PHX": 1610612756,
        "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759, "TOR": 1610612761,
        "UTA": 1610612762, "WAS": 1610612764
    }

    # From standard_matchup
    if "standard_matchup" in df.columns:
        def extract_teams_from_matchup(row):
            try:
                parts = row.split(" ")
                if len(parts) >= 3:
                    team1, sep, team2 = parts[0], parts[1], parts[2]
                    if sep == "vs.":
                        return team1, team2  # home vs. away
                    elif sep == "@":
                        return team2, team1  # away @ home
                return None, None
            except:
                return None, None

        df[["standard_team_abb", "standard_vs_team_abb"]] = df["standard_matchup"].apply(
            lambda x: pd.Series(extract_teams_from_matchup(x))
        )

        df["standard_team_id"] = df["standard_team_abb"].map(team_abb_to_id)
        df["standard_vs_team_id"] = df["standard_vs_team_abb"].map(team_abb_to_id)

        logger.info("✅ Parsed standard_matchup → team_abb, vs_team_abb → team_id, vs_team_id.")

    # From standard_vs_team_full_name
    if "standard_vs_team_full_name" in df.columns:
        df["standard_vs_team_id"] = df["standard_vs_team_full_name"].map(team_name_to_id)
        logger.info("✅ Mapped standard_vs_team_full_name → standard_vs_team_id.")

    # From HOME and VISITOR team short names
    if "standard_home_team_name" in df.columns and "standard_visitor_team_name" in df.columns:
        df["standard_home_team_full_name"] = df["standard_home_team_name"].map(short_to_full)
        df["standard_visitor_team_full_name"] = df["standard_visitor_team_name"].map(short_to_full)

        df["standard_home_team_id"] = df["standard_home_team_full_name"].map(team_name_to_id)
        df["standard_visitor_team_id"] = df["standard_visitor_team_full_name"].map(team_name_to_id)

        logger.info("✅ Mapped HOME_TEAM and VISITOR_TEAM short names → full names and team IDs.")

    if "standard_team_name" in df.columns and "standard_team_full_name" not in df.columns:
        df["standard_team_full_name"] = df["standard_team_name"].map(short_to_full)
        logger.info("✅ Mapped standard_team_name → standard_team_full_name.")

    if (
        "standard_team_city" in df.columns and
        "standard_team_name" in df.columns and
        "standard_team_full_name" not in df.columns
    ):
        df["standard_team_full_name"] = df["standard_team_city"] + " " + df["standard_team_name"]
        logger.info("✅ Constructed standard_team_full_name from city + name.")

    if "standard_team_city" in df.columns and "standard_team_full_name" not in df.columns:
        df["standard_team_full_name"] = df["standard_team_city"].map(team_city_to_full_name)
        logger.info("✅ Mapped standard_team_city → standard_team_full_name.")

    if "last_game_home_team_city" in df.columns and "last_game_home_team_name" in df.columns:
        df["last_game_home_team_full_name"] = (
            df["last_game_home_team_city"] + " " + df["last_game_home_team_name"]
        )
        logger.info("✅ Created last_game_home_team_full_name from city + name.")

    if "last_game_visitor_team_city" in df.columns and "last_game_visitor_team_name" in df.columns:
        df["last_game_visitor_team_full_name"] = (
            df["last_game_visitor_team_city"] + " " + df["last_game_visitor_team_name"]
        )
        logger.info("✅ Created last_game_visitor_team_full_name from city + name.")

    if (
        "standard_home_team" in df.columns and
        "standard_visitor_team" in df.columns and
        "standard_team_id" in df.columns
    ):
        df["home_team_id"] = df["standard_home_team"].map(team_abb_to_id)
        df["visitor_team_id"] = df["standard_visitor_team"].map(team_abb_to_id)

        def resolve_opponent(row):
            if row["standard_team_id"] == row["home_team_id"]:
                return row["visitor_team_id"]
            elif row["standard_team_id"] == row["visitor_team_id"]:
                return row["home_team_id"]
            else:
                return None

        df["standard_vs_team_id"] = df.apply(resolve_opponent, axis=1)

        logger.info("✅ Inferred standard_vs_team_id from standard_home_team and standard_visitor_team.")

        df.drop(columns=["home_team_id", "visitor_team_id"], inplace=True)

    return df




# WIN PROBABILITY CODE


def extract_play_description_features(df, game_id=None):

    from nba_api_fetch import fetch_dataset
    from nba_api.stats.endpoints import WinProbabilityPBP

    logger.info("Starting extract play description features.")

    df = convert_time_to_seconds(df)

    if game_id is not None:
        try:
            logger.info(f"[PlayFeatureExtraction] Fetching game info for game_id={game_id}")
            game_info_df = fetch_dataset(WinProbabilityPBP, 1, game_id=game_id, timeout=60)

            time.sleep(random.uniform(0.1, 0.5)) 

            if not game_info_df.empty:
                home_team_id = int(game_info_df.iloc[0]["HOME_TEAM_ID"])
                visitor_team_id = int(game_info_df.iloc[0]["VISITOR_TEAM_ID"])
                logger.info(f"[PlayFeatureExtraction] Home Team ID: {home_team_id}, Visitor Team ID: {visitor_team_id}")

                if "play_home_or_away_team" in df.columns:
                    logger.debug(f"[PlayFeatureExtraction] Unique values in play_home_or_away_team: {df['play_home_or_away_team'].dropna().unique().tolist()}")
                    
                    df["standard_team_id"] = df["play_home_or_away_team"].map({
                        "h": home_team_id,
                        "v": visitor_team_id
                    })

                    # ✅ Force type to nullable integer for clean ID handling
                    df["standard_team_id"] = df["standard_team_id"].astype("Int64")

                    logger.debug(f"[PlayFeatureExtraction] Sample team assignment:\n{df[['play_home_or_away_team', 'standard_team_id']].dropna().head()}")
                else:
                    logger.warning("Missing column: play_home_or_away_team. Cannot assign standard_team_id.")
            else:
                logger.warning(f"[PlayFeatureExtraction] Empty game_info_df for game_id={game_id}")
                df["standard_team_id"] = None

        except Exception as e:
            logger.warning(f"[PlayFeatureExtraction] Failed to fetch team IDs for game_id={game_id}: {e}")
            df["standard_team_id"] = None

    logger.info("[PlayFeatureExtraction] Feature extraction complete.")

    # Initialize feature columns
    df['event_type'] = None
    df['shot_type'] = None
    df['result'] = None
    df['points_gained'] = 0
    df['point_type'] = None
    df['play_success'] = 0
    df['player_involved'] = None
    df['event_type_secondary'] = None
    df['player_secondary'] = None

    # Contextual columns
    df['score_margin'] = df['home_pts'] - df['visitor_pts']
    df['total_seconds_remaining'] = (4 - df['period']).clip(lower=0) * 720 + df['seconds_remaining']
    df['game_progress'] = 1 - (df['total_seconds_remaining'] / (4 * 720))
    df['is_home_event'] = df['play_home_or_away_team'] == 'h'
    df['possession_change'] = df['home_poss_ind'] != df['home_poss_ind'].shift(-1)
    df['next_home_pct'] = df['home_pct'].shift(-1)
    df['win_prob_delta_next'] = df['next_home_pct'] - df['home_pct']
    df['score_changed'] = ((df['home_pts'].diff() != 0) | (df['visitor_pts'].diff() != 0)).astype(int)
    df['period_progress_pct'] = (720 - df['seconds_remaining']) / 720
    df['is_clutch_time'] = (
        (df['period'] == 4) & (df['seconds_remaining'] <= 120) & (df['score_margin'].abs() <= 5)
    ).astype(int)

    # Shot type mappings
    shot_keywords = {
        "Free Throw": ("free_throw", "ft"),
        "3PT": ("3pt", "3pt"),
        "Layup": ("layup", "2pt"),
        "Dunk": ("dunk", "2pt"),
        "Hook": ("hook", "2pt"),
        "Tip": ("tip", "2pt"),
        "Fadeaway": ("fadeaway", "2pt"),
        "Float": ("floating", "2pt"),
        "Jump": ("jump", "2pt"),
        "Reverse": ("reverse", "2pt"),
        "Running": ("running", "2pt"),
        "Pullup": ("pullup", "2pt"),
        "Pull-up": ("pullup", "2pt"),
        "Turnaround": ("turnaround", "2pt"),
        "Bank": ("bank", "2pt"),
        "Step Back": ("step_back", "2pt"),
        "Finger Roll": ("finger_roll", "2pt"),
        "Alley Oop": ("alley_oop", "2pt"),
    }

    def parse_description(desc):
        event_type = shot_type = result = point_type = player = event_type_secondary = player_secondary = None
        play_success = points = 0

        if not isinstance(desc, str):
            return pd.Series([
                event_type, shot_type, result, points, point_type,
                play_success, player, event_type_secondary, player_secondary
            ])

        desc = desc.strip().upper()
        result = "miss" if "MISS" in desc else ("make" if "PTS" in desc or "Free throw" in desc else None)
        play_success = 1 if result == "make" else 0 if result == "miss" else None

        for keyword, (stype, ptype) in shot_keywords.items():
            if keyword.replace(" ", "") in desc.replace(" ", ""):
                shot_type = stype
                point_type = ptype
                event_type = "shot" if stype != "free_throw" else "free_throw"
                break

        if match := re.search(r"\((\d+) PTS\)", desc):
            points = int(match.group(1))

        if match := re.match(r"([A-Z '.-]+)", desc):
            player = match.group(1).strip().title()

        if "REBOUND" in desc:
            event_type = "rebound"
            play_success = 1
        elif "TURNOVER" in desc:
            event_type = "turnover"
            play_success = 0
        elif "FOUL" in desc:
            event_type = "foul"
            play_success = 0
        elif "SUB:" in desc:
            event_type = "substitution"

        # Dual events like #@#BLOCK or #@#STEAL
        if "#@#" in desc:
            second_part = desc.split("#@#")[1]
            if "STEAL" in second_part and (match := re.match(r"([A-Z '.-]+)", second_part)):
                event_type_secondary = "steal"
                player_secondary = match.group(1).strip().title()
            elif "BLOCK" in second_part and (match := re.match(r"([A-Z '.-]+)", second_part)):
                event_type_secondary = "block"
                player_secondary = match.group(1).strip().title()

        if "AST" in desc and (match := re.search(r"\(([^()]+ AST)\)", desc)):
            event_type_secondary = "assist"
            if player_match := re.search(r"\((.*?) \d+ AST\)", desc):
                player_secondary = player_match.group(1).strip().title()

        return pd.Series([
            event_type, shot_type, result, points, point_type,
            play_success, player, event_type_secondary, player_secondary
        ])

    df[[
        'event_type', 'shot_type', 'result', 'points_gained', 'point_type',
        'play_success', 'player_involved', 'event_type_secondary', 'player_secondary'
    ]] = df['standard_description'].apply(parse_description)

    def score_bin(margin):
        if pd.isna(margin):
            return None
        abs_margin = abs(margin)
        if abs_margin <= 5:
            return "close"
        elif abs_margin <= 15:
            return "moderate"
        else:
            return "blowout"

    df['score_diff_bin'] = df['score_margin'].apply(score_bin)

    def label_time_bucket(period, seconds_remaining):
        if pd.isna(period) or pd.isna(seconds_remaining):
            return None
        sec = int(seconds_remaining)
        if sec > 480:
            return f"Q{int(period)}_early"
        elif sec > 240:
            return f"Q{int(period)}_mid"
        else:
            return f"Q{int(period)}_late"

    df['time_bucket'] = df.apply(lambda x: label_time_bucket(x['period'], x['seconds_remaining']), axis=1)

    df['game_flow'] = df['home_pct'].diff().apply(
        lambda x: 'gaining' if x > 0.005 else 'losing' if x < -0.005 else 'stable'
    )

    def detect_momentum_flags(win_prob_deltas):
        momentum_flags = []
        streak = 0
        for delta in win_prob_deltas:
            if pd.isna(delta):
                momentum_flags.append("neutral")
                continue
            if delta > 0.005:
                streak = streak + 1 if streak >= 0 else 1
            elif delta < -0.005:
                streak = streak - 1 if streak <= 0 else -1
            else:
                streak = 0

            if streak >= 3:
                momentum_flags.append("positive_momentum")
            elif streak <= -3:
                momentum_flags.append("negative_momentum")
            else:
                momentum_flags.append("neutral")
        return momentum_flags

    df['momentum_flag'] = detect_momentum_flags(df['win_prob_delta_next'])

    return df




# MATCHUP-AWARE MODELING TO CAPTURE OPPONENT ID'S AND STATS


def add_team_matchup_opponent_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds opponent team stats to each team's row in a game, allowing for matchup-aware modeling.
    
    Args:
        df (pd.DataFrame): DataFrame containing team stats. Must include 'standard_game_id' and 'standard_team_id'.
    
    Returns:
        pd.DataFrame: DataFrame where each team row includes opponent stats prefixed with 'opponent_'.
    """
    if df is None or df.empty:
        print("Input DataFrame is empty. Returning as is.")
        return df

    # Make a copy of the original to act as the opponent set
    opponent_df = df.copy()

    # Rename all columns that are not ID columns or already prefixed to 'opponent_'
    columns_to_prefix = [
        col for col in df.columns
        if col not in ["standard_game_id", "standard_team_id", "standard_season"] 
        and not col.startswith("opponent_")
        and not col.startswith("standard_")
    ]

    opponent_df = opponent_df.rename(columns={
        col: f"opponent_{col}" for col in columns_to_prefix
    })

    # Rename the team ID column so it can be preserved separately
    opponent_df = opponent_df.rename(columns={
        "standard_team_id": "opponent_team_id"
    })

    # Perform the merge on game_id and season (if exists)
    merge_keys = ["standard_game_id"]
    if "standard_season" in df.columns:
        merge_keys.append("standard_season")

    merged_df = df.merge(
        opponent_df,
        on=merge_keys,
        how="left",
        suffixes=("", "_opp")
    )

    # Remove self-joins (same team)
    merged_df = merged_df[merged_df["standard_team_id"] != merged_df["opponent_team_id"]]

    # Reset index for cleanliness
    merged_df = merged_df.reset_index(drop=True)

    return merged_df


def normalize_vs_player_name_format(df: pd.DataFrame, column="standard_vs_player_name") -> pd.DataFrame:
    """
    Converts vs_player_name from 'Last, First' to 'First Last' to match PLAYER_NAME format.
    """
    if column in df.columns:
        df[column] = df[column].apply(
            lambda name: " ".join(reversed(name.split(", "))) if isinstance(name, str) and ", " in name else name
        )
    return df


def merge_playervsplayer_generic_matchups(df_a: pd.DataFrame, df_b: pd.DataFrame, merge_keys: list) -> pd.DataFrame:
    if df_a.empty or df_b.empty:
        return pd.DataFrame()

    exclude_cols = set(merge_keys + [
        "standard_player_id", "standard_vs_player_id", "standard_player_name", "standard_vs_player_name"
    ])

    # Prepare reversed df_b with vs_player_ columns
    df_b_renamed = df_b.rename(columns={
        col: f"vs_player_{col}" for col in df_b.columns if col not in exclude_cols
    }).rename(columns={
        "standard_player_id": "standard_vs_player_id",
        "standard_vs_player_id": "standard_player_id"
    })

    # Drop overlapping vs_ columns before merging
    overlapping_cols = set(df_a.columns).intersection(set(df_b_renamed.columns)) - set(merge_keys)
    df_b_renamed.drop(columns=list(overlapping_cols), errors="ignore", inplace=True)

    merged_a = df_a.merge(df_b_renamed, on=merge_keys, how="inner")

    # Do the reverse: swap roles and rename
    df_a_renamed = df_a.rename(columns={
        col: f"vs_player_{col}" for col in df_a.columns if col not in exclude_cols
    }).rename(columns={
        "standard_player_id": "standard_vs_player_id",
        "standard_vs_player_id": "standard_player_id"
    })

    overlapping_cols = set(df_b.columns).intersection(set(df_a_renamed.columns)) - set(merge_keys)
    df_a_renamed.drop(columns=list(overlapping_cols), errors="ignore", inplace=True)

    merged_b = df_b.merge(df_a_renamed, on=merge_keys, how="inner")

    return pd.concat([merged_a, merged_b], ignore_index=True)




# ADD BOXSCORE DATASETS 


def enrich_boxscore_player_stats_with_summary(player_df: pd.DataFrame, game_id: Union[str, List[str]], timeout: int = 60) -> pd.DataFrame:
    """
    Enrich boxscore player stats with game context, refs, inactives, last meeting, etc.
    Uses BoxScoreSummaryV2 directly via dataset index.
    Supports single or multiple game_id values.
    """
    from nba_api_fetch import fetch_dataset
    from nba_api.stats.endpoints import BoxScoreSummaryV2

    def fetch_summary(dataset_index, gid):
        try:
            df = fetch_dataset(BoxScoreSummaryV2, dataset_index=dataset_index, game_id=gid, timeout=timeout)
            time.sleep(random.uniform(0.1, 0.5)) 
            return df
        except Exception as e:
            logger.warning(f"[EnrichPlayerStats] Failed to fetch dataset index {dataset_index} for game_id {gid}: {e}")
            return pd.DataFrame()

    # Handle list of game_ids (multi-game flow)
    if isinstance(game_id, list):
        enriched_dfs = []
        for gid in game_id:
            sub_df = player_df[player_df["standard_game_id"] == gid].copy()
            if sub_df.empty:
                continue
            enriched = enrich_boxscore_player_stats_with_summary(sub_df, gid, timeout)
            if not enriched.empty:
                enriched_dfs.append(enriched)
        return pd.concat(enriched_dfs, ignore_index=True) if enriched_dfs else player_df

    # === SINGLE GAME FLOW BELOW ===
    if "standard_game_id" not in player_df.columns:
        return player_df
    
    # Create synthetic standard_team_id for home/visitor rows
    if "standard_home_team_id" in player_df.columns and "standard_visitor_team_id" in player_df.columns:
        player_df = pd.concat([
            player_df.assign(standard_team_id=player_df["standard_home_team_id"]),
            player_df.assign(standard_team_id=player_df["standard_visitor_team_id"])
        ], ignore_index=True)

    def align_merge_keys(df1, df2, keys):
        # Force all merge keys to string
        for col in keys:
            if col in df1.columns:
                df1[col] = df1[col].astype(str)
            if col in df2.columns:
                df2[col] = df2[col].astype(str)

        # Extra: normalize all *_team_id columns and *_game_id columns in both dfs
        for df in [df1, df2]:
            for col in df.columns:
                if any(key in col.lower() for key in ["team_id", "game_id"]):
                    df[col] = df[col].astype(str)

        return df1, df2

    # Game Info
    gameinfo_df = fetch_summary(4, game_id)
    if not gameinfo_df.empty:
        gameinfo_df["standard_game_id"] = game_id
        gameinfo_df = gameinfo_df.rename(columns={
            "GAME_DATE": "standard_game_date",
            "GAME_TIME": "standard_game_time"
        })

        # Convert GAME_TIME to seconds
        def convert_game_time_to_seconds(time_str):
            try:
                if isinstance(time_str, str) and ":" in time_str:
                    h, m = map(int, time_str.split(":"))
                    return h * 60 + m
            except:
                pass
            return np.nan

        gameinfo_df["standard_game_time_seconds"] = gameinfo_df["standard_game_time"].apply(convert_game_time_to_seconds)

        # Bucket into time-of-day
        def bucket_game_time(seconds):
            if pd.isna(seconds):
                return "unknown"
            if seconds < 720:
                return "morning"
            elif seconds < 1080:
                return "afternoon"
            else:
                return "evening"

        gameinfo_df["standard_game_time_bucket"] = gameinfo_df["standard_game_time_seconds"].apply(bucket_game_time)

        # Parse date
        gameinfo_df["standard_game_date_dt"] = pd.to_datetime(gameinfo_df["standard_game_date"], errors="coerce")

        # Calendar-based features
        gameinfo_df["standard_game_dayofyear"] = gameinfo_df["standard_game_date_dt"].dt.dayofyear
        gameinfo_df["standard_game_date_dayofweek"] = gameinfo_df["standard_game_date_dt"].dt.day_name()
        gameinfo_df["standard_game_date_month"] = gameinfo_df["standard_game_date_dt"].dt.month_name()

        # Season bucket
        def bucket_game_day(day_of_year):
            if pd.isna(day_of_year):
                return "unknown"
            if 275 <= day_of_year < 305:
                return "pre_season"
            elif 305 <= day_of_year <= 365 or 1 <= day_of_year < 30:
                return "early_regular"
            elif 30 <= day_of_year < 60:
                return "mid_regular"
            elif 60 <= day_of_year < 110:
                return "late_regular"
            elif 110 <= day_of_year < 130:
                return "early_playoffs"
            elif 130 <= day_of_year < 180:
                return "late_playoffs"
            else:
                return "offseason"

        gameinfo_df["standard_game_day_bucket"] = gameinfo_df["standard_game_dayofyear"].apply(bucket_game_day)

        # Ensure dtype consistency for merge keys
        player_df, gameinfo_df = align_merge_keys(player_df, gameinfo_df, ["standard_game_id"])

        # Merge with player_df
        player_df = player_df.merge(
            gameinfo_df[[
                "standard_game_id", "standard_game_date", "standard_game_time", "standard_game_time_seconds",
                "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek",
                "standard_game_date_month", "ATTENDANCE"
            ]],
            on="standard_game_id", how="left"
        )
    else:
        logger.warning(f"[Enrich] No Game Info for game_id {game_id} — filling defaults.")
        player_df["standard_game_date"] = "unknown"
        player_df["standard_game_time"] = "unknown"
        player_df["standard_game_time_seconds"] = np.nan
        player_df["standard_game_time_bucket"] = "unknown"
        player_df["standard_game_day_bucket"] = "unknown"
        player_df["standard_game_date_dayofweek"] = "unknown"
        player_df["standard_game_date_month"] = "unknown"
        player_df["ATTENDANCE"] = 0

    # Officials
    officials_df = fetch_summary(2, game_id)
    if not officials_df.empty:
        officials_df["standard_game_id"] = game_id
        officials_df["OFFICIAL_NAME"] = officials_df["FIRST_NAME"].str.strip() + "_" + officials_df["LAST_NAME"].str.strip()
        officials_df["ref_rank"] = officials_df.groupby("standard_game_id").cumcount() + 1

        ref_names = officials_df.pivot(index="standard_game_id", columns="ref_rank", values="OFFICIAL_NAME").reset_index()
        ref_names.columns = ["standard_game_id"] + [f"ref_{i}_name" for i in range(1, ref_names.shape[1])]

        ref_ids = officials_df.pivot(index="standard_game_id", columns="ref_rank", values="OFFICIAL_ID").reset_index()
        ref_ids.columns = ["standard_game_id"] + [f"ref_{i}_id" for i in range(1, ref_ids.shape[1])]

        # Ensure dtype consistency for merge keys
        player_df, officials_df = align_merge_keys(player_df, officials_df, ["standard_game_id"])

        player_df = player_df.merge(ref_names, on="standard_game_id", how="left")
        player_df = player_df.merge(ref_ids, on="standard_game_id", how="left")
    else:
        logger.warning(f"[Enrich] No Officials data for game_id {game_id} — filling defaults.")
        for i in range(1, 4):  # NBA normally lists 3 refs
            player_df[f"ref_{i}_name"] = "unknown"
            player_df[f"ref_{i}_id"] = "unknown"

    # Linescore
    linescore_df = fetch_summary(5, game_id)
    if not linescore_df.empty:
        linescore_df = linescore_df.rename(columns={"GAME_ID": "standard_game_id", "TEAM_ID": "standard_team_id"})
        linescore_df = linescore_df[[
            "standard_game_id", "standard_team_id", "TEAM_ABBREVIATION", 
            "TEAM_CITY_NAME", "TEAM_NICKNAME", "PTS_QTR1", "PTS_QTR2", 
            "PTS_QTR3", "PTS_QTR4", "PTS_OT1", "PTS_OT2", "PTS_OT3", "PTS_OT4", 
            "PTS_OT5", "PTS_OT6"
        ]]

        # Ensure dtype consistency for merge keys
        player_df, linescore_df = align_merge_keys(player_df, linescore_df, ["standard_game_id", "standard_team_id"])

        player_df = player_df.merge(linescore_df, on=["standard_game_id", "standard_team_id"], how="left")
    else:
        logger.warning(f"[Enrich] No Linescore data for game_id {game_id} — filling defaults.")
        
        # Fill categorical/context columns with 'unknown'
        player_df["TEAM_ABBREVIATION"] = "unknown"
        player_df["TEAM_CITY_NAME"] = "unknown"
        player_df["TEAM_NICKNAME"] = "unknown"
        
        # Fill numeric box score columns with 0
        for col in ["PTS_QTR1", "PTS_QTR2", "PTS_QTR3", "PTS_QTR4", 
                    "PTS_OT1", "PTS_OT2", "PTS_OT3", "PTS_OT4", "PTS_OT5", "PTS_OT6"]:
            player_df[col] = 0

    # Inactive Players
    inactive_df = fetch_summary(3, game_id)
    if not inactive_df.empty:
        inactive_df["standard_game_id"] = game_id
        inactive_df = inactive_df.rename(columns={
            "PLAYER_ID": "inactive_context_ids",
            "TEAM_ID": "standard_team_id"
        })

        inactive_df["rank"] = inactive_df.groupby(["standard_game_id", "standard_team_id"]).cumcount()
        inactive_df = inactive_df[inactive_df["rank"] < 10].drop(columns=["rank"])

        # Safely convert to list of ints
        inactive_summary = (
            inactive_df.groupby(["standard_game_id", "standard_team_id"])["inactive_context_ids"]
            .agg(lambda x: [int(pid) for pid in x if pd.notnull(pid)])
            .reset_index()
        )
        inactive_summary["num_inactives"] = inactive_summary["inactive_context_ids"].apply(len)

        # Ensure dtype consistency for merge keys
        player_df, inactive_df = align_merge_keys(player_df, inactive_df, ["standard_game_id", "standard_team_id"])
        inactive_summary = align_merge_keys(inactive_summary, inactive_df, ["standard_game_id", "standard_team_id"])[0]

        player_df = player_df.merge(inactive_summary, on=["standard_game_id", "standard_team_id"], how="left")

        player_df["inactive_context_ids"] = player_df["inactive_context_ids"].apply(
            lambda x: x if isinstance(x, list) else []
        )
        player_df["num_inactives"] = player_df["num_inactives"].fillna(0).astype(int)

        # Final filter — remove self from their inactive list
        player_df["inactive_context_ids"] = player_df.apply(
            lambda row: [int(pid) for pid in row["inactive_context_ids"] if int(pid) != int(row["standard_player_id"])]
            if isinstance(row["inactive_context_ids"], list) and pd.notnull(row["standard_player_id"]) else [],
            axis=1
        )
    else:
        # No inactive data — add default columns so no KeyError later
        player_df["inactive_context_ids"] = player_df["inactive_context_ids"] = player_df.apply(lambda _: [], axis=1)
        player_df["num_inactives"] = 0

        logger.info("[Enrich] Added 'inactive_context_ids' and 'num_inactives' for player embedding context.")
    
    # Last Meeting
    lastmeeting_df = fetch_summary(6, game_id)
    if not lastmeeting_df.empty:
        lastmeeting_df = lastmeeting_df.rename(columns={
            "GAME_ID": "standard_game_id",
            "LAST_GAME_ID": "standard_last_game_id",
            "LAST_GAME_DATE_EST": "standard_last_game_date",
            "LAST_GAME_HOME_TEAM_CITY": "last_game_home_team_city",
            "LAST_GAME_VISITOR_TEAM_CITY": "last_game_visitor_team_city",
            "LAST_GAME_VISITOR_TEAM_CITY1": "last_game_vistior_team_abb",
            "LAST_GAME_HOME_TEAM_ABBREVIATION": "last_game_home_team_abb",
            "LAST_GAME_HOME_TEAM_NAME": "last_game_home_team_name",
            "LAST_GAME_VISITOR_TEAM_NAME": "last_game_visitor_team_name"
        })

        # Ensure dtype consistency for merge keys
        player_df, lastmeeting_df = align_merge_keys(player_df, lastmeeting_df, ["standard_game_id"])

        player_df = player_df.merge(
            lastmeeting_df[[
                "standard_game_id", "standard_last_game_id", "standard_last_game_date", 
                "LAST_GAME_HOME_TEAM_ID", "last_game_home_team_city", "last_game_home_team_name",
                "last_game_home_team_abb", "LAST_GAME_HOME_TEAM_POINTS",
                "LAST_GAME_VISITOR_TEAM_ID", "last_game_visitor_team_name", "last_game_visitor_team_city",
                "last_game_vistior_team_abb", "LAST_GAME_VISITOR_TEAM_POINTS"
            ]],
            on="standard_game_id", how="left"
        )
    else:
        logger.warning(f"[Enrich] No Last Meeting data for game_id {game_id} — filling defaults.")
        player_df["standard_last_game_id"] = "unknown"
        player_df["standard_last_game_date"] = "unknown"
        player_df["LAST_GAME_HOME_TEAM_ID"] = "unknown"
        player_df["last_game_home_team_city"] = "unknown"
        player_df["last_game_home_team_name"] = "unknown"
        player_df["last_game_home_team_abb"] = "unknown"
        player_df["LAST_GAME_HOME_TEAM_POINTS"] = 0
        player_df["LAST_GAME_VISITOR_TEAM_ID"] = "unknown"
        player_df["last_game_visitor_team_name"] = "unknown"
        player_df["last_game_visitor_team_city"] = "unknown"
        player_df["last_game_vistior_team_abb"] = "unknown"
        player_df["LAST_GAME_VISITOR_TEAM_POINTS"] = 0

    # Other Stats
    otherstats_df = fetch_summary(1, game_id)
    if not otherstats_df.empty:
        otherstats_df["standard_game_id"] = game_id
        otherstats_df.columns = otherstats_df.columns.str.lower()  # normalize everything to lowercase
        
        # Rename team_id after lowercase conversion
        if "team_id" in otherstats_df.columns:
            otherstats_df = otherstats_df.rename(columns={"team_id": "standard_team_id"})
        
        # Rename team-level columns to avoid collision with player-level (all lowercase now)
        rename_map = {
            "pts_paint": "pts_paint_team",
            "pts_2nd_chance": "pts_2nd_chance_team",
            "pts_fb": "pts_fb_team"
        }
        otherstats_df = otherstats_df.rename(columns=rename_map)

        # Safe merge with lowercase column names
        merge_cols = [
            "standard_game_id", "standard_team_id",
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team",
            "largest_lead", "lead_changes", "times_tied",
            "team_turnovers", "total_turnovers", "team_rebounds", "pts_off_to"
        ]
        merge_cols = [col for col in merge_cols if col in otherstats_df.columns]  # only keep available columns

        # Ensure dtype consistency for merge keys
        player_df, otherstats_df = align_merge_keys(player_df, otherstats_df, ["standard_game_id", "standard_team_id"])

        player_df = player_df.merge(
            otherstats_df[merge_cols],
            on=["standard_game_id", "standard_team_id"], how="left"
        )
    else:
        logger.warning(f"[Enrich] No Other Stats data for game_id {game_id} — filling defaults.")
        # Fill defaults for all expected columns
        player_df["pts_paint_team"] = 0
        player_df["pts_2nd_chance_team"] = 0
        player_df["pts_fb_team"] = 0
        player_df["largest_lead"] = 0
        player_df["lead_changes"] = 0
        player_df["times_tied"] = 0
        player_df["team_turnovers"] = 0
        player_df["total_turnovers"] = 0
        player_df["team_rebounds"] = 0
        player_df["pts_off_to"] = 0

    # Game Summary
    gamesummary_df = fetch_summary(0, game_id)
    if not gamesummary_df.empty:
        logger.debug(f"🧾 Game Summary columns: {gamesummary_df.columns.tolist()}")

        # Rename known columns if they exist
        gamesummary_df = gamesummary_df.rename(columns={
            "GAME_ID": "standard_game_id",
            "GAME_DATE_EST": "standard_game_date",
            "HOME_TEAM_ID": "standard_home_team_id",
            "VISITOR_TEAM_ID": "standard_visitor_team_id"
        })

        if "standard_game_id" not in gamesummary_df.columns:
            gamesummary_df["standard_game_id"] = game_id

        # Defensive subsetting
        desired_cols = [
            "standard_game_id", "GAME_SEQUENCE", "GAME_STATUS_ID", "GAME_STATUS_TEXT",
            "standard_home_team_id", "standard_visitor_team_id", "LIVE_PERIOD", 
            "NATL_TV_BROADCASTER_ABBREVIATION"
        ]
        available_cols = [c for c in desired_cols if c in gamesummary_df.columns]
        missing = [c for c in desired_cols if c not in gamesummary_df.columns]

        if missing:
            logger.warning(f"⚠️ Missing Game Summary columns: {missing}")
        logger.debug(f"📋 Subsetting to available columns: {available_cols}")

        # Ensure dtype consistency for merge keys
        player_df, gamesummary_df = align_merge_keys(player_df, gamesummary_df, ["standard_game_id", "standard_home_team_id", "standard_visitor_team_id"])

        try:
            gamesummary_df = gamesummary_df[available_cols]
            player_df = player_df.merge(gamesummary_df, on="standard_game_id", how="left")
            logger.info("[Enrich] Added BoxScoreSummaryV2 Game Summary data.")
        except Exception as e:
            logger.error(f"❌ Failed to merge Game Summary data: {e}")
            import traceback
            logger.error(traceback.format_exc())
    else:
        logger.warning(f"[Enrich] No Game Summary data for game_id {game_id} — filling defaults.")
        player_df["GAME_SEQUENCE"] = "unknown"
        player_df["GAME_STATUS_ID"] = "unknown"
        player_df["GAME_STATUS_TEXT"] = "unknown"
        player_df["standard_home_team_id"] = "unknown"
        player_df["standard_visitor_team_id"] = "unknown"
        player_df["LIVE_PERIOD"] = 0
        player_df["NATL_TV_BROADCASTER_ABBREVIATION"] = "unknown"

    # Season Series
    seasonseries_df = fetch_summary(7, game_id)
    if not seasonseries_df.empty:
        seasonseries_df = seasonseries_df.rename(columns={
            "GAME_ID": "standard_game_id",
            "HOME_TEAM_ID": "standard_home_team_id",
            "VISITOR_TEAM_ID": "standard_visitor_team_id",
            # "GAME_DATE_EST": "standard_game_date"
        })

        # Ensure dtype consistency for merge keys
        player_df, seasonseries_df = align_merge_keys(player_df, seasonseries_df, ["standard_game_id", "standard_home_team_id", "standard_visitor_team_id"])

        player_df = player_df.merge(
            seasonseries_df[[
                "standard_game_id", "HOME_TEAM_WINS", "HOME_TEAM_LOSSES", "SERIES_LEADER"
            ]],
            on="standard_game_id", how="left"
        )
    else:
        logger.warning(f"[Enrich] No Season Series data for game_id {game_id} — filling defaults.")
        player_df["HOME_TEAM_WINS"] = 0
        player_df["HOME_TEAM_LOSSES"] = 0
        player_df["SERIES_LEADER"] = "unknown"

    if "standard_game_id" in player_df.columns:
        player_df["standard_season"] = player_df["standard_game_id"].map(infer_season_from_game_id)
        player_df["standard_season"] = player_df["standard_season"].apply(
            lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x) if x is not None else None
        )
        sample = player_df["standard_season"].dropna().iloc[0]
        logger.info(f"✅ Sample standard_season value: {sample} ({type(sample)})")
        missing = player_df["standard_season"].isna().sum()
        if missing > 0:
            logger.warning(f"⚠️ {missing} game_id(s) could not be mapped to a season.")

    # === Define enrichment numeric columns explicitly
    enrichment_numeric_cols = [
        "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
        "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4", "pts_ot5", "pts_ot6",
        "num_inactives",
        "last_game_home_team_points", "last_game_visitor_team_points",
        "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead",
        "lead_changes", "times_tied", "team_turnovers", "total_turnovers", 
        "team_rebounds", "pts_off_to", "home_team_wins", "home_team_losses"
    ]

    # === Add flag based on enrichment-only numeric columns
    def check_no_enrichment(row):
        values = [row.get(col, 0) for col in enrichment_numeric_cols if col in row]
        all_zero_or_nan = all(pd.isna(v) or v == 0 for v in values)
        return 1 if all_zero_or_nan else 0

    player_df["no_enrichment_flag"] = player_df.apply(check_no_enrichment, axis=1)

    # DEBUG logging to verify flag assignment
    logger.debug(f"[Enrich] no_enrichment_flag value counts: {player_df['no_enrichment_flag'].value_counts().to_dict()}")

    player_df = player_df.loc[:, ~player_df.columns.duplicated()]
    logger.info("Enrichment done.")
    return player_df


def enrich_boxscore_team_stats_with_summary(team_df: pd.DataFrame, game_id: str, timeout: int = 60) -> pd.DataFrame:
    """
    Enrich boxscore team stats with contextual summary data: game info, officials, linescore,
    inactive players (with one-hot), other stats, last meeting, and season series.
    """
    from nba_api_fetch import fetch_dataset
    from nba_api.stats.endpoints import BoxScoreSummaryV2

    if "standard_game_id" not in team_df.columns:
        return team_df

    def fetch_summary(dataset_index):
        try:
            df = fetch_dataset(BoxScoreSummaryV2, dataset_index=dataset_index, game_id=game_id, timeout=timeout)
            time.sleep(random.uniform(0.1, 0.5)) 
            return df
        except Exception as e:
            logger.warning(f"[EnrichPlayerStats] Failed to fetch dataset index {dataset_index}: {e}")
            return pd.DataFrame()
        
    # Game Info
    gameinfo_df = fetch_summary(4, game_id)
    if not gameinfo_df.empty:
        gameinfo_df["standard_game_id"] = game_id
        gameinfo_df = gameinfo_df.rename(columns={"GAME_DATE": "standard_game_date", "GAME_TIME": "standard_game_time"})

        # Convert GAME_TIME (e.g., '2:01') to seconds
        def convert_game_time_to_seconds(time_str):
            try:
                if isinstance(time_str, str) and ":" in time_str:
                    h, m = map(int, time_str.split(":"))
                    return h * 60 + m
            except:
                pass
            return np.nan

        gameinfo_df["standard_game_time_seconds"] = gameinfo_df["standard_game_time"].apply(convert_game_time_to_seconds)

        # Optional: Bucket into time-of-day (categorical)
        def bucket_game_time(seconds):
            if pd.isna(seconds):
                return "unknown"
            if seconds < 720:
                return "morning"
            elif seconds < 1080:
                return "afternoon"
            else:
                return "evening"

        gameinfo_df["standard_game_time_bucket"] = gameinfo_df["standard_game_time_seconds"].apply(bucket_game_time)

        # Merge with enriched columns
        team_df = team_df.merge(
            gameinfo_df[[
                "standard_game_id", "standard_game_date", "standard_game_time", "standard_game_time_seconds",
                "standard_game_time_bucket", "ATTENDANCE"
            ]],
            on="standard_game_id", how="left"
        )

    # Officials
    officials_df = fetch_summary(2)
    if not officials_df.empty:
        officials_df["standard_game_id"] = game_id
        officials_df["OFFICIAL_NAME"] = officials_df["FIRST_NAME"].str.strip() + "_" + officials_df["LAST_NAME"].str.strip()
        officials_df["ref_rank"] = officials_df.groupby("standard_game_id").cumcount() + 1

        # Ref Names
        ref_names = officials_df.pivot(index="standard_game_id", columns="ref_rank", values="OFFICIAL_NAME").reset_index()
        ref_names.columns = ["standard_game_id", "ref_1_name", "ref_2_name", "ref_3_name"]

        # Ref IDs
        ref_ids = officials_df.pivot(index="standard_game_id", columns="ref_rank", values="OFFICIAL_ID").reset_index()
        ref_ids.columns = ["standard_game_id", "ref_1_id", "ref_2_id", "ref_3_id"]

        team_df = team_df.merge(ref_names, on="standard_game_id", how="left")
        team_df = team_df.merge(ref_ids, on="standard_game_id", how="left")

    # Linescore
    linescore_df = fetch_summary(5)
    if not linescore_df.empty:
        linescore_df = linescore_df.rename(columns={"GAME_ID": "standard_game_id", "TEAM_ID": "standard_team_id"})
        linescore_df = linescore_df[[
            "standard_game_id", "standard_team_id", "TEAM_ABBREVIATION", 
            "TEAM_CITY_NAME", "TEAM_NICKNAME", "PTS_QTR1", "PTS_QTR2", 
            "PTS_QTR3", "PTS_QTR4", "PTS_OT1", "PTS_OT2", "PTS_OT3", "PTS_OT4", 
            "PTS_OT5", "PTS_OT6"
        ]]
        team_df = team_df.merge(linescore_df, on=["standard_game_id", "standard_team_id"], how="left")

    # Inactive Players
    inactive_df = fetch_summary(3)
    if not inactive_df.empty:
        inactive_df["standard_game_id"] = game_id
        inactive_df = inactive_df.rename(columns={
            "PLAYER_ID": "inactive_context_ids",
            "TEAM_ID": "standard_team_id"
        })

        # Sort and limit to top 10 inactives per team
        inactive_df["rank"] = inactive_df.groupby(["standard_game_id", "standard_team_id"]).cumcount()
        inactive_df = inactive_df[inactive_df["rank"] < 10].drop(columns=["rank"])

        # Group and cast IDs to int safely
        inactive_summary = (
            inactive_df.groupby(["standard_game_id", "standard_team_id"])["inactive_context_ids"]
            .agg(lambda x: [int(pid) for pid in x if pd.notnull(pid)])
            .reset_index()
        )
        inactive_summary["num_inactives"] = inactive_summary["inactive_context_ids"].apply(len)

        # Merge enriched data into team_df
        team_df = team_df.merge(inactive_summary, on=["standard_game_id", "standard_team_id"], how="left")

        # Ensure safe lists + numeric count
        team_df["inactive_context_ids"] = team_df["inactive_context_ids"].apply(
            lambda x: x if isinstance(x, list) else []
        )
        team_df["num_inactives"] = team_df["num_inactives"].fillna(0).astype(int)

        logger.info(f"[Enrich] Added 'inactive_context_ids' and 'num_inactives' to team_df")

    # Last Meeting
    lastmeeting_df = fetch_summary(6)
    if not lastmeeting_df.empty:
        lastmeeting_df = lastmeeting_df.rename(columns={"GAME_ID": "standard_game_id", "LAST_GAME_ID": "standard_last_game_id",
                                                        "LAST_GAME_DATE_EST": "standard_last_game_date",
                                                        "LAST_GAME_VISITOR_TEAM_CITY1": "last_game_vistior_team_abb",
                                                        "LAST_GAME_HOME_TEAM_ABBREVIATION": "last_game_home_team_abb"})
        team_df = team_df.merge(
            lastmeeting_df[[
                "standard_game_id", "standard_last_game_id", "standard_last_game_date", 
                "LAST_GAME_HOME_TEAM_ID", "LAST_GAME_HOME_TEAM_CITY", "LAST_GAME_HOME_TEAM_NAME", 
                "last_game_home_team_abb", "LAST_GAME_HOME_TEAM_POINTS",
                "LAST_GAME_VISITOR_TEAM_ID", "LAST_GAME_VISITOR_TEAM_NAME", "LAST_GAME_VISITOR_TEAM_CITY",
                "last_game_vistior_team_abb", "LAST_GAME_VISITOR_TEAM_POINTS"
            ]],
            on="standard_game_id", how="left"
        )

    # Other Stats
    otherstats_df = fetch_summary(1, game_id)
    if not otherstats_df.empty:
        otherstats_df["standard_game_id"] = game_id
        otherstats_df = otherstats_df.rename(columns={"TEAM_ID": "standard_team_id"})

        # Rename team-level columns to avoid collision with player-level
        otherstats_df = otherstats_df.rename(columns={
            "PTS_PAINT": "pts_paint_team",
            "PTS_2ND_CHANCE": "pts_2nd_chance_team",
            "PTS_FB": "pts_fb_team"
        })

        player_df = player_df.merge(
            otherstats_df[[
                "standard_game_id", "standard_team_id", "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team",
                "LARGEST_LEAD", "LEAD_CHANGES", "TIMES_TIED", "TEAM_TURNOVERS", "TOTAL_TURNOVERS",
                "TEAM_REBOUNDS", "PTS_OFF_TO"
            ]],
            on=["standard_game_id", "standard_team_id"], how="left"
        ) # .drop(columns=["standard_game_id", "standard_team_id"])

    # Game Summary
    gamesummary_df = fetch_summary(0, game_id)
    if not gamesummary_df.empty:
        gamesummary_df = gamesummary_df.rename(columns={
            "GAME_ID": "standard_game_id",
            "GAME_DATE_EST": "standard_game_date",
            "HOME_TEAM_ID": "standard_home_team_id",
            "VISITOR_TEAM_ID": "standard_visitor_team_id"
        })

        gamesummary_df = gamesummary_df[[
            "standard_game_id", "GAME_SEQUENCE", "GAME_STATUS_ID", "GAME_STATUS_TEXT",
            "standard_home_team_id", "standard_visitor_team_id", "LIVE_PERIOD", 
            "NATL_TV_BROADCASTER_ABBREVIATION"
        ]]

        team_df = team_df.merge(gamesummary_df, on="standard_game_id", how="left")
        logger.info("[Enrich] Added BoxScoreSummaryV2 Game Summary data.")

    # Season Series (optional: playoff only)
    seasonseries_df = fetch_summary(7)
    if not seasonseries_df.empty:
        seasonseries_df = seasonseries_df.rename(columns={
            "GAME_ID": "standard_game_id",
            "HOME_TEAM_ID": "standard_home_team_id",
            "VISITOR_TEAM_ID": "standard_visitor_team_id",
            "GAME_DATE_EST": "standard_game_date"
        })
        team_df = team_df.merge(
            seasonseries_df[[
                "standard_game_id", "standard_home_team_id", "standard_visitor_team_id", "standard_game_date",
                "HOME_TEAM_WINS", "HOME_TEAM_LOSSES", "SERIES_LEADER"
            ]],
            on="standard_game_id", how="left"
        )
    
    if "standard_game_id" in team_df.columns:
        team_df["standard_season"] = team_df["standard_game_id"].map(infer_season_from_game_id)

        # 🧹 Fix if accidentally assigned list-form
        team_df["standard_season"] = team_df["standard_season"].apply(
            lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x) if x is not None else None
        )
        sample = team_df["standard_season"].dropna().iloc[0]
        logger.info(f"✅ Sample standard_season value: {sample} ({type(sample)})")

        missing = team_df["standard_season"].isna().sum()
        if missing > 0:
            logger.warning(f"⚠️ {missing} game_id(s) could not be mapped to a season.")
 
    # Final Cleanup
    team_df = team_df.loc[:, ~team_df.columns.duplicated()]
    return team_df


def infer_season_from_game_id(game_id: str) -> str:
    """
    Infers the NBA season in 'YYYY-YY' format from a GAME_ID.
    Example: '0022300001' => '2023-24'
    """
    if not isinstance(game_id, str) or len(game_id) < 5:
        return None
    start_year = 2000 + int(game_id[3:5])  # e.g., '23' => 2023
    end_year_short = (start_year + 1) % 100
    return f"{start_year}-{end_year_short:02d}"


def enrich_with_coach_info_for_team(df: pd.DataFrame, team_id: int, season: str, timeout: int = 60) -> pd.DataFrame:
    """
    Enrich the dataset with head coach info for a single team and season.
    Adds default fallback if coach is not found.
    """
    from nba_api_fetch import fetch_dataset
    from nba_api.stats.endpoints import CommonTeamRoster

    logger.info("✅ Starting Coach Enrichment")

    try:
        coach_df = fetch_dataset(CommonTeamRoster, dataset_index=1, team_id=team_id, season=season, timeout=timeout)
        time.sleep(random.uniform(0.1, 0.5)) 
    except Exception as e:
        logger.warning(f"[CoachEnrich] Failed to fetch for team {team_id}, season {season}: {e}")
        # Inject fallback values
        df["standard_coach_id"] = -1
        df["standard_coach_name"] = "Unknown_Coach"
        return df

    if not coach_df.empty:
        coach_df = coach_df.rename(columns={
            "TEAM_ID": "standard_team_id",
            "SEASON": "standard_season",
            "COACH_ID": "standard_coach_id",
            "COACH_NAME": "standard_coach_name"
        })

        coach_df["standard_season"] = coach_df["standard_season"].apply(
            lambda s: f"{int(s)}-{str(int(s) + 1)[-2:]}" if pd.notnull(s) else None
        )

        head_coach_df = coach_df[coach_df["COACH_TYPE"].str.lower() == "head coach"]

        if not head_coach_df.empty and all(col in head_coach_df.columns for col in ["standard_coach_id", "standard_coach_name"]):
            df = df.merge(
                head_coach_df[["standard_team_id", "standard_season", "standard_coach_id", "standard_coach_name"]],
                on=["standard_team_id", "standard_season"],
                how="left"
            )
        else:
            logger.warning(f"⚠️ No head coach rows found for team {team_id}, season {season}. Filling with fallback values.")
            df["standard_coach_id"] = -1
            df["standard_coach_name"] = "Unknown_Coach"
    else:
        logger.warning(f"⚠️ Coach DataFrame is empty for team {team_id}, season {season}. Filling with fallback values.")
        df["standard_coach_id"] = -1
        df["standard_coach_name"] = "Unknown_Coach"

    logger.debug(f"[CoachEnrich] Merging coach info for team {team_id}, season {season}")
    logger.debug(f"[CoachEnrich] Enriched columns preview:\n{df[['standard_team_id', 'standard_season', 'standard_coach_id', 'standard_coach_name']].head()}")

    logger.info("✅ Finished Coach Enrichment")
    return df


def infer_game_type_from_id(game_id: str) -> str:
    """
    Infers NBA game type based on the prefix of the game ID.

    Args:
        game_id (str): The standard game ID (e.g., '0022401195')

    Returns:
        str: One of 'regular_season', 'playoffs', 'preseason', 'play_in', or 'unknown'
    """
    if not isinstance(game_id, str) or len(game_id) < 3:
        return "unknown"

    prefix = game_id[:3]
    return {
        "001": "pre_season",
        "002": "regular_season",
        "004": "post_season",
        "005": "play_in",
        "006": "in_season"
    }.get(prefix, "unknown")


TEAMS = {
    "ATL": {"team_id": 1610612737, "city": "Atlanta", "name": "Hawks", "abb": "ATL"},
    "BOS": {"team_id": 1610612738, "city": "Boston", "name": "Celtics", "abb": "BOS"},
    "CLE": {"team_id": 1610612739, "city": "Cleveland", "name": "Cavaliers", "abb": "CLE"},
    "NOP": {"team_id": 1610612740, "city": "New Orleans", "name": "Pelicans", "abb": "NOP"},
    "CHI": {"team_id": 1610612741, "city": "Chicago", "name": "Bulls", "abb": "CHI"},
    "DAL": {"team_id": 1610612742, "city": "Dallas", "name": "Mavericks", "abb": "DAL"},
    "DEN": {"team_id": 1610612743, "city": "Denver", "name": "Nuggets", "abb": "DEN"},
    "GSW": {"team_id": 1610612744, "city": "Golden State", "name": "Warriors", "abb": "GSW"},
    "HOU": {"team_id": 1610612745, "city": "Houston", "name": "Rockets", "abb": "HOU"},
    "LAC": {"team_id": 1610612746, "city": "LA", "name": "Clippers", "abb": "LAC"},
    "LAL": {"team_id": 1610612747, "city": "Los Angeles", "name": "Lakers", "abb": "LAL"},
    "MIA": {"team_id": 1610612748, "city": "Miami", "name": "Heat", "abb": "MIA"},
    "MIL": {"team_id": 1610612749, "city": "Milwaukee", "name": "Bucks", "abb": "MIL"},
    "MIN": {"team_id": 1610612750, "city": "Minnesota", "name": "Timberwolves", "abb": "MIN"},
    "BKN": {"team_id": 1610612751, "city": "Brooklyn", "name": "Nets", "abb": "BKN"},
    "NYK": {"team_id": 1610612752, "city": "New York", "name": "Knicks", "abb": "NYK"},
    "ORL": {"team_id": 1610612753, "city": "Orlando", "name": "Magic", "abb": "ORL"},
    "IND": {"team_id": 1610612754, "city": "Indiana", "name": "Pacers", "abb": "IND"},
    "PHI": {"team_id": 1610612755, "city": "Philadelphia", "name": "76ers", "abb": "PHI"},
    "PHX": {"team_id": 1610612756, "city": "Phoenix", "name": "Suns", "abb": "PHX"},
    "POR": {"team_id": 1610612757, "city": "Portland", "name": "Trail Blazers", "abb": "POR"},
    "SAC": {"team_id": 1610612758, "city": "Sacramento", "name": "Kings", "abb": "SAC"},
    "SAS": {"team_id": 1610612759, "city": "San Antonio", "name": "Spurs", "abb": "SAS"},
    "OKC": {"team_id": 1610612760, "city": "Oklahoma City", "name": "Thunder", "abb": "OKC"},
    "TOR": {"team_id": 1610612761, "city": "Toronto", "name": "Raptors", "abb": "TOR"},
    "UTA": {"team_id": 1610612762, "city": "Utah", "name": "Jazz", "abb": "UTA"},
    "MEM": {"team_id": 1610612763, "city": "Memphis", "name": "Grizzlies", "abb": "MEM"},
    "WAS": {"team_id": 1610612764, "city": "Washington", "name": "Wizards", "abb": "WAS"},
    "DET": {"team_id": 1610612765, "city": "Detroit", "name": "Pistons", "abb": "DET"},
    "CHA": {"team_id": 1610612766, "city": "Charlotte", "name": "Hornets", "abb": "CHA"}
}


COACHES_BY_TEAM = {
    "ATL": "Quin Snyder",
    "BOS": "Joe Mazzulla",
    "BKN": "Jordi Fernández",
    "CHA": "Charles Lee",
    "CHI": "Billy Donovan",
    "CLE": "Kenny Atkinson",
    "DAL": "Jason Kidd",
    "DEN": "David Adelman",
    "DET": "J.B. Bickerstaff",
    "GSW": "Steve Kerr",
    "HOU": "Ime Udoka",
    "IND": "Rick Carlisle",
    "LAC": "Tyronn Lue",
    "LAL": "JJ Redick",
    "MEM": "Tuomas Iisalo",
    "MIA": "Erik Spoelstra",
    "MIL": "Doc Rivers",
    "MIN": "Chris Finch",
    "NOP": "Willie Green",
    "NYK": "Tom Thibodeau",
    "OKC": "Mark Daigneault",
    "ORL": "Jamahl Mosley",
    "PHI": "Nick Nurse",
    "PHX": "Mike Budenholzer", # "Jordan Ott", # "Mike Budenholzer" # was fired for missing playoffs. Maybe use. Ott is new head coach
    "POR": "Chauncey Billups",
    "SAC": "Doug Christie",
    "SAS": "Mitch Johnson",
    "TOR": "Darko Rajaković",
    "UTA": "Will Hardy",
    "WAS": "Brian Keefe",
}

COACH_IDS_BY_NAME = {
    "Quin Snyder": 202439,
    "Joe Mazzulla": 1628210,
    "Kenny Atkinson": 201690,
    "Willie Green": 1628228,
    "Billy Donovan": 1627310,
    "Jason Kidd": 203456,
    "David Adelman": 203600,
    "Steve Kerr": 204005,
    "Ime Udoka": 203152,
    "Tyronn Lue": 202978,
    "JJ Redick": 200755,
    "Tom Thibodeau": 169420,
    "Erik Spoelstra": 1787,
    "Doc Rivers": 1941,
    "Chris Finch": 202896,
    "Jordi Fernández": 203759,
    "Jamahl Mosley": 202427,
    "Rick Carlisle": 1320,
    "Nick Nurse": 203606,
    "Mike Budenholzer": 1627877,
    "Chauncey Billups": 1497,
    "Doug Christie": 57,
    "Mitch Johnson": 1628188,
    "Mark Daigneault": 1627327,
    "Darko Rajaković": 204011,
    "Will Hardy": 1628181,
    "Tuomas Iisalo": 1642453,
    "Brian Keefe": 201449,
    "J.B. Bickerstaff": 2794,
    "Charles Lee": 204225,
}

def enrich_with_coach_info_for_team2(df: pd.DataFrame, team_id: int, season: str, timeout: int = 60) -> pd.DataFrame:
    """
    Enrich the dataset with coach info using a fallback static mapping.
    """
    logger.info("Enriching with Coach info for team")
    TEAM_ID_TO_ABBREVIATION = {
        team_info["team_id"]: abbr for abbr, team_info in TEAMS.items()
    }

    team_abbr = TEAM_ID_TO_ABBREVIATION.get(team_id)
    coach_name = COACHES_BY_TEAM.get(team_abbr)
    coach_id = COACH_IDS_BY_NAME.get(coach_name, -1)

    df["standard_coach_name"] = coach_name or "Unknown_Coach"
    df["standard_coach_id"] = coach_id

    return df