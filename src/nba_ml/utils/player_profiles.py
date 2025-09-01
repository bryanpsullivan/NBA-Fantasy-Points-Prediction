import logging
import json
import torch
import os 
import pandas as pd
from collections import defaultdict
from datetime import datetime
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# Initialize logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)




# Global profile dictionaries
player_profiles = defaultdict(dict)
team_profiles = defaultdict(dict)

# Track which profiles were modified
modified_profiles = {
    "players": set(),
    "teams": set()
}

# ----------------------------
# Profile Initialization
# ----------------------------
def initialize_profiles(profile_type, profile_id):
    profile_store = player_profiles if profile_type == "player" else team_profiles
    profile = profile_store.get(profile_id, {})
    if not profile:
        profile = {
            "created_at": datetime.utcnow().isoformat(),
            "history": {},
            "monitoring": {},
            "raw_stats": {},
            "predictions": {},
            "metrics": {}
        }
        profile_store[profile_id] = profile
    return profile


# ----------------------------
# Profile Update after Training
# ----------------------------
def update_profile_after_training(profile_id, profile_type, profile_section, actuals, predictions, raw_stats=None):
    profile = initialize_profiles(profile_type, profile_id)
    section_hierarchy = profile_section.split(".")
    section = profile
    for level in section_hierarchy:
        if level not in section:
            section[level] = {}
        section = section[level]

    section.setdefault("Actual_Target", []).extend(actuals)
    section.setdefault("Predicted_Target", []).extend(predictions)

    if raw_stats:
        section.setdefault("Raw_Stats", []).extend(raw_stats)

    mark_profile_modified(profile_type, profile_id)


# ----------------------------
# Save Profiles
# ----------------------------
def save_profiles(profile_store, json_path=None, parquet_path=None, write_json=False):
    # Determine profile type from the store
    if profile_store is player_profiles:
        profile_type = "players"
    elif profile_store is team_profiles:
        profile_type = "teams"
    else:
        logger.error("Unrecognized profile_store passed to save_profiles.")
        return

    modified_ids = modified_profiles[profile_type]
    if not modified_ids:
        return

    # Prepare data for saving
    save_data = []
    for profile_id in modified_ids:
        profile = profile_store[profile_id]
        flat = {"profile_id": profile_id, **flatten_dict(profile)}
        save_data.append(flat)

    df = pd.DataFrame(save_data)
    df.replace({np.nan: None}, inplace=True)

    if parquet_path:
        pq.write_table(pa.Table.from_pandas(df), parquet_path)

    if write_json and json_path:
        with open(json_path, "w") as f:
            json.dump(profile_store, f, indent=2, default=str)

    # Clear modified flags
    modified_profiles[profile_type].clear()


# ----------------------------
# Load Profiles
# ----------------------------
def load_profiles(json_path=None, parquet_path=None, profile_type="player"):
    if parquet_path and os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        for _, row in df.iterrows():
            profile_id = row["profile_id"]
            profile = unflatten_dict(row.drop("profile_id").to_dict())
            if profile_type == "player":
                player_profiles[profile_id] = profile
            else:
                team_profiles[profile_id] = profile

    elif json_path and os.path.exists(json_path):
        with open(json_path, "r") as f:
            profiles = json.load(f)
        if profile_type == "player":
            player_profiles.update(profiles)
        else:
            team_profiles.update(profiles)


# ----------------------------
# Log Individual Prediction
# ----------------------------
def record_prediction(profile_id, profile_type, profile_section, prediction, actual, metadata=None):
    profile = initialize_profiles(profile_type, profile_id)
    section_hierarchy = profile_section.split(".")
    section = profile
    for level in section_hierarchy:
        if level not in section:
            section[level] = {}
        section = section[level]

    section.setdefault("Predicted_Target", []).append(prediction)
    section.setdefault("Actual_Target", []).append(actual)
    if metadata:
        section.setdefault("Metadata", []).append(metadata)

    mark_profile_modified(profile_type, profile_id)


# ----------------------------
# Utility Helpers
# ----------------------------
def mark_profile_modified(profile_type, profile_id):
    if profile_type == "player":
        modified_profiles["players"].add(profile_id)
    else:
        modified_profiles["teams"].add(profile_id)


def flatten_dict(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(d, sep='.'):
    result_dict = {}
    for k, v in d.items():
        keys = k.split(sep)
        d_ref = result_dict
        for part in keys[:-1]:
            d_ref = d_ref.setdefault(part, {})
        d_ref[keys[-1]] = v
    return result_dict


def get_profile_key_and_id_column(df, dataset_config):
    """
    Determines whether the dataset is player-based or team-based and returns the key type and the profile ID column name.
    Returns:
        profile_key (str): one of 'player', 'team', 'group'
        profile_id_column (str): the actual column name in the DataFrame
    """
    standard_id_prefixes = [
        "standard_player_id", "standard_team_id", "standard_group_id",
        "standard_off_player_id", "standard_def_player_id"
    ]

    categorical_features = dataset_config.get("categorical_features", [])
    column_mappings = dataset_config.get("column_mappings", {})

    for feature in categorical_features:
        if feature in standard_id_prefixes:
            if feature in df.columns:
                if "player" in feature:
                    return "player", feature
                elif "team" in feature:
                    return "team", feature
                elif "group" in feature:
                    return "group", feature

    # Fallback using column mappings if not found directly in df
    for standard_id in standard_id_prefixes:
        if standard_id in column_mappings:
            for col in column_mappings[standard_id]:
                if col in df.columns:
                    if "player" in standard_id:
                        return "player", col
                    elif "team" in standard_id:
                        return "team", col
                    elif "group" in standard_id:
                        return "group", col

    return None, None


def update_profile_section(
    profile_data,
    profile_section_path,
    actual=None,
    predicted=None,
    raw_stats=None
):
    """
    Updates the profile section within a player's or team's profile.

    Args:
        profile_data (dict): The profile dictionary to update.
        profile_section_path (str): Dot-separated path like 'fantasy.points' or 'team_stats.boxscore'.
        actual (float): The actual target value.
        predicted (float): The predicted target value.
        raw_stats (list of dict): List of raw feature rows associated with this prediction.
    """
    if not profile_section_path:
        profile_section_path = "general"

    section_hierarchy = profile_section_path.split(".")
    section = profile_data

    # Navigate or create section path
    for key in section_hierarchy:
        if key not in section:
            section[key] = {}
        section = section[key]

    # Append or initialize Actual/Predicted
    if actual is not None:
        section.setdefault("Actual_Target", []).append(actual)
    if predicted is not None:
        section.setdefault("Predicted_Target", []).append(predicted)

    # Append raw stats (if any)
    if raw_stats:
        section.setdefault("Raw_Stats", []).extend(raw_stats)



def save_model(model, model_name, save_dir="saved_models", metadata=None):
    """
    Save a trained PyTorch model to disk with optional metadata.

    Args:
        model: The trained PyTorch model to save.
        model_name (str): Name of the model.
        save_dir (str): Directory to save the model files.
        metadata (dict): Additional metadata to save with the model.
    """
    save_dir = os.path.normpath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    # Use .pt extension for PyTorch models.
    save_path = os.path.join(save_dir, f"{model_name}.pt")
    
    # Save the model's state_dict (recommended) or the whole model if preferred.
    torch.save(model.state_dict(), save_path)
    print(f"Model saved: {save_path}")

    # Save metadata if provided.
    if metadata:
        metadata_path = os.path.join(save_dir, f"{model_name}_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)
        print(f"Metadata saved: {metadata_path}")


def load_model(model_instance, model_name, save_dir="saved_models", load_metadata=False):
    """
    Load a saved PyTorch model state_dict from disk into the provided model instance,
    with optional metadata.

    Args:
        model_instance: The model architecture instance into which the state_dict is loaded.
        model_name (str): Name of the model.
        save_dir (str): Directory containing saved models.
        load_metadata (bool): Whether to load associated metadata (if available).

    Returns:
        model_instance: The model with loaded parameters.
        metadata (dict, optional): The loaded metadata if requested.
    """
    # Normalize paths
    save_dir = os.path.normpath(save_dir)
    save_path = os.path.join(save_dir, f"{model_name}.pt")

    if not os.path.exists(save_path):
        raise FileNotFoundError(f"Model not found: {save_path}")

    # Load the state_dict and update the model instance.
    state_dict = torch.load(save_path, map_location=torch.device('cpu'))
    model_instance.load_state_dict(state_dict)
    print(f"Model loaded: {save_path}")

    # Load metadata if requested
    if load_metadata:
        metadata_path = os.path.join(save_dir, f"{model_name}_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            print(f"Metadata loaded: {metadata_path}")
            return model_instance, metadata
        else:
            print("No metadata found for this model.")
            return model_instance, None

    return model_instance

