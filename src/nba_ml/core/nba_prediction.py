import os
import json
import torch
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

# ============================================================================
# 1. GAME DESCRIPTOR TEMPLATE (All possible context features you can use)
# ============================================================================

def create_game_descriptor_template():
    """
    Complete template showing ALL context features your model can use for predictions.
    You only need to provide the ones relevant to your specific game scenario.
    """
    return {
        # === CORE IDENTIFIERS (Always needed) ===
        "standard_player_id": [1628369],  # Player(s) you want predictions for
        "standard_team_id": [1610612738],  # Player's team ID
        "standard_season": ["2024-25"],    # Current season
        
        # === GAME CONTEXT ===
        "standard_game_id": ["0042400215"],           # Specific game (optional)
        "standard_game_type": ["post_season"],        # "regular_season" or "post_season" 
        "is_home_game": [1],                          # 1=home, 0=away
        "standard_vs_team_id": [1610612752],          # Opponent team ID
        "standard_home_team_id": [1610612738],        # Home team ID
        "standard_visitor_team_id": [1610612752],     # Away team ID
        
        # === PLAYER CHARACTERISTICS ===
        "standard_player_position": ["F-G"],          # Player position
        "standard_age": [27.0],                       # Player age
        "height": [80],                               # Height in inches
        "weight": [210],                              # Weight in lbs
        "standard_college": ["California"],           # College
        "standard_country": ["USA"],                  # Country
        
        # === GAME TIMING & CONTEXT ===
        "standard_game_date_dayofweek": ["Wednesday"], # Day of week
        "standard_game_date_month": ["May"],           # Month
        "standard_game_time_bucket": ["evening"],      # Time of day
        "standard_game_day_bucket": ["late_playoffs"], # Playoff stage
        
        # === REST & PERFORMANCE CONTEXT ===
        "standard_general_splits_daysrest": ["1 Days Rest"],     # Rest days
        "standard_general_splits_startingposition": ["Starters"], # Starter/bench
        "standard_general_splits_location": ["Home"],             # Home/Away
        "standard_general_splits_month": ["March"],               # Performance by month
        "standard_general_splits_prepostallstar": ["Post All-Star"], # Season phase
        
        # === OFFICIALS & BROADCAST ===
        "ref_1_id": [1155],                           # Referee IDs
        "ref_2_id": [1830], 
        "ref_3_id": [202049],
        "natl_tv_broadcaster_abbreviation": ["TNT/truTV/Max"], # TV coverage
        
        # === OPPONENT CONTEXT ===
        "standard_vs_player_id": [1628973, 1628384, 1628404, 1628969, 1626157], # Key opponents
        "standard_def_player_id": [1628973, 1628384, 1628404, 1628969, 1626157], # Defenders
        
        # === COACHING & TEAM CONTEXT ===
        "standard_coach_id": [1628210],               # Coach ID
        "series_leader": ["New York"],                # Playoff series context
        
        # === GAME HISTORY ===
        "standard_last_game_id": ["0042400214"],      # Previous game
        "last_game_home_team_id": [1610612752],       # Previous game context
        "last_game_visitor_team_id": [1610612738],
        
        # === SPECIAL CONTEXTS ===
        "inactive_context_ids": [],                   # Special inactive contexts
    }

# ============================================================================
# 2. MODEL LOADING & CONFIG VALIDATION
# ============================================================================

class ModelRegistry:
    """Registry to track all trained models and their configurations"""
    _models = {}
    
    @classmethod
    def register_model(cls, model_key: str, model_dir: str):
        """Register a trained model"""
        cls._models[model_key] = {
            "model_dir": model_dir,
            "model_path": os.path.join(model_dir, "model.pt"),
            "meta_path": os.path.join(model_dir, "meta.json"),
            "context_config_path": os.path.join(model_dir, "context_config.json"),
            "feature_config_path": os.path.join(model_dir, "feature_config.json"),
            "branch_config_path": os.path.join(model_dir, "branch_configs.json"),
        }
        logger.info(f"✅ Registered model: {model_key} from {model_dir}")
    
    @classmethod
    def auto_discover_models(cls, base_dir: str = "model_outputs"):
        """Auto-discover all models from training output directory"""
        if not os.path.exists(base_dir):
            logger.warning(f"Model directory {base_dir} not found")
            return
            
        for folder in os.listdir(base_dir):
            model_dir = os.path.join(base_dir, folder)
            if os.path.isdir(model_dir) and "model.pt" in os.listdir(model_dir):
                # Extract model_key from folder name (remove timestamp suffix)
                model_key = folder.replace("_model_", "_").split("_model_")[0]
                cls.register_model(model_key, model_dir)
    
    @classmethod
    def get_model_config(cls, model_key: str) -> Dict:
        """Get complete model configuration for predictions"""
        if model_key not in cls._models:
            cls.auto_discover_models()  # Try auto-discovery
            
        if model_key not in cls._models:
            raise ValueError(f"Model {model_key} not found. Available: {list(cls._models.keys())}")
            
        return cls._models[model_key]

def load_model_and_configs(model_key: str) -> Tuple:
    """Load model and all required configurations"""
    config = ModelRegistry.get_model_config(model_key)
    
    # Load model architecture first
    with open(config["meta_path"]) as f:
        meta = json.load(f)
    
    # Load configurations
    with open(config["context_config_path"]) as f:
        context_config = json.load(f)
        
    with open(config["feature_config_path"]) as f:
        feature_config = json.load(f)
        
    with open(config["branch_config_path"]) as f:
        branch_configs = json.load(f)
    
    # Load vocabulary maps
    vocab_maps = {}
    vocab_dir = config["model_dir"]
    for file in os.listdir(vocab_dir):
        if file.endswith("_vocab.json"):
            context_name = file.replace("_vocab.json", "")
            with open(os.path.join(vocab_dir, file)) as f:
                vocab_maps[context_name] = json.load(f)
    
    # Import and recreate model architecture
    from nba_ml.core.general_model import CombinedNetwork  # Import from your training file
    
    model = CombinedNetwork(
        branch_configs=branch_configs,
        combined_hidden_size=meta["combined_hidden_size"],
        output_size=meta["output_size"],
        context_id_configs=context_config,
    )
    
    # Load trained weights
    model.load_state_dict(torch.load(config["model_path"], map_location="cpu"))
    model.eval()
    
    logger.info(f"✅ Loaded model {model_key} with {len(context_config)} context features")
    
    return model, meta, feature_config, context_config, vocab_maps, branch_configs

# ============================================================================
# 3. CONTEXT PROCESSING (Game Descriptor → Model Inputs)
# ============================================================================

def validate_context_features(game_descriptor: Dict, context_config: Dict) -> Dict:
    """
    Validate that your game descriptor has all required context features.
    Returns processed descriptor with warnings for missing features.
    """
    processed = {}
    missing_contexts = []
    
    for ctx_name, ctx_cfg in context_config.items():
        if ctx_name in game_descriptor:
            value = game_descriptor[ctx_name]
            # Ensure it's a list
            if not isinstance(value, list):
                value = [value]
            processed[ctx_name] = value
        else:
            missing_contexts.append(ctx_name)
            # Use default/padding value
            processed[ctx_name] = [0]  # Or appropriate default
    
    if missing_contexts:
        logger.warning(f"⚠️ Missing context features (using defaults): {missing_contexts}")
    
    logger.info(f"✅ Context validation: {len(processed)} features processed")
    return processed

def build_context_inputs(game_descriptor: Dict, context_config: Dict, 
                        vocab_maps: Dict, num_players: int = 1) -> Dict:
    """
    Convert game descriptor to model-ready context tensors.
    This matches the exact processing from temp_combined.py
    """
    context_inputs = {}
    
    for ctx_name, ctx_cfg in context_config.items():
        raw_vals = game_descriptor.get(ctx_name, [0])
        
        # Ensure list format
        if not isinstance(raw_vals, list):
            raw_vals = [raw_vals]
        
        # Extend/truncate to match number of players
        if len(raw_vals) != num_players:
            if len(raw_vals) > num_players:
                raw_vals = raw_vals[:num_players]
            elif len(raw_vals) > 0:
                # Repeat last value
                raw_vals = raw_vals + [raw_vals[-1]] * (num_players - len(raw_vals))
            else:
                raw_vals = [0] * num_players
        
        # Map to vocabulary indices
        vocab = vocab_maps.get(ctx_name, {})
        encoded = [vocab.get(str(v), 0) for v in raw_vals]
        
        # Create tensor (matching training format)
        max_len = ctx_cfg.get("max_len", 20)
        if max_len > 1:
            # Pad/truncate to max_len
            padded = encoded[:max_len] + [0] * max(0, max_len - len(encoded))
            context_tensor = torch.tensor([padded] * num_players, dtype=torch.long)
        else:
            context_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(1)
        
        context_inputs[ctx_name] = context_tensor
    
    logger.info(f"✅ Built context inputs: {len(context_inputs)} features")
    return context_inputs

# ============================================================================
# 4. FEATURE BRANCH BUILDING (Your NBA stats → Model inputs)
# ============================================================================

def build_feature_branches_from_descriptor(datasets_to_run: List[str], 
                                         game_descriptor: Dict,
                                         feature_config: Dict) -> List[torch.Tensor]:
    """
    Build feature branches from game descriptor.
    For prediction, we typically use aggregate stats or fill with defaults.
    """
    branches = []
    
    for dataset_key in datasets_to_run:
        features = feature_config.get(dataset_key, [])
        
        if not features:
            # Empty branch
            branches.append(torch.zeros((1, 1)))
            continue
        
        # Build feature vector from descriptor
        feature_values = []
        for feature in features:
            if feature in game_descriptor:
                value = game_descriptor[feature]
                if isinstance(value, list):
                    value = value[0] if value else 0.0
                feature_values.append(float(value))
            else:
                # Use reasonable defaults for NBA stats
                default_value = get_feature_default(feature)
                feature_values.append(default_value)
        
        branch_tensor = torch.tensor([feature_values], dtype=torch.float32)
        branches.append(branch_tensor)
        
        logger.debug(f"Built branch for {dataset_key}: {branch_tensor.shape}")
    
    logger.info(f"✅ Built {len(branches)} feature branches")
    return branches

def get_feature_default(feature_name: str) -> float:
    """Get reasonable default values for NBA statistical features"""
    defaults = {
        # Basic stats
        "gp": 20.0, "gs": 15.0, "min": 25.0,
        "pts": 15.0, "reb": 5.0, "ast": 4.0,
        "stl": 1.0, "blk": 0.5, "tov": 2.0,
        
        # Shooting
        "fgm": 5.0, "fga": 12.0, "fg_pct": 0.45,
        "fg3m": 1.5, "fg3a": 4.0, "fg3_pct": 0.35,
        "ftm": 3.0, "fta": 4.0, "ft_pct": 0.75,
        
        # Advanced
        "oreb": 1.0, "dreb": 4.0, "pf": 2.0,
        "plus_minus": 0.0,
        
        # Per-game rates (divide by games)
        "pts_per_game": 15.0, "reb_per_game": 5.0,
        "ast_per_game": 4.0, "min_per_game": 25.0,
        
        # Per-minute rates (divide by minutes)
        "pts_per_min": 0.6, "reb_per_min": 0.2,
        "ast_per_min": 0.16, "fgm_per_min": 0.2,
        
        # Rankings/percentiles
        "rank_pts": 50, "rank_reb": 50, "rank_ast": 50,
        
        # Binary/categorical
        "is_home": 0.5, "standard_age": 27.0,
        "height": 78, "weight": 220,
    }
    
    # Pattern matching for similar features
    for pattern, value in defaults.items():
        if pattern in feature_name.lower():
            return value
    
    return 0.0  # Final fallback

# ============================================================================
# 5. PREDICTION PIPELINE
# ============================================================================

def predict_fantasy_points(model_key: str, 
                          player_ids: List[int],
                          player_names: List[str],
                          game_descriptor: Dict) -> Dict:
    """
    Main prediction function that handles everything.
    
    Args:
        model_key: Trained model identifier
        player_ids: List of NBA player IDs to predict for
        player_names: Corresponding player names
        game_descriptor: Game context (see create_game_descriptor_template())
    
    Returns:
        Dict with predictions for each player
    """
    logger.info(f"🎯 Starting prediction for {len(player_ids)} players")
    
    # 1. Load model and configurations
    model, meta, feature_config, context_config, vocab_maps, branch_configs = load_model_and_configs(model_key)
    
    # 2. Validate player IDs against vocabulary
    player_vocab = vocab_maps.get("standard_player_id", {})
    valid_players = []
    encoded_player_ids = []
    
    for pid, pname in zip(player_ids, player_names):
        str_pid = str(pid)
        if str_pid in player_vocab:
            valid_players.append((pid, pname))
            encoded_player_ids.append(player_vocab[str_pid])
        else:
            logger.warning(f"⚠️ Player {pname} (ID: {pid}) not in training vocabulary")
    
    if not valid_players:
        raise ValueError("No valid players found in model vocabulary")
    
    logger.info(f"✅ {len(valid_players)} players validated")
    
    # 3. Process game descriptor
    processed_descriptor = validate_context_features(game_descriptor, context_config)
    
    # 4. Build context inputs
    context_inputs = build_context_inputs(
        processed_descriptor, context_config, vocab_maps, len(valid_players)
    )
    # Override player IDs with actual encoded values
    context_inputs["standard_player_id"] = torch.tensor(encoded_player_ids).unsqueeze(1)
    
    # 5. Build feature branches
    datasets_to_run = meta.get("dataset_names", [])
    feature_branches = build_feature_branches_from_descriptor(
        datasets_to_run, processed_descriptor, feature_config
    )
    
    # Repeat branches for each player
    feature_branches = [
        branch.repeat(len(valid_players), 1) if branch.size(0) == 1 else branch
        for branch in feature_branches
    ]
    
    # 6. Run prediction
    with torch.no_grad():
        model.eval()
        predictions = model(feature_branches, **context_inputs)
        
        # Handle multi-task output (Task 1 = fantasy points)
        if isinstance(predictions, tuple):
            fantasy_predictions = predictions[0]  # Task 1
        else:
            fantasy_predictions = predictions
        
        # Convert to numpy
        pred_values = fantasy_predictions.detach().cpu().numpy().flatten()
    
    # 7. Format results
    results = {}
    for (pid, pname), pred_val in zip(valid_players, pred_values):
        results[str(pid)] = {
            "name": pname,
            "fantasy_points": float(pred_val),
            "player_id": pid
        }
    
    logger.info(f"✅ Predictions completed for {len(results)} players")
    return results

# ============================================================================
# 6. VALIDATION & DEBUGGING TOOLS
# ============================================================================

def validate_prediction_setup(model_key: str) -> bool:
    """
    Validate that everything is set up correctly for predictions.
    Run this after training to catch any missing files/configs.
    """
    try:
        logger.info(f"🔍 Validating prediction setup for model: {model_key}")
        
        # 1. Check model registration
        config = ModelRegistry.get_model_config(model_key)
        logger.info(f"✅ Model config found: {config['model_dir']}")
        
        # 2. Check required files
        required_files = [
            "model.pt", "meta.json", "context_config.json", 
            "feature_config.json", "branch_configs.json"
        ]
        
        for file in required_files:
            path = os.path.join(config["model_dir"], file)
            if not os.path.exists(path):
                logger.error(f"❌ Missing required file: {path}")
                return False
            logger.info(f"✅ Found: {file}")
        
        # 3. Check vocabulary files
        vocab_files = [f for f in os.listdir(config["model_dir"]) if f.endswith("_vocab.json")]
        if not vocab_files:
            logger.warning("⚠️ No vocabulary files found")
        else:
            logger.info(f"✅ Found {len(vocab_files)} vocabulary files")
        
        # 4. Try loading model
        model, meta, feature_config, context_config, vocab_maps, branch_configs = load_model_and_configs(model_key)
        logger.info(f"✅ Model loaded successfully")
        logger.info(f"   - Datasets: {meta.get('dataset_names', [])}")
        logger.info(f"   - Context features: {len(context_config)}")
        logger.info(f"   - Feature branches: {len(feature_config)}")
        logger.info(f"   - Vocabularies: {list(vocab_maps.keys())}")
        
        # 5. Check for player vocabulary (essential)
        if "standard_player_id" not in vocab_maps:
            logger.error("❌ Missing player ID vocabulary - predictions will fail")
            return False
        
        player_count = len(vocab_maps["standard_player_id"])
        logger.info(f"✅ Player vocabulary: {player_count} players")
        
        logger.info("🎉 Prediction setup validation PASSED")
        return True
        
    except Exception as e:
        logger.error(f"❌ Validation failed: {e}")
        return False

def create_sample_prediction():
    """Create a sample prediction to test the pipeline"""
    # Auto-discover models
    ModelRegistry.auto_discover_models()
    available_models = list(ModelRegistry._models.keys())
    
    if not available_models:
        print("❌ No models found. Train a model first.")
        return
    
    model_key = available_models[0]
    print(f"🧪 Testing with model: {model_key}")
    
    # Sample game descriptor (minimal required fields)
    game_descriptor = {
        "standard_player_id": [1628369],  # Jayson Tatum
        "standard_team_id": [1610612738],  # Celtics
        "standard_season": ["2024-25"],
        "standard_game_type": ["regular_season"],
        "is_home_game": [1],
        "standard_vs_team_id": [1610612752],  # vs Knicks
        "standard_age": [27.0],
    }
    
    try:
        results = predict_fantasy_points(
            model_key=model_key,
            player_ids=[1628369],
            player_names=["Jayson Tatum"],
            game_descriptor=game_descriptor
        )
        
        for pid, result in results.items():
            print(f"✅ {result['name']}: {result['fantasy_points']:.2f} fantasy points")
            
    except Exception as e:
        print(f"❌ Test prediction failed: {e}")

# ============================================================================
# 7. USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    # Example usage after training
    
    # 1. Auto-discover all trained models
    ModelRegistry.auto_discover_models()
    
    # 2. Validate setup for your model
    model_key = "fantasywidget_12ab34_nba_fantasy_pts_fantasywidgetresult"  # Replace with your actual model key
    if validate_prediction_setup(model_key):
        print("🎉 Ready for predictions!")
    
    # 3. Make predictions for upcoming game
    game_descriptor = create_game_descriptor_template()
    
    # Customize for your specific game scenario
    game_descriptor.update({
        "standard_player_id": [1628369, 203999],  # Tatum, Dončić
        "standard_team_id": [1610612738, 1610612742],  # Celtics, Mavericks
        "standard_season": ["2024-25"],
        "standard_game_type": ["regular_season"],
        "is_home_game": [1, 0],  # Celtics home, Mavs away
        "standard_vs_team_id": [1610612742, 1610612738],
        "standard_general_splits_daysrest": ["2 Days Rest", "1 Days Rest"],
        "standard_age": [27.0, 25.0],
    })
    
    try:
        results = predict_fantasy_points(
            model_key=model_key,
            player_ids=[1628369, 203999],
            player_names=["Jayson Tatum", "Luka Dončić"],
            game_descriptor=game_descriptor
        )
        
        print("\n🎯 Fantasy Points Predictions:")
        for pid, result in results.items():
            print(f"   {result['name']}: {result['fantasy_points']:.2f}")
            
    except Exception as e:
        print(f"❌ Prediction failed: {e}")