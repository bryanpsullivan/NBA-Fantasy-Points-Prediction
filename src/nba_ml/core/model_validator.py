import os
import sys
import glob
import json
import logging


# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler) 


def validate_saved_model_for_predictions(model_dir):
    """
    Comprehensive validation function to check if a model is ready for predictions.
    
    Checks:
    - Required config files exist
    - Vocabulary files exist and are valid
    - Scaler files exist
    - Model weights file exists
    - Config file structure is valid
    
    Args:
        model_dir (str): Path to model directory
        
    Returns:
        bool: True if model is ready for predictions, False otherwise
    """
    logger.info(f"🔍 Validating model for predictions: {model_dir}")
    issues = []
    
    # Check if directory exists
    if not os.path.exists(model_dir):
        logger.error(f"❌ Model directory does not exist: {model_dir}")
        return False
    
    # Check required files
    required_files = [
        "model.pt",           # PyTorch model weights
        "meta.json",          # Model metadata  
        "context_config.json", # Context feature configs
        "feature_config.json", # Feature column configs
        "branch_configs.json"  # Branch architecture configs
    ]
    
    logger.info("📋 Checking required files...")
    for file in required_files:
        path = os.path.join(model_dir, file)
        if not os.path.exists(path):
            issues.append(f"Missing required file: {file}")
            logger.error(f"   ❌ Missing: {file}")
        else:
            logger.info(f"   ✅ Found: {file}")
    
    # Check vocabulary files
    logger.info("📚 Checking vocabulary files...")
    vocab_files = [f for f in os.listdir(model_dir) if f.endswith("_vocab.json")]
    if not vocab_files:
        issues.append("No vocabulary files found")
        logger.error("   ❌ No vocabulary files found")
    else:
        logger.info(f"   ✅ Found {len(vocab_files)} vocabulary files")
        for vocab_file in vocab_files:
            logger.info(f"      - {vocab_file}")
    
    # Check scalers directory and files
    logger.info("⚖️ Checking scaler files...")
    scaler_dir = os.path.join(model_dir, "scalers")
    if not os.path.exists(scaler_dir):
        issues.append("Missing scalers directory")
        logger.error("   ❌ Missing scalers directory")
    else:
        scaler_files = [f for f in os.listdir(scaler_dir) if f.endswith("_scaler.pkl")]
        if not scaler_files:
            issues.append("No scaler files found")
            logger.error("   ❌ No scaler files found in scalers directory")
        else:
            logger.info(f"   ✅ Found {len(scaler_files)} scaler files")
            for scaler_file in scaler_files:
                logger.info(f"      - {scaler_file}")
    
    # Validate configuration file contents
    logger.info("🔧 Validating configuration files...")
    try:
        # Load and validate meta.json
        with open(os.path.join(model_dir, "meta.json")) as f:
            meta = json.load(f)
        
        required_meta_fields = ["model_key", "dataset_names", "branch_configs", "context_configs"]
        for field in required_meta_fields:
            if field not in meta:
                issues.append(f"meta.json missing field: {field}")
        
        logger.info(f"   ✅ meta.json valid - Model: {meta.get('model_key', 'unknown')}")
        
        # Load and validate context_config.json
        with open(os.path.join(model_dir, "context_config.json")) as f:
            context_config = json.load(f)
        
        if not context_config:
            issues.append("context_config.json is empty")
            logger.error("   ❌ context_config.json is empty")
        else:
            logger.info(f"   ✅ context_config.json valid - {len(context_config)} context features")
            
            # Validate each context config has required fields
            for ctx_name, ctx_cfg in context_config.items():
                required_fields = ["num_embeddings", "embedding_dim"]
                for field in required_fields:
                    if field not in ctx_cfg:
                        issues.append(f"Context '{ctx_name}' missing '{field}'")
                        logger.error(f"      ❌ Context '{ctx_name}' missing '{field}'")
                
                logger.info(f"      ✅ {ctx_name}: vocab_size={ctx_cfg.get('num_embeddings', '?')}, embed_dim={ctx_cfg.get('embedding_dim', '?')}")
        
        # Load and validate feature_config.json
        with open(os.path.join(model_dir, "feature_config.json")) as f:
            feature_config = json.load(f)
        
        if not feature_config:
            issues.append("feature_config.json is empty")
            logger.error("   ❌ feature_config.json is empty")
        else:
            logger.info(f"   ✅ feature_config.json valid - {len(feature_config)} datasets")
            
            # Validate each dataset has features
            for dataset, features in feature_config.items():
                if not features:
                    issues.append(f"Dataset '{dataset}' has empty feature list")
                    logger.error(f"      ❌ Dataset '{dataset}' has empty feature list")
                else:
                    logger.info(f"      ✅ {dataset}: {len(features)} features")
        
        # Check vocabulary file consistency with context config
        logger.info("🔗 Checking vocabulary-context consistency...")
        for ctx_name in context_config.keys():
            vocab_file = os.path.join(model_dir, f"{ctx_name}_vocab.json")
            if not os.path.exists(vocab_file):
                issues.append(f"Missing vocab file for context '{ctx_name}'")
                logger.error(f"   ❌ Missing vocab file: {ctx_name}_vocab.json")
            else:
                # Validate vocab file content
                try:
                    with open(vocab_file) as f:
                        vocab = json.load(f)
                    
                    if not vocab:
                        issues.append(f"Empty vocab file: {ctx_name}_vocab.json")
                        logger.error(f"   ❌ Empty vocab file: {ctx_name}_vocab.json")
                    else:
                        vocab_size = len(vocab)
                        expected_size = context_config[ctx_name].get("num_embeddings", 0)
                        
                        if vocab_size != expected_size:
                            logger.warning(f"   ⚠️ Vocab size mismatch for '{ctx_name}': file={vocab_size}, config={expected_size}")
                        else:
                            logger.info(f"   ✅ {ctx_name}_vocab.json: {vocab_size} entries")
                            
                except json.JSONDecodeError:
                    issues.append(f"Invalid JSON in vocab file: {ctx_name}_vocab.json")
                    logger.error(f"   ❌ Invalid JSON: {ctx_name}_vocab.json")
    
    except FileNotFoundError as e:
        issues.append(f"Missing config file: {e.filename}")
        logger.error(f"   ❌ Missing config file: {e}")
    except json.JSONDecodeError as e:
        issues.append(f"Invalid JSON in config file: {e}")
        logger.error(f"   ❌ Invalid JSON: {e}")
    except Exception as e:
        issues.append(f"Config validation error: {e}")
        logger.error(f"   ❌ Config error: {e}")
    
    # Final validation summary
    if issues:
        logger.error("\n❌ PREDICTION VALIDATION FAILED!")
        logger.error("📋 Issues found:")
        for i, issue in enumerate(issues, 1):
            logger.error(f"   {i}. {issue}")
        logger.error("\n🔧 Fix these issues before using model for predictions")
        return False
    else:
        logger.info("\n✅ PREDICTION VALIDATION PASSED!")
        logger.info("🎉 Model is ready for predictions!")
        return True


def find_latest_model_directory(base_dir="model_outputs"):
    """
    Find the most recently created model directory.
    
    Args:
        base_dir (str): Base directory containing model outputs
        
    Returns:
        str or None: Path to latest model directory, or None if not found
    """
    if not os.path.exists(base_dir):
        logger.error(f"❌ Model outputs directory not found: {base_dir}")
        return None
    
    # Find all model directories (they end with timestamp)
    pattern = os.path.join(base_dir, "*_model_*")
    model_dirs = glob.glob(pattern)
    
    if not model_dirs:
        logger.error(f"❌ No model directories found in {base_dir}")
        logger.info(f"   Looking for pattern: *_model_*")
        logger.info(f"   Available directories: {os.listdir(base_dir) if os.path.exists(base_dir) else 'None'}")
        return None
    
    # Sort by modification time (most recent first)
    model_dirs.sort(key=os.path.getmtime, reverse=True)
    latest = model_dirs[0]
    
    logger.info(f"🔍 Found latest model directory: {os.path.basename(latest)}")
    return latest


def list_all_models(base_dir="model_outputs"):
    """List all available model directories."""
    if not os.path.exists(base_dir):
        logger.error(f"❌ Model outputs directory not found: {base_dir}")
        return []
    
    pattern = os.path.join(base_dir, "*_model_*")
    model_dirs = glob.glob(pattern)
    
    if not model_dirs:
        logger.info(f"📁 No model directories found in {base_dir}")
        return []
    
    # Sort by modification time (most recent first)
    model_dirs.sort(key=os.path.getmtime, reverse=True)
    
    logger.info(f"📁 Found {len(model_dirs)} model directories:")
    for i, model_dir in enumerate(model_dirs, 1):
        basename = os.path.basename(model_dir)
        mtime = os.path.getmtime(model_dir)
        import datetime
        time_str = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"   {i}. {basename} (created: {time_str})")
    
    return model_dirs


def main():
    """Main validation function with CLI interface."""
    print("🚀 NBA Model Validation Tool")
    print("=" * 50)
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--list":
            # List all available models
            list_all_models()
            return True
        elif sys.argv[1] == "--help":
            print("Usage:")
            print("  python model_validator.py                    # Validate latest model")
            print("  python model_validator.py <model_path>       # Validate specific model")
            print("  python model_validator.py --list             # List all models")
            print("  python model_validator.py --help             # Show this help")
            return True
        else:
            # User provided specific model path
            model_dir = sys.argv[1]
            logger.info(f"📁 Using provided model directory: {model_dir}")
    else:
        # Auto-find latest model
        logger.info("🔍 Auto-finding latest model...")
        model_dir = find_latest_model_directory()
        if not model_dir:
            logger.error("\n❌ No model directory found!")
            logger.info("💡 Options:")
            logger.info("   1. Provide model path: python model_validator.py path/to/model")
            logger.info("   2. List available models: python model_validator.py --list")
            logger.info("   3. Check if training completed successfully")
            return False
    
    # Validate the model exists
    if not os.path.exists(model_dir):
        logger.error(f"❌ Model directory does not exist: {model_dir}")
        return False
    
    # Run validation
    try:
        logger.info(f"\n📂 Model directory: {model_dir}")
        is_valid = validate_saved_model_for_predictions(model_dir)
        
        if is_valid:
            print("\n" + "=" * 50)
            print("🎉 SUCCESS: Model is ready for predictions!")
            print("=" * 50)
            print(f"📂 Model location: {model_dir}")
            print(f"🔑 Model key: {os.path.basename(model_dir)}")
            print("\n✅ Next steps:")
            print("   1. Note the model directory path above")
            print("   2. Use your prediction pipeline with this model")
            print("   3. Start making NBA fantasy predictions!")
            print("\n💡 Tips:")
            print("   - Save the model path for your prediction scripts")
            print("   - The model key is the folder name")
            print("   - All required files are present and valid")
            return True
        else:
            print("\n" + "=" * 50)
            print("❌ VALIDATION FAILED")
            print("=" * 50)
            print("📋 Model has issues that need to be fixed before predictions")
            print("⚠️  You may need to retrain the model with fixes")
            print("\n🔧 Common solutions:")
            print("   1. Check that training completed successfully")
            print("   2. Ensure all vocabulary files were saved")
            print("   3. Verify context features are properly configured")
            print("   4. Check temp_combined.py has all recent fixes")
            return False
            
    except Exception as e:
        logger.error(f"\n❌ VALIDATION ERROR: {e}")
        logger.error("📋 Check your model directory and try again")
        import traceback
        logger.debug(f"Full traceback: {traceback.format_exc()}")
        return False


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️ Validation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)