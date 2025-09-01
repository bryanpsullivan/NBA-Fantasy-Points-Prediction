from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from nba_ml.data.nba_api_fetch import (fetch_specific_target_variable, fetch_general_dataset_fpwl, calculate_fantasy_points_playbyplayv3, calculate_fantasy_points_playbyplayv2)
from nba_ml.utils.player_profiles import (player_profiles, team_profiles, load_model)
from nba_ml.data.data_preprocessing import preprocess_general_dataset_fpwl, get_dynamic_feature_columns, preprocess_playbyplay_data, preprocess_playbyplayv3
from nba_ml.config.all_parameters import game_id_all, seasons, player_id_all, team_id_all, vs_player_id_all
import psutil
import time
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Dataset
from datetime import datetime
from collections import defaultdict
import math
import hashlib
import traceback
import pickle
import numpy as np
import pandas as pd
import json 
import logging
import os


__all__ = ['CombinedNetwork', 'BranchNetwork', 'FantasyPointsLoss', 'MultiBranchDataset']
 



# Initialize logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)




class BranchNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0.0, activation=nn.ReLU):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            activation(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        )

    def forward(self, x):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.layers(x)


class CombinedNetwork(nn.Module):
    """Enhanced network with better stability and collapse resistance"""
    
    def __init__(
        self,
        branch_configs,
        combined_hidden_size,
        output_size=1,
        context_id_configs=None,
        enforce_strict_shape=True,
        activation_fn=nn.ReLU,
        summary_pooling="mean",
        use_branch_batchnorm=False,
        shared_dropout=0.15,
    ):
        super().__init__()
        self.activation_fn = activation_fn
        self.use_branch_batchnorm = use_branch_batchnorm
        self.summary_pooling = summary_pooling
        self.enforce_strict_shape = enforce_strict_shape

        self.branch_layers = nn.ModuleList()
        self.summary_layers = nn.ModuleList()
        self.branch_output_dims = []
        self.summary_output_dims = []

        summary_dim = 32  # Increased for more capacity

        # Enhanced branch processing with better regularization
        for idx, (input_size, hidden_size, dropout) in enumerate(branch_configs):
            branch_net = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                self.activation_fn(),
                nn.Dropout(dropout * 0.5),
            )
            
            self.branch_layers.append(branch_net)
            self.branch_output_dims.append(hidden_size)
            
            # Better summary layer
            summary_layer = nn.Sequential(
                nn.Linear(hidden_size, summary_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            self.summary_layers.append(summary_layer)
            self.summary_output_dims.append(summary_dim)

        # Context embeddings
        self.context_id_configs = context_id_configs or {}
        self.context_embeddings = nn.ModuleDict()
        for ctx_name, cfg in self.context_id_configs.items():
            emb = nn.Embedding(cfg["num_embeddings"], cfg["embedding_dim"])
            nn.init.normal_(emb.weight, mean=0, std=0.1)
            self.context_embeddings[ctx_name] = emb
        self.context_keys = list(self.context_embeddings.keys())
        self.context_dropout = nn.Dropout(0.1)

        # Combined input dimension
        combined_input_dim = (
            sum(self.branch_output_dims) +
            sum(self.summary_output_dims) +
            sum(self.context_id_configs[k]["embedding_dim"] for k in self.context_keys)
        )
        self.expected_combined_input_size = combined_input_dim

        # Enhanced shared layers with residual connections and better stability
        self.shared_input = nn.Linear(combined_input_dim, combined_hidden_size)
        
        # First residual block
        self.shared_block1 = nn.Sequential(
            nn.LayerNorm(combined_hidden_size),
            nn.Linear(combined_hidden_size, combined_hidden_size),
            nn.LayerNorm(combined_hidden_size),
            self.activation_fn(),
            nn.Dropout(shared_dropout),
            nn.Linear(combined_hidden_size, combined_hidden_size),
        )
        
        # Second residual block
        self.shared_block2 = nn.Sequential(
            nn.LayerNorm(combined_hidden_size),
            nn.Linear(combined_hidden_size, combined_hidden_size),
            nn.LayerNorm(combined_hidden_size),
            self.activation_fn(),
            nn.Dropout(shared_dropout),
            nn.Linear(combined_hidden_size, combined_hidden_size),
        )
        
        self.final_norm = nn.LayerNorm(combined_hidden_size)
        self.activation = self.activation_fn()

        # Enhanced task-specific heads
        self.output_layer_task1 = nn.Sequential(
            nn.Linear(combined_hidden_size, combined_hidden_size // 2),
            nn.LayerNorm(combined_hidden_size // 2),
            self.activation_fn(),
            nn.Dropout(0.1),
            nn.Linear(combined_hidden_size // 2, combined_hidden_size // 4),
            nn.LayerNorm(combined_hidden_size // 4),
            self.activation_fn(),
            nn.Dropout(0.05),
            nn.Linear(combined_hidden_size // 4, 1)
        )
        
        self.output_layer_task2 = nn.Sequential(
            nn.Linear(combined_hidden_size, combined_hidden_size // 4),
            nn.LayerNorm(combined_hidden_size // 4), 
            self.activation_fn(),
            nn.Dropout(0.1),
            nn.Linear(combined_hidden_size // 4, 1)
        )

    def forward(self, x_branches, **context_id_tensors):
        if len(x_branches) != len(self.branch_layers):
            raise ValueError(f"❌ Mismatch: received {len(x_branches)} branches, expected {len(self.branch_layers)}.")

        branch_outputs, summary_outputs = [], []

        # Process branches with NO residual connections (input/output dimensions don't match)
        for i, (layer, x) in enumerate(zip(self.branch_layers, x_branches)):
            if x.ndim == 1:
                x = x.unsqueeze(0)
            
            # Forward through branch network - NO residual connection
            out = layer(x)
            branch_outputs.append(out)

            # Summary vector
            if self.summary_pooling == "max":
                pooled = out.max(dim=0, keepdim=True)[0]
            else:
                pooled = out.mean(dim=0, keepdim=True)

            summary = self.summary_layers[i](pooled)
            summary_outputs.append(summary.expand(out.shape[0], -1))

        # Context embeddings
        context_embedded_outputs = []
        for ctx_name in self.context_keys:
            ctx_tensor = context_id_tensors.get(ctx_name)
            emb_dim = self.context_id_configs[ctx_name]["embedding_dim"]

            if ctx_tensor is None:
                batch_size = x_branches[0].shape[0]
                context_embedded_outputs.append(
                    torch.zeros((batch_size, emb_dim), device=next(self.parameters()).device)
                )
                continue

            if ctx_tensor.ndim == 1:
                ctx_tensor = ctx_tensor.unsqueeze(1)
            embedded = self.context_embeddings[ctx_name](ctx_tensor)
            pooled = embedded.mean(dim=1)
            context_embedded_outputs.append(self.context_dropout(pooled))

        # Combine all features
        combined = torch.cat(branch_outputs + summary_outputs + context_embedded_outputs, dim=1)

        if combined.shape[1] != self.expected_combined_input_size:
            if self.enforce_strict_shape:
                raise ValueError(f"❌ Shape mismatch: got {combined.shape[1]}, expected {self.expected_combined_input_size}")

        # Enhanced shared processing with residual blocks
        x = self.shared_input(combined)
        
        # First residual block
        residual1 = x
        x = self.shared_block1(x) + residual1
        
        # Second residual block
        residual2 = x
        x = self.shared_block2(x) + residual2
        
        # Final processing
        shared_repr = self.final_norm(x)
        shared_repr = self.activation(shared_repr)

        return self.output_layer_task1(shared_repr), self.output_layer_task2(shared_repr)

    def reset_weights(self):
        def _reset(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif hasattr(m, 'reset_parameters'):
                m.reset_parameters()
        self.apply(_reset)


class MultiBranchDataset(Dataset):
    def __init__(
        self,
        branches,
        targets,
        context_inputs=None,
        sample_weights=None,
        max_context_len=20,
        used_branch_indices=None
    ):
        self.branches = branches
        self.targets = targets
        self.primary_len = len(targets[0])
        self.context_inputs = context_inputs or {}
        self.sample_weights = sample_weights
        self.max_context_len = max_context_len
        self.used_branch_indices = used_branch_indices if used_branch_indices is not None else list(range(len(branches)))

        self.branch_indices = []
        for i, branch in enumerate(branches):
            if len(branch) == self.primary_len:
                self.branch_indices.append(np.arange(self.primary_len))
            else:
                self.branch_indices.append(np.arange(len(branch)))
                logger.warning(f"⚠️ Branch {i} soft-aligned: {len(branch)} rows vs target {self.primary_len}")

        for name, arr in self.context_inputs.items():
            if len(arr) != self.primary_len:
                logger.warning(f"⚠️ Context '{name}' has length {len(arr)} vs target {self.primary_len} — will be padded or broadcasted.")

        if self.sample_weights is not None and len(self.sample_weights) != self.primary_len:
            raise ValueError(f"❌ sample_weights has length {len(self.sample_weights)} but expected {self.primary_len}")

    def __len__(self):
        return self.primary_len

    def __getitem__(self, idx):
        sample = {
            "branches": []
        }

        for i in self.used_branch_indices:
            indices = self.branch_indices[i]
            row_idx = indices[idx] if idx < len(indices) else indices[-1]
            branch_input = self.branches[i][row_idx]
            
            # FIX: Use .clone().detach() instead of torch.tensor()
            if torch.is_tensor(branch_input):
                sample["branches"].append(branch_input.clone().detach().float())
            else:
                sample["branches"].append(torch.tensor(branch_input, dtype=torch.float32))

        target1, target2 = self.targets
        val1 = target1[idx]
        val2 = target2[idx]

        # Validation: avoid training on NaN or inf
        if not np.isfinite(val1):
            raise ValueError(f"❌ target1 is not finite at index {idx}: {val1}")

        sample["target_task1"] = torch.tensor(val1, dtype=torch.float32)
        sample["target_task2"] = torch.tensor(val2, dtype=torch.float32)

        for name, context in self.context_inputs.items():
            val = context[idx] if idx < len(context) else context[0]

            if isinstance(val, torch.Tensor):
                val = val.view(-1)  # ensures shape is at least (L,)
                sample[name] = val
            else:
                val_list = list(val) if isinstance(val, (list, tuple, np.ndarray)) else [val]
                padded = val_list[:self.max_context_len] + [0] * max(0, self.max_context_len - len(val_list))
                sample[name] = torch.tensor(padded, dtype=torch.long)

        if self.sample_weights is not None:
            sample["sample_weight"] = torch.tensor(self.sample_weights[idx], dtype=torch.float32)

        return sample
    

class FantasyPointsLoss(nn.Module):
    """Exploration-friendly loss that encourages broad learning without forcing"""
    
    def __init__(self, huber_beta=1.2, diversity_weight=0.02, min_std=0.8, target_std_ratio=0.4):
        super().__init__()
        self.huber_loss = nn.SmoothL1Loss(beta=huber_beta, reduction='none')
        self.diversity_weight = diversity_weight  # Gentle encouragement
        self.min_std = min_std  # Achievable target
        self.target_std_ratio = target_std_ratio
        
    def __call__(self, pred1, pred2, target1, target2, sample_weights=None):
        # Task 1 loss
        loss1_vec = self.huber_loss(pred1.squeeze(), target1)
        
        # Task 2 loss  
        valid_mask2 = ~torch.isnan(target2)
        if valid_mask2.any() and valid_mask2.sum() > 1:
            loss2_vec = self.huber_loss(pred2[valid_mask2].squeeze(), target2[valid_mask2])
            loss2 = loss2_vec.mean()
        else:
            loss2 = torch.tensor(0.0, device=pred1.device)
        
        # Apply sample weights
        if sample_weights is not None:
            if isinstance(sample_weights, torch.Tensor):
                sample_weights = sample_weights.to(loss1_vec.device)
            else:
                sample_weights = torch.tensor(sample_weights, device=loss1_vec.device, dtype=loss1_vec.dtype)
            loss1_vec = loss1_vec * sample_weights
        loss1 = loss1_vec.mean()
        
        # SIMPLIFIED diversity loss - just one penalty
        eps = 1e-6
        pred1_flat = pred1.squeeze()
        
        if pred1_flat.numel() > 1:
            pred1_std = torch.std(pred1_flat) + eps
            
            # SINGLE penalty: encourage minimum std
            if pred1_std < self.min_std:
                diversity_loss = (self.min_std - pred1_std) * self.diversity_weight
            else:
                diversity_loss = torch.tensor(0.0, device=pred1.device)
        else:
            diversity_loss = torch.tensor(0.0, device=pred1.device)
        
        return loss1, loss2, diversity_loss




def save_dataset_to_parquet(df: pd.DataFrame, dataset_key: str, season: str, save_dir: str = "saved_datasets_parquet"):
    if df.empty:
        logger.warning(f"⚠️ Not saving '{dataset_key}' — dataframe is empty.")
        return

    save_path = os.path.join(save_dir, season)
    os.makedirs(save_path, exist_ok=True)

    filename = f"{dataset_key}.parquet"
    full_path = os.path.join(save_path, filename)
    df.to_parquet(full_path, index=False)
    logger.info(f"✅ Saved dataset '{dataset_key}' for season '{season}' to: {full_path}")


def load_parquet_dataset(dataset_key: str, seasons: list[str] | None = None, save_dir: str = "saved_datasets_parquet") -> pd.DataFrame:
    all_dfs = []

    # If no specific seasons, load from all available subfolders
    if seasons is None:
        seasons = [s for s in os.listdir(save_dir) if os.path.isdir(os.path.join(save_dir, s))]

    for season in seasons:
        path = os.path.join(save_dir, season, f"{dataset_key}.parquet")
        if os.path.exists(path):
            df = pd.read_parquet(path)
            df["season_loaded_from"] = season  # optional season tag
            all_dfs.append(df)
        else:
            logger.warning(f"⚠️ Missing parquet file: '{dataset_key}.parquet' for season '{season}'")

    if not all_dfs:
        raise FileNotFoundError(f"No data found for dataset '{dataset_key}' in season(s): {seasons}")

    logger.info(f"📦 Loaded '{dataset_key}' from {len(all_dfs)} season(s): {seasons}")
    return pd.concat(all_dfs, ignore_index=True)


def check_and_wait_for_ram_availability(
    max_usage_percent=98,
    check_interval=60,
    logger=None,
    max_attempts=10,  # Add max attempts to prevent infinite loops
    force_cleanup_threshold=99  # Force cleanup if above this
):
    """
    Enhanced memory management with active cleanup and timeout.
    """
    log = logger or logging.getLogger(__name__)
    check_count = 0
    attempts = 0
    
    while attempts < max_attempts:
        mem = psutil.virtual_memory()
        used_percent = mem.percent
        total_gb = mem.total / 1e9
        used_gb = (mem.total - mem.available) / 1e9
        
        # Log CPU RAM usage
        log.info(f"📊 RAM usage: {used_gb:.2f} GB / {total_gb:.2f} GB ({used_percent:.1f}%)")
        
        # Force cleanup if above threshold
        if used_percent >= force_cleanup_threshold:
            log.warning(f"⚠️ RAM at {used_percent:.1f}% - Forcing cleanup...")
            
            # Aggressive garbage collection
            gc.collect()
            gc.collect()  # Run twice for thorough cleanup
            
            # Clear PyTorch caches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Force Python to release memory back to OS (Windows compatible)
            try:
                # Try Linux first
                import ctypes
                libc = ctypes.CDLL("libc.so.6")
                libc.malloc_trim(0)
            except:
                # Windows/other OS fallback - just rely on gc.collect()
                pass
            
            time.sleep(2)  # Give system time to reclaim memory
            
            # Re-check memory
            mem = psutil.virtual_memory()
            used_percent = mem.percent
            log.info(f"📊 After cleanup: {used_percent:.1f}%")
        
        # Log GPU usage if available
        if torch.cuda.is_available():
            gpu_mem_allocated = torch.cuda.memory_allocated() / 1e9
            gpu_mem_reserved = torch.cuda.memory_reserved() / 1e9
            gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            log.info(
                f"🖥️ GPU memory: "
                f"Allocated: {gpu_mem_allocated:.2f} GB | "
                f"Reserved: {gpu_mem_reserved:.2f} GB | "
                f"Total: {gpu_total:.2f} GB"
            )
            
            # Clear GPU cache if needed
            if gpu_mem_reserved / gpu_total >= 0.85:
                log.warning("⚠️ High GPU memory - clearing cache")
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        if used_percent >= max_usage_percent:
            log.warning(
                f"⚠️ High RAM usage ({used_percent:.1f}% >= {max_usage_percent}%). "
                f"Waiting {check_interval}s (attempt {attempts+1}/{max_attempts})"
            )
            time.sleep(check_interval)
            attempts += 1
        else:
            break
    
    if attempts >= max_attempts:
        log.error(f"❌ Memory management timeout after {max_attempts} attempts!")
        # Don't crash - let training continue but warn
        log.warning("⚠️ Continuing despite high memory - monitor closely!")


def save_model_configs_and_vocabs_enhanced(model_params, context_inputs, final_train_branches, target_variable, logger):
    """
    COMPLETELY FIXED function to save all model configurations and vocabularies
    """
    try:
        # Get pre-built raw_context_values (built during context processing)
        raw_context_values = model_params.get("raw_context_values", {})
        
        if not raw_context_values:
            logger.error("❌ CRITICAL: raw_context_values not found in model_params!")
            raise ValueError("Missing raw_context_values - check context processing phase")

        check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

        # Validate final_train_branches
        if not final_train_branches:
            logger.error("❌ CRITICAL: final_train_branches is empty!")
            raise ValueError("final_train_branches is required for model saving")

        # Build branch configs
        branch_configs = [
            {
                "dataset_key": model_params["datasets"][i],
                "input_size": X.shape[1],
                "hidden_size": model_params.get("branch_hidden_size", 32),
                "dropout": model_params.get("dropout", 0.0)
            }
            for i, X in enumerate(final_train_branches)
        ]

        branch_configs_tuples = [
            (cfg["input_size"], cfg["hidden_size"], cfg["dropout"])
            for cfg in branch_configs
        ]

        logger.info("📀 Branch configs used for model:")
        for i, cfg in enumerate(branch_configs):
            logger.info(f" - Branch {i}: input={cfg['input_size']}, hidden={cfg['hidden_size']}, dropout={cfg['dropout']}")

        # Generate model key
        dataset_list_str = "_".join(model_params["datasets"])
        short_hash = hashlib.md5(dataset_list_str.encode()).hexdigest()[:6]
        model_key = model_params.setdefault(
            "model_key",
            f"{model_params['datasets'][0]}_{short_hash}_{target_variable}"
        )

        # Create save directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join("model_outputs", f"{model_key}_model_{timestamp}")
        os.makedirs(save_dir, exist_ok=True)

        # === VALIDATE AND SAVE CONTEXT CONFIG ===
        full_context_config = model_params.get("context_id_configs", {})
        
        if not full_context_config:
            logger.error("❌ CRITICAL: context_id_configs is empty!")
            raise ValueError("context_id_configs is required for predictions")

        # Validate each context config has required fields
        for ctx_name, ctx_cfg in full_context_config.items():
            required_fields = ["num_embeddings", "embedding_dim"]
            for field in required_fields:
                if field not in ctx_cfg:
                    logger.error(f"❌ Context '{ctx_name}' missing '{field}'")
                    raise ValueError(f"Invalid context config for {ctx_name}")

        context_config_path = os.path.join(save_dir, "context_config.json")
        with open(context_config_path, "w") as f:
            json.dump(full_context_config, f, indent=2)
        logger.info(f"✅ Saved context config to {context_config_path}")

        # === VALIDATE AND SAVE FEATURE CONFIG ===
        branch_feature_sets = model_params.get("branch_feature_sets", [])
        
        if not branch_feature_sets or len(branch_feature_sets) != len(model_params["datasets"]):
            logger.error("❌ CRITICAL: branch_feature_sets is missing or invalid!")
            logger.error(f"Expected {len(model_params['datasets'])} feature sets, got {len(branch_feature_sets)}")
            raise ValueError("branch_feature_sets is required for predictions")

        # Validate no empty feature sets
        for i, features in enumerate(branch_feature_sets):
            if not features:
                logger.error(f"❌ Branch {i} has empty feature set!")
                raise ValueError(f"Branch {i} feature set cannot be empty")

        feature_config = {
            dataset: features for dataset, features in zip(model_params["datasets"], branch_feature_sets)
        }

        feature_config_path = os.path.join(save_dir, "feature_config.json")
        with open(feature_config_path, "w") as f:
            json.dump(feature_config, f, indent=2)
        logger.info(f"✅ Saved feature config to {feature_config_path}")

        # === SAVE BRANCH CONFIGS ===
        branch_config_path = os.path.join(save_dir, "branch_configs.json")
        with open(branch_config_path, "w") as f:
            json.dump(branch_configs_tuples, f, indent=2) 
        logger.info(f"✅ Saved branch configs to {branch_config_path}")

        # === SAVE SCALERS TO SAME DIRECTORY ===
        scalers = model_params.get("scalers", {})
        if scalers:
            scaler_dir = os.path.join(save_dir, "scalers")
            os.makedirs(scaler_dir, exist_ok=True)
            for key, scaler in scalers.items():
                scaler_path = os.path.join(scaler_dir, f"{key}_scaler.pkl")
                with open(scaler_path, "wb") as f:
                    pickle.dump(scaler, f)
            logger.info(f"✅ Saved {len(scalers)} scalers to {scaler_dir}")
        else:
            logger.warning("⚠️ No scalers found in model_params")

        # === SAVE VOCABULARY FILES ===
        vocab_count = 0
        for ctx_name in full_context_config.keys():
            raw_vals = raw_context_values.get(ctx_name, set())

            if not raw_vals:
                logger.warning(f"⚠️ No raw values for context '{ctx_name}', creating minimal vocab")
                vocab = {"PAD": 0}
            else:
                # Build proper vocabulary
                sorted_vals = sorted(map(str, raw_vals))
                vocab = {val: i + 1 for i, val in enumerate(sorted_vals)}
                vocab["PAD"] = 0
                
                # Log sample values
                sample_vals = sorted_vals[:5]
                logger.info(f"🧾 Context '{ctx_name}' — vocab size: {len(vocab)}, sample: {sample_vals}")

            # Save vocab file
            vocab_path = os.path.join(save_dir, f"{ctx_name}_vocab.json")
            with open(vocab_path, "w") as f:
                json.dump(vocab, f, indent=2)
            vocab_count += 1
            logger.info(f"✅ Saved vocab for '{ctx_name}' to {vocab_path}")

        if vocab_count == 0:
            logger.error("❌ CRITICAL: No vocabulary files saved!")
            raise ValueError("At least one vocabulary file is required")

        # === SAVE ENHANCED META.JSON ===
        meta = {
            "model_key": model_key,
            "target_variable": target_variable,
            "model_type": model_params.get("model_type", "regression"),
            "trained_on_rows": model_params.get("trained_on_rows", 0),
            "combined_hidden_size": model_params.get("combined_hidden_size", 64),
            "output_size": model_params.get("output_size", 1),
            "dataset_names": model_params.get("datasets", []),
            "branch_configs": branch_configs_tuples,
            "context_configs": full_context_config,
            "y_source_dataset_index": model_params.get("y_source_dataset_index", 0),
            "timestamp": timestamp,
            "model_class": "CombinedNetwork",  # For import reference
            "model_module": "temp_combined",   # For import reference
        }
        
        meta_path = os.path.join(save_dir, "meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"✅ Saved enhanced meta info to {meta_path}")

        # === FINAL VALIDATION ===
        required_files = [
            "context_config.json", "feature_config.json", 
            "branch_configs.json", "meta.json"
        ]
        
        missing_files = [f for f in required_files if not os.path.exists(os.path.join(save_dir, f))]
        if missing_files:
            logger.error(f"❌ Missing required files: {missing_files}")
            raise ValueError(f"Model saving incomplete - missing: {missing_files}")
        
        # Check vocab files exist
        vocab_files = [f for f in os.listdir(save_dir) if f.endswith("_vocab.json")]
        if not vocab_files:
            logger.error("❌ No vocabulary files found!")
            raise ValueError("At least one vocabulary file is required")
        
        logger.info(f"✅ Found {len(vocab_files)} vocab files")
        logger.info(f"🎉 All model configurations saved successfully to: {save_dir}")

        return save_dir, model_key

    except Exception as e:
        logger.error(f"❌ Model saving failed: {e}")
        logger.error(f"❌ Traceback: {traceback.format_exc()}")
        raise e


def check_and_reset_on_collapse(model, pred1, target1, epoch, batch_idx, logger, mean1):
    """VERY conservative collapse detection - only reset in extreme emergencies"""
    
    pred_std = float(torch.std(pred1.detach()))
    target_std = float(torch.std(target1.detach()))
    pred_range = float(torch.max(pred1.detach()) - torch.min(pred1.detach()))
    std_ratio = pred_std / max(target_std, 1e-6)
    
    # EXTREMELY conservative - only reset in true emergencies
    extreme_collapse = (
        pred_std < 0.001 and      # Nearly zero variance
        pred_range < 0.01 and     # Nearly zero range  
        std_ratio < 0.0001 and    # Less than 0.01% of target variance
        epoch <= 3 and           # Only in very early training
        batch_idx < 10            # Only in first few batches
    )
    
    if extreme_collapse:
        logger.warning(f"🚨 EMERGENCY: Extreme collapse detected - gentle weight reset")
        logger.warning(f"   Pred std: {pred_std:.6f}, Target std: {target_std:.3f}")
        logger.warning(f"   Pred range: {pred_range:.6f}, Ratio: {std_ratio:.6f}")
        
        # GENTLE weight reset - much more conservative
        def gentle_reset(m):
            if isinstance(m, nn.Linear):
                # Very small perturbation instead of full reset
                with torch.no_grad():
                    noise = torch.randn_like(m.weight) * 0.001  # Tiny noise
                    m.weight.data += noise
                    if m.bias is not None:
                        bias_noise = torch.randn_like(m.bias) * 0.01
                        m.bias.data += bias_noise
        
        # Only reset final layers, keep learned representations
        model.output_layer_task1.apply(gentle_reset)
        model.output_layer_task2.apply(gentle_reset)
        
        logger.info(f"🔧 Applied gentle weight perturbation to output layers only")
        return True
    
    return False


def check_model_health(model, epoch, optimizer, logger):
    """Quick model health check - no loops"""
    warnings = []
    
    # Check for dead neurons
    dead_neurons = 0
    total_neurons = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            with torch.no_grad():
                output_std = torch.std(module.weight, dim=1)
                dead_neurons += (output_std < 1e-6).sum().item()
                total_neurons += len(output_std)
    
    if dead_neurons > total_neurons * 0.1:  # More than 10% dead
        warnings.append(f"🚨 {dead_neurons}/{total_neurons} dead neurons")
    
    # Check learning rate
    current_lr = optimizer.param_groups[0]['lr']
    if current_lr < 1e-6:
        warnings.append(f"🚨 LR too low: {current_lr:.2e}")
    
    # Log warnings
    if warnings:
        logger.warning(f"Health Check (Epoch {epoch+1}): " + " | ".join(warnings))
    
    return len(warnings) == 0




def track_exploration_progress(pred_std, target_std, epoch):
    """
    Track and categorize the exploration progress of the model
    
    Args:
        pred_std: Current prediction standard deviation
        target_std: Target standard deviation
        epoch: Current training epoch
    
    Returns:
        String describing current exploration stage with guidance
    """
    std_ratio = pred_std / max(target_std, 1e-6)
    
    # Define exploration stages based on variance achievement
    if std_ratio < 0.02:
        stage = "🌱 Initial Exploration"
        guidance = "Model starting to learn - expect gradual variance growth"
    elif std_ratio < 0.08:
        stage = "🔍 Early Learning"
        guidance = "Building prediction diversity - on track for healthy exploration"
    elif std_ratio < 0.20:
        stage = "📈 Developing Range"
        guidance = "Good progress - predictions becoming more varied and meaningful"
    elif std_ratio < 0.45:
        stage = "🎯 Mature Learning"
        guidance = "Excellent variance development - approaching target diversity"
    elif std_ratio < 0.70:
        stage = "🏆 Advanced Exploration"
        guidance = "Strong performance - well-distributed predictions across range"
    else:
        stage = "⚡ Full Exploration"
        guidance = "Maximum exploration achieved - predictions span full target range"
    
    # Add epoch-based context
    if epoch < 10:
        context = "Early training phase"
    elif epoch < 30:
        context = "Active learning phase"
    elif epoch < 60:
        context = "Refinement phase"
    else:
        context = "Mature training phase"
    
    return f"{stage} ({std_ratio*100:.1f}% variance, {context}) - {guidance}"


def calculate_training_quality_score(
    final_rmse, baseline_rmse, final_pred_std, target_std, 
    final_val_loss, best_val_loss, epochs_completed, total_epochs,
    gradient_health_score=1.0, convergence_stability=1.0
):
    """Calculate a comprehensive training quality score (0-100)"""
    
    # Component 1: RMSE Improvement (0-25 points)
    rmse_improvement = max(0, (baseline_rmse - final_rmse) / baseline_rmse)
    rmse_score = min(25, rmse_improvement * 50)
    
    # Component 2: Variance Recovery (0-25 points) 
    variance_ratio = final_pred_std / target_std
    if variance_ratio >= 0.7:
        variance_score = 25
    elif variance_ratio >= 0.5:
        variance_score = 20
    elif variance_ratio >= 0.3:
        variance_score = 15
    elif variance_ratio >= 0.15:
        variance_score = 10
    elif variance_ratio >= 0.05:
        variance_score = 5
    else:
        variance_score = 0
    
    # Component 3: Validation Performance (0-20 points)
    val_improvement = max(0, min(1.0, (final_val_loss - best_val_loss) / final_val_loss))
    val_score = 20 * (1 - val_improvement)
    
    # Component 4: Training Efficiency (0-15 points)
    completion_ratio = epochs_completed / total_epochs
    if completion_ratio < 0.3:
        efficiency_score = 15
    elif completion_ratio < 0.6:
        efficiency_score = 12  
    elif completion_ratio < 0.8:
        efficiency_score = 8
    else:
        efficiency_score = 5
    
    # Component 5: Stability (0-15 points)
    stability_score = min(15, gradient_health_score * convergence_stability * 15)
    
    # Total Score
    total_score = rmse_score + variance_score + val_score + efficiency_score + stability_score
    
    # Grade Assignment
    if total_score >= 90:
        grade, quality = "A+", "🏆 EXCEPTIONAL"
    elif total_score >= 85:
        grade, quality = "A", "🌟 EXCELLENT" 
    elif total_score >= 80:
        grade, quality = "A-", "✨ VERY GOOD"
    elif total_score >= 75:
        grade, quality = "B+", "👍 GOOD"
    elif total_score >= 70:
        grade, quality = "B", "👌 SOLID"
    elif total_score >= 65:
        grade, quality = "B-", "📈 ACCEPTABLE"
    elif total_score >= 60:
        grade, quality = "C+", "⚠️ BELOW AVERAGE"
    elif total_score >= 50:
        grade, quality = "C", "⚠️ POOR"
    else:
        grade, quality = "F", "❌ FAILED"
    
    return total_score, grade, quality, {
        "rmse_improvement": rmse_improvement,
        "variance_ratio": variance_ratio,
        "val_improvement": val_improvement,
        "completion_ratio": completion_ratio,
        "scores": [rmse_score, variance_score, val_score, efficiency_score, stability_score]
    }


def log_training_summary(
    final_rmse, baseline_rmse, final_pred_std, target_std,
    final_val_loss, best_val_loss, epochs_completed, total_epochs,
    config_save_dir=None, logger=None
):
    """Log comprehensive training performance summary"""
    
    # Calculate quality score
    score, grade, quality, breakdown = calculate_training_quality_score(
        final_rmse, baseline_rmse, final_pred_std, target_std,
        final_val_loss, best_val_loss, epochs_completed, total_epochs
    )
    
    # Main summary
    logger.info("=" * 80)
    logger.info("🎯 FINAL TRAINING PERFORMANCE SUMMARY")
    logger.info("=" * 80)
    logger.info(f"🏅 OVERALL TRAINING GRADE: {grade} ({score:.1f}/100)")
    logger.info(f"🎭 QUALITY ASSESSMENT: {quality}")
    logger.info("")
    
    # Detailed metrics
    logger.info("📊 DETAILED PERFORMANCE BREAKDOWN:")
    logger.info(f"   🎯 Final RMSE: {final_rmse:.4f} (Baseline: {baseline_rmse:.4f})")
    logger.info(f"   📈 RMSE Improvement: {breakdown['rmse_improvement']:.1%}")
    logger.info(f"   🔄 Variance Recovery: {breakdown['variance_ratio']:.1%} of target")
    logger.info(f"   ✅ Validation Stability: {(1-breakdown['val_improvement']):.1%}")
    logger.info(f"   ⚡ Training Efficiency: {breakdown['completion_ratio']:.1%} epochs used")
    logger.info("")
    
    # Component scores
    logger.info("🏗️ COMPONENT SCORES:")
    score_names = ["RMSE", "Variance", "Validation", "Efficiency", "Stability"]
    score_maxes = [25, 25, 20, 15, 15]
    for name, score_val, max_val in zip(score_names, breakdown['scores'], score_maxes):
        logger.info(f"   {name}: {score_val:.1f}/{max_val}")
    logger.info("")
    
    # Recommendations
    if score >= 85:
        logger.info("🚀 RECOMMENDATIONS: Excellent training! This model is production-ready.")
    elif score >= 75:
        logger.info("👍 RECOMMENDATIONS: Good training with minor areas for improvement.")
    elif score >= 60:
        logger.info("⚠️ RECOMMENDATIONS: Acceptable but needs improvement.")
    else:
        logger.info("❌ RECOMMENDATIONS: Training needs significant improvement.")
    
    if config_save_dir:
        logger.info(f"💾 Model artifacts saved to: {config_save_dir}")
    logger.info("=" * 80)
    
    return score, grade


def aggressive_memory_cleanup():
    """Comprehensive memory cleanup"""
    import gc
    import torch
    
    # Multiple garbage collection passes
    for _ in range(3):
        gc.collect()
    
    # Clear PyTorch caches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # Force Python to release memory back to OS
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except:
        pass


def monitor_fantasy_predictions(pred1, target1, epoch, batch_idx, train_loader, logger):
    """Smart monitoring that tracks exploration progress"""
    
    monitor_freq = max(200, len(train_loader) // 8)  # Less frequent monitoring
    if batch_idx % monitor_freq == 0:
        pred_std = float(torch.std(pred1.detach()))
        pred_mean = float(torch.mean(pred1.detach()))
        target_std = float(torch.std(target1.detach()))
        target_mean = float(torch.mean(target1.detach()))
        
        pred_min = float(torch.min(pred1.detach()))
        pred_max = float(torch.max(pred1.detach()))
        target_min = float(torch.min(target1.detach()))
        target_max = float(torch.max(target1.detach()))
        
        std_ratio = pred_std / max(target_std, 1e-6)
        
        # SMART logging based on exploration progress
        if batch_idx % 5000 == 0:  # Detailed logging every 1000 batches
            logger.info(f"🎯 Fantasy Monitor - Epoch {epoch+1}, Batch {batch_idx}:")
            logger.info(f"   Pred: μ={pred_mean:.1f}, σ={pred_std:.3f}, range=[{pred_min:.1f}, {pred_max:.1f}]")
            logger.info(f"   Target: μ={target_mean:.1f}, σ={target_std:.3f}, range=[{target_min:.1f}, {target_max:.1f}]")
            logger.info(f"   Exploration progress: {std_ratio:.1%} of target variance")
        
        # BALANCED warning system - only warn if truly problematic
        if pred_std < 0.05:  # Only warn for severe collapse
            logger.warning(f"⚠️ Severe collapse detected - Epoch {epoch+1}, Batch {batch_idx}: "
                          f"Pred std={pred_std:.4f} | Target std={target_std:.3f}")
        elif pred_std < 0.5 and batch_idx % 1000 == 0:  # Progress tracking
            if std_ratio < 0.05:
                logger.info(f"🔍 Early exploration - Epoch {epoch+1}: variance at {std_ratio:.1%} of target")
            else:
                logger.info(f"📈 Exploration progressing - Epoch {epoch+1}: variance at {std_ratio:.1%} of target")
        
        return {
            "healthy": pred_std > 0.01,  # Very lenient health check
            "pred_std": pred_std,
            "target_std": target_std,
            "std_ratio": std_ratio,
            "exploration_stage": "early" if std_ratio < 0.1 else "developing" if std_ratio < 0.3 else "mature"
        }
    
    return {"healthy": True, "exploration_stage": "monitoring"}




def preprocess_nba_features(X_branches, logger=None):
    """BULLETPROOF NBA feature preprocessing - NEVER removes features from small branches"""
    processed_branches = []
    
    for i, X in enumerate(X_branches):
        if logger:
            logger.info(f"🏀 Preprocessing NBA branch {i}: shape {X.shape}")
        
        df = pd.DataFrame(X)
        original_cols = df.shape[1]
        
        # BULLETPROOF FIX: Absolutely NO processing for small branches
        if df.shape[0] <= 10:  # Increased threshold to be extra safe
            # For small branches, do NOTHING except fill NaNs and ensure float32
            if logger:
                logger.info(f"   Small branch detected - preserving ALL {original_cols} features (ZERO processing)")
            df = df.fillna(0.0)
            processed_branches.append(df.values.astype(np.float32))
            
            if logger:
                logger.info(f"   Final NBA branch shape: {df.shape} (preserved {original_cols}/{original_cols} features, 100.0% retention)")
            continue  # Skip ALL processing below
            
        # Only for larger branches (>10 samples), do MINIMAL processing
        if logger:
            logger.info(f"   Large branch detected - applying minimal processing")
        
        try:
            # 1. Only remove TRULY constant columns with extreme caution
            constant_mask = (df.std() < 1e-12) & (df.nunique() == 1)  # Much stricter
            truly_constant = constant_mask.sum()
            
            # NEVER remove all features - require at least 5 features to remain
            if truly_constant > 0 and (df.shape[1] - truly_constant) >= 5:
                df = df.loc[:, ~constant_mask]
                if logger:
                    logger.info(f"   Removed {truly_constant} truly constant columns")
            elif truly_constant > 0:
                if logger:
                    logger.info(f"   Skipping constant removal - would leave <5 features")
        except Exception as e:
            if logger:
                logger.warning(f"   Constant removal failed: {e}, keeping all features")
        
        try:
            # 2. Very conservative outlier clipping
            for col in df.columns:
                if df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                    q_low, q_high = df[col].quantile([0.0001, 0.9999])  # Even more conservative
                    if q_high > q_low:
                        outlier_count = ((df[col] < q_low) | (df[col] > q_high)).sum()
                        if outlier_count > 0:
                            df[col] = df[col].clip(q_low, q_high)
                            if outlier_count > 10 and logger:
                                logger.debug(f"   Clipped {outlier_count} extreme outliers in {col}")
        except Exception as e:
            if logger:
                logger.warning(f"   Outlier clipping failed: {e}")
        
        try:
            # 3. Very conservative correlation removal
            if df.shape[1] > 30:  # Only if we have >30 features
                corr_matrix = df.corr().abs()
                upper_triangle = corr_matrix.where(
                    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
                )
                to_drop = [col for col in upper_triangle.columns 
                          if (upper_triangle[col] > 0.995).any()]  # Even higher threshold
                
                # Only drop if we'll still have many features
                if len(to_drop) > 0 and (df.shape[1] - len(to_drop)) >= 15:
                    df = df.drop(columns=to_drop)
                    if logger:
                        logger.info(f"   Removed {len(to_drop)} highly correlated features")
        except Exception as e:
            if logger:
                logger.warning(f"   Correlation removal failed: {e}")
        
        # Final cleanup
        df = df.fillna(0.0)
        
        # Emergency protection
        if df.shape[1] == 0:
            if logger:
                logger.error(f"   EMERGENCY: Branch {i} became empty! Creating dummy feature.")
            df = pd.DataFrame({'dummy_feature': [0.0] * df.shape[0]})
        
        final_cols = df.shape[1]
        retention_pct = (final_cols / original_cols) * 100
        
        if logger:
            logger.info(f"   Final NBA branch shape: {df.shape} (preserved {final_cols}/{original_cols} features, {retention_pct:.1f}% retention)")
        
        processed_branches.append(df.values.astype(np.float32))
    
    return processed_branches


def get_nba_optimized_params(model_params):
    """Balanced parameters for large-scale datasets with broad exploration"""
    
    # BALANCED learning parameters - not too aggressive for large datasets
    model_params["learning_rate"] = 1e-4    # 8e-5
    model_params["weight_decay"] = 1e-5     # 5e-6
    model_params["batch_size"] = 32         # 24        
    model_params["max_grad_norm"] = 5.0  
    
    # DataLoader configuration (keep same)
    model_params["num_workers"] = 0
    model_params["prefetch_factor"] = None
    model_params["persistent_workers"] = False
    model_params["pin_memory"] = False
    
    # MODERATE architecture - let the large dataset drive learning
    model_params["branch_hidden_size"] = 48    # 64
    model_params["combined_hidden_size"] = 96  # 128
    model_params["shared_dropout"] = 0.15      # 0.12
    
    # Multi-task setup encouraging exploration
    model_params["task1_weight"] = 1.0              
    model_params["task2_weight"] = 0.3         
    model_params["task2_warmup_epochs"] = 8   
    
    # EXPLORATION-FOCUSED diversity - let the model explore broadly
    model_params["huber_beta"] = 1.2           # 1.2
    model_params["var_penalty"] = 0.08         # 0.05 
    model_params["min_pred_std"] = 1.5         # 0.8 / 2.0
    model_params["target_std_ratio"] = 0.4     # 0.5
    
    # EXPLORATION-FRIENDLY training schedule
    model_params["warmup_epochs"] = 3        
    model_params["early_stopping_patience"] = 25   # 30
    model_params["min_delta"] = 0.0001
    model_params["num_epochs"] = 100   # 75
    
    return model_params




# TRAIN AND RUN FUNCTIONS


def train_general_model_fpwl_2(
    df,
    feature_columns,
    target_variable,
    model_type,  
    model_params=None,
    test_size=0.2,
    random_state=42,
    categorical_columns=None,
    load_model_flag=True, 
    save_model_flag=True,
    dataset_config=None,
    aligned_data=None,
    custom_target_variable=None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler_amp = GradScaler() if model_params.get("use_amp", True) else None
    logger.info(f"📦 Using device: {device}")
    logger.info("🔁 Starting multi-branch training")
    
    # FIXED: Apply optimized parameters
    model_params = get_nba_optimized_params(model_params)

    global player_profiles, team_profiles

    if dataset_config is None:
        raise ValueError("❌ dataset_config must be provided to train_general_model_fpwl_2")

    # Profile Section Handling
    profile_section = dataset_config.get("profile_section")
    if not profile_section:
        profile_section = "teams" if "standard_team_id" in df.columns else "players"

    model_name = dataset_config.get("model_name", f"{profile_section}_model")
    model_save_path = dataset_config.get("save_model_path", f"saved_models/{profile_section}/{model_name}.pt")
    save_dir = os.path.dirname(model_save_path)
    profile_save_json = dataset_config.get("profile_save_json", f"saved_profiles/players_json/{profile_section}.json")
    profile_save_parquet = dataset_config.get("profile_save_parquet", f"saved_profiles/players_parquet/{profile_section}.parquet")
    profile_tracking = dataset_config.get("profile_tracking", False)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(profile_save_json), exist_ok=True)
    os.makedirs(os.path.dirname(profile_save_parquet), exist_ok=True)

    # FIXED: Sample weights computation
    sample_weights = None
    if isinstance(df, pd.DataFrame) and "standard_season" in df.columns:
        try:
            def season_to_weight(season_str):
                try:
                    base_year = int(season_str.split("-")[0])
                    current_year = 2025
                    alpha = 0.3  # Reduced decay rate for more balanced weights
                    return np.exp(-alpha * (current_year - base_year))
                except Exception:
                    return 1.0

            df["standard_season"] = df["standard_season"].apply(
                lambda x: x[0] if isinstance(x, list) and len(x) > 0 else x
            )
            sample_weights = df["standard_season"].apply(season_to_weight).values
            logger.info(f"✅ Computed recency-based sample weights. Sample: {sample_weights[:5]}")
        except Exception as e:
            logger.error(f"❌ Error computing sample weights: {e}")
            sample_weights = None

    if sample_weights is None:
        sample_weights = model_params.get("sample_weights", None)

    # Profile configuration
    standard_id_prefixes = [
        "standard_player_id", "standard_team_id", "standard_group_id",
        "standard_off_player_id", "standard_def_player_id"
    ]
    profile_key = None
    profile_id_column = None

    for feature in dataset_config.get("context_id_features", []):
        if feature in standard_id_prefixes:
            profile_key = (
                "group" if feature == "standard_group_id"
                else "team" if feature == "standard_team_id"
                else "player"
            )
            profile_id_column = feature
            break

    if not profile_id_column:
        for feature, possible_names in dataset_config.get("column_mappings", {}).items():
            if feature in standard_id_prefixes and any(name in df.columns for name in possible_names):
                profile_key = "team" if feature == "standard_team_id" else "player"
                profile_id_column = feature
                break

    profile_store = team_profiles if profile_key == "team" else player_profiles

    # FIXED: Early model loading check
    if load_model_flag:
        try:
            model = load_model(model_name, save_dir).to(device)
            logger.info(f"📦 Loaded existing model from: {os.path.join(save_dir, model_name)}.pt")
            return model, None, None, None
        except FileNotFoundError:
            logger.info("🔁 No existing model found — proceeding to train a new one.")

    # FIXED: Multi-branch training logic
    if not model_params.get("multi_branch", False) or "multi_branch_data" not in model_params:
        raise ValueError("❌ This function requires multi_branch mode with multi_branch_data")

    logger.info("🧠 Multi-branch data detected. Training using aligned dataset arrays.")
    
    X_branches, y_multi = model_params["multi_branch_data"]
    target1 = y_multi[:, 0]
    target2 = y_multi[:, 1]
    
    context_inputs = model_params["context_inputs"]
    aligned_data = model_params.get("aligned_data", [])
    datasets = model_params.get("datasets", [])

    logger.info(f"🎯 Initial target stats → Task1: len={len(target1)}, NaNs={np.isnan(target1).sum()}")
    logger.info(f"🎯 Initial target stats → Task2: len={len(target2)}, NaNs={np.isnan(target2).sum()}")

    # FIXED: Data alignment and preprocessing
    if not aligned_data:
        raise ValueError("❌ 'aligned_data' missing in model_params. Cannot perform soft alignment.")

    # MEMORY-OPTIMIZED DATA ALIGNMENT - FIXED VERSION
    logger.info(f"🔄 Performing GRANULARITY-AWARE soft alignment for target '{target_variable}'...")

    # Step 1: Analyze data granularity per branch
    logger.info("🔍 Analyzing data granularity per branch...")
    branch_granularities = []

    for i, df_branch in enumerate(aligned_data):
        if "standard_player_id" not in df_branch.columns:
            logger.warning(f"⚠️ Branch {i} missing 'standard_player_id', marking as unknown granularity")
            branch_granularities.append("unknown")
            continue
            
        # Standardize player IDs
        df_branch["standard_player_id"] = df_branch["standard_player_id"].apply(
            lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
        )
        
        unique_players = df_branch["standard_player_id"].nunique()
        total_rows = len(df_branch)
        rows_per_player = total_rows / unique_players if unique_players > 0 else 0
        
        # Determine granularity
        if rows_per_player <= 1.1:  # Allow small tolerance for missing data
            granularity = "player_level"
        else:
            granularity = "game_level"
            
        branch_granularities.append(granularity)
        
        dataset_key = datasets[i] if i < len(datasets) else f"branch_{i}"
        logger.info(f"Branch {i} ({dataset_key}): {unique_players} players, {total_rows} rows, {rows_per_player:.1f} rows/player")

    # Step 2: Determine target granularity
    target_granularity = "game_level"  # We want to preserve game-level data
    player_level_branches = [i for i, g in enumerate(branch_granularities) if g == "player_level"]
    game_level_branches = [i for i, g in enumerate(branch_granularities) if g == "game_level"]

    logger.info(f"🎯 Target granularity: {target_granularity}")
    logger.info(f"   Player-level branches: {len(player_level_branches)}")
    logger.info(f"   Game-level branches: {len(game_level_branches)}")

    # Step 3: Find players that appear in ANY branch (union instead of intersection) - FIXED VERSION
    all_players = set()
    source_players = set()

    # First, get players from the source dataset (for targets)
    source_idx = model_params.get("y_source_dataset_index", 0)
    if source_idx < len(aligned_data):
        source_df = aligned_data[source_idx].copy()
        if "standard_player_id" in source_df.columns:
            source_df["standard_player_id"] = source_df["standard_player_id"].apply(
                lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
            )
            source_players = set(source_df["standard_player_id"].unique())
            logger.info(f"Source dataset has {len(source_players)} players")

    # Then collect all players from all branches
    for i, df_branch in enumerate(aligned_data):
        if "standard_player_id" not in df_branch.columns:
            continue
            
        df_branch["standard_player_id"] = df_branch["standard_player_id"].apply(
            lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
        )
        
        branch_players = set(df_branch["standard_player_id"].unique())
        all_players = all_players.union(branch_players)

    # CRITICAL FIX: Use players that exist in the source dataset (for targets) AND in at least one other branch
    common_players = source_players.intersection(all_players) if source_players else all_players

    logger.info(f"Players in source dataset: {len(source_players)}")
    logger.info(f"Players across all branches: {len(all_players)}")
    logger.info(f"Players to use (source ∩ all): {len(common_players)}")

    # If we still have too few players, relax further
    if len(common_players) < 50:  # Minimum threshold
        logger.warning(f"Only {len(common_players)} players found, using all source players")
        common_players = source_players if source_players else all_players

    # FIXED: Create target lookup from source dataset
    source_df = aligned_data[source_idx].copy()

    # Filter source to common players only
    if "standard_player_id" in source_df.columns:
        source_df["standard_player_id"] = source_df["standard_player_id"].apply(
            lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
        )
        source_df = source_df[source_df["standard_player_id"].isin(common_players)]
    else:
        raise ValueError("No standard_player_id found in source dataset")

    # Create target lookup: player_id -> target_value (using mean for multiple games)
    if target_variable not in source_df.columns:
        logger.error(f"❌ Target variable '{target_variable}' not found in source dataset")
        raise ValueError(f"Target variable '{target_variable}' missing from source")

    # Build target lookup with per-player aggregation
    target_lookup = source_df.groupby("standard_player_id")[target_variable].agg(['mean', 'count']).reset_index()
    target_lookup.columns = ["standard_player_id", "target_mean", "target_count"]

    # FIXED: Global normalization stats from source
    target_vals = source_df[target_variable].dropna().astype(float)
    global_mean = float(target_vals.mean())
    global_std = float(target_vals.std()) if target_vals.std() > 0 else 1.0

    # CRITICAL: Delete source_df immediately after getting what we need
    del source_df, target_vals
    aggressive_memory_cleanup()

    # Store global stats
    model_params["task1_global_mean"] = global_mean
    model_params["task1_global_std"] = global_std
    logger.info(f"📊 Global Task1 stats — mean={global_mean:.3f}, std={global_std:.3f}")

    # MEMORY-EFFICIENT: Process branches ONE AT A TIME - FIXED VERSION
    new_X_branches = []
    new_y_task1 = []
    new_y_task2 = []

    total_branches = len(aligned_data)
    logger.info(f"🔄 Processing {total_branches} branches with memory optimization...")

    for i, df_branch in enumerate(aligned_data):
        dataset_key = datasets[i] if i < len(datasets) else f"branch_{i}"
        branch_granularity = branch_granularities[i]
        
        # Progress tracking for branch processing
        if total_branches > 1:
            branch_progress = (i + 1) / total_branches * 100
            logger.info(f"🔄 Processing branch {i+1}/{total_branches} ({branch_progress:.1f}%): {dataset_key} - {branch_granularity}")
        else:
            logger.info(f"Processing branch {i} ({dataset_key}) - {branch_granularity}...")
        
        if "standard_player_id" not in df_branch.columns:
            logger.warning(f"⚠️ Branch {i} missing 'standard_player_id', skipping.")
            continue

        # CRITICAL FIX: Ensure standardization happens on a copy
        df_work = df_branch.copy()
        df_work["standard_player_id"] = df_work["standard_player_id"].apply(
            lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
        )

        # Filter to common players only
        df_filtered = df_work[df_work["standard_player_id"].isin(common_players)].copy()
        del df_work  # Free immediately
        
        if len(df_filtered) == 0:
            logger.warning(f"⚠️ No common players in branch {i}")
            del df_filtered
            continue

        # Handle granularity conversion based on working logic
        if branch_granularity == "player_level" and target_granularity == "game_level":
            logger.info(f"Keeping branch {i} at game-level")
            # For player-level branches, we use them as-is since they contain season aggregates
        elif branch_granularity == "game_level" and target_granularity == "game_level":
            logger.info(f"Keeping branch {i} at game-level")
            # Perfect match - use as-is
        else:
            logger.info(f"Keeping branch {i} at {branch_granularity}")

        # Merge with target lookup to broadcast targets to all rows
        merged_df = df_filtered.merge(target_lookup, on="standard_player_id", how="left")
        del df_filtered  # Free immediately
        
        # Use the mean target value for each player (broadcast to all their games)
        merged_df[target_variable] = merged_df["target_mean"]
        
        before_count = len(merged_df)

        # Handle task2 variable
        dataset_config_branch = DATASET_CONFIGS_2.get(dataset_key, {})
        task2_var = dataset_config_branch.get("target_variable_config", {}).get("variable")

        if task2_var and task2_var in merged_df.columns:
            merged_df = merged_df.dropna(subset=[target_variable, task2_var])
        else:
            merged_df = merged_df.dropna(subset=[target_variable])
            if task2_var:
                merged_df[task2_var] = np.nan

        after_count = len(merged_df)
        logger.info(f"Branch {i} ('{dataset_key}'): kept {after_count}/{before_count} rows after alignment.")

        # Feature extraction - same as working version
        if isinstance(feature_columns, dict):
            features = feature_columns.get(dataset_key, [])
        elif isinstance(feature_columns, list):
            features = feature_columns[i] if isinstance(feature_columns[0], list) else feature_columns
        else:
            logger.error(f"❌ Unexpected feature_columns type: {type(feature_columns)}")
            features = []

        # Robust feature processing
        available_features = [f for f in features if f in merged_df.columns]
        if len(available_features) != len(features):
            missing_features = set(features) - set(available_features)
            logger.warning(f"⚠️ Branch {i} missing features: {missing_features}")

        if not available_features:
            logger.warning(f"⚠️ No valid features for branch {i}, skipping")
            del merged_df
            continue

        X = merged_df[available_features].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
        y1_branch = merged_df[target_variable].astype(np.float32).values

        # Task1 stats tracking
        if "task1_branch_stats" not in model_params:
            model_params["task1_branch_stats"] = {}
        model_params["task1_branch_stats"][dataset_key] = {
            "mean": float(global_mean), 
            "std": float(global_std)
        }

        # Task2 processing - same as working version
        if task2_var and task2_var in merged_df.columns:
            vals = merged_df[task2_var].astype(float).values
            mean_val = np.nanmean(vals)
            std_val = np.nanstd(vals) if np.nanstd(vals) > 0 else 1.0
            y2_branch = ((vals - mean_val) / std_val).astype(np.float32)
            
            if "task2_branch_stats" not in model_params:
                model_params["task2_branch_stats"] = {}
            model_params["task2_branch_stats"][dataset_key] = {
                "mean": float(mean_val), 
                "std": float(std_val)
            }
        else:
            y2_branch = np.full(len(y1_branch), np.nan, dtype=np.float32)

        new_X_branches.append(X)
        new_y_task1.append(y1_branch)
        new_y_task2.append(y2_branch)
        
        logger.info(f"Branch {i} final arrays: X={X.shape}, y1={len(y1_branch)}, y2={len(y2_branch)}")
        
        # CRITICAL: Free merged_df immediately
        del merged_df, X, y1_branch, y2_branch
        
        # Cleanup after every 2 branches
        if i % 2 == 0:
            aggressive_memory_cleanup()

    # Final cleanup of intermediate variables
    del target_lookup
    aggressive_memory_cleanup()

    # Update arrays with processed data
    if not new_X_branches:
        logger.error("❌ No branches processed successfully")
        raise ValueError("No valid branches after alignment")
        
    # MEMORY-EFFICIENT: Process features one branch at a time
    logger.info("🔧 Preprocessing features with memory optimization...")
    X_branches = []
    
    for i, X in enumerate(new_X_branches):
        # Process one branch at a time
        processed_X = preprocess_nba_features([X], logger)[0]
        X_branches.append(processed_X.astype(np.float32))  # Ensure float32
        
        # Clear original immediately
        new_X_branches[i] = None
    
    # Clear the list
    del new_X_branches
    aggressive_memory_cleanup()
    
    # MEMORY-EFFICIENT: Concatenate targets
    logger.info("🔧 Concatenating targets with memory optimization...")
    target1 = np.concatenate(new_y_task1).astype(np.float32)
    target2 = np.concatenate(new_y_task2).astype(np.float32)
    
    # Clear intermediate lists immediately
    del new_y_task1, new_y_task2
    aggressive_memory_cleanup()

    # Detailed debugging info
    logger.info("🔍 DEBUGGING GRANULARITY-AWARE SOFT ALIGNMENT:")
    total_samples = len(target1)
    # Store for later use in model saving
    model_params["total_training_samples"] = total_samples 
    logger.info(f"Total samples preserved: {total_samples}")
    logger.info(f"Target1 NaNs: {np.isnan(target1).sum()}")
    logger.info(f"Target2 NaNs: {np.isnan(target2).sum()}")
    
    # Verify we didn't lose massive amounts of data
    expected_minimum = sum(len(df) for df in aligned_data) // 10  # At least 10% should be preserved
    if total_samples < expected_minimum:
        logger.warning(f"⚠️ Only preserved {total_samples} samples, expected at least {expected_minimum}")
    else:
        logger.info(f"✅ Successfully preserved {total_samples} samples with granularity-aware alignment")

    logger.info(f"✅ Completed granularity-aware soft alignment.")

    # FIXED: Data validation
    for i, X in enumerate(X_branches):
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(f"❌ Branch {i} is empty after preprocessing: shape={X.shape}")
        if np.isnan(X).any() or np.isinf(X).any():
            logger.warning(f"⚠️ Branch {i} contains NaNs or Infs.")

    if np.isnan(target1).any() or np.isinf(target1).any():
        raise ValueError("❌ Target 1 contains NaNs or Infs.")

    logger.info("🔧 Ensuring proper tensor dtype consistency...")
    
    # Fix X_branches dtypes
    for i, X in enumerate(X_branches):
        if X.dtype != np.float32:
            logger.warning(f"Converting branch {i} from {X.dtype} to float32")
            X_branches[i] = X.astype(np.float32)
    
    # Fix target dtypes
    if target1.dtype != np.float32:
        logger.warning(f"Converting target1 from {target1.dtype} to float32")
        target1 = target1.astype(np.float32)
    
    if target2.dtype != np.float32:
        logger.warning(f"Converting target2 from {target2.dtype} to float32") 
        target2 = target2.astype(np.float32)
    
    logger.info("✅ Dtype consistency validation complete")

    # MEMORY-EFFICIENT CONTEXT INPUT PROCESSING
    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    logger.info("🔧 Processing context inputs efficiently...")
    
    for name in list(context_inputs.keys()):
        values = context_inputs[name]
        
        if isinstance(values, list):
            values = np.array(values, dtype=object)
        elif isinstance(values, str):
            values = np.array([values] * len(target1))
        elif not isinstance(values, (np.ndarray, torch.Tensor)):
            logger.warning(f"⚠️ Unexpected context format for '{name}': {type(values)} — dropping.")
            del context_inputs[name]
            continue

        # FIXED: Handle 2D arrays properly
        if hasattr(values, '__len__') and len(values) != len(target1):
            logger.warning(f"⚠️ Context '{name}' length mismatch: {len(values)} vs {len(target1)} - fixing")
            
            if len(values) < len(target1):
                if len(values) > 0:
                    padding_needed = len(target1) - len(values)
                    
                    # CRITICAL FIX: Handle 2D arrays correctly
                    if isinstance(values, np.ndarray) and values.ndim == 2:
                        # For 2D arrays, repeat the last row
                        last_row = values[-1:] # Keep as 2D (1, 20)
                        padding = np.repeat(last_row, padding_needed, axis=0)  # Shape: (padding_needed, 20)
                        values = np.concatenate([values, padding], axis=0)  # Concatenate along first axis
                        logger.info(f"✅ Fixed 2D context '{name}' from {values.shape[0]-padding_needed} to {values.shape[0]} rows")
                    
                    elif isinstance(values, np.ndarray) and values.ndim == 1:
                        # For 1D arrays, check if elements are arrays
                        if len(values) > 0 and hasattr(values[0], '__len__') and not isinstance(values[0], str):
                            # Array of arrays (object array)
                            last_value = values[-1]
                            padding = [last_value] * padding_needed
                            values = np.concatenate([values, padding])
                        else:
                            # Simple 1D array of scalars
                            last_value = values[-1]
                            padding = np.full(padding_needed, last_value)
                            values = np.concatenate([values, padding])
                    
                    else:
                        # Fallback for other types
                        last_value = values[-1]
                        padding = [last_value] * padding_needed
                        if isinstance(values, np.ndarray):
                            values = np.concatenate([values, padding])
                        else:
                            values = list(values) + padding
                            values = np.array(values)
                else:
                    # Empty array - create appropriate zeros
                    if isinstance(values, np.ndarray) and values.ndim == 2:
                        # Create 2D zeros matching the second dimension
                        second_dim = values.shape[1] if values.shape[1] > 0 else 20
                        values = np.zeros((len(target1), second_dim), dtype=values.dtype)
                    else:
                        values = np.zeros(len(target1), dtype=int)
            else:
                # Simple truncation - preserve dimensionality
                values = values[:len(target1)]
            
            logger.info(f"✅ Fixed context '{name}' length to {len(values)}")

        context_inputs[name] = values
        
        # Periodic cleanup during context processing
        if len(context_inputs) % 3 == 0:
            aggressive_memory_cleanup()

    # MEMORY-EFFICIENT TRAIN/TEST SPLIT
    shared_idx = np.arange(len(target1))
    train_idx, test_idx = train_test_split(shared_idx, test_size=test_size, random_state=random_state)

    train_branches, test_branches = [], []
    for i, X in enumerate(X_branches):
        if X.shape[0] == len(target1):
            train_branches.append(X[train_idx].astype(np.float32))
            test_branches.append(X[test_idx].astype(np.float32))
        else:
            # Handle soft-aligned branches
            train_branches.append(X.astype(np.float32))
            test_branches.append(X.astype(np.float32))
        
        # Clear original to free memory
        X_branches[i] = None

    # Clear original list
    del X_branches
    aggressive_memory_cleanup()

    # FIXED: Scaling with proper directory
    scalers = {}
    for i, (train_X, test_X) in enumerate(zip(train_branches, test_branches)):
        scaler = StandardScaler()
        train_branches[i] = scaler.fit_transform(train_X)
        if test_X is not None and test_X.shape[0] > 0:
            test_branches[i] = scaler.transform(test_X)
        scalers[model_params["datasets"][i]] = scaler

    # Save scalers to SAME directory as model configs (to be created later)
    model_params["scalers"] = scalers  # Store in model_params for later saving
    logger.info(f"✅ Stored {len(scalers)} scalers in model_params for later saving")

    # Save scalers
    scaler_dir = os.path.join(save_dir, "scalers")
    os.makedirs(scaler_dir, exist_ok=True)
    for key, scaler in scalers.items():
        path = os.path.join(scaler_dir, f"{key}_scaler.pkl")
        with open(path, "wb") as f:
            pickle.dump(scaler, f)

    # FIXED: Target preparation
    train_target1 = target1[train_idx]
    train_target2 = target2[train_idx]
    test_target1 = target1[test_idx]
    test_target2 = target2[test_idx]

    logger.info(f"📊 Data Quality Analysis:")
    logger.info(f"   Train samples: {len(train_target1)}, Test samples: {len(test_target1)}")

    # Target distribution analysis
    percentiles = np.percentile(train_target1, [5, 25, 50, 75, 95])
    logger.info(f"   Target distribution: P5={percentiles[0]:.1f}, Q1={percentiles[1]:.1f}, "
            f"Med={percentiles[2]:.1f}, Q3={percentiles[3]:.1f}, P95={percentiles[4]:.1f}")

    # Feature quality per branch
    for i, X in enumerate(train_branches):  # FIX: Use train_branches instead
        zero_ratio = np.mean(X == 0)
        feature_var = np.mean(np.var(X, axis=0))
        logger.info(f"   Branch {i}: {zero_ratio:.1%} zeros, avg feature variance: {feature_var:.3f}")

    # Class imbalance check
    high_performers = np.sum(train_target1 > np.percentile(train_target1, 80))
    logger.info(f"   High performers (>P80): {high_performers}/{len(train_target1)} ({100*high_performers/len(train_target1):.1f}%)")

    train_y = (train_target1, train_target2)
    test_y = (test_target1, test_target2)

    mean1, std1 = np.nanmean(train_target1), np.nanstd(train_target1)
    mean2, std2 = np.nanmean(train_target2), np.nanstd(train_target2)

    logger.info(f"🎯 Target statistics:")
    logger.info(f"🎯 Task 1 → Mean: {mean1:.2f}, Std: {std1:.2f}")
    logger.info(f"🎯 Task 2 → Mean: {mean2:.2f}, Std: {std2:.2f}")

    # FIXED: Context splitting
    train_context, test_context = {}, {}
    for name, tensor in context_inputs.items():
        if len(tensor) >= len(target1):
            try:
                train_context[name] = tensor[train_idx]
                test_context[name] = tensor[test_idx]
            except IndexError as e:
                logger.error(f"❌ Split failed for context '{name}': {e}")

    # FIXED: Sample weights - use total_samples instead of deleted variables
    if sample_weights is not None and len(sample_weights) == len(train_target1) + len(test_target1):
        train_weights = sample_weights[train_idx]
        test_weights = sample_weights[test_idx]
    else:
        # Create balanced weights based on final data
        train_weights = np.ones(len(train_target1))
        test_weights = np.ones(len(test_target1))
        logger.info("✅ Using uniform sample weights for training")

    # FIXED: Dataset creation
    final_train_branches = train_branches
    # Adaptive architecture sizing based on feature count
    avg_features = np.mean([X.shape[1] for X in final_train_branches])
    model_params["branch_hidden_size"] = max(64, min(128, int(avg_features * 2)))
    model_params["combined_hidden_size"] = max(128, min(256, int(avg_features * 4)))

    logger.info(f"🏗️ Adaptive architecture: avg_features={avg_features:.1f}, "
            f"branch_hidden={model_params['branch_hidden_size']}, "
            f"combined_hidden={model_params['combined_hidden_size']}")
    
    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
    
    used_branch_indices = list(range(len(train_branches)))

    train_ds = MultiBranchDataset(
        branches=final_train_branches,
        targets=train_y,
        context_inputs=train_context,
        sample_weights=train_weights,
        max_context_len=20,
        used_branch_indices=used_branch_indices
    )

    test_ds = MultiBranchDataset(
        branches=[test_branches[i] for i in used_branch_indices],
        targets=test_y,
        context_inputs=test_context,
        sample_weights=test_weights,
        max_context_len=20
    )

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    # DataLoaders
    train_loader = DataLoader(
        train_ds, 
        batch_size=model_params["batch_size"],  # Use adaptive batch size
        shuffle=True, 
        pin_memory=False,
        num_workers=0,
        prefetch_factor=None,
        persistent_workers=False,
        drop_last=True
    )

    test_loader = DataLoader(
        test_ds,  
        batch_size=64,  # INCREASED from 16
        shuffle=False, 
        pin_memory=False,
        num_workers=0,
        prefetch_factor=None,
        persistent_workers=False,
        drop_last=False
    )

    # FIXED: Model parameter validation before training
    logger.info("🔍 Validating model parameters before creation...")

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
    
    # Validate final_train_branches instead of X_branches (which was deleted)
    if not final_train_branches:
        logger.error("❌ No final_train_branches available for model creation")
        return None, None, None, None

    if len(final_train_branches) == 0:
        logger.error("❌ Empty final_train_branches list")
        return None, None, None, None

    # Validate branch dimensions
    for i, X in enumerate(final_train_branches):
        if X.shape[0] == 0:
            logger.error(f"❌ Branch {i} has 0 samples: {X.shape}")
            return None, None, None, None
        if X.shape[1] == 0:
            logger.error(f"❌ Branch {i} has 0 features: {X.shape}")
            return None, None, None, None
        logger.debug(f"✅ Branch {i} validation passed: {X.shape}")

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    # Validate context configurations
    full_context_config = model_params.get("context_id_configs", {})
    if model_params.get("context_inputs") and not full_context_config:
        logger.warning("⚠️ Context inputs expected but context_id_configs is empty")
        # Don't fail, just warn - model can work without context features

    # Validate targets
    if len(target1) == 0:
        logger.error("❌ No target1 data available")
        return None, None, None, None

    # Log validation summary
    total_features = sum(X.shape[1] for X in final_train_branches)
    total_samples = sum(X.shape[0] for X in final_train_branches)
    logger.info(f"✅ Model parameter validation passed:")
    logger.info(f"   Branches: {len(final_train_branches)}")
    logger.info(f"   Total features: {total_features}")
    logger.info(f"   Total samples: {total_samples}")
    logger.info(f"   Context configs: {len(full_context_config)}")
    logger.info(f"   Train target1 samples: {len(train_target1)}")

    # PRE-MODEL CLEANUP - CRITICAL FOR MEMORY
    logger.info("🧹 Performing pre-model cleanup to reduce memory before model creation...")
    
    # Clear any remaining large variables
    if 'aligned_data' in locals():
        aligned_data.clear()  # Clear list content
        del aligned_data
    
    # Aggressive cleanup before model creation
    aggressive_memory_cleanup()
    
    # Emergency check before model creation
    mem = psutil.virtual_memory()
    if mem.percent > 95:
        logger.warning(f"🚨 High memory before model creation: {mem.percent:.1f}%")
        # Force additional cleanup
        time.sleep(2)
        aggressive_memory_cleanup()
        mem = psutil.virtual_memory()
        logger.info(f"📊 After pre-model cleanup: {mem.percent:.1f}%")

    # FIXED: Model configuration
    branch_configs_tuples = [
        (X.shape[1], model_params.get("branch_hidden_size", 128), model_params.get("dropout", 0.1))
        for X in final_train_branches
    ]

    # FIXED: Model creation
    torch.cuda.empty_cache()
    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    model = CombinedNetwork(
        branch_configs=branch_configs_tuples,
        combined_hidden_size=model_params.get("combined_hidden_size", 256),
        output_size=1,
        context_id_configs=full_context_config,
        activation_fn=model_params.get("activation_fn", nn.ReLU),
        shared_dropout=model_params.get("shared_dropout", 0.15),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"🏗️ Model Architecture: {total_params:,} total params, {trainable_params:,} trainable")

    # Analyze branch capacity
    for i, (input_size, hidden_size, dropout) in enumerate(branch_configs_tuples):
        capacity_ratio = hidden_size / input_size
        logger.info(f"   Branch {i}: {input_size}→{hidden_size} features (ratio: {capacity_ratio:.2f})")

    # Memory footprint
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    logger.info(f"   Model size: {model_size_mb:.1f} MB")

    # Model initialization
    def better_weight_init(m):
        if isinstance(m, nn.Linear):
            # Xavier init with smaller scale for stability
            nn.init.xavier_uniform_(m.weight, gain=0.3)  # SMALLER gain
            if m.bias is not None:
                # Smaller bias initialization
                fan_in = m.weight.size(1)
                bound = 0.05 / math.sqrt(fan_in) if fan_in > 0 else 0.01
                nn.init.uniform_(m.bias, -bound, bound)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1)

    model.apply(better_weight_init)

    # Output layer bias initialization
    with torch.no_grad():
        for name, module in model.output_layer_task1.named_modules():
            if isinstance(module, nn.Linear) and module.out_features == 1:
                # Very conservative initialization
                nn.init.normal_(module.weight, mean=0.0, std=0.001)  # MUCH smaller std
                module.bias.fill_(float(mean1))
                logger.info(f"🎯 Initialized Task1 final layer: weight_std=0.01, bias={mean1:.3f}")
                break
        
        # Zero out task2 head completely
        for name, module in model.output_layer_task2.named_modules():
            if isinstance(module, nn.Linear) and module.out_features == 1:
                nn.init.xavier_uniform_(module.weight, gain=0.1)  # Small but non-zero
                module.bias.fill_(float(mean2) if 'mean2' in locals() and not np.isnan(mean2) else 0.0)
                break

    # FIXED: Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=model_params.get("learning_rate", 1e-4),
        weight_decay=model_params.get("weight_decay", 1e-5),
        betas=(0.9, 0.999),
        eps=1e-8
    )

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, 
        start_factor=0.8,      # Start at 80% of target LR (much higher)
        total_iters=2          # Reach full LR in just 2 epochs (much faster)
    )
    
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode="min", 
        factor=0.7,
        patience=8,
        verbose=True,
        min_lr=1e-7
    )

    # FIXED: Training variables
    best_val_loss = float("inf")
    patience = model_params.get("early_stopping_patience", 25)
    min_delta = model_params.get("min_delta", 0.0001)
    epochs_without_improvement = 0
    best_model_state = None

    baseline_rmse = np.sqrt(np.nanmean((train_target1 - np.nanmean(train_target1)) ** 2))
    logger.info(f"📊 Baseline RMSE: {baseline_rmse:.4f}")

    # FIXED: Training loop
    use_amp = isinstance(scaler_amp, torch.cuda.amp.grad_scaler.GradScaler)

    total_epochs = model_params.get("num_epochs", 100)
    logger.info(f"🏃‍♂️ Starting training for {total_epochs} epochs")

    logger.info(f"🎯 Early stopping config: patience={patience}, min_delta={min_delta}")
    
    for epoch in range(total_epochs):
        # ENHANCED EMERGENCY MEMORY CHECK
        mem = psutil.virtual_memory()
        if mem.percent > 92:  # Start warning earlier
            logger.warning(f"🚨 HIGH MEMORY: RAM at {mem.percent:.1f}% - forcing cleanup before epoch {epoch+1}")
            aggressive_memory_cleanup()
            # Re-check after cleanup
            mem = psutil.virtual_memory()
            if mem.percent > 98:  # More reasonable threshold
                logger.warning(f"⚠️ Very high memory: {mem.percent:.1f}% - continuing with caution")
                break
            else:
                logger.info(f"✅ Memory reduced to {mem.percent:.1f}% after cleanup")
    
        model.train()
        
        # Progress tracking for epochs
        if epoch == 0:
            logger.info("🚀 Beginning training...")
        elif (epoch + 1) % 10 == 0 or epoch == total_epochs - 1:
            epoch_progress = (epoch + 1) / total_epochs * 100
            logger.info(f"📈 Training progress: Epoch {epoch+1}/{total_epochs} ({epoch_progress:.1f}%)")

        model_healthy = check_model_health(model, epoch, optimizer, logger)
        if not model_healthy and epoch > 10:
            logger.error("🛑 Model health issues detected - consider stopping")
        
        epoch_loss_sum = 0.0
        epoch_loss1_sum = 0.0
        epoch_loss2_sum = 0.0
        num_samples = 0
        
        sse_task1 = 0.0
        n_task1 = 0
        
        pred_sum = 0.0
        pred_sq_sum = 0.0
        pred_count = 0

        for batch_idx, batch in enumerate(train_loader):
            inputs = [batch["branches"][i].to(device) for i in used_branch_indices]
            target1 = batch["target_task1"].to(device)
            target2 = batch["target_task2"].to(device)
            grad_norm = 0.0

            # FIXED: Context handling
            context_kwargs = {}
            for k in model.context_keys:
                val = batch.get(k)
                if val is None:
                    # Create placeholder tensor on correct device
                    val = torch.zeros((len(target1), 1), dtype=torch.long, device=device)
                else:
                    if isinstance(val, torch.Tensor):
                        if val.ndim == 1:
                            val = val.unsqueeze(1)
                        val = val.to(device)
                    else:
                        # Convert to tensor if not already
                        val = torch.tensor(val, dtype=torch.long, device=device)
                        if val.ndim == 1:
                            val = val.unsqueeze(1)
                context_kwargs[k] = val

            optimizer.zero_grad(set_to_none=True)

            # FIXED: Forward pass with proper autocast
            with torch.amp.autocast('cuda', enabled=use_amp):
                pred1, pred2 = model(inputs, **context_kwargs)
                
                # Monitor predictions FIRST to get pred_std
                #monitor_result = monitor_fantasy_predictions(pred1, target1, epoch, batch_idx, train_loader, logger)
                monitor_result = {"healthy": True}

                # NOW we can use pred_std from monitor_result
                '''if epoch < 10 and monitor_result.get("pred_std", 0) < 0.5:
                    with torch.no_grad():
                        pred_std = monitor_result.get("pred_std", 0)
                        noise_scale = 0.1 * (0.5 - pred_std) / 0.5
                        pred1 = pred1 + torch.randn_like(pred1) * noise_scale
                        if batch_idx % 1000 == 0:
                            logger.info(f"🔧 Temporary noise injection: {noise_scale:.4f}")'''
                
                # THEN do clamping and collapse check
                target_min, target_max = float(target1.min()), float(target1.max())
                margin = (target_max - target_min) * 0.2
                pred1 = torch.clamp(pred1, min=target_min - margin, max=target_max + margin)
                
                # Check for collapse
                reset_occurred = check_and_reset_on_collapse(model, pred1, target1, epoch, batch_idx, logger, mean1)
                if reset_occurred:
                    continue

                # Loss calculation
                fantasy_loss_fn = FantasyPointsLoss(
                    huber_beta=model_params.get("huber_beta", 1.5),
                    diversity_weight=model_params.get("var_penalty", 0.01),
                    min_std=model_params.get("min_pred_std", 1.0),
                    target_std_ratio=model_params.get("target_std_ratio", 0.3)
                )

                loss1, loss2, diversity_loss = fantasy_loss_fn(
                    pred1, pred2, target1, target2, batch.get("sample_weight")
                )

                # Task2 warmup
                warm_frac = min(1.0, (epoch + 1) / max(1, model_params.get("task2_warmup_epochs", 10)))
                task2_weight = model_params.get("task2_weight", 0.1)
                effective_task2_weight = task2_weight * warm_frac

                total_loss_batch = loss1 + effective_task2_weight * loss2 + diversity_loss

                # Loss validation
                if not torch.isfinite(total_loss_batch):
                    logger.warning(f"⚠️ Non-finite loss: {total_loss_batch.item()}, skipping batch")
                    continue

                # Backward pass with CONSISTENT gradient handling
                if use_amp:
                    scaler_amp.scale(total_loss_batch).backward()
                    scaler_amp.unscale_(optimizer)
                    
                    # Check for NaN/Inf gradients
                    has_nan_inf = False
                    for param in model.parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                has_nan_inf = True
                                break
                    
                    if has_nan_inf:
                        if batch_idx % 2000 == 0:
                            logger.warning(f"⚠️ NaN/Inf in gradients, skipping batch")
                        optimizer.zero_grad()
                        scaler_amp.update()
                        continue
                    
                    # CONSISTENT gradient clipping and skipping
                    max_grad_norm = model_params.get("max_grad_norm", 5.0)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 
                        max_grad_norm,
                        norm_type=2.0
                    )
                    
                    # Only skip on extremely large gradients (unified threshold)
                    if grad_norm > max_grad_norm * 3:  # Skip if >3x the clipping threshold
                        if batch_idx % 1000 == 0:
                            logger.warning(f"⚠️ Extreme gradient: {grad_norm:.2f}, skipping")
                        optimizer.zero_grad()
                        scaler_amp.update()
                        continue
                    
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                    
                else:
                    total_loss_batch.backward()
                    
                    # Check for NaN/Inf gradients
                    has_nan_inf = False
                    for param in model.parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                has_nan_inf = True
                                break
                    
                    if has_nan_inf:
                        if batch_idx % 2000 == 0:
                            logger.warning(f"⚠️ NaN/Inf in gradients, skipping batch")
                        optimizer.zero_grad()
                        continue
                    
                    # CONSISTENT gradient clipping and skipping (same as AMP path)
                    max_grad_norm = model_params.get("max_grad_norm", 5.0)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 
                        max_grad_norm
                    )
                    
                    # Only skip on extremely large gradients (same threshold as AMP)
                    if grad_norm > max_grad_norm * 3:  # Skip if >3x the clipping threshold
                        if batch_idx % 1000 == 0:
                            logger.warning(f"⚠️ Extreme gradient: {grad_norm:.2f}, skipping")
                        optimizer.zero_grad()
                        continue
                    
                    optimizer.step()

                # Learning progress logging AFTER gradient calculation
                if batch_idx % 5000 == 0:
                    pred_std = float(torch.std(pred1.detach()))
                    target_std = float(torch.std(target1.detach()))
                    std_ratio = pred_std / target_std
                    
                    logger.info(f"📊 Learning Progress - Epoch {epoch+1}, Batch {batch_idx}:")
                    logger.info(f"   Pred std: {pred_std:.4f} (target: {target_std:.2f})")
                    logger.info(f"   Pred mean: {float(torch.mean(pred1.detach())):.2f}")
                    logger.info(f"   Pred range: {float(torch.max(pred1.detach()) - torch.min(pred1.detach())):.3f}")
                    logger.info(f"   Std ratio: {std_ratio:.4f}")
                    logger.info(f"   Gradient norm: {grad_norm:.2f}")
                    logger.info(f"   Loss: {total_loss_batch.item():.4f}")
                    
                    # Progress milestones
                    if pred_std > 2.0:
                        logger.info(f"   🎉 MILESTONE: Reached 2.0 std! ({std_ratio*100:.1f}% of target)")
                    elif pred_std > 1.0:
                        logger.info(f"   🎯 Good progress: {std_ratio*100:.1f}% of target variance")
                    elif pred_std > 0.5:
                        logger.info(f"   📈 Building momentum: {std_ratio*100:.1f}% of target")
                    else:
                        logger.info(f"   ⬆️ Still building: {std_ratio*100:.1f}% of target")

                # Metrics accumulation
                bs = target1.size(0)
                num_samples += bs
                epoch_loss_sum += total_loss_batch.item() * bs
                epoch_loss1_sum += loss1.item() * bs
                epoch_loss2_sum += loss2.item() * bs

                sse_task1 += torch.sum((pred1.squeeze() - target1)**2).item()
                n_task1 += bs

                pred_sum += pred1.detach().sum().item()
                pred_sq_sum += (pred1.detach()**2).sum().item()
                pred_count += pred1.numel()

                # Logging
                if batch_idx % 1000 == 0:  # CHANGED from 500 to 100
                    logger.info(f"🧪 Epoch {epoch+1} Batch {batch_idx} → "
                            f"Loss1={loss1.item():.4f}, Loss2={loss2.item():.4f}, "
                            f"Div={diversity_loss.item():.4f}, Total={total_loss_batch.item():.4f}")
                    
                    # ENHANCED memory cleanup in training loop
                    if batch_idx % 25 == 0:  # More frequent cleanup
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    
                    # Emergency memory check during training
                    if batch_idx % 1000 == 0:
                        mem = psutil.virtual_memory()
                        if mem.percent > 95:
                            logger.warning(f"🚨 High memory during training: {mem.percent:.1f}%")
                            aggressive_memory_cleanup()

        # Epoch metrics
        epoch_loss = epoch_loss_sum / max(1, num_samples)
        epoch_loss1 = epoch_loss1_sum / max(1, num_samples)
        epoch_loss2 = epoch_loss2_sum / max(1, num_samples)
        epoch_rmse = float(np.sqrt(sse_task1 / max(1, n_task1)))

        # Task2 learning monitor
        task2_samples = np.sum(~np.isnan(train_target2))
        task2_learning_ratio = task2_samples / len(train_target2) if len(train_target2) > 0 else 0

        if task2_learning_ratio > 0.1:  # Only log if we have meaningful task2 data
            task2_status = "🔥" if epoch_loss2 < 1.0 else "📈" if epoch_loss2 < 5.0 else "⚠️"
            logger.info(f"{task2_status} Task2: Loss={epoch_loss2:.4f}, Coverage={task2_learning_ratio:.1%}, Weight={effective_task2_weight:.3f}")

        # Enhanced learning dynamics
        current_lr = optimizer.param_groups[0]['lr']
        if pred_count > 0:
            pred_std_epoch = float(np.sqrt(pred_sq_sum / pred_count - (pred_sum / pred_count) ** 2))
        else:
            pred_std_epoch = 0.0
            logger.warning(f"⚠️ No predictions accumulated in epoch {epoch+1}")
        target_std_train = float(np.std(train_target1))

        # Learning velocity (how much predictions changed)
        if epoch > 0 and hasattr(model, '_last_epoch_pred_mean'):
            pred_velocity = abs(pred_sum / pred_count - model._last_epoch_pred_mean)
            convergence_indicator = "📈" if pred_velocity > 0.1 else "📉" if pred_velocity < 0.01 else "➡️"
        else:
            pred_velocity = 0.0
            convergence_indicator = "🆕"

        model._last_epoch_pred_mean = pred_sum / pred_count

        # Variance recovery ratio
        variance_recovery = pred_std_epoch / target_std_train
        recovery_status = "🎯" if variance_recovery > 0.7 else "📈" if variance_recovery > 0.4 else "⚠️"

        logger.info(f"{convergence_indicator} Epoch {epoch+1} Summary:")
        logger.info(f"   Combined Loss: {epoch_loss:.4f} | Task1: {epoch_loss1:.4f} | Task2: {epoch_loss2:.4f}")
        logger.info(f"   RMSE: {epoch_rmse:.4f} | LR: {current_lr:.2e}")
        logger.info(f"   {recovery_status} Pred variance: {pred_std_epoch:.3f} ({variance_recovery:.1%} of target)")
        logger.info(f"   Learning velocity: {pred_velocity:.3f} | Batches processed: {num_samples//model_params['batch_size']}")

        # Track overall exploration progress for the epoch
        if pred_count > 0:
            epoch_pred_std = float(np.sqrt(pred_sq_sum / pred_count - (pred_sum / pred_count) ** 2))
            epoch_exploration = track_exploration_progress(epoch_pred_std, target_std_train, epoch)
            logger.info(f"📊 Epoch {epoch+1} Exploration: {epoch_exploration}")
            
            # Provide milestone feedback
            epoch_std_ratio = epoch_pred_std / max(target_std_train, 1e-6)
            if epoch_std_ratio > 0.05 and not hasattr(model, '_hit_5_percent'):
                logger.info("🎉 Milestone: Achieved 5% variance exploration!")
                model._hit_5_percent = True
            elif epoch_std_ratio > 0.15 and not hasattr(model, '_hit_15_percent'):
                logger.info("🎉 Milestone: Achieved 15% variance exploration!")
                model._hit_15_percent = True
            elif epoch_std_ratio > 0.35 and not hasattr(model, '_hit_35_percent'):
                logger.info("🎉 Milestone: Achieved 35% variance exploration - Excellent progress!")
                model._hit_35_percent = True

        # Collapse monitoring
        if pred_count > 1:
            mean_pred = pred_sum / pred_count
            var_pred = max(0.0, pred_sq_sum / pred_count - mean_pred * mean_pred)
            pred_std_epoch = float(np.sqrt(var_pred))
            
            variance_ratio = pred_std_epoch / target_std_train
            if variance_ratio < 0.02:  # Less than 2% of target
                logger.warning(f"⚠️ Low variance warning — std={pred_std_epoch:.2f} ({variance_ratio*100:.1f}% of target)")
            elif variance_ratio < 0.05:  # Less than 5% but more than 2%
                logger.info(f"📈 Building variance — std={pred_std_epoch:.2f} ({variance_ratio*100:.1f}% of target)")
            else:
                logger.info(f"✅ Healthy variance — std={pred_std_epoch:.2f} ({variance_ratio*100:.1f}% of target)")
            
            if variance_ratio < 0.005 and epoch > 10:  # Less than 0.5% of target AND after epoch 10
                logger.error("❌ Task1 predictions collapsed — aborting training.")
                logger.error(f"   Variance ratio: {variance_ratio:.4f} ({variance_ratio*100:.2f}% of target)")
                break
            elif pred_std_epoch < 2.0 and epoch > 5:
                logger.warning(f"⚠️ Task1 predictions low variance — std={pred_std_epoch:.2f} ({variance_ratio*100:.1f}% of target)")

        # Scheduler
        if epoch < model_params.get("warmup_epochs", 5):
            warmup_scheduler.step()

        total_grad_norm = 0.0
        zero_grad_count = 0
        large_grad_count = 0
        param_count = 0

        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                total_grad_norm += grad_norm
                param_count += 1
                
                if grad_norm < 1e-6:
                    zero_grad_count += 1
                elif grad_norm > 10.0:
                    large_grad_count += 1

        avg_grad_norm = total_grad_norm / max(1, param_count)
        grad_health = "🟢" if avg_grad_norm > 0.001 and large_grad_count == 0 else "🟡" if avg_grad_norm > 1e-5 else "🔴"

        logger.info(f"{grad_health} Gradient Health: avg_norm={avg_grad_norm:.2e}, "
                f"dead_params={zero_grad_count}/{param_count}, large_grads={large_grad_count}")

        # FIXED: Validation
        if test_loader is not None:
            model.eval()
            val_loss = 0.0
            all_preds1, all_targets1 = [], []

            with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
                for batch in test_loader:
                    inputs = [batch["branches"][i].to(device) for i in used_branch_indices]
                    target1 = batch["target_task1"].to(device)
                    target2 = batch["target_task2"].to(device)

                    context_kwargs = {}
                    for k in model.context_keys:
                        val = batch.get(k, torch.zeros((len(target1), 1), dtype=torch.long))
                        if isinstance(val, torch.Tensor):
                            if val.ndim == 1:
                                val = val.unsqueeze(1)
                        context_kwargs[k] = val.to(device)

                    pred1, pred2 = model(inputs, **context_kwargs)

                    # Calculate validation loss
                    criterion = nn.SmoothL1Loss(reduction='mean')
                    loss1 = criterion(pred1.squeeze(), target1)
                    valid_mask2 = ~torch.isnan(target2)
                    loss2 = criterion(pred2[valid_mask2].squeeze(), target2[valid_mask2]) if valid_mask2.any() else torch.tensor(0.0)

                    batch_loss = loss1 + effective_task2_weight * loss2
                    val_loss += batch_loss.item() * target1.size(0)

                    all_preds1.append(pred1.detach().cpu())
                    all_targets1.append(target1.detach().cpu())

            # FIXED: Validation metrics
            all_preds1 = torch.cat(all_preds1).view(-1).numpy()
            all_targets1 = torch.cat(all_targets1).view(-1).numpy()

            val_loss /= len(test_loader.dataset)
            val_rmse = float(np.sqrt(np.mean((all_preds1 - all_targets1) ** 2)))
            val_mae = float(np.mean(np.abs(all_preds1 - all_targets1)))
            
            ss_res = np.sum((all_targets1 - all_preds1) ** 2)
            ss_tot = np.sum((all_targets1 - np.mean(all_targets1)) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

            logger.info(f"📉 Validation Loss: {val_loss:.4f}")
            logger.info(f"✅ Task 1 RMSE: {val_rmse:.4f}, MAE: {val_mae:.4f}, R²: {r2:.4f}")

            if epoch % 5 == 0:  # Only every 5 epochs to avoid spam
                # Prediction quality analysis
                pred_range = all_preds1.max() - all_preds1.min()
                target_range = all_targets1.max() - all_targets1.min()
                range_ratio = pred_range / target_range if target_range > 0 else 0
                
                # Error analysis by prediction magnitude
                low_preds = all_preds1 < np.percentile(all_preds1, 33)
                mid_preds = (all_preds1 >= np.percentile(all_preds1, 33)) & (all_preds1 <= np.percentile(all_preds1, 67))
                high_preds = all_preds1 > np.percentile(all_preds1, 67)
                
                low_mae = np.mean(np.abs(all_preds1[low_preds] - all_targets1[low_preds]))
                mid_mae = np.mean(np.abs(all_preds1[mid_preds] - all_targets1[mid_preds]))
                high_mae = np.mean(np.abs(all_preds1[high_preds] - all_targets1[high_preds]))
                
                # Bias analysis
                overall_bias = np.mean(all_preds1 - all_targets1)
                bias_direction = "📈 Over-predicting" if overall_bias > 0.5 else "📉 Under-predicting" if overall_bias < -0.5 else "🎯 Well-calibrated"
                
                logger.info(f"🔍 Prediction Analysis (Epoch {epoch+1}):")
                logger.info(f"   Range coverage: {range_ratio:.1%} | Bias: {overall_bias:+.2f} ({bias_direction})")
                logger.info(f"   MAE by tier: Low={low_mae:.2f}, Mid={mid_mae:.2f}, High={high_mae:.2f}")

            # FIXED: Collapse check for validation
            val_pred_std = np.std(all_preds1)
            if val_pred_std < 2.0:
                logger.warning(f"⚠️ Validation predictions collapsing — std={val_pred_std:.2f}")

            # FIXED: Early stopping with collapse monitoring
            collapse_epochs = getattr(model, '_collapse_count', 0)
            
            if monitor_result and not monitor_result.get('healthy', True):
                collapse_epochs += 1
                model._collapse_count = collapse_epochs
                
                if collapse_epochs >= 3:
                    logger.error("❌ Model collapsed for 3+ epochs - aborting training")
                    break
            else:
                model._collapse_count = 0

            # LR scheduler - delay plateau reduction
            if epoch >= 8:
                plateau_scheduler.step(val_loss)

            logger.info(f"🔍 Debug: val_loss={val_loss:.6f}, best_val_loss={best_val_loss:.6f}")
            logger.info(f"🔍 Debug: improvement_threshold={best_val_loss - min_delta:.6f}")
            logger.info(f"🔍 Debug: would_improve={val_loss < (best_val_loss - min_delta)}")

            # Early stopping with better logging
            improvement_threshold = best_val_loss - min_delta
            logger.info(f"🔍 Early stopping check: val_loss={val_loss:.6f}, best={best_val_loss:.6f}, threshold={improvement_threshold:.6f}")

            if val_loss < improvement_threshold:  # Meaningful improvement
                improvement = best_val_loss - val_loss
                best_val_loss = val_loss
                best_model_state = model.state_dict()
                epochs_without_improvement = 0
                logger.info(f"✅ Validation loss improved by {improvement:.6f} — saving model state.")
                logger.info(f"🔄 Reset early stopping counter to 0")
            else:
                epochs_without_improvement += 1
                logger.info(f"⏳ No improvement for {epochs_without_improvement}/{patience} epochs")
                
                if epochs_without_improvement >= patience:
                    logger.warning(f"🛑 Early stopping triggered after {epochs_without_improvement} epochs without improvement")
                    logger.warning(f"   Best val loss: {best_val_loss:.6f}, Current: {val_loss:.6f}")
                    break

        # Memory cleanup
        if epoch % 2 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            # Performance tracking every 10 epochs
            if epoch % 10 == 0:
                memory_used = psutil.Process().memory_info().rss / 1024**2  # MB
                gpu_memory = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
                logger.info(f"💾 Memory: RAM={memory_used:.0f}MB, GPU={gpu_memory:.0f}MB")

        if epoch % 2 == 0:  # Every 2 epochs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Memory status check
            memory_used = psutil.Process().memory_info().rss / 1024**2  # MB
            if memory_used > 8000:  # More than 8GB
                logger.warning(f"⚠️ High memory usage: {memory_used:.0f}MB")

    # FIXED: Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info("✅ Restored best model weights.")

    full_context_config = model_params.get("context_id_configs", {})
    
    # Store branch configs for saving
    branch_configs_tuples = [
        (X.shape[1], model_params.get("branch_hidden_size", 96), model_params.get("dropout", 0.1))
        for X in final_train_branches
    ]
    model_params["branch_configs"] = branch_configs_tuples
    
    # Store branch feature sets
    if "branch_feature_sets" not in model_params:
        # Create from feature_config if available
        if isinstance(feature_columns, dict):
            model_params["branch_feature_sets"] = [
                feature_columns.get(dataset, []) 
                for dataset in model_params.get("datasets", [])
            ]
        else:
            # Fallback: assume feature_columns is a list of lists
            model_params["branch_feature_sets"] = feature_columns if isinstance(feature_columns, list) else []

    # FIXED: Model saving
    ENABLE_MODEL_SAVE = True

    try:
        if ENABLE_MODEL_SAVE and save_model_flag:
            logger.info("💾 Starting enhanced model saving with all configurations...")
            
            # Prepare model_params with required data
            model_params["context_inputs"] = context_inputs
            model_params["final_train_branches"] = final_train_branches
            model_params["trained_on_rows"] = model_params.get("total_training_samples", len(train_target1) + len(test_target1))
            model_params["target_variable"] = target_variable
            
            # Save all config files and vocabs
            config_save_dir, model_key = save_model_configs_and_vocabs_enhanced(
                model_params=model_params,
                context_inputs=context_inputs,
                final_train_branches=final_train_branches,
                target_variable=target_variable,
                logger=logger
            )
            
            # Save the actual model weights to the same directory
            model_weights_path = os.path.join(config_save_dir, "model.pt")
            torch.save(model.state_dict(), model_weights_path)
            logger.info(f"✅ Saved model weights to {model_weights_path}")
            
            # Prepare comprehensive metadata for backward compatibility
            if isinstance(feature_columns, dict):
                feature_columns_metadata = {
                    dataset_key: feature_columns.get(dataset_key, [])
                    for dataset_key in model_params.get("datasets", [])
                }
            elif isinstance(feature_columns, list):
                if all(isinstance(sub, list) for sub in feature_columns):
                    flat_list = [col for sub in feature_columns for col in sub]
                    feature_columns_metadata = list(sorted(set(flat_list)))
                else:
                    feature_columns_metadata = list(sorted(set(feature_columns)))
            else:
                feature_columns_metadata = {}

            dataset_names_metadata = model_params.get("datasets", [])

            # Save enhanced metadata for backward compatibility
            enhanced_metadata = {
                "dataset_names": dataset_names_metadata,
                "feature_columns": feature_columns_metadata,
                "target_variable": target_variable,
                "model_type": model_type,
                "trained_on_rows": len(train_target1) + len(test_target1),
                "task1_stats": {
                    "mean": float(mean1),
                    "std": float(std1)
                },
                "branch_configs": branch_configs_tuples,
                "context_configs": full_context_config,
                "model_key": model_key,
                "config_save_dir": config_save_dir
            }
            
            # Save to both new and old locations for compatibility
            old_style_path = os.path.join(os.path.dirname(model_save_path), f"{model_name}.pt")
            torch.save(model.state_dict(), old_style_path)
            
            metadata_path = os.path.join(config_save_dir, "enhanced_metadata.json")
            with open(metadata_path, "w") as f:
                json.dump(enhanced_metadata, f, indent=2)
            
            # Validate all required files are present
            required_files = ["model.pt", "context_config.json", "feature_config.json", "branch_configs.json", "meta.json"]
            missing_files = [f for f in required_files if not os.path.exists(os.path.join(config_save_dir, f))]
            
            if missing_files:
                logger.error(f"❌ Missing required files: {missing_files}")
                raise ValueError(f"Model saving incomplete - missing files: {missing_files}")
            
            # Check for vocab files
            vocab_files = [f for f in os.listdir(config_save_dir) if f.endswith("_vocab.json")]
            logger.info(f"✅ Found {len(vocab_files)} vocab files in {config_save_dir}")
            
            logger.info(f"🎉 Model and all configurations successfully saved to: {config_save_dir}")
            logger.info(f"🔗 Backward compatibility model saved to: {old_style_path}")
        
    except Exception as e:
        logger.error(f"❌ Enhanced model saving failed: {e}")
        import traceback
        logger.error(f"❌ Traceback: {traceback.format_exc()}")
        # Continue without crashing
        pass

    logger.info("🎉 Training completed successfully!")
    
    # TRAINING PERFORMANCE SUMMARY
    final_pred_std = pred_std_epoch if 'pred_std_epoch' in locals() else 1.0
    final_rmse = epoch_rmse if 'epoch_rmse' in locals() else baseline_rmse
    final_val_loss = val_loss if 'val_loss' in locals() else float('inf')
    epochs_completed = epoch + 1 if 'epoch' in locals() else total_epochs
    
    score, grade = log_training_summary(
        final_rmse=final_rmse,
        baseline_rmse=baseline_rmse, 
        final_pred_std=final_pred_std,
        target_std=target_std_train,
        final_val_loss=final_val_loss,
        best_val_loss=best_val_loss,
        epochs_completed=epochs_completed,
        total_epochs=total_epochs,
        config_save_dir=config_save_dir if 'config_save_dir' in locals() else None,
        logger=logger
    )
    
    return model, scalers, {"train_rmse": epoch_rmse, "val_rmse": val_rmse if 'val_rmse' in locals() else None, "quality_score": score, "grade": grade}, {}




def run_specific_target_multi_model(
    datasets,
    column_mappings,
    feature_columns,
    target_dataset_keys,
    target_variable_config,
    model_type="classification",
    model_params=None,
    fetch_params=None,
    preprocess_params=None,
    merge_config=None,
    test_size=0.2,
    random_state=42,
    dataset_parameter_map=None,
    target_encoders=None,
    frequency_maps=None,
    scaler=None,
    skip_training=False,
    load_from_parquet=False,
    parquet_dir="saved_parquets_fpwl",
    seasons=["2024-25"]
):
    """
    Comprehensive function that handles both dataset fetching/processing AND model training.
    
    Key functionality:
    1. Fetches/loads datasets from API or Parquet
    2. Performs data preprocessing and feature extraction
    3. Aligns datasets using player-season combinations
    4. Creates multi-task targets for each dataset
    5. Processes context features and builds embeddings
    6. Exports processed data to CSV/Parquet
    7. Trains multi-branch neural network model
    """
    logger.info("🚀 Starting comprehensive multi-branch model pipeline")
    
    if fetch_params is None:
        fetch_params = {}
    if preprocess_params is None:
        preprocess_params = {}
    if merge_config is None:
        merge_config = {}

    target_variable = target_variable_config["variable"]
    target_type = target_variable_config["type"]
    target_transformation = target_variable_config.get("transformation")

    dataframes = {}
    feature_sets = []
    vocab_maps = {}

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    # ========================================
    # PHASE 1: DATASET FETCHING AND LOADING
    # ========================================

    total_datasets = len(datasets)
    logger.info(f"📊 Starting processing of {total_datasets} datasets")

    for idx, dataset_key in enumerate(datasets):
        # Progress tracking for multiple datasets
        if total_datasets > 1:
            progress = (idx + 1) / total_datasets * 100
            logger.info(f"🔄 Processing dataset {idx+1}/{total_datasets} ({progress:.1f}%): {dataset_key}")
        else:
            logger.info(f"🔍 Processing dataset: {dataset_key}")

        dataset_config = DATASET_CONFIGS_2[dataset_key]
        this_column_mapping = column_mappings[dataset_key]
        this_fetch_params = dataset_config.get("fetch_params", {}).copy()
        preprocess_params = dataset_config.get("preprocess_params", {}).copy() 

        # Load from Parquet or fetch from API
        if load_from_parquet:
            try:
                dataset_df = load_parquet_dataset(dataset_key, seasons=seasons, save_dir=parquet_dir)
                logger.info(f"📥 Loaded dataset '{dataset_key}' from seasons {seasons} (shape={dataset_df.shape})")

                # Log target variable presence for debugging
                target_cfg = dataset_config.get("target_variable_config", {})
                target_var1 = "nba_fantasy_pts_fantasywidgetresult"  # Task 1 target
                target_var2 = target_cfg.get("variable")  # Task 2 target

                logger.info(f"🧠 Target config for '{dataset_key}' → task1: '{target_var1}', task2: '{target_var2}'")

                for col in [target_var1, target_var2]:
                    if isinstance(col, str) and col in dataset_df.columns:
                        col_vals = dataset_df[col]
                        logger.info(
                            f"🎯 Dataset '{dataset_key}' → target column '{col}' stats: "
                            f"len={len(col_vals)}, NaNs={col_vals.isna().sum()}, "
                            f"min={col_vals.min(skipna=True):.2f}, max={col_vals.max(skipna=True):.2f}"
                        )
                    elif isinstance(col, str):
                        logger.warning(f"⚠️ Target column '{col}' not found in dataset '{dataset_key}'")

            except FileNotFoundError as e:
                logger.error(str(e))
                continue
        else:
            # Fetch from API
            dataset_df = fetch_general_dataset_fpwl(
                dataset_key=dataset_key,
                column_mapping=this_column_mapping,
                other_params=this_fetch_params,
                dataset_parameter_map=dataset_parameter_map,
                dataset_config=dataset_config,
                preprocess_params=preprocess_params  
            )

        # Clean duplicate columns
        if dataset_df.columns.duplicated().any():
            duplicated_columns = dataset_df.columns[dataset_df.columns.duplicated()].tolist()
            logger.warning(f"⚠️ Duplicate columns found after fetch: {duplicated_columns}. Dropping.")
            dataset_df = dataset_df.loc[:, ~dataset_df.columns.duplicated()]

        logger.debug(f"✅ Fetched dataset shape for {dataset_key}: {dataset_df.shape}")

        # ========================================
        # PHASE 2: DATASET-SPECIFIC PREPROCESSING (INSIDE LOOP)
        # ========================================

        # Custom preprocessing for play-by-play V2 datasets
        if dataset_key in ("playbyplayv2_playbyplay", "playbyplayv2_playbyplay_teams"):
            logger.info(f"🛠️ Custom preprocessing for {dataset_key}")
            try:
                dataset_df = preprocess_playbyplay_data(dataset_df)
                dynamic_features = get_dynamic_feature_columns(dataset_df)
                logger.info(f"✅ Extracted dynamic features: {dynamic_features}")
            except Exception as e:
                logger.error(f"❌ Error during play-by-play preprocessing: {e}")
                continue

        # Custom preprocessing for play-by-play V3 datasets
        if dataset_key in ("playbyplayv3_playbyplay", "playbyplayv3_playbyplay_teams"):
            logger.info(f"🛠️ Custom preprocessing for {dataset_key}")
            try:
                dataset_df = preprocess_playbyplayv3(dataset_df)
            except Exception as e:
                logger.error(f"❌ Error during play-by-play V3 preprocessing: {e}")
                continue

        # Add dynamic inactive player columns for boxscore datasets
        if dataset_key.startswith("boxscore") and "playerstats" in dataset_key:
            inactive_cols = [col for col in dataset_df.columns if col.startswith("inactive_player_")]
            logger.info(f"➕ Appending {len(inactive_cols)} dynamic inactive_player_* columns to features")
            dataset_config["feature_columns"] = list(dict.fromkeys(dataset_config["feature_columns"] + inactive_cols))

        if dataset_key.startswith("boxscore") and "teamstats" in dataset_key:
            inactive_cols = [col for col in dataset_df.columns if col.startswith("inactive_player_")]
            logger.info(f"➕ Appending {len(inactive_cols)} dynamic inactive_player_* columns to features")
            dataset_config["feature_columns"] = list(dict.fromkeys(dataset_config["feature_columns"] + inactive_cols))

        # Handle fantasy point generation for play-by-play datasets (ONLY IF NOT PARQUET)
        if not load_from_parquet:  # ← FIXED: Skip in parquet mode
            if target_variable == "cumulative_fantasy_points":
                logger.info("🧮 Calculating cumulative fantasy points per game (V2 format)")
                game_ids = dataset_df["standard_game_id"].unique()
                logger.info(f"🔁 Processing {len(game_ids)} unique games.")

                fantasy_points_dfs = [
                    calculate_fantasy_points_playbyplayv2(
                        dataset_df[dataset_df["standard_game_id"] == game_id].copy(),
                        column_mappings
                    )
                    for game_id in game_ids if not dataset_df[dataset_df["standard_game_id"] == game_id].empty
                ]

                if not fantasy_points_dfs:
                    logger.error("❌ No fantasy points data generated. Skipping dataset.")
                    return

                fantasy_points_df = pd.concat(fantasy_points_dfs, ignore_index=True)
                dataset_df = dataset_df.merge(
                    fantasy_points_df,
                    on=["standard_game_id", "eventnum", "standard_player1_id"],
                    how="left",
                    suffixes=("", "_dup")
                )

                # Clean duplicate columns from merge
                duplicate_columns = [col for col in dataset_df.columns if col.endswith("_dup")]
                if duplicate_columns:
                    logger.warning(f"🧹 Dropping duplicate columns: {duplicate_columns}")
                    dataset_df.drop(columns=duplicate_columns, inplace=True)

                logger.info(f"✅ Merged fantasy points. Final rows: {len(dataset_df)}")

            elif target_variable == "cumulative_fantasy_points_v3":
                logger.info("🧮 Calculating fantasy points for Play-by-Play V3 dataset")
                if dataset_df.empty:
                    logger.error("❌ Dataset is empty. Skipping processing.")
                    return

                game_ids = dataset_df["standard_game_id"].unique()
                logger.info(f"🔁 Processing {len(game_ids)} unique games.")

                fantasy_points_dfs = [
                    calculate_fantasy_points_playbyplayv3(
                        dataset_df.loc[dataset_df["standard_game_id"] == game_id].copy()
                    )
                    for game_id in game_ids if not dataset_df.loc[dataset_df["standard_game_id"] == game_id].empty
                ]

                if not fantasy_points_dfs:
                    logger.error("❌ No fantasy points data generated. Skipping dataset.")
                    return

                fantasy_points_df = pd.concat(fantasy_points_dfs, ignore_index=True)
                dataset_df = dataset_df.merge(
                    fantasy_points_df,
                    on=["standard_game_id", "eventnum", "standard_player_id"],
                    how="left",
                    suffixes=("", "_dup")
                )

                duplicate_columns = [col for col in dataset_df.columns if col.endswith("_dup")]
                if duplicate_columns:
                    logger.warning(f"🧹 Dropping duplicate columns: {duplicate_columns}")
                    dataset_df.drop(columns=duplicate_columns, inplace=True)

                logger.info(f"✅ Merged fantasy points. Final rows: {len(dataset_df)}")
        else:
            logger.info("📦 PARQUET MODE: Skipping fantasy points calculation (using pre-computed values)")

        # Store processed DataFrame
        dataframes[dataset_key] = dataset_df

        # ========================================
        # PHASE 3: FEATURE VALIDATION AND COLLECTION (INSIDE LOOP)
        # ========================================

        expected_features = dataset_config.get("feature_columns", [])
        available_columns = dataset_df.columns.tolist()
        actual_features = [col for col in expected_features if col in available_columns]
        missing_features = [col for col in expected_features if col not in available_columns]

        expected_context_ids = dataset_config.get("context_id_features", [])
        actual_context_ids = [col for col in expected_context_ids if col in available_columns]
        missing_context_ids = [col for col in expected_context_ids if col not in available_columns]

        expected_branch_cats = dataset_config.get("branch_categorical_features", [])
        actual_branch_cats = [col for col in expected_branch_cats if col in available_columns]
        missing_branch_cats = [col for col in expected_branch_cats if col not in available_columns]

        # Log feature presence summary
        logger.info(f"🧾 Dataset '{dataset_key}' final column summary:")
        logger.info(f"📌 Total fetched columns: {len(available_columns)}")
        logger.info(f"✅ Valid feature columns present: {len(actual_features)}/{len(expected_features)}")
        
        if missing_features:
            logger.warning(f"⚠️ Missing expected feature columns: {missing_features}")
        
        logger.info(f"✅ Context ID features present: {len(actual_context_ids)}/{len(expected_context_ids)}")
        if missing_context_ids:
            logger.warning(f"⚠️ Missing context ID features: {missing_context_ids}")

        logger.info(f"✅ Branch categorical features present: {len(actual_branch_cats)}/{len(expected_branch_cats)}")
        if missing_branch_cats:
            logger.warning(f"⚠️ Missing branch categorical features: {missing_branch_cats}")

        if not actual_features:
            logger.warning(f"⚠️ No valid features found for dataset {dataset_key}. Skipping.")
            continue

        feature_sets.append(actual_features)

    # END OF MAIN DATASET LOADING LOOP

    # ========================================
    # PHASE 1.5: PARQUET-SPECIFIC TARGET VALIDATION AND CORRECTION (OUTSIDE LOOP)
    # ========================================

    if load_from_parquet:
        logger.info("🔧 PARQUET MODE: Validating and correcting target distribution...")
        
        # Find which dataset contains the main target variable
        target_source_dataset = None
        target_source_df = None
        
        for dataset_key in datasets:
            df = dataframes[dataset_key]
            if target_variable in df.columns:
                non_null_count = df[target_variable].notna().sum()
                if non_null_count > 0:
                    target_source_dataset = dataset_key
                    target_source_df = df.copy()
                    logger.info(f"✅ Found target '{target_variable}' in dataset '{dataset_key}' with {non_null_count} non-null values")
                    break
        
        if target_source_dataset is None:
            logger.error(f"❌ Target variable '{target_variable}' not found in any parquet dataset!")
            return False
        
        # Standardize IDs in target source
        if 'standard_player_id' in target_source_df.columns:
            target_source_df['standard_player_id'] = target_source_df['standard_player_id'].apply(
                lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
            )
        if 'standard_season' in target_source_df.columns:
            target_source_df['standard_season'] = target_source_df['standard_season'].apply(
                lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
            )
        
        # Create target lookup for broadcasting
        if 'standard_season' in target_source_df.columns:
            # Player-season level targets
            target_lookup = target_source_df.groupby(['standard_player_id', 'standard_season'])[target_variable].first().reset_index()
            merge_keys = ['standard_player_id', 'standard_season']
            logger.info(f"📊 Created player-season target lookup: {len(target_lookup)} unique combinations")
        else:
            # Player level targets only
            target_lookup = target_source_df.groupby('standard_player_id')[target_variable].first().reset_index()
            merge_keys = ['standard_player_id']
            logger.info(f"📊 Created player target lookup: {len(target_lookup)} unique players")
        
        # Broadcast targets to ALL datasets (including the source)
        for dataset_key in datasets:
            df = dataframes[dataset_key]
            
            # Standardize IDs
            if 'standard_player_id' in df.columns:
                df['standard_player_id'] = df['standard_player_id'].apply(
                    lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
                )
            if 'standard_season' in df.columns:
                df['standard_season'] = df['standard_season'].apply(
                    lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
                )
            
            # Check if we can merge
            available_keys = [k for k in merge_keys if k in df.columns]
            if not available_keys:
                logger.warning(f"⚠️ Dataset '{dataset_key}' missing merge keys {merge_keys}")
                continue
            
            # Merge with target lookup
            before_target_count = df[target_variable].notna().sum() if target_variable in df.columns else 0
            
            # Drop existing target column if it exists to avoid conflicts
            if target_variable in df.columns:
                df = df.drop(columns=[target_variable])
            
            merged_df = df.merge(target_lookup, on=available_keys, how='left')
            after_target_count = merged_df[target_variable].notna().sum()
            
            logger.info(f"📡 Dataset '{dataset_key}': Target broadcast {before_target_count} → {after_target_count} non-null values")
            
            # Update the dataframes dict
            dataframes[dataset_key] = merged_df
        
        logger.info("✅ PARQUET MODE: Target broadcasting completed")
        
        # Verify target distribution after broadcasting
        total_targets = 0
        total_non_null = 0
        for dataset_key in datasets:
            df = dataframes[dataset_key]
            if target_variable in df.columns:
                non_null = df[target_variable].notna().sum()
                total_targets += len(df)
                total_non_null += non_null
                logger.info(f"   Dataset '{dataset_key}': {non_null}/{len(df)} non-null targets")
        
        logger.info(f"📊 Overall target coverage: {total_non_null}/{total_targets} ({100*total_non_null/total_targets:.1f}%)")
        
        if total_non_null < total_targets * 0.1:  # Less than 10% coverage
            logger.error(f"❌ Poor target coverage after broadcasting: {total_non_null}/{total_targets}")
            return False

    # Ensure at least one dataset succeeded
    if not dataframes:
        logger.error("❌ No datasets loaded successfully. Aborting run.")
        return
    
    # Set primary dataset config for downstream training
    primary_dataset_key = datasets[0]
    dataset_config = DATASET_CONFIGS_2[primary_dataset_key]

    # ========================================
    # Initialize target_source_key for all modes
    # ========================================
    
    # Initialize target_source_key based on mode
    if load_from_parquet:
        # In parquet mode, find which dataset has the most non-null targets
        target_source_key = None
        max_targets = 0
        
        for dataset_key in datasets:
            df = dataframes[dataset_key]
            if target_variable in df.columns:
                non_null_count = df[target_variable].notna().sum()
                if non_null_count > max_targets:
                    max_targets = non_null_count
                    target_source_key = dataset_key
        
        if target_source_key is None:
            # Fallback to first dataset
            target_source_key = datasets[0]
            logger.warning(f"⚠️ Could not determine target source dataset, using first: {target_source_key}")
        else:
            logger.info(f"✅ Target source dataset identified: {target_source_key} ({max_targets} targets)")
    else:
        # In fetch mode, use the configured target dataset
        target_source_key = target_dataset_keys[0] if target_dataset_keys else datasets[0]
        logger.info(f"✅ Target source dataset (fetch mode): {target_source_key}")
    
    # ========================================
    # PHASE 4: DATA ALIGNMENT (CRITICAL FIX)
    # ========================================
    
    logger.info("🔧 Performing data alignment across branches...")

    if load_from_parquet:
        # For parquet mode, we already broadcast targets, so just filter to valid targets
        logger.info("📦 PARQUET MODE: Filtering to rows with valid targets...")
        
        aligned_data = []
        for dataset_key in datasets:
            df = dataframes[dataset_key].copy()
            
            # Ensure consistent ID format
            if 'standard_player_id' in df.columns:
                df['standard_player_id'] = df['standard_player_id'].apply(
                    lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
                )
            if 'standard_season' in df.columns:
                df['standard_season'] = df['standard_season'].apply(
                    lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
                )
            
            # Filter to rows with valid targets
            if target_variable in df.columns:
                before_count = len(df)
                df = df[df[target_variable].notna()].reset_index(drop=True)
                after_count = len(df)
                logger.info(f"Dataset {dataset_key}: {before_count} → {after_count} rows after filtering to valid targets")
            else:
                logger.warning(f"Dataset {dataset_key} missing target variable {target_variable}")
            
            aligned_data.append(df)
        
    else:
        # Original alignment logic for fetch mode
        target_source_key = target_dataset_keys[0]
        target_df = dataframes[target_source_key].copy()

        # Ensure target variable exists in target dataset
        if target_variable not in target_df.columns:
            logger.error(f"❌ Target variable '{target_variable}' not found in target dataset '{target_source_key}'")
            return

        # Get players with valid targets
        valid_player_seasons = target_df[
            target_df[target_variable].notna()
        ][['standard_player_id', 'standard_season']].drop_duplicates()

        logger.info(f"Found {len(valid_player_seasons)} valid player-season combinations")

        # Filter ALL datasets to only these valid combinations
        aligned_data = []
        for dataset_key in datasets:
            df = dataframes[dataset_key].copy()
            
            # Ensure consistent ID format
            if 'standard_player_id' in df.columns:
                df['standard_player_id'] = df['standard_player_id'].apply(
                    lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
                )
            if 'standard_season' in df.columns:
                df['standard_season'] = df['standard_season'].apply(
                    lambda x: str(x[0]) if isinstance(x, list) and len(x) > 0 else str(x)
                )
            
            # Filter to valid player-seasons only
            if 'standard_player_id' in df.columns and 'standard_season' in df.columns:
                aligned_df = df.merge(
                    valid_player_seasons,
                    on=['standard_player_id', 'standard_season'],
                    how='inner'
                )
                logger.info(f"Dataset {dataset_key}: {len(df)} → {len(aligned_df)} rows after alignment")
            else:
                logger.warning(f"Dataset {dataset_key} missing alignment keys, using as-is")
                aligned_df = df
            
            aligned_data.append(aligned_df)

    # Use aligned data for target processing
    combined_df_for_target = aligned_data[0].copy()  # Use first aligned dataset

    # ========================================
    # PHASE 5: TARGET VARIABLE PROCESSING
    # ========================================

    # Fetch static target only if needed and not already present
    if not load_from_parquet and target_variable not in combined_df_for_target.columns:
        logger.info("📡 Fetching target variable because load_from_parquet=False")
        combined_df_for_target = fetch_specific_target_variable(
            dataset_df=combined_df_for_target,
            target_dataset_keys=target_dataset_keys,
            column_mappings=column_mappings[target_source_key],
            target_variable=target_variable,
            target_type=target_type,
            target_transformation=target_transformation,
            fetch_params=dataset_config.get("fetch_params", {}),
            merge_config=merge_config.get(target_source_key, {}),
            dataset_config=DATASET_CONFIGS_2[target_source_key],
            main_dataset_key=target_source_key
        )
    else:
        if target_variable not in combined_df_for_target.columns:
            logger.error(f"❌ Target variable '{target_variable}' not found in data. Cannot proceed.")
            return
        else:
            logger.info(f"📦 Using existing target variable '{target_variable}' from data.")

    # Ensure target variable has valid data
    if combined_df_for_target[target_variable].isna().all():
        logger.error(f"❌ All values in target variable '{target_variable}' are NaN")
        return

    logger.info(f"✅ Retrieved target. Columns: {len(combined_df_for_target.columns)}")
    logger.info(f"🎯 Target data: {len(combined_df_for_target)} rows, {combined_df_for_target[target_variable].notna().sum()} non-null targets")

    # Apply transformation if applicable
    if target_transformation is not None and target_variable in combined_df_for_target.columns:
        logger.info(f"⚙️ Applying transformation to target variable '{target_variable}'")
        try:
            combined_df_for_target[target_variable] = combined_df_for_target.apply(target_transformation, axis=1)
            logger.info(f"✅ Transformation complete for target variable '{target_variable}'")
        except Exception as e:
            logger.error(f"❌ Error applying transformation to '{target_variable}': {e}")
            return

    # Flatten player IDs for operations
    if "standard_player_id" in combined_df_for_target.columns:
        combined_df_for_target["standard_player_id"] = combined_df_for_target["standard_player_id"].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0 else (x if not pd.isna(x) else None)
        )
        logger.debug(f"✅ Flattened 'standard_player_id' values")
    else:
        logger.error("❌ 'standard_player_id' missing from combined_df_for_target")
        raise ValueError("'standard_player_id' column missing in combined_df_for_target")

    logger.info(f"🔢 Unique player_ids in target: {combined_df_for_target['standard_player_id'].nunique()}")

    if not load_from_parquet:
        # ========================================
        # PHASE 6: TARGET BROADCASTING TO OTHER DATASETS
        # ========================================

        # Broadcast target variable to all datasets using dynamic common key
        merge_keys = merge_config.get(datasets[0], {}).get("custom_merge_keys", ["standard_player_id"])
        broadcast_key = merge_keys[0] if isinstance(merge_keys, list) else merge_keys

        if broadcast_key not in combined_df_for_target.columns:
            logger.error(f"❌ Broadcast key '{broadcast_key}' not found in target dataset columns")
        else:
            # Extract the key + target from combined target df
            target_broadcast_df = combined_df_for_target[[broadcast_key, target_variable]].drop_duplicates()
            target_broadcast_df[broadcast_key] = target_broadcast_df[broadcast_key].astype(str)

            for i, dataset_key in enumerate(datasets):
                # Skip broadcasting to the dataset that already holds the target
                if dataset_key == target_source_key:
                    logger.debug(f"⏩ Skipping broadcast to original target source '{dataset_key}'")
                    continue

                df = aligned_data[i]

                if broadcast_key in df.columns:
                    before = len(df)

                    # Flatten ID values if wrapped in lists or brackets
                    df[broadcast_key] = df[broadcast_key].apply(
                        lambda x: x[0] if isinstance(x, list) and len(x) > 0
                        else (str(x).strip("[]").strip() if isinstance(x, str) else x)
                    )

                    # Normalize key type in dataset
                    df[broadcast_key] = df[broadcast_key].astype(str)

                    # Merge target data
                    merged_df = df.merge(target_broadcast_df, on=broadcast_key, how="left")
                    after = len(merged_df)

                    if target_variable not in merged_df.columns:
                        logger.warning(
                            f"⚠️ Target variable '{target_variable}' not found in dataset '{dataset_key}' after merge"
                        )
                    else:
                        null_count = merged_df[target_variable].isna().sum()
                        logger.info(f"📡 Broadcasted '{target_variable}' to '{dataset_key}' — {before} → {after} rows. Null targets: {null_count}")

                    aligned_data[i] = merged_df
                else:
                    logger.warning(f"⚠️ Broadcast key '{broadcast_key}' not found in dataset '{dataset_key}'")

    else:
        logger.info("📦 PARQUET MODE: Skipping target broadcasting (already done in Phase 1.5)")

    # ========================================
    # PHASE 7: MULTI-TASK TARGET CREATION
    # ========================================

    logger.info("🎯 Creating multi-task targets for all branches...")

    multi_task_targets = []

    for idx, (df, dataset_key) in enumerate(zip(aligned_data, datasets)):
        logger.info(f"Processing targets for branch {idx} ({dataset_key}): {len(df)} rows")
        cfg = DATASET_CONFIGS_2[dataset_key]
        
        # Task 1: Fantasy points (main target)
        if target_variable in df.columns:
            fantasy_target = df[target_variable].astype("float32")
            logger.info(f"Branch {idx} Task1: Using existing {target_variable}")
        else:
            fantasy_target = pd.Series([np.nan] * len(df), index=df.index)
            logger.warning(f"Branch {idx} Task1: Missing target, using NaN")

        # Task 2: Dataset-specific custom target
        custom_var = None
        if dataset_key != target_source_key and "target_variable_config" in cfg:
            custom_cfg = cfg["target_variable_config"]
            custom_var = custom_cfg.get("variable")
            custom_type = custom_cfg.get("type", "regression")
            custom_transform = custom_cfg.get("transformation", None)
            
            logger.info(f"Branch {idx} Task2: Looking for custom target '{custom_var}'")
            
            if load_from_parquet:
                # Using parquet data
                if custom_var and custom_var != target_variable and custom_var in df.columns:
                    custom_target = df[custom_var].astype("float32")
                    logger.info(f"Branch {idx} Task2: Found '{custom_var}' in parquet data")
                else:
                    custom_target = pd.Series([np.nan] * len(df), index=df.index)
                    logger.info(f"Branch {idx} Task2: Using NaN as fallback")
            else:
                # Fetch custom target if different from main target
                if custom_var and custom_var != target_variable:
                    try:
                        logger.info(f"Branch {idx} Task2: Fetching custom target '{custom_var}'")
                        df_with_custom = fetch_specific_target_variable(
                            dataset_df=df,
                            target_dataset_keys=[dataset_key],
                            column_mappings=column_mappings.get(dataset_key, {}),
                            target_variable=custom_var,
                            target_type=custom_type,
                            target_transformation=custom_transform,
                            fetch_params=cfg.get("fetch_params", {}),
                            merge_config=merge_config.get(dataset_key, {}),
                            dataset_config=cfg,
                            main_dataset_key=dataset_key
                        )
                        
                        if custom_var in df_with_custom.columns:
                            # Apply transformation if needed
                            if custom_transform is not None:
                                df_with_custom[custom_var] = df_with_custom.apply(custom_transform, axis=1)
                            
                            custom_target = df_with_custom[custom_var].astype("float32")
                            # Update the aligned_data with the enhanced dataframe
                            aligned_data[idx] = df_with_custom
                            logger.info(f"Branch {idx} Task2: Successfully fetched '{custom_var}'")
                        else:
                            custom_target = pd.Series([np.nan] * len(df), index=df.index)
                            logger.warning(f"Branch {idx} Task2: Custom target '{custom_var}' not found, using NaN")
                            
                    except Exception as e:
                        logger.error(f"Branch {idx} Task2: Error fetching '{custom_var}': {e}")
                        custom_target = pd.Series([np.nan] * len(df), index=df.index)
                else:
                    custom_target = pd.Series([np.nan] * len(df), index=df.index)
                    logger.info(f"Branch {idx} Task2: No custom target defined, using NaN")
        else:
            # No custom target for this branch
            custom_target = pd.Series([np.nan] * len(df), index=df.index)
            logger.info(f"Branch {idx} Task2: No custom config, using NaN")

        # Ensure targets have matching indices
        if not custom_target.index.equals(df.index):
            custom_target = custom_target.reindex(df.index)

        # Resolve column conflicts from merges
        current_df = aligned_data[idx] if idx < len(aligned_data) else df
        conflict_cols = [col for col in current_df.columns if col.endswith("_x") and f"{col[:-2]}_y" in current_df.columns]
        for col in conflict_cols:
            base_col = col[:-2]
            logger.debug(f"🧹 Resolving column conflict for '{base_col}' — keeping '_y', dropping '_x'")
            current_df.drop(columns=[col], inplace=True)
            current_df.rename(columns={f"{base_col}_y": base_col}, inplace=True)

        aligned_data[idx] = current_df

        # Validate target shapes
        if fantasy_target.shape[0] != custom_target.shape[0]:
            logger.error(f"❌ Shape mismatch: Task 1 {fantasy_target.shape} vs Task 2 {custom_target.shape} for '{dataset_key}'")

        # Create combined target for this branch
        combined_target = np.stack([
            fantasy_target.values,
            custom_target.values
        ], axis=1).astype("float32")

        multi_task_targets.append(combined_target)
        
        # Log target statistics
        task1_mean = np.nanmean(fantasy_target.values)
        task2_mean = np.nanmean(custom_target.values)
        logger.info(f"Branch {idx} final: Task1 mean={task1_mean:.2f}, Task2 mean={task2_mean:.2f}")

    # After you build feature_columns, add this validation:
    if isinstance(feature_columns, dict):
        # Validate all datasets have non-empty feature lists
        for dataset_key in datasets:
            features = feature_columns.get(dataset_key, [])
            if not features:
                logger.error(f"❌ Dataset '{dataset_key}' has empty feature list!")
                raise ValueError(f"Feature columns required for all datasets")
            logger.info(f"✅ Dataset '{dataset_key}': {len(features)} features validated")

    # Store in model_params IMMEDIATELY 
    model_params["branch_feature_sets"] = [
        feature_columns.get(dataset, []) for dataset in datasets
    ] if isinstance(feature_columns, dict) else feature_columns

    logger.info("✅ Feature column validation completed")

    # Create final target matrix
    y_multi = np.concatenate(multi_task_targets, axis=0)
    
    nan_counts = np.isnan(y_multi).sum(axis=0)
    logger.info(f"✅ Multi-task target matrix created: shape {y_multi.shape}")
    logger.info(f"   Task 1 - mean: {np.nanmean(y_multi[:, 0]):.2f}, std: {np.nanstd(y_multi[:, 0]):.2f}")
    logger.info(f"   Task 2 - mean: {np.nanmean(y_multi[:, 1]):.2f}, std: {np.nanstd(y_multi[:, 1]):.2f}")
    logger.info(f"   NaN counts: Task1={nan_counts[0]}, Task2={nan_counts[1]} / {len(y_multi)}")

    # Validate target quality
    if nan_counts[0] > len(y_multi) * 0.5:
        logger.error(f"❌ Too many NaN values in Task 1 targets: {nan_counts[0]}/{len(y_multi)}")
        return

    # ========================================
    # PHASE 8: CONTEXT FEATURE PROCESSING
    # ========================================

    logger.info("🧩 Processing context features across all datasets...")

    # Initialize context structures
    context_inputs = {}
    context_id_configs = {}
    raw_context_values = defaultdict(set)  # ← INITIALIZE HERE FIRST

    # Constants for context processing
    MAX_CONTEXT_IDS = 20
    PAD_VALUE = "0"
    PAD_INT = 0

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    # Process categorical context features for each aligned branch
    for idx, branch_key in enumerate(datasets):
        df = aligned_data[idx]

        # Drop DNP (Did Not Play) rows to improve data quality
        if "min" in df.columns:
            before = len(df)
            df = df[df["min"].fillna(0) > 0].reset_index(drop=True)
            after = len(df)
            logger.info(f"🧹 Dropped {before - after} DNP rows from '{branch_key}'. Remaining: {after}")
            aligned_data[idx] = df

        # Get context features for this dataset
        dataset_config = DATASET_CONFIGS_2[branch_key]
        all_cats = dataset_config.get("context_id_features", [])
        dataset_parameter_map.setdefault(branch_key, {})["context_id_features"] = all_cats

        logger.info(f"🧠 Processing context features for '{branch_key}': {all_cats}")

        # Process each context feature
        for col in all_cats:
            if col in df.columns and not df.empty:
                # Ensure values are list-like for consistent processing
                df[col] = df[col].apply(lambda x: [x] if not isinstance(x, list) else x)

                # CRITICAL FIX: Collect RAW VALUES before encoding
                raw_context_values.setdefault(col, set())
                for row in df[col]:
                    for val in row:
                        if val and str(val) != "0" and str(val).strip():
                            raw_context_values[col].add(str(val))

                # Build vocabulary mapping from RAW values
                sorted_vals = sorted(raw_context_values[col])
                vocab = {token: idx + 1 for idx, token in enumerate(sorted_vals)}
                vocab["PAD"] = 0  # Add padding token
                vocab_maps[col] = vocab

                # Create padded tensor for this context feature
                padded = [
                    [vocab.get(str(val), PAD_INT) for val in row[:MAX_CONTEXT_IDS]] +
                    [PAD_INT] * max(0, MAX_CONTEXT_IDS - len(row))
                    for row in df[col]
                ]

                check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
                context_tensor = torch.tensor(padded, dtype=torch.long)
                context_inputs[col] = context_tensor

                logger.debug(f"✅ Context tensor ready for '{col}': shape={context_tensor.shape}, vocab_size={len(vocab)}")

        # Log vocabulary sizes after processing
        for ctx_name, vocab in vocab_maps.items():
            sample_tokens = list(vocab.keys())[:5]
            logger.info(f"✅ Context '{ctx_name}' — vocab size: {len(vocab)}, sample tokens: {sample_tokens}")

    # CRITICAL: Store all needed data in model_params IMMEDIATELY
    model_params["raw_context_values"] = dict(raw_context_values)
    model_params["y_source_dataset_index"] = datasets.index(target_source_key) if target_source_key in datasets else 0
    logger.info(f"✅ Stored {len(raw_context_values)} context vocabularies in model_params")
    logger.info(f"✅ Stored y_source_dataset_index: {model_params['y_source_dataset_index']}")

    # ========================================
    # PHASE 9: NUMERIC FEATURE EXTRACTION
    # ========================================

    logger.info("🔢 Extracting numeric features from all branches...")

    # Encode categorical features into padded lists for consistency
    for idx, df in enumerate(aligned_data):
        dataset_key = datasets[idx]
        context_id_features = dataset_parameter_map[dataset_key].get("context_id_features", [])

        if idx >= len(feature_sets):
            logger.warning(f"⚠️ No feature set available for branch {dataset_key} (index {idx}). Skipping.")
            continue

        # Process features in this branch
        for col in feature_sets[idx]:
            if col not in df.columns:
                continue

            if col in context_id_features:
                logger.debug(f"Converting categorical '{col}' in branch '{dataset_key}' to padded format.")
                df[col] = df[col].apply(
                    lambda val: [str(val)] + [PAD_VALUE] * (MAX_CONTEXT_IDS - 1)
                    if not isinstance(val, (list, np.ndarray)) else
                    [str(v) for v in val[:MAX_CONTEXT_IDS]] +
                    [PAD_VALUE] * max(0, MAX_CONTEXT_IDS - len(val))
                )
            elif np.issubdtype(df[col].dtype, np.datetime64):
                logger.debug(f"Encoding datetime column '{col}' in branch '{dataset_key}' as ordinal.")
                df[col] = df[col].map(pd.Timestamp.toordinal)

    # Extract numeric matrices for training
    X_branches = []

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    for idx, branch_key in enumerate(datasets):
        if idx >= len(feature_sets):
            logger.warning(f"⚠️ No feature set found for branch index {idx} ({branch_key}). Skipping this branch.")
            continue

        df = aligned_data[idx]
        raw_features = feature_sets[idx]

        # Remove list-like or context/embedding features
        safe_features = [
            col for col in raw_features
            if col in df.columns and not df[col].apply(lambda x: isinstance(x, list)).any()
        ]

        X = df[safe_features].copy()

        # Clean numeric data
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.fillna(0, inplace=True)

        # Optional: Remove all-zero rows if configured
        drop_rows = merge_config.get(branch_key, {}).get("drop_all_zero_rows", False)
        if drop_rows:
            X_numeric_temp = X.select_dtypes(include=["float32", "float64", "int32", "int64"])
            before = len(X)
            X = X[X_numeric_temp.any(axis=1)]
            after = len(X)
            logger.info(f"🧹 Dropped {before - after} all-zero rows from '{branch_key}' (allowed by config).")

        # Fallback if empty
        if X.empty:
            logger.warning(f"⚠️ Branch '{branch_key}' has no valid rows after cleaning. Creating zero padding.")
            pad_dim = len(safe_features)
            X = pd.DataFrame(np.zeros((1, pad_dim)), columns=safe_features)

        X.reset_index(drop=True, inplace=True)

        # Store processed features back in aligned_data
        for col in safe_features:
            if col in df.columns and col in X.columns:
                df[col] = X[col].astype("float32")

        aligned_data[idx] = df
        logger.info(f"✅ Branch '{branch_key}' processed: {X.shape}")

        # Extract numeric input for training
        X_numeric = X.select_dtypes(include=["float32", "float64", "int32", "int64"])

        try:
            X_branches.append(X_numeric.values.astype("float32"))
        except RuntimeError as e:
            logger.error(f"❌ Failed to append numeric matrix for branch '{branch_key}': {e}")
            logger.warning("⏳ Retrying after memory cleanup...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            time.sleep(5)
            X_branches.append(X_numeric.values.astype("float32"))

    logger.info(f"✅ Extracted {len(X_branches)} numeric branches using soft-alignment mode.")
    logger.info(f"Branch shapes: {[X.shape for X in X_branches]}")
    logger.info(f"Target shape: {y_multi.shape}")

    # ========================================
    # PHASE 10: CONTEXT EMBEDDING CONFIGURATION
    # ========================================

    # Create context embedding configs with dynamic dimensions
    MAX_EMBEDDING_DIM = 64
    MAX_CONTEXT_LEN = 20
    context_id_configs = {}

    for name in context_inputs:
        raw_vals = raw_context_values.get(name, [])
        vocab_size = len(raw_vals) + 1
        embed_dim = min(MAX_EMBEDDING_DIM, max(4, round(vocab_size ** 0.25 * 4)))
        context_id_configs[name] = {
            "num_embeddings": vocab_size,
            "embedding_dim": embed_dim,
            "max_len": MAX_CONTEXT_LEN
        }
        logger.info(f"📀 Context ID: {name} → vocab_size={vocab_size}, embedding_dim={embed_dim}")

    # Apply clamping and tensor conversion using context configs with error handling
    contexts_to_remove = []  # Track contexts that fail processing
    
    for name, data in context_inputs.items():
        try:
            if not isinstance(data, (list, torch.Tensor)):
                logger.warning(f"⚠️ Unexpected type for context input '{name}': {type(data)}. Skipping.")
                contexts_to_remove.append(name)
                continue

            if isinstance(data, torch.Tensor):
                data = data.tolist()

            padded = []
            for row in data:
                if isinstance(row, list) and len(row) > 0 and isinstance(row[0], list):
                    logger.warning(f"⚠️ Flattening nested list in context input '{name}'")
                    row = row[0]
                if not isinstance(row, list):
                    row = [row]

                padded_row = [
                    int(float(x)) if str(x).replace('.', '', 1).isdigit() else PAD_INT
                    for x in row[:MAX_CONTEXT_LEN]
                ]
                padded_row += [PAD_INT] * max(0, MAX_CONTEXT_LEN - len(padded_row))
                padded.append(padded_row)

            check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

            # Validate context config exists
            if name not in context_id_configs:
                logger.error(f"❌ Context config missing for '{name}' - skipping")
                contexts_to_remove.append(name)
                continue

            context_tensor = torch.tensor(padded, dtype=torch.long)
            max_index = context_id_configs[name]["num_embeddings"] - 1
            context_tensor = torch.clamp(context_tensor, min=0, max=max_index)

            context_inputs[name] = context_tensor
            logger.debug(f"✅ Context tensor for '{name}' has shape {context_tensor.shape}")

        except Exception as e:
            logger.error(f"❌ Error processing context '{name}': {e}")
            logger.error(f"   Data type: {type(data)}, Length: {len(data) if hasattr(data, '__len__') else 'N/A'}")
            contexts_to_remove.append(name)
            continue

    # Remove failed contexts from both dictionaries
    for name in contexts_to_remove:
        if name in context_inputs:
            del context_inputs[name]
        if name in context_id_configs:
            del context_id_configs[name]
        logger.warning(f"🗑️ Removed problematic context '{name}' from processing")

    if contexts_to_remove:
        logger.warning(f"⚠️ Removed {len(contexts_to_remove)} problematic contexts: {contexts_to_remove}")

    logger.info(f"🧾 Total context configs: {len(context_id_configs)}")
    logger.info(f"✅ Context feature names: {list(context_id_configs.keys())}")

    # ========================================
    # PHASE 11: DATA EXPORT AND PERSISTENCE
    # ========================================

    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    # Build target dataframe for export purposes
    all_merge_keys = set()
    for dataset_key in datasets:
        keys = merge_config.get(dataset_key, {}).get("custom_merge_keys", ["standard_player_id"])
        keys = keys if isinstance(keys, list) else [keys]
        all_merge_keys.update(keys)

    existing_keys = [k for k in all_merge_keys if k in combined_df_for_target.columns]

    if not existing_keys:
        logger.error("❌ No valid shared merge keys in combined_df_for_target for export.")
        return

    # Create target dataframe for export
    cols_to_include = existing_keys + [target_variable]
    cols_to_include = [col for col in cols_to_include if col in combined_df_for_target.columns]

    target_df = combined_df_for_target[cols_to_include].copy()

    for k in existing_keys:
        target_df[k] = target_df[k].apply(lambda x: str(x[0]) if isinstance(x, list) else str(x)).astype(str)

    target_df = target_df.iloc[:len(y_multi)].reset_index(drop=True)

    logger.info(f"✅ Export target_df shape: {target_df.shape}")

    global_detected_season = None

    # Export processed branches with targets to CSV and Parquet
    total_exports = len(X_branches)
    logger.info(f"📤 Starting export of {total_exports} processed datasets")
    
    for idx, _ in enumerate(X_branches):
        dataset_key = datasets[idx]
        export_progress = (idx + 1) / total_exports * 100
        logger.info(f"🔁 Exporting dataset {idx + 1}/{total_exports} ({export_progress:.1f}%): '{dataset_key}'")

        df_export = aligned_data[idx].copy()

        # Flatten single-item lists in numeric features
        expected_feature_columns = feature_sets[idx]
        check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
        
        for col in expected_feature_columns:           
            if col in df_export.columns:
                df_export = df_export.copy()
                df_export[col] = df_export[col].apply(lambda x: x[0] if isinstance(x, list) and len(x) == 1 else x)

        # Coerce all feature values to float
        for col in expected_feature_columns:
            if col in df_export.columns:
                df_export = df_export.copy()
                df_export[col] = df_export[col].apply(
                    lambda x: (
                        float(x[0]) if isinstance(x, list) and len(x) > 0 and isinstance(x[0], (int, float, str)) and str(x[0]).replace('.', '', 1).replace('-', '', 1).isdigit()
                        else float(x) if not isinstance(x, list) and isinstance(x, (int, float, str)) and str(x).replace('.', '', 1).replace('-', '', 1).isdigit()
                        else 0.0
                    )
                )
            else:
                logger.warning(f"⚠️ Column '{col}' missing in dataset '{dataset_key}', filling with 0.0")
                df_export[col] = 0.0

        # Ensure all expected features are present
        missing = [col for col in expected_feature_columns if col not in df_export.columns]
        if missing:
            logger.warning(f"⚠️ Dataset '{dataset_key}' missing expected features: {missing}")
            for col in missing:
                df_export[col] = 0.0

        # Rebuild numeric matrix after processing
        try:
            check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
            X_numeric = df_export[expected_feature_columns].to_numpy().astype("float32")
            X_branches[idx] = X_numeric  # Update the branch data
        except Exception as e:
            logger.error(f"❌ Failed to rebuild numeric matrix for '{dataset_key}': {e}")
            continue

        # Handle context and categorical columns
        context_cols = dataset_parameter_map[datasets[idx]].get("context_id_features", [])
        branch_cats = dataset_parameter_map[datasets[idx]].get("branch_categorical_features", [])

        # Merge with target for export
        merge_key_fallbacks = []
        custom_keys = merge_config.get(dataset_key, {}).get("custom_merge_keys", ["standard_player_id"])
        custom_keys = custom_keys if isinstance(custom_keys, list) else [custom_keys]
        custom_keys = [k for k in custom_keys if k in df_export.columns and k in target_df.columns]
        
        if custom_keys:
            merge_key_fallbacks.append(custom_keys)
        if all(k in df_export.columns and k in target_df.columns for k in ["standard_player_id", "standard_season"]):
            merge_key_fallbacks.append(["standard_player_id", "standard_season"])
        if "standard_player_id" in df_export.columns and "standard_player_id" in target_df.columns:
            merge_key_fallbacks.append(["standard_player_id"])

        merged_df = df_export.copy()
        successful_merge = False

        for merge_keys in merge_key_fallbacks:
            logger.debug(f"🔗 Attempting merge on keys: {merge_keys}")
            
            for k in merge_keys:
                if k in df_export.columns:
                    merged_df[k] = merged_df[k].apply(lambda x: str(x[0]) if isinstance(x, list) else str(x)).astype(str)
                if k in target_df.columns:
                    target_df[k] = target_df[k].apply(lambda x: str(x[0]) if isinstance(x, list) else str(x)).astype(str)

            # Handle conflicting columns
            conflicting_cols = [col for col in target_df.columns if col in merged_df.columns and col not in merge_keys]
            if conflicting_cols:
                logger.debug(f"⚠️ Dropping conflicting columns from target_df: {conflicting_cols}")
                target_df = target_df.drop(columns=conflicting_cols)

            check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
            attempt = merged_df.merge(target_df, on=merge_keys, how="left")

            # Handle duplicate column resolution
            if f"{target_variable}_y" in attempt.columns:
                logger.debug(f"🧹 Resolving target column duplication")
                attempt[target_variable] = attempt[f"{target_variable}_y"]
                attempt.drop([f"{target_variable}_x", f"{target_variable}_y"], axis=1, inplace=True)

            null_count = attempt[target_variable].isna().sum()
            logger.debug(f"✅ Merge attempt with keys {merge_keys} — Null targets: {null_count} of {len(attempt)}")

            if null_count == 0:
                merged_df = attempt
                successful_merge = True
                break
            else:
                merged_df = attempt

        if not successful_merge:
            remaining_nulls = merged_df[target_variable].isna().sum()
            logger.warning(f"🚨 Unmatched rows after all fallbacks: {remaining_nulls}")

        # Drop rows with missing targets
        before_drop = len(merged_df)
        merged_df = merged_df[merged_df[target_variable].notna()].reset_index(drop=True)
        after_drop = len(merged_df)
        logger.info(f"🧹 Dropped {before_drop - after_drop} rows with missing target '{target_variable}'")

        df_export = merged_df

        # Prepare export columns
        feature_cols = feature_sets[idx]
        all_categoricals = context_cols + branch_cats
        export_cols = feature_cols + all_categoricals + [target_variable]

        # Add dataset-specific second target if available
        if dataset_key != target_source_key and "target_variable_config" in DATASET_CONFIGS_2[dataset_key]:
            custom_var = DATASET_CONFIGS_2[dataset_key]["target_variable_config"].get("variable")
            if custom_var and custom_var != target_variable and custom_var in df_export.columns:
                export_cols.append(custom_var)
                logger.info(f"✅ Exporting custom target '{custom_var}' for dataset '{dataset_key}'")

        ordered_cols = [col for col in export_cols if col in df_export.columns]
        df_export = df_export[ordered_cols]

        # Handle data type issues for export
        placeholder_context = "none"
        placeholder_generic = "unknown"

        for col in context_cols:
            if col in df_export.columns:
                df_export = df_export.copy()
                df_export[col] = df_export[col].apply(
                    lambda x: placeholder_context 
                    if (pd.isna(x) or str(x).strip() == "" or str(x).lower() in ["nan", "none"]) 
                    else str(x)
                )

        for col in df_export.select_dtypes(include="object").columns:
            if col not in context_cols:
                df_export = df_export.copy()
                df_export[col] = df_export[col].apply(
                    lambda x: placeholder_generic 
                    if (pd.isna(x) or str(x).strip() == "" or str(x).lower() in ["nan", "unknown"]) 
                    else str(x)
                )

        # Save CSV for debugging SAVE = FALSE
        '''path = f"debug_outputs/aligned_branch_{dataset_key}_with_target.csv"
        os.makedirs("debug_outputs", exist_ok=True)
        check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)
        df_export.to_csv(path, index=False, float_format="%.3f")
        logger.info(f"✅ Saved debug CSV for '{dataset_key}' to {path}")'''

        # Detect season for Parquet saving
        if dataset_key == "fantasywidget_fantasywidgetresult" and "standard_season" in df_export.columns:
            df_export["standard_season"] = df_export["standard_season"].apply(
                lambda x: x[0] if isinstance(x, list) and len(x) > 0 else x
            )
            try:
                global_detected_season = df_export["standard_season"].mode().iloc[0]
                logger.info(f"🗓️ Detected season: '{global_detected_season}'")
            except Exception:
                logger.warning("⚠️ Could not determine season — using 'unknown'")
                global_detected_season = "unknown"

        # Handle data type issues for Parquet compatibility
        def ensure_list(val):
            if isinstance(val, list):
                return val
            elif pd.isnull(val):
                return []
            return [val]

        list_like_context_features = ["inactive_context_ids"]

        for col in list_like_context_features:
            if col in df_export.columns:
                df_export = df_export.copy()
                df_export[col] = df_export[col].apply(ensure_list)

        # Clean mixed-type columns
        def clean_mixed_type_column(val):
            if isinstance(val, list) and len(val) > 0:
                val = val[0]
            if val == 0 or val is None or pd.isna(val):
                return ""
            return str(val)

        problematic_object_columns = [
            "natl_tv_broadcaster_abbreviation",
            "draft_round", 
            "draft_number"
        ]

        for col in problematic_object_columns:
            if col in df_export.columns:
                try:
                    df_export = df_export.copy()
                    df_export[col] = df_export[col].apply(clean_mixed_type_column)
                except Exception as e:
                    logger.warning(f"⚠️ Could not clean column '{col}': {e}")

        # Convert object columns to string
        for col in df_export.columns:
            if df_export[col].dtype == "object":
                if col in context_cols:
                    continue  # keep context id features as-is
                if df_export[col].apply(lambda x: isinstance(x, list)).any():
                    continue  # preserve list-type values
                try:
                    df_export.loc[:, col] = df_export[col].astype(str)
                except Exception as e:
                    logger.warning(f"⚠️ Could not convert column '{col}' to string: {e}")

        # Sanitize ID columns
        def sanitize_identifier_column(val):
            if isinstance(val, bool):
                return ""
            if isinstance(val, list):
                return str(val[0]) if val else ""
            if pd.isna(val):
                return ""
            return str(val)

        id_columns_to_fix = [
            "standard_player_id", "standard_team_id", "standard_game_id", "standard_season"
        ]

        for col in id_columns_to_fix:
            if col in df_export.columns:
                df_export = df_export.copy()
                df_export[col] = df_export[col].apply(sanitize_identifier_column)

        # Drop duplicate columns before saving
        dupe_cols = df_export.columns[df_export.columns.duplicated()].tolist()
        if dupe_cols:
            logger.warning(f"⚠️ Duplicate columns detected: {dupe_cols}")
            df_export = df_export.loc[:, ~df_export.columns.duplicated()]

        # Save to Parquet SAVE = TRUE
        '''effective_season = global_detected_season or "unknown"
        save_dataset_to_parquet(df_export, dataset_key, effective_season, parquet_dir)'''

    # ========================================
    # PHASE 12: FINAL MODEL PREPARATION
    # ========================================

    # Determine custom target variable
    custom_target_variable = None
    for dataset_key in datasets:
        cfg = DATASET_CONFIGS_2.get(dataset_key, {})
        if "target_variable_config" in cfg:
            var = cfg["target_variable_config"].get("variable")
            if var and var != target_variable:
                custom_target_variable = var
                break

    # Validate final arrays
    total_target_length = len(y_multi)
    total_branch_samples = sum(len(X) for X in X_branches)

    logger.info(f"🔍 Final validation before training:")
    logger.info(f"   Target length: {total_target_length}")
    logger.info(f"   Total branch samples: {total_branch_samples}")
    logger.info(f"   Branch shapes: {[X.shape for X in X_branches]}")

    # Soft alignment allows differences, but log if they're extreme
    if abs(total_branch_samples - total_target_length) > total_target_length * 0.5:
        logger.warning(f"⚠️ Large mismatch between features ({total_branch_samples}) and targets ({total_target_length})")

    if isinstance(feature_columns, dict):
    # Ensure all datasets have feature columns defined
        for dataset_key in datasets:
            if dataset_key not in feature_columns:
                logger.warning(f"⚠️ No feature columns defined for {dataset_key}")
                feature_columns[dataset_key] = []

    # Prepare final model parameters
    model_params = model_params or {}
    model_params.update({
        "multi_branch": True,
        "multi_branch_data": (X_branches, y_multi),
        "branch_feature_sets": feature_sets,
        "context_inputs": context_inputs,
        "context_id_configs": context_id_configs,
        "datasets": datasets,
        "aligned_data": aligned_data,
        "raw_context_values": dict(raw_context_values),
        "target_variable": target_variable,
        "custom_target_variable": custom_target_variable,
        
        # Training parameters to prevent collapse
        "learning_rate": 1e-3,
        "batch_size": 64,
        "min_pred_std": 0.5,
        "var_penalty": 0.0,  # Start with no diversity penalty
    })

    # Final logging
    logger.info("✅ Final preparation complete:")
    for i, X in enumerate(X_branches):
        logger.info(f"   Branch {i}: {X.shape}")
    logger.info(f"   Targets: {y_multi.shape}")
    logger.info(f"   Context configs: {len(context_id_configs)}")

    # Target presence validation
    for idx, df in enumerate(aligned_data):
        dataset_name = datasets[idx]
        if target_variable not in df.columns:
            logger.warning(f"⚠️ Dataset '{dataset_name}' missing target '{target_variable}'")
        else:
            non_null = df[target_variable].notna().sum()
            total = len(df)
            if non_null == 0:
                logger.warning(f"⚠️ Dataset '{dataset_name}' has all null targets")
            else:
                logger.debug(f"✅ Dataset '{dataset_name}' has {non_null}/{total} non-null targets")

    # ========================================
    # PHASE 13: MODEL TRAINING
    # ========================================

    logger.info("🧹 Running garbage collection before training...")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    check_and_wait_for_ram_availability(max_usage_percent=98, check_interval=60, logger=logger)

    if not X_branches or len(X_branches) == 0:
        logger.error("❌ No valid X_branches for training")
        return False

    if len(y_multi) == 0:
        logger.error("❌ No valid targets for training") 
        return False

    # Validate that we have matching data
    total_samples = sum(len(X) for X in X_branches)
    if total_samples == 0:
        logger.error("❌ No training samples available")
        return False

    logger.info(f"✅ Training validation passed: {len(X_branches)} branches, {total_samples} total samples")

    if skip_training:
        logger.info("🚫 Skipping training step — pipeline completed successfully.")
        return True

    # Launch training
    logger.info("🚀 Launching multi-branch model training...")
    try:
        model, performance_metric, target_encoders, frequency_maps = train_general_model_fpwl_2(
            df=combined_df_for_target,
            feature_columns=feature_columns,
            target_variable=target_variable,
            custom_target_variable=custom_target_variable,  # ← Ensure this is present
            model_type=target_type,
            model_params=model_params,
            test_size=test_size,
            random_state=random_state,
            categorical_columns=None,
            dataset_config=dataset_config,
        )

        logger.info(f"✅ Multi-branch model training completed successfully!")
        logger.info(f"📊 Performance metric: {performance_metric}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error during model training: {e}")
        logger.error(traceback.format_exc())
        return False




#"custom_target_fetch_func": "fetch_and_calculate_dk_fp_season_avg_regularseason",
# ------------------------------------------------------------------------------------------------------------


DATASET_CONFIGS_2 = {

# TEAM GAME LOGS
    "teamgamelogs_gamelogs": {   
        "name": "Team Game Logs",
        "requires_injection": False,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_season": ["SEASON_YEAR"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_game_date": ["GAME_DATE"],
            "standard_matchup": ["MATCHUP"]
        },
        "feature_columns": [
            "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov",
            "stl", "blk", "blka", "pf", "pfd", "pts",

            "fgm_rank", "fga_rank", "fg_pct_rank",
            "fg3m_rank", "fg3a_rank", "fg3_pct_rank", "ftm_rank", "fta_rank", "ft_pct_rank", "oreb_rank",
            "dreb_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank", "blk_rank", "blka_rank",
            "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank",

            "fgm_per_min", "fga_per_min", "fg_pct_per_min", "fg3m_per_min", "fg3a_per_min", "fg3_pct_per_min",
            "ftm_per_min", "fta_per_min", "ft_pct_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min",
            "ast_per_min", "tov_per_min", "stl_per_min", "blk_per_min", "blka_per_min", "pf_per_min",
            "pfd_per_min", "pts_per_min",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "win_result",  # Win/Loss
            "type": "classification",
            "transformation": lambda row: 1 if row["wl"] == "W" else 0  # Convert W/L to binary
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season_nullable": [
                "2023-24", "2022-23", "2021-22", "2020-21", "2019-20", "2018-19", "2017-18", "2016-17", "2015-16", "2014-15",
                "2013-14", "2012-13", "2011-12", "2010-11", "2009-10", "2008-09", "2007-08", "2006-07", "2005-06", "2004-05",
                "2003-04", "2002-03", "2001-02", "2000-01", "1999-00", "1998-99", "1997-98", "1996-97", "1995-96", "1994-95",
                "1993-94", "1992-93", "1991-92", "1990-91", "1989-90", "1988-89", "1987-88", "1986-87", "1985-86", "1984-85"
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_game_id", "standard_team_id"]
        },
        "context_id_features": [
            "standard_game_id", "standard_team_id", "standard_season", "standard_vs_team_id", 
            "is_home_game", "standard_game_type", 
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_vs_team_abb", "standard_team_full_name",
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "team_game_logs.game_logs", 
        "save_model_path": "saved_models_fpwl/teams/team_game_logs_game_logs_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_game_logs_game_logs.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_game_logs_game_logs.parquet",
        "profile_tracking": True
    },

# PLAYER GAME LOGS
    "playergamelogs_gamelogs": {
        "name": "Player Game Logs",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_game_date": ["GAME_DATE"],
            "standard_matchup": ["MATCHUP"],
            "nba_fantasy_pts_per_game": ["NBA_FANTASY_PTS"]
        },
        "feature_columns": [
            "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov",
            "stl", "blk", "blka", "pf", "pfd", "pts", "plus_minus",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  #/ row["gp"] if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season_nullable": seasons,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_game_id", "standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_game_id",
            "standard_season", "standard_game_type", "is_home_game", "standard_vs_team_id",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month" 
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_full_name", "standard_team_abb",
            "standard_vs_team_abb", "wl"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "player_game_logs.game_logs",
        "save_model_path": "saved_models_fpwl/players/player_game_logs__game_logs_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_game_logs_game_logs.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_game_logs_game_logs.parquet",
        "profile_tracking": True
    },

# TEAM DASH LINEUPS - player target variable
    "teamdashlineups_lineups": {
        "name": "Team Lineups nba_fantasy_pts Regression",
        "requires_injection": True,
        "column_mappings": {
            "standard_group_id": ["GROUP_ID"],
            "standard_group_name": ["GROUP_NAME"],
            "standard_group_set": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg3m", "fg3a",
            "ftm", "fta", "oreb", "dreb", "reb", "ast", "tov", "stl", 
            "blk", "blka", "pf", "pfd", "pts", "plus_minus",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", 
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", 
            "reb_per_game", "ast_per_game", "tov_per_game", "stl_per_game", 
            "blk_per_game", "blka_per_game", "pf_per_game", "pfd_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", 
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", 
            "reb_per_min", "ast_per_min", "tov_per_min", "stl_per_min", 
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5) +
                (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None 
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
            "reg_lambda": 10,  # L2 Regularization
            "reg_alpha": 5,     # L1 Regularization
            #"rare_category_threshold": 5
        },
        "fetch_params": {
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "season": ["2023-24"],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a","ftm", "fta", "oreb", "dreb", "reb", 
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a","ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "apply_target_encoding": True,
            "apply_frequency_encoding": True
        },
        "merge_config": {
            "custom_merge_keys": ["standard_group_id", "standard_team_id", "standard_season"],
        },
        "context_id_features": [
            "standard_group_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_coach_name", "standard_group_name", "standard_group_set",
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "team_dash_lineups.lineups",
        "save_model_path": "saved_models_fpwl/teams/team_dash_lineups_lineups_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_lineups_lineups.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_lineups_lineups.parquet",
        "profile_tracking": True
    },

    # team target variable
    "teamdashlineups_lineups_2": {
        "name": "Team Lineups W_PCT Regression",
        "requires_injection": True,
        "column_mappings": {
            "standard_group_id": ["GROUP_ID"],
            "standard_group_name": ["GROUP_NAME"],
            "standard_group_set": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg3m", "fg3a",
            "ftm", "fta", "oreb", "dreb", "reb", "ast", "tov", "stl", 
            "blk", "blka", "pf", "pfd", "pts", "plus_minus", # "w_pct", "w", "l",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", 
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", 
            "reb_per_game", "ast_per_game", "tov_per_game", "stl_per_game", 
            "blk_per_game", "blka_per_game", "pf_per_game", "pfd_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", 
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", 
            "reb_per_min", "ast_per_min", "tov_per_min", "stl_per_min", 
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
            "reg_lambda": 10,  # L2 Regularization
            "reg_alpha": 5,     # L1 Regularization
            #"rare_category_threshold": 5
        },
        "fetch_params": {
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "season": ["2023-24"],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a","ftm", "fta", "oreb", "dreb", "reb", 
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a","ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "apply_target_encoding": True,
            "apply_frequency_encoding": True
        },
        "merge_config": {
            "custom_merge_keys": ["standard_group_id", "standard_team_id", "standard_season"],
        },
        "context_id_features": [
            "standard_group_id", "standard_team_id", "standard_season",
            "standard_group_name", "standard_group_set", "standard_coach_id", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "team_dash_lineups.lineups",
        "save_model_path": "saved_models_fpwl/teams/team_dash_lineups_lineups_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_lineups_lineups.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_lineups_lineups.parquet",
        "profile_tracking": True
    },

# BOXSCORE TRADITIONAL PLAYER STATS
    "boxscoretraditionalv2_playerstats": {  
        "name": "Box Score Traditional - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_player_position": ["START_POSITION"]
        },
        "feature_columns": [
            # Core stats
            "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", 
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", 
            "stl", "blk", "to", "pf", "pts", "plus_minus",

            # Per-minute stats
            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", 
            "ftm_per_min", "fta_per_min", "oreb_per_min", 
            "dreb_per_min", "reb_per_min", "ast_per_min", "stl_per_min", "blk_per_min", 
            "to_per_min", "pf_per_min", "pts_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) #/ row["gp"] if row["gp"] > 0 else None
            #"custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "game_id": game_id_all,  
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct", 
                "oreb", "dreb", "reb", "ast", "stl", "blk", "to", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_game_id",
            "standard_season", "standard_player_position", "standard_game_type",

            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",

            "standard_last_game_id",
            "last_game_home_team_id", "last_game_visitor_team_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
            #"game_status_id"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_player_name", "standard_team_full_name",
            "last_game_home_team_full_name", "last_game_home_team_abb", 
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            #"game_status_text"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "boxscore_traditional_v2.player_stats",
        "save_model_path": "saved_models_fpwl/players/boxscore_traditional_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/boxscore_traditional_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/boxscore_traditional_v2_player_stats.parquet",
        "profile_tracking": True
    },

# BOXSCORE TRADITIONAL TEAM STATS
    "boxscoretraditionalv2_teamstats": {   
        "name": "Boxscore Traditional V2 Team Stats",
        "requires_injection": False,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_city": ["TEAM_CITY"]
        },
        "feature_columns": [
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb",
            "ast", "stl", "blk", "to", "pf", 

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", 
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min",
            "ast_per_min", "stl_per_min", "blk_per_min", "to_per_min", "pf_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend", 
    
            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend"
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": [
                "0022300001", "0022300002", "0022300003", "0022300004", "0022300005", 
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb","ast", 
                "stl", "blk", "to", "pf"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_game_id", "standard_team_id"]
        },
        "context_id_features": [
            "standard_game_id", "standard_team_id", "standard_team_full_name", 
            "standard_team_abb", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id", "last_game_home_team_full_name",
            "last_game_home_team_abb", "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "boxscore_traditional_v2.team_stats",
        "save_model_path": "saved_models_fpwl/teams/boxscore_traditional_v2_team_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/boxscore_traditional_v2_team_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/boxscore_traditional_v2_team_stats.parquet",
        "profile_tracking": True
    },

    "boxscoretraditionalv2_teamstarterbenchstats": {   
        "name": "Boxscore Traditional V2 Team Starter/Bench Stats",
        "requires_injection": False,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_starters_bench": ["STARTERS_BENCH"]
        },
        "feature_columns": [
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb",
            "ast", "stl", "blk", "to", "pf",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", 
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min",
            "ast_per_min", "stl_per_min", "blk_per_min", "to_per_min", "pf_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num",  
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "starters_vs_bench",
            "type": "regression",
            "transformation": lambda row: (
                ((row["fg_pct"] + row["fg3_pct"] + row["ft_pct"]) +  # Shooting efficiency
                (row["reb"] + row["ast"] - row["to"]) +  # Playmaking & rebounding
                (row["pts"] / max(row["min"], 1e-6)))  # Prevents division by zero
            ) if all(k in row and row[k] is not None for k in [ 
                "fg_pct", "fg3_pct", "ft_pct", "reb", "ast", "to", "min", "pts"
            ]) else None

        # extra
        #"target_dataset_keys": ["boxscoresummaryv2_linescore"],
        #"target_variable_config": {
            #"variable": "win_loss_result",
            #"type": "classification",
            #"transformation": lambda row: (
            #    1 if row["pts"] == max(row["pts"], row.get("opponent_pts", 0)) else 0
            #)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": [
                "0022300001", "0022300002", "0022300003", "0022300004", "0022300005", 
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb","ast", 
                "stl", "blk", "to", "pf"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_starters_bench", "standard_game_id", "standard_team_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_game_id", "standard_team_full_name",
            "standard_team_abb", "standard_starters_bench", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id",
            "last_game_home_team_abb", "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "boxscore_traditional_v2.team_starter_bench_stats",
        "save_model_path": "saved_models_fpwl/teams/boxscore_traditional_v2_team_starter_bench_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/boxscore_traditional_v2_team_starter_bench_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/boxscore_traditional_v2_team_starter_bench_stats.parquet",
        "profile_tracking": True
    },

# PLAY BY PLAY V2
    "playbyplayv2_playbyplay": {
        "name": "Play-by-Play Event Tracking",
        "requires_injection": False,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_home_description": ["HOMEDESCRIPTION"],
            "standard_neutral_description": ["NEUTRALDESCRIPTION"],
            "standard_visitor_description": ["VISITORDESCRIPTION"],
            "standard_player1_id": ["PLAYER1_ID"],
            "standard_player2_id": ["PLAYER2_ID"],
            "standard_player3_id": ["PLAYER3_ID"],
            "standard_player1_name": ["PLAYER1_NAME"],
            "standard_player2_name": ["PLAYER2_NAME"],
            "standard_player3_name": ["PLAYER3_NAME"],
            "standard_player1_team_id": ["PLAYER1_TEAM_ID"],
            "standard_player2_team_id": ["PLAYER2_TEAM_ID"],
            "standard_player3_team_id": ["PLAYER3_TEAM_ID"],
            "standard_player1_team_city": ["PLAYER1_TEAM_CITY"],
            "standard_player2_team_city": ["PLAYER2_TEAM_CITY"],
            "standard_player3_team_city": ["PLAYER3_TEAM_CITY"],
            "standard_player1_team_abb": ["PLAYER1_TEAM_ABBREVIATION"],
            "standard_player2_team_abb": ["PLAYER2_TEAM_ABBREVIATION"],
            "standard_player3_team_abb": ["PLAYER3_TEAM_ABBREVIATION"],
        },
        "feature_columns": [
            #'eventnum', 'eventmsgtype', 'eventmsgactiontype', 'period', 'scoremargin',
            #'person1type', 'person2type', 'person3type', 'seconds_remaining',
            #'home_score', 'away_score'

            # in my get_dynamic_feature_columns function
        ],
        "target_dataset_keys": [],  
        "target_variable_config": {
            "variable": "cumulative_fantasy_points",
            "type": "regression",
            "transformation": lambda row: row.get("cumulative_fantasy_points", 0)  # Avoid missing data issues
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": ["0022201076", 
                #"0042300172", "0042300173", "0042300174", "0022300001", 
                "0022300002", 
                #"0022300003", "0022300004", "0022300005", "0022300006", "0022300007"
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl  
        },
        "merge_config": {
            "custom_merge_keys": ["eventnum", "standard_player1_id", "standard_game_id"] # maybe pctimestring too
        },
        "context_id_features": [
            "standard_game_id", "standard_player1_id", "standard_player1_team_id",
            "standard_player2_id", "standard_player2_team_id",
            "standard_player3_id", "standard_player3_team_id", "standard_game_type"
        ],
        "branch_categorical_features": [
            "standard_player1_name", "standard_player2_name", "standard_player3_name",
            "standard_player1_team_city", "standard_player2_team_city", "standard_player3_team_city",
            "standard_player1_team_abb", "standard_player2_team_abb", "standard_player3_team_abb",
            "standard_home_description", "standard_neutral_description", "standard_visitor_description",
            'substitution_team_id', 'subbed_out_player_id', 'subbed_in_player_id'
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "play_by_play_v2.play_by_play",
        "save_model_path": "saved_models_fpwl/teams/play_by_play_v2_play_by_play_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/play_by_play_v2_play_by_play.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/play_by_play_v2_play_by_play.parquet",
        "profile_tracking": True
    },

# PLAY BY PLAY V2 TEAM TARGET VARIABLE. May need to add home team id and away team id to columns.
    "playbyplayv2_playbyplay_teams": {
        "name": "Play-by-Play Event Tracking",
        "requires_injection": False,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_home_description": ["HOMEDESCRIPTION"],
            "standard_neutral_description": ["NEUTRALDESCRIPTION"],
            "standard_visitor_description": ["VISITORDESCRIPTION"],
            "standard_player1_id": ["PLAYER1_ID"],
            "standard_player2_id": ["PLAYER2_ID"],
            "standard_player3_id": ["PLAYER3_ID"],
            "standard_player1_name": ["PLAYER1_NAME"],
            "standard_player2_name": ["PLAYER2_NAME"],
            "standard_player3_name": ["PLAYER3_NAME"],
            "standard_player1_team_id": ["PLAYER1_TEAM_ID"],
            "standard_player2_team_id": ["PLAYER2_TEAM_ID"],
            "standard_player3_team_id": ["PLAYER3_TEAM_ID"],
            "standard_player1_team_city": ["PLAYER1_TEAM_CITY"],
            "standard_player2_team_city": ["PLAYER2_TEAM_CITY"],
            "standard_player3_team_city": ["PLAYER3_TEAM_CITY"],
            "standard_player1_team_abb": ["PLAYER1_TEAM_ABBREVIATION"],
            "standard_player2_team_abb": ["PLAYER2_TEAM_ABBREVIATION"],
            "standard_player3_team_abb": ["PLAYER3_TEAM_ABBREVIATION"],
        },
        "feature_columns": [
            #'eventnum', 'eventmsgtype', 'eventmsgactiontype', 'period', 'scoremargin',
            #'person1type', 'person2type', 'person3type', 'seconds_remaining',
            #'home_score', 'away_score'

            # in my get_dynamic_feature_columns function
        ],
        "target_dataset_keys": [],  
        "target_variable_config": {
            "variable": "score_margin", 
            "type": "regression",
            "transformation": lambda row: row["home_score"] - row["away_score"]
        },
        #"target_variable_config": {
        #    "variable": "win_probability",
        #    "type": "regression",
        #    "transformation": lambda row: 1 / (1 + np.exp(-(row["home_score"] - row["away_score"]) / (row["seconds_remaining"] + 1)))
        #}, 
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": ["0022201076", 
                #"0042300172", "0042300173", "0042300174", "0022300001", 
                #"0022300002", 
                #"0022300003", "0022300004", "0022300005", "0022300006", "0022300007"
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl  
        },
        "merge_config": {
            "custom_merge_keys": ["eventnum", "standard_player1_team_id", "standard_game_id"] # maybe pctimestring too
        },
        "context_id_features": [
            'standard_game_id', 'standard_home_description', 'standard_neutral_description',
            'standard_visitor_description', 'standard_player1_id', 'standard_player1_name',
            'standard_player1_team_id', 'standard_player1_team_city', 'standard_player1_team_abb',
            'standard_player2_id', 'standard_player2_name', 'standard_player2_team_id',
            'standard_player2_team_city', 'standard_player2_team_abb', 'standard_player3_id',
            'standard_player3_name', 'standard_player3_team_id', 'standard_player3_team_city',
            'standard_player3_team_abb', 'substitution_team_id', 'subbed_out_player_id',
            'subbed_in_player_id', 'standard_game_type'
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "play_by_play_v2.play_by_play",
        "save_model_path": "saved_models_fpwl/teams/play_by_play_v2_play_by_play_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/play_by_play_v2_play_by_play.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/play_by_play_v2_play_by_play.parquet",
        "profile_tracking": True
    },

# PLAY BY PLAY V3
    "playbyplayv3_playbyplay": {
        "name": "Play-by-Play Event Tracking v3",
        "requires_injection": False,
        "column_mappings": {
            "standard_game_id": ["gameId"],
            "standard_player_id": ["personId"],
            "standard_player_name": ["playerNameI"],
            "standard_team_id": ["teamId"],
            "standard_team_abb": ["teamTricode"],
            "eventnum": ["actionNumber"],
            "seconds_remaining": ["clock"],
            "x_location": ["xLegacy"],
            "y_location": ["yLegacy"],
            "shot_distance": ["shotDistance"],
            "shot_result": ["shotResult"],
            "is_field_goal": ["isFieldGoal"],
            "home_score": ["scoreHome"],
            "away_score": ["scoreAway"],
            "total_points": ["pointsTotal"],
            "play_home_or_away_team": ["location"],
            "standard_description": ["description"],
            "action_type": ["actionType"],
            "shot_type": ["subType"],
            "action_id": ["actionId"],
        },
        "feature_columns": [ 
            "action_id", "eventnum", "seconds_remaining", "period", "x_location", "y_location", "shot_distance", "shot_result",  
            "home_score", "away_score", "total_points"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "cumulative_fantasy_points_v3",
            "type": "regression",
            "transformation": lambda row: row.get("cumulative_fantasy_points", 0)  # Default to 0 if missing
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": [
                "0022201076", #"0042300172", "0042300173", "0042300174", "0022300001", 
                #"0022300002", "0022300003", "0022300004", "0022300005", "0022300006", "0022300007"
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl  # General preprocessing (no special modifications)
        },
        "merge_config": {
            "custom_merge_keys": ["eventnum", "standard_player_id", "standard_game_id"]
        },
        "context_id_features": [
            "is_field_goal", "play_home_or_away_team", "standard_description", "action_type", "shot_type"
            "standard_game_id", "standard_team_id", "standard_team_abb", "standard_player_id", "standard_player_name", 
            "standard_game_type"
        ],
        "profile_section": "play_by_play_v3.play_by_play",
        "save_model_path": "saved_models_fpwl/teams/play_by_play_v3_play_by_play_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/play_by_play_v3_play_by_play.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/play_by_play_v3_play_by_play.parquet",
        "profile_tracking": True
    },

# PLAY BY PLAY V3 TEAM TARGET VARIABLE
    "playbyplayv3_playbyplay_teams": {
        "name": "Play-by-Play Event Tracking v3",
        "requires_injection": False,
        "column_mappings": {
            "standard_game_id": ["gameId"],
            "standard_player_id": ["personId"],
            "standard_player_name": ["playerNameI"],
            "standard_team_id": ["teamId"],
            "standard_team_abb": ["teamTricode"],
            "eventnum": ["actionNumber"],
            "seconds_remaining": ["clock"],
            "x_location": ["xLegacy"],
            "y_location": ["yLegacy"],
            "shot_distance": ["shotDistance"],
            "shot_result": ["shotResult"],
            "is_field_goal": ["isFieldGoal"],
            "home_score": ["scoreHome"],
            "away_score": ["scoreAway"],
            "total_points": ["pointsTotal"],
            "play_home_or_away_team": ["location"],
            "standard_description": ["description"],
            "action_type": ["actionType"],
            "shot_type": ["subType"],
            "action_id": ["actionId"],
        },
        "feature_columns": [ 
            "action_id", "eventnum", "seconds_remaining", "period", "x_location", "y_location", "shot_distance", "shot_result",  
            "home_score", "away_score", "total_points",            
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "score_margin", # "team_relative_score",
            "type": "regression",
            "transformation": lambda row: row["home_score"] - row["away_score"]
            # lambda row: calculate_team_relative_score_v3(row)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": [
                "0022201076", #"0042300172", "0042300173", "0042300174", "0022300001", 
                #"0022300002", "0022300003", "0022300004", "0022300005", "0022300006", "0022300007"
            ],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl  # General preprocessing (no special modifications)
        },
        "merge_config": {
            "custom_merge_keys": ["eventnum", "standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "is_field_goal", "play_home_or_away_team", "standard_description", "action_type", "shot_type"
            "standard_game_id", "standard_team_id", "standard_team_abb", "standard_player_id", "standard_player_name",
            "standard_game_type" 
        ],
        "profile_section": "play_by_play_v3.play_by_play",
        "save_model_path": "saved_models_fpwl/teams/play_by_play_v3_play_by_play_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/play_by_play_v3_play_by_play.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/play_by_play_v3_play_by_play.parquet",
        "profile_tracking": True
    },

# LEAGUE DASH PLAYER CLUTCH
    "leaguedashplayerclutch_clutchstats": {
        "name": "League Dash Player Clutch Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_age": ["AGE"],
            "standard_group_set": ["GROUP_SET"]
        },
        "feature_columns": [
            "standard_age", "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min",

            "gp_rank", "min_rank", "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank", "fg3_pct_rank",
            "ftm_rank", "fta_rank", "ft_pct_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank", "blk_rank",
            "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank", "dd2_rank", "td3_rank", # "nba_fantasy_pts_rank",
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", 
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3",
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3",
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb", "standard_group_set"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "league_dash_player_clutch.clutch_stats",
        "save_model_path": "saved_models_fpwl/players/league_dash_player_clutch_clutch_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/league_dash_player_clutch_clutch_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/league_dash_player_clutch_clutch_stats.parquet",
        "profile_tracking": True
    },

# LEAGUE DASH TEAM CLUTCH
    "leaguedashteamclutch_teamclutch": { 
        "name": "League Dash Team Clutch Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"]
        },
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov",
            "stl", "blk", "blka", "pf", "pfd", "pts", "plus_minus",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game",
            "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", "ast_per_game",
            "tov_per_game", "stl_per_game", "blk_per_game", "blka_per_game", "pf_per_game",
            "pfd_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min",
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "tov_per_min", "stl_per_min", "blk_per_min", "blka_per_min", "pf_per_min",
            "pfd_per_min", "pts_per_min",

            "gp_rank", "min_rank", "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank", "fg3_pct_rank",
            "ftm_rank", "fta_rank", "ft_pct_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank", "blk_rank",
            "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank", "w_rank", "l_rank", "w_pct_rank"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",  # Win percentage
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24", "2022-23"],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",  
            "min_column": "min",  
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", 
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_season"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "league_dash_team_clutch.team_clutch_stats",
        "save_model_path": "saved_models_fpwl/teams/league_dash_team_clutch_team_clutch_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/league_dash_team_clutch_team_clutch_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/league_dash_team_clutch_team_clutch_stats.parquet"
    },

# LEAGUE LINEUP VIZ
    "leaguelineupviz_leaguelineupviz": {
        "name": "League Lineup Viz",
        "requires_injection": True,
        "column_mappings": {
            "standard_group_id": ["GROUP_ID"],
            "standard_group_name": ["GROUP_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"]
        },
        "feature_columns": [
            "min", "off_rating", "def_rating", "pace", "ts_pct", "fta_rate", 
            "tm_ast_pct", "pct_fga_2pt", "pct_fga_3pt", "pct_pts_2pt_mr", 
            "pct_pts_fb", "pct_pts_ft", "pct_pts_paint", "pct_ast_fgm", 
            "pct_uast_fgm", "opp_fg3_pct", "opp_efg_pct", "opp_fta_rate", 
            "opp_tov_pct"
        ],
        "target_dataset_keys": ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "group_nba_fantasy_pts",  
            # extra
            # "variable": "net_rating",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
            "reg_lambda": 10,  # L2 Regularization
            "reg_alpha": 5,     # L1 Regularization
            #"rare_category_threshold": 5
        },
        "fetch_params": {
            "season": ["2023-24"], 
            "dataset_index": 0,
            "minutes_min": 10  # Minimum minutes for a lineup to be included
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl, 
            "apply_target_encoding": True,
            "apply_frequency_encoding": True
        },
        "merge_config": {
            "custom_merge_keys": ["standard_group_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_group_id", "standard_group_name", "standard_team_id", 
            "standard_team_abb", "standard_season"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "league_lineup_viz.league_lineup_viz_stats",
        "save_model_path": "saved_models_fpwl/teams/league_lineup_viz_league_lineup_viz_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/league_lineup_viz_league_lineup_viz.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/league_lineup_viz_league_lineup_viz.parquet",
        "profile_tracking": True
    },

# LEAGUE PLAYER ON DETAILS
    "leagueplayerondetails_playersoncourt": { 
        "name": "League Player On/Off Court Details - W_PCT",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_vs_player_id": ["VS_PLAYER_ID"], # probably should just be standard player id
            "standard_team_name": ["TEAM_NAME"],
            "standard_vs_player_name": ["VS_PLAYER_NAME"],
            "standard_group_set": ["GROUP_SET"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_court_status": ["COURT_STATUS"],
        },
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov",
            "stl", "blk", "blka", "pf", "pfd", "pts",
            
            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", 
            "reb_per_game", "ast_per_game", "tov_per_game", "stl_per_game", 
            "blk_per_game", "blka_per_game", "pf_per_game", "pfd_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", 
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", 
            "reb_per_min", "ast_per_min", "tov_per_min", "stl_per_min", 
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min", "pts_per_min"
        ],
        "target_variable_config": {
            "variable": "w_pct",  # Win Percentage
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
            #"reg_lambda": 10,  # L2 Regularization
            #"reg_alpha": 5,    # L1 Regularization
        },
        "fetch_params": {
            "team_id": [1610612737, 1610612738],
            "season": ["2023-24", "2022-23"],
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", 
                "dreb", "reb", "ast", "tov", "stl", "blk", "blka", 
                "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", 
                "dreb", "reb", "ast", "tov", "stl", "blk", "blka", 
                "pf", "pfd", "pts"
            ]
            #"apply_target_encoding": True,
            #"apply_frequency_encoding": True
        },
        "merge_config": {
            "custom_merge_keys": ["standard_vs_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_vs_player_id", "standard_team_full_name", "standard_season",
            "standard_vs_player_name", "standard_group_set", "standard_team_abb", "standard_court_status"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "league_player_on_details.player_on_court",
        "save_model_path": "saved_models_fpwl/teams/league_player_on_details_players_on_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/league_player_on_details_players_on_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/league_player_on_details_players_on_court.parquet"
    },

# LEAGUE SEASON MATCHUPS
    "leagueseasonmatchups_seasonmatchups": {
        "name": "League Season Matchups - Nba Fantasy Pts",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["OFF_PLAYER_ID"],
            "standard_def_player_id": ["DEF_PLAYER_ID"],
            "standard_player_name": ["OFF_PLAYER_NAME"],
            "standard_def_player_name": ["DEF_PLAYER_NAME"],
            "min": ["MATCHUP_MIN"]
        },
        "feature_columns": [
            "gp", "min", "partial_poss", "team_pts", "player_pts", "matchup_ast", "matchup_tov", "matchup_blk", 
            "matchup_fgm", "matchup_fga", "matchup_fg_pct", "matchup_fg3m", "matchup_fg3a", "matchup_fg3_pct", 
            #"help_blk", "help_fgm", "help_fga", "help_fg_perc", # for some reason all are 0
            "matchup_ftm", "matchup_fta", "sfl", "matchup_time_sec",

            "min_per_game", "partial_poss_per_game", "team_pts_per_game", "player_pts_per_game", "matchup_ast_per_game", "matchup_tov_per_game",
            "matchup_blk_per_game", "matchup_fgm_per_game", "matchup_fga_per_game", "matchup_fg3m_per_game",
            "matchup_fg3a_per_game", 
            #"help_blk_per_game", "help_fgm_per_game", "help_fga_per_game", # for some reason all are 0
            "matchup_ftm_per_game", "matchup_fta_per_game", "sfl_per_game", "matchup_time_sec_per_game",

            "partial_poss_per_min", "team_pts_per_min", "player_pts_per_min", "matchup_ast_per_min", "matchup_tov_per_min",
            "matchup_blk_per_min", "matchup_fgm_per_min", "matchup_fga_per_min", "matchup_fg3m_per_min",
            "matchup_fg3a_per_min", 
            #"help_blk_per_min", "help_fgm_per_min", "help_fga_per_min", # for some reason all are 0
            "matchup_ftm_per_min", "matchup_fta_per_min", "sfl_per_min" # "matchup_time_sec_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "matchup_impact_score",
            "type": "regression",
             "transformation": lambda row: (
                 (row["player_pts"] + 1.5 * row["matchup_ast"] - 1.5 * row["matchup_tov"] + 3 * row["matchup_fgm"]) / 
                 row["partial_poss"] if row["partial_poss"] > 0 else None
             )
        },
        # extra
            #"target_dataset_keys": ["fantasywidget_fantasywidgetresult"],
            #"variable": "nba_fantasy_pts",
            #"type": "regression",
            #"transformation": None  # Fantasy points already fetched from the widget dataset
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
            #"reg_lambda": 10,  # L2 Regularization
            #"reg_alpha": 5,    # L1 Regularization
        },
        "fetch_params": {
            "season": seasons,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "partial_poss","team_pts", "player_pts", "matchup_ast", "matchup_tov", "matchup_blk", "matchup_fgm", 
                "matchup_fga", "matchup_fg3m", "matchup_fg3a", "help_blk", "help_fgm", "help_fga", "matchup_ftm", 
                "matchup_fta", "sfl", "matchup_time_sec" 
            ],
            "columns_to_minute_average": [
                "partial_poss","team_pts", "player_pts", "matchup_ast", "matchup_tov", "matchup_blk", "matchup_fgm", 
                "matchup_fga", "matchup_fg3m", "matchup_fg3a", "help_blk", "help_fgm", "help_fga", "matchup_ftm", 
                "matchup_fta", "sfl", "matchup_time_sec"
            ],
            "apply_target_encoding": True,
            "apply_frequency_encoding": True
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_def_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_def_player_id", "standard_season"            
        ],

        "branch_categorical_features": [
            "standard_player_name", "standard_def_player_name"   
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "league_season_matchups.season_matchups",
        "save_model_path": "saved_models_fpwl/players/league_season_matchups_season_matchups_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/league_season_matchups_season_matchups.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/league_season_matchups_season_matchups.parquet"
    },

# MATCHUPSROLLUP DATASET
    "matchupsrollup_matchupsrollup": {
        "name": "Matchups Rollup - Position Specific - Defensive Fantasy Impact Score",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["DEF_PLAYER_ID"],
            "standard_player_name": ["DEF_PLAYER_NAME"],
            "standard_player_position": ["POSITION"],
            "min": ["MATCHUP_MIN"]
        },
        "feature_columns": [
            #"percent_of_time",
            "gp", "min", "partial_poss", "matchup_fgm", "matchup_fga", "matchup_fg_pct",
            "matchup_fg3m", "matchup_fg3a", "matchup_fg3_pct", "matchup_ftm", "matchup_fta",
            "player_pts", "team_pts", "matchup_ast", "matchup_tov", "matchup_blk", "sfl",

            "min_per_game", "player_pts_per_game", "team_pts_per_game", "matchup_ast_per_game", "matchup_tov_per_game",
            "matchup_blk_per_game", "matchup_fgm_per_game", "matchup_fga_per_game",
            "matchup_fg3m_per_game", "matchup_fg3a_per_game", "matchup_ftm_per_game", "matchup_fta_per_game", "sfl_per_game",

            "player_pts_per_min", "team_pts_per_min", "matchup_ast_per_min", "matchup_tov_per_min",
            "matchup_blk_per_min", "matchup_fgm_per_min", "matchup_fga_per_min",
            "matchup_fg3m_per_min", "matchup_fg3a_per_min", "matchup_ftm_per_min", "matchup_fta_per_min", "sfl_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "defensive_fantasy_impact_score",
            "type": "regression",
            "transformation": lambda row: (
                (row["matchup_tov"] + row["matchup_blk"] - row["player_pts"] - row["sfl"]) / row["min"]
                if row["min"] > 0.1 else None
            )
        },
        # extra - probably don't use since no team id
        #     "variable": "team_def_efficiency",
        #     "transformation": lambda row: (
        #         1 - (row["team_pts"] / row["partial_poss"]) if row["partial_poss"] > 0 else None
        #     )
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
            #"reg_lambda": 10,  # L2 Regularization
            #"reg_alpha": 5     # L1 Regularization
        },

        "fetch_params": {
            "season": seasons,
            "dataset_index": 0
        },

        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "player_pts", "team_pts", "matchup_ast", "matchup_tov",
                "matchup_blk", "matchup_fgm", "matchup_fga",
                "matchup_fg3m", "matchup_fg3a", "matchup_ftm", "matchup_fta", "sfl"
            ],
            "columns_to_minute_average": [
                "player_pts", "team_pts", "matchup_ast", "matchup_tov",
                "matchup_blk", "matchup_fgm", "matchup_fga",
                "matchup_fg3m", "matchup_fg3a", "matchup_ftm", "matchup_fta", "sfl"
            ],
            #"apply_target_encoding": True,
            #"apply_frequency_encoding": True
        },

        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"] # "standard_player_position",
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_player_position"
        ],
        #"row_filter": lambda df: df["standard_player_position"] != "TOTAL",  # Train on individual position rows only
        "row_filter": lambda df: df["standard_player_position"] == "TOTAL",  # Train on TOTAL rows only
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "matchups_rollup.matchups_rollup",
        "save_model_path": "saved_models_fpwl/players/matchups_rollup_matchups_rollup_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/matchups_rollup_matchups_rollup.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/matchups_rollup_matchups_rollup.parquet"
    },

# PLAYERCAREERSTATS DATASET
    "playercareerstats_careertotalregularseason": {
        "name": "Player Career Stats - Regular Season",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"] # not adding to categorical or features because all 0.
        },
        "add_columns": {"standard_game_type": "regular_season"},
        "feature_columns": [
            "gp", "gs", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
            "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", 
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min",
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
             # 0.08 Slightly lower learning rate for stability
            #"reg_lambda": 12,  # Prevents overfitting
            #"reg_alpha": 6,  # L1 regularization to drop unimportant features
          },
        "fetch_params": {
            "player_id": player_id_all,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ],
            #"apply_target_encoding": True,
            #"apply_frequency_encoding": True
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_type"
        ],
        "branch_categorical_features": [],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_career_stats.career_total_regular_season",
        "save_model_path": "saved_models_fpwl/players/player_career_stats_career_total_regular_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_career_stats_career_total_regular_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_career_stats_career_total_regular_season.parquet"
    },

    "playercareerstats_careertotalpostseason": {
        "name": "Player Career Stats - Postseason",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["Team_ID"],
            "min": ["MIN"],
            "standard_age": ["PLAYER_AGE"]
        },
        "add_columns": {"standard_game_type": "post_season"},
        "feature_columns": [
            "gp", "gs", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
            "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min",
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
             # 0.08 Slightly lower learning rate for stability
            #"reg_lambda": 12,  # Prevents overfitting
            #"reg_alpha": 6,  # L1 regularization to drop unimportant features
        },
        "fetch_params": {
            "player_id": player_id_all,
            "dataset_index": 3  # Postseason-specific index
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_type", # "standard_team_id", # team id all 0
        ],
        "branch_categorical_features": [],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_career_stats.career_total_post_season",
        "save_model_path": "saved_models_fpwl/players/player_career_stats_career_total_post_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_career_stats_career_total_post_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_career_stats_career_total_post_season.parquet"
    },

    "playercareerstats_seasontotalregularseason": {
        "name": "Player Career Stats - Season Total Regular Season",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_season": ["SEASON_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_age": ["PLAYER_AGE"]
        },
        "add_columns": {"standard_game_type": "regular_season"},
        "feature_columns": [
            "standard_age", "gp", "gs", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
            "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min",
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
             # 0.08 Slightly lower learning rate for stability
            #"reg_lambda": 12,  # Prevents overfitting
            #"reg_alpha": 6,  # L1 regularization to drop unimportant features
        },
        "fetch_params": {
            "player_id": player_id_all,  
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season", "standard_team_id", "standard_game_type"
        ],
        "branch_categorical_features": [],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_career_stats.season_total_regular_season",
        "save_model_path": "saved_models_fpwl/players/player_career_stats_season_total_regular_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_career_stats_season_total_regular_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_career_stats_season_total_regular_season.parquet"
    },

    "playercareerstats_seasontotalpostseason": {
        "name": "Player Career Stats - Season Totals Postseason",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_season": ["SEASON_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_age": ["PLAYER_AGE"]
        },
        "add_columns": {"standard_game_type": "post_season"},
        "feature_columns": [
            "standard_age", "gp", "gs", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
            "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min",
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_points",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
             # 0.08 Slightly lower learning rate for stability
            #"reg_lambda": 12,  # Prevents overfitting
            #"reg_alpha": 6,  # L1 regularization to drop unimportant features
        },
        "fetch_params": {
            "player_id": player_id_all,  
            "dataset_index": 2  
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_game_type"
        ],
        "branch_categorical_features": [],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_career_stats.season_total_post_season",
        "save_model_path": "saved_models_fpwl/players/player_career_stats_season_total_post_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_career_stats_season_total_post_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_career_stats_season_total_post_season.parquet"
    },

# PLAYER COMPARE. check to use.
    "playercompare_overallcompare": {
        "name": "Player Compare - Overall Comparison",
        "requires_injection": True,
        "column_mappings": {
            "standard_overall_compare": ["GROUP_SET"],
            "standard_player_description": ["DESCRIPTION"]
        },
        "add_columns": {},
        "feature_columns": [
            "comparison_id",
            "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov",
            "stl", "blk", "blka", "pf", "pfd", "pts",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "reb_per_min", "ast_per_min", "stl_per_min", "blk_per_min", 
            "tov_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                (row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5) +
                (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +
                (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +
                (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3
                ) / row["min"] if row["min"] > 0 else None
            )
        },
        # "variable": "fantasy_win",
        # "transformation": lambda row: 1 if row["nba_fantasy_pts"] > row["vs_nba_fantasy_pts"] else 0
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id_list": [2544, 101108, 200768, 200782, 201142],
                               #201143, 201144, 201145, 201152, 201565], 
            "vs_player_id_list": [201565, 201566, 201567, 201568, 201569], 
                                  #201572, 201577, 201580, 201587, 201599],  
            "season": ["2023-24"],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "reb", "ast",
                "stl", "blk", "tov", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_vs_player_id", "comparison_id", "standard_overall_compare"]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_season", "standard_overall_compare", "comparison_id",
            "standard_player_description"
        ],
        "row_filter": lambda df: df["standard_player_id"] != df["standard_vs_player_id"],  # Exclude self-matchups
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_compare.overall_compare",
        "save_model_path": "saved_models_fpwl/players/player_compare_overall_compare_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_compare_overall_compare.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_compare_overall_compare.parquet"
    },

# PLAYER DASHBOARD BY CLUTCH
    "playerdashboardbyclutch_last30sec3point": {
        "name": "Player Dashboard by Clutch - Last 30 Sec 3 Point",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last30sec3point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last30sec3point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_10_sec_3pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_10_sec_3pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_10_sec_3pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_10_sec_3pt.parquet"
    },

    "playerdashboardbyclutch_last30sec3point2": {
        "name": "Player Dashboard by Clutch - Last 30 Sec 3 Point 2",
        "requires_injection": True,
        "column_mappings": {
            "standard_clutch_last30sec3point2": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 9
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last30sec3point2"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_30_sec_3pt_2",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_30_sec_3pt_2_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_30_sec_3pt_2.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_30_sec_3pt_2.parquet"
    },

    "playerdashboardbyclutch_last10sec3point": {
        "name": "Player Dashboard by Clutch - Last 10 Sec 3 Point",
        "requires_injection": True,
        "column_mappings": {
            "standard_clutch_last10sec3point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last10sec3point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_10_sec_3pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_10_sec_3pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_10_sec_3pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_10_sec_3pt.parquet"
    },

    "playerdashboardbyclutch_last10sec3point2": {
        "name": "Player Dashboard by Clutch - Last 10 Sec 3 Point 2",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last10sec3point2": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "n_estimators": 25, 
            "learning_rate": 0.05, 
            "max_depth": 2
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 10
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last10sec3point2"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_10_sec_3pt_2",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_10_sec_3pt_2_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_10_sec_3pt_2.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_10_sec_3pt_2.parquet"
    },

    "playerdashboardbyclutch_last1min5point": {
        "name": "Player Dashboard by Clutch - Last 1 Min 5 Point",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last1min5point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 3
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last1min5point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_1_min_5pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_1_min_5pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_1_min_5pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_1_min_5pt.parquet"
    },

    "playerdashboardbyclutch_last1minplusminus5point": {
        "name": "Player Dashboard by Clutch - Last 1 Min ± 5 Points",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last1minplusminus5point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 8
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last1minplusminus5point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_1_min_plus_minus_5pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_1_min_plus_minus_5pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_1_min_plus_minus_5pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_1_min_plus_minus_5pt.parquet"
    },

    "playerdashboardbyclutch_last3min5point": {
        "name": "Player Dashboard by Clutch - Last 3 Min ≤ 5 Points",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last3min5point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 2
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last3min5point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_3_min_5pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_3_min_5pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_3_min_5pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_3_min_5pt.parquet"
    },

    "playerdashboardbyclutch_last3minplusminus5point": {
        "name": "Player Dashboard by Clutch - Last 3 Min ±5 Points",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last3minplusminus5point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 7
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last3minplusminus5point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_3_min_plusminus_5pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_3_min_plusminus_5pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_3_min_plusminus_5pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_3_min_plusminus_5pt.parquet"
    },

    "playerdashboardbyclutch_last5min5point": {
        "name": "Player Dashboard by Clutch - Last 5 Min ≤ 5 Points",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last5min5point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last5min5point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_5_min_5pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_5_min_5pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_5_min_5pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_5_min_5pt.parquet"
    },

    "playerdashboardbyclutch_last5minplusminus5point": {
        "name": "Player Dashboard by Clutch - Last 5 Min ± 5 Points",
        "requires_injection": True,  
        "column_mappings": {
            "standard_clutch_last5minplusminus5point": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts_last5minplusminus5point",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["min"]
            #    if row["min"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 6
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_clutch_last5minplusminus5point"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_clutch.last_5_min_plus_minus_5pt",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_clutch_last_5_min_plus_minus_5pt_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_clutch_last_5_min_plus_minus_5pt.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_clutch_last_5_min_plus_minus_5pt.parquet"
    },

# PLAYER DASHBOARD BY GAME SPLITS
    "playerdashboardbygamesplits_byactualmargin": {
        "name": "Player Dashboard by Game Splits - By Actual Margin",
        "requires_injection": True,  
        "column_mappings": {
            "standard_game_splits_actualmargin": ["GROUP_VALUE"],
            "standard_game_splits_type_byactualmargin": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_game_splits_actualmargin"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_game_splits_actualmargin", "standard_game_splits_type_byactualmargin"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_game_splits.by_actual_margin",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_game_splits_by_actual_margin_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_game_splits_by_actual_margin.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_game_splits_by_actual_margin.parquet"
    },

    "playerdashboardbygamesplits_byhalf": {
        "name": "Player Dashboard by Game Splits - By Half",
        "requires_injection": True,  
        "column_mappings": {
            "standard_game_splits_byhalf": ["GROUP_VALUE"],
            "standard_game_splits_type_byhalf": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_game_splits_byhalf"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_game_splits_byhalf", "standard_game_splits_type_byhalf"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_game_splits.by_half",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_game_splits_by_half_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_game_splits_by_half.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_game_splits_by_half.parquet"
    },

    "playerdashboardbygamesplits_byperiod": {
        "name": "Player Dashboard by Game Splits - By Period",
        "requires_injection": True,  
        "column_mappings": {
            "standard_game_splits_byperiod": ["GROUP_VALUE"],
            "standard_game_splits_type_byperiod": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 2
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_game_splits_byperiod"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_game_splits_byperiod", "standard_game_splits_type_byperiod"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_game_splits.by_period",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_game_splits_by_period_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_game_splits_by_period.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_game_splits_by_period.parquet"
    },

# PLAYER DASHBOARD BY GAME SPLITS - BY SCORE MARGIN
    "playerdashboardbygamesplits_byscoremargin": {
        "name": "Player Dashboard by Game Splits - By Score Margin",
        "requires_injection": True,  
        "column_mappings": {
            "standard_game_splits_scoremargin": ["GROUP_VALUE"],
            "standard_game_splits_type_byscoremargin": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 3
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_game_splits_scoremargin"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_game_splits_scoremargin", "standard_game_splits_type_byscoremargin"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_game_splits.by_score_margin",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_game_splits_by_score_margin_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_game_splits_by_score_margin.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_game_splits_by_score_margin.parquet"
    },

# overall stats for a season. using as main for per game.
    "playerdashboardbygamesplits_overall": {
        "name": "Player Dashboard by Game Splits - Overall",
        "requires_injection": True,  
        "column_mappings": {
            "standard_game_splits_overall": ["GROUP_VALUE"],
            "standard_game_splits_type_overall": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_game_splits_overall"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_game_splits_overall", "standard_game_splits_type_overall"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_game_splits.overall",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_game_splits_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_game_splits_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_game_splits_overall.parquet"
    },

# PLAYER DASHBOARD BY GENERAL SPLITS. seems better than playerfantasyprofile_daysrest. double check. using.
    "playerdashboardbygeneralsplits_daysrest": {
        "name": "Player Dashboard by General Splits - Days Rest",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_daysrest": ["GROUP_VALUE"],
            "standard_general_splits_type_daysrest": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 6
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_daysrest"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season", "standard_general_splits_daysrest"
        ],
        "branch_categorical_features": [
            "standard_general_splits_type_daysrest"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.days_rest",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_days_rest_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_days_rest.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_days_rest.parquet"
    },

# other identical _location in y_extra_dataset.py
    "playerdashboardbygeneralsplits_location": {
        "name": "Player Dashboard by General Splits - Location",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_location": ["GROUP_VALUE"],
            "standard_general_splits_type_location": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 1  
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_location"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season", "standard_general_splits_location"
        ],
        "branch_categorical_features": [
            "standard_general_splits_type_location"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.location",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_location_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_location.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_location.parquet"
    },

    "playerdashboardbygeneralsplits_month": {
        "name": "Player Dashboard by General Splits - Month",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_month": ["GROUP_VALUE"],
            "standard_general_splits_type_month": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 3
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_month"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season", "standard_general_splits_month"
        ],
        "branch_categorical_features": [
            "standard_general_splits_type_month"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.month",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_month_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_month.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_month.parquet"
    },

    "playerdashboardbygeneralsplits_prepostallstar": {
        "name": "Player Dashboard by General Splits - Pre/Post All-Star",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_prepostallstar": ["GROUP_VALUE"],
            "standard_general_splits_type_prepostallstar": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_prepostallstar"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season", "standard_general_splits_prepostallstar"
        ],
        "branch_categorical_features": [
            "standard_general_splits_type_prepostallstar"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.pre_post_all_star",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_pre_post_all_star_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_pre_post_all_star.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_pre_post_all_star.parquet"
    },

# just overall stats for a season. double check to use. seems different from other overalls.
    "playerdashboardbygeneralsplits_startingposition": {
        "name": "Player Dashboard by General Splits - Starting Position",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_startingposition": ["GROUP_VALUE"],
            "standard_general_splits_type_startingposition": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_startingposition"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season", "standard_general_splits_startingposition"
        ],
        "branch_categorical_features": [
            "standard_general_splits_type_startingposition"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.starting_position",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_starting_position_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_starting_position.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_starting_position.parquet"
    },

    "playerdashboardbygeneralsplits_winslosses": {
        "name": "Player Dashboard by General Splits - Wins & Losses",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_winslosses": ["GROUP_VALUE"],
            "standard_general_splits_type_winslosses": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 2
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_winslosses"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_general_splits_winslosses", "standard_general_splits_type_winslosses"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.wins_losses",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_wins_losses_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_wins_losses.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_wins_losses.parquet"
    },

# just overall stats for a season. double check to use.
    "playerdashboardbygeneralsplits_overall": {
        "name": "Player Dashboard by General Splits - Overall",
        "requires_injection": True,  
        "column_mappings": {
            "standard_general_splits_overall": ["GROUP_VALUE"],
            "standard_general_splits_type_overall": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row["nba_fantasy_pts"] / max(row["min"], 1)  # Ensures no division by zero
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_general_splits_overall"]
        },
        "context_id_features": ["standard_player_id", "standard_season", "standard_general_splits_overall", "standard_general_splits_type_overall"],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_general_splits.overall",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_general_splits_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_general_splits_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_general_splits_overall.parquet"
    },

# PLAYER DASHBOARD BY LAST N GAMES
    "playerdashboardbylastngames_gamenumber": {
        "name": "Player Dashboard by Last N Games - Game Number",
        "requires_injection": True,  
        "column_mappings": {
            "standard_last_n_games_gamenumber": ["GROUP_VALUE"],
            "standard_last_n_games_type_gamenumber": ["GROUP_SET"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_last_n_games_gamenumber"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_last_n_games_gamenumber", "standard_last_n_games_type_gamenumber"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_last_n_games.game_number",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_last_n_games_game_number_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_last_n_games_game_number.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_last_n_games_game_number.parquet"
    },

# check for use. maybe just use for profiles since needs updated often.
    "playerdashboardbylastngames_last20": {
        "name": "Player Dashboard by Last N Games - Last 20",
        "requires_injection": True,  
        "column_mappings": {
            "standard_last_n_games_last20": ["GROUP_SET"]
        },
        "columns_to_drop": ["GROUP_VALUE"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_last_n_games_last20"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_last_n_games_last20"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_last_n_games.last_20",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_last_n_games_last_20_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_last_n_games_last_20.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_last_n_games_last_20.parquet"
    },

# check for use. 
    "playerdashboardbylastngames_last15": {
        "name": "Player Dashboard by Last N Games - Last 15",
        "requires_injection": True,  
        "column_mappings": {
            "standard_last_n_games_last15": ["GROUP_SET"]
        },
        "columns_to_drop": ["GROUP_VALUE"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 3
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_last_n_games_last15"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_last_n_games_last15"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_last_n_games.last_15",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_last_n_games_last_15_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_last_n_games_last_15.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_last_n_games_last_15.parquet"
    },

# check for use.
    "playerdashboardbylastngames_last10": {
        "name": "Player Dashboard by Last N Games - Last 10",
        "requires_injection": True,  
        "column_mappings": {
            "standard_last_n_games_last10": ["GROUP_SET"]
        },
        "columns_to_drop": ["GROUP_VALUE"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 2
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_last_n_games_last10"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_last_n_games_last10"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_last_n_games.last_10",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_last_n_games_last_10_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_last_n_games_last_10.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_last_n_games_last_10.parquet"
    },

# check for use. 
    "playerdashboardbylastngames_last5": {
        "name": "Player Dashboard by Last N Games - Last 5",
        "requires_injection": True,  
        "column_mappings": {
            "standard_last_n_games_last5": ["GROUP_SET"]
        },
        "columns_to_drop": ["GROUP_VALUE"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: (row["nba_fantasy_pts"] / max(row["gp"], 1)  # Per-minute target)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_last_n_games_last5"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_last_n_games_last5"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_last_n_games.last_5",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_last_n_games_last_5_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_last_n_games_last_5.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_last_n_games_last_5.parquet"
    },

# check for use.
    "playerfantasyprofilebargraph_lastfivegamesavg": {
        "name": "Player Fantasy Profile - Bar Graph Last 5 Games Avg",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "pts", "reb", "ast", "fg3m", "ft_pct", "stl", "blk", "tov", "fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row["nba_fantasy_pts"] if "nba_fantasy_pts" in row else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_fantasy_profile_bar_graph.last_five_games_avg",
        "save_model_path": "saved_models_fpwl/players/player_fantasy_profile_bar_graph_last_five_games_avg_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_fantasy_profile_bar_graph_last_five_games_avg.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_fantasy_profile_bar_graph_last_five_games_avg.parquet"
    },

# PLAYER DASHBOARD BY SHOOTING SPLITS
    "playerdashboardbyshootingsplits_assistedby": {
        "name": "Player Dashboard by Shooting Splits - Assisted By",
        "requires_injection": True,  
        "column_mappings": {
            "standard_assisted_by_player_id": ["PLAYER_ID"],
            "standard_assisted_by_player_name": ["PLAYER_NAME"],
            "standard_shooting_splits_type_assistedby": ["GROUP_SET"]
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "efg_pct",

            "fgm_rank", "fga_rank","fg3m_rank", "fg3a_rank", "efg_pct_rank",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "adjusted_player_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 7  # Use correct dataset index
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_assisted_by_player_name", "standard_assisted_by_player_id", "standard_shooting_splits_type_assistedby"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.assisted_by",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_assisted_by_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_assisted_by.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_assisted_by.parquet"
    },

    "playerdashboardbyshootingsplits_assistedshot": {
        "name": "Player Dashboard by Shooting Splits - Assisted Shot",
        "requires_injection": True, 
        "column_mappings": {
            "standard_shooting_splits_type_assistedshot": ["GROUP_SET"],  
            "standard_assisted_unassisted": ["GROUP_VALUE"],  
            "standard_player_id": ["PLAYER_ID"],
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "efg_pct",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "adjusted_player_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 4  # Ensure correct dataset index
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_assisted_unassisted", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_assisted_unassisted", "standard_shooting_splits_type_assistedshot"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.assisted_shot",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_assisted_shot_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_assisted_shot.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_assisted_shot.parquet"
    },

    "playerdashboardbyshootingsplits_overall": { 
        "name": "Player Dashboard by Shooting Splits - Overall",
        "requires_injection": True,  
        "column_mappings": {
            "standard_shooting_splits_type_overall": ["GROUP_SET"],    
        },
        "columns_to_drop": ["GROUP_VALUE"],
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "player_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0  # Ensure correct dataset index
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shooting_splits_type_overall"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.overall",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_overall.parquet"
    },

    "playerdashboardbyshootingsplits_shot5ft": {
        "name": "Player Dashboard by Shooting Splits - Shot 5 ft",
        "requires_injection": True,  
        "column_mappings": {
            "standard_shooting_splits_type_shot5ft": ["GROUP_SET"],    
            "standard_shot_distance_5ft": ["GROUP_VALUE"],  
            "standard_player_id": ["PLAYER_ID"],
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "distance_weighted_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 6  # Ensure correct dataset index
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_distance_5ft", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shot_distance_5ft", "standard_shooting_splits_type_shot5ft"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.shot_5ft",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_shot_5ft_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_shot_5ft.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_shot_5ft.parquet"
    },

    "playerdashboardbyshootingsplits_shot8ft": {
        "name": "Player Dashboard by Shooting Splits - Shot Distance (8ft)",
        "requires_injection": True,  
        "column_mappings": {
            "standard_shooting_splits_type_shot8ft": ["GROUP_SET"],    
            "standard_shot_distance_8ft": ["GROUP_VALUE"],  
            "standard_player_id": ["PLAYER_ID"],
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "distance_weighted_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 2  # Ensure correct dataset index
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_distance_8ft", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shot_distance_8ft", "standard_shooting_splits_type_shot8ft"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.shot_8ft",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_shot_8ft_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_shot_8ft.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_shot_8ft.parquet"
    },

    "playerdashboardbyshootingsplits_shottype": {
        "name": "Player Dashboard by Shooting Splits - Shot Type",
        "requires_injection": True,  
        "column_mappings": {
            "standard_shooting_splits_type_shottype": ["GROUP_SET"],    
            "standard_shot_type": ["GROUP_VALUE"],  
            "standard_player_id": ["PLAYER_ID"],
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "shot_type_weighted_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 6  
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_type", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shot_type", "standard_shooting_splits_type_shottype"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.shot_type",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_shot_type_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_shot_type.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_shot_type.parquet"
    },

    "playerdashboardbyshootingsplits_shottypesummary": {
        "name": "Player Dashboard by Shooting Splits - Shot Type Summary",
        "requires_injection": True,  
        "column_mappings": {
            "standard_shooting_splits_type_shottypesummary": ["GROUP_SET"],    
            "standard_shot_type_summary": ["GROUP_VALUE"],  
            "standard_player_id": ["PLAYER_ID"],
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "shot_type_weighted_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 5  
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_type_summary", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shot_type_summary", "standard_shooting_splits_type_shottypesummary"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.shot_type_summary",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_shot_type_summary_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_shot_type_summary.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_shot_type_summary.parquet"
    },

    "playerdashboardbyshootingsplits_shotarea": {
        "name": "Player Dashboard by Shooting Splits - Shot Area",
        "requires_injection": True,  
        "column_mappings": {
            "standard_shooting_splits_type_shotarea": ["GROUP_SET"],    
            "standard_shot_area": ["GROUP_VALUE"],  
            "standard_player_id": ["PLAYER_ID"],
        },
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm",

            "gp", "min"
        ],
        "target_dataset_keys": [], # ["playerdashboardbygeneralsplits_overall"], # ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "shot_type_weighted_points", # "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "calculate_player_points",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 3  
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_area", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shot_area", "standard_shooting_splits_type_shotarea"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_shooting_splits.shot_area",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_shooting_splits_shot_area_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_shooting_splits_shot_area.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_shooting_splits_shot_area.parquet"
    },

# PLAYER DASHBOARD BY TEAM PERFORMANCE
    "playerdashboardbyteamperformance_pointsagainst": {
        "name": "Player Dashboard by Team Performance - Points Against",
        "requires_injection": True,  
        "column_mappings": {
            "standard_team_performance_pointsagainst": ["GROUP_SET"],
            "standard_win_loss": ["GROUP_VALUE"],
            "standard_points_allowed": ["GROUP_VALUE_2"]
        },
        "columns_to_drop": ["GROUP_VALUE_ORDER"],  
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: row["nba_fantasy_pts"] / row["gp"] if row["gp"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,  
            "timeout": 60,
            "dataset_index": 3
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_points_allowed", "standard_win_loss", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_team_performance_pointsagainst", "standard_points_allowed", "standard_win_loss"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_team_performance.points_against",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_team_performance_points_against_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_team_performance_points_against.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_team_performance_points_against.parquet"
    },

    "playerdashboardbyteamperformance_pointsscored": {
        "name": "Player Dashboard by Team Performance - Points Scored",
        "requires_injection": True,  
        "column_mappings": {
            "standard_team_performance_pointsscored": ["GROUP_SET"],
            "standard_win_loss": ["GROUP_VALUE"],
            "standard_points_scored": ["GROUP_VALUE_2"]
        },
        "columns_to_drop": ["GROUP_VALUE_ORDER"],  
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
            
            #"transformation": lambda row: row["nba_fantasy_pts"] / row["gp"] if row["gp"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,  
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_points_scored", "standard_win_loss", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_team_performance_pointsscored", "standard_points_scored", "standard_win_loss"                      
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_team_performance.points_scored",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_team_performance_points_scored_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_team_performance_points_scored.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_team_performance_points_scored.parquet"
    },

    "playerdashboardbyteamperformance_scoredifferential": {
        "name": "Player Dashboard by Team Performance - Score Differential",
        "requires_injection": True,  
        "column_mappings": {
            "standard_team_performance_scoredifferential": ["GROUP_SET"],
            "standard_win_loss": ["GROUP_VALUE"],
            "standard_score_differential": ["GROUP_VALUE_2"]
        },
        "columns_to_drop": ["GROUP_VALUE_ORDER"],  
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
            
            #"transformation": lambda row: row["nba_fantasy_pts"] / row["gp"] if row["gp"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,  
            "timeout": 60,
            "dataset_index": 2
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_score_differential", "standard_win_loss", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_score_differential", "standard_win_loss", "standard_team_performance_scoredifferential"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_team_performance.score_differential",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_team_performance_score_differential_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_team_performance_score_differential.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_team_performance_score_differential.parquet"
    },

# PLAYER DASHBOARD BY YEAR 
    "playerdashboardbyyear_byyear": {
        "name": "Player Dashboard by Year - By Year",
        "requires_injection": True,  
        "column_mappings": {
            "standard_by_year": ["GROUP_SET"],
            "standard_season": ["GROUP_VALUE"],  
            "standard_team_id": ["TEAM_ID"],     
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_game_date": ["MAX_GAME_DATE"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min",

            "gp_rank", "w_rank", "l_rank", "w_pct_rank", "min_rank",
            "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank", "fg3_pct_rank",
            "ftm_rank", "fta_rank", "ft_pct_rank", "oreb_rank", "dreb_rank", "reb_rank",
            "ast_rank", "tov_rank", "stl_rank", "blk_rank", "blka_rank",
            "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank",
            "nba_fantasy_pts_rank", "dd2_rank", "td3_rank", "wnba_fantasy_pts_rank",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
            
            #"transformation": lambda row: row["nba_fantasy_pts"] / row["gp"] if row["gp"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,   
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "standard_team_id"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "standard_by_year", "standard_team_abb"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dashboard_by_year.by_year",
        "save_model_path": "saved_models_fpwl/players/player_dashboard_by_year_by_year_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dashboard_by_year_by_year.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dashboard_by_year_by_year.parquet"
    },

# PLAYER DASH PT PASS
    "playerdashptpass_passesmade": {
        "name": "Player Dash PT Pass - Passes Made",
        "requires_injection": True,  
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"], 
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_team_id": ["TEAM_ID"],  
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_teammate_player_id": ["PASS_TEAMMATE_PLAYER_ID"],
            "standard_teammate_player_name": ["PASS_TO"],
            "standard_pass_passesmade": ["PASS_TYPE"],
            "gp": ["G"] 
        },
        "feature_columns": [
            "gp", "frequency", "pass", "ast", "fgm", "fga", "fg_pct",
            "fg2m", "fg2a", "fg2_pct", "fg3m", "fg3a", "fg3_pct",

            "pass_per_game", "ast_per_game", "fgm_per_game", "fga_per_game",
            "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "assist_points_made",
            "type": "regression",
            "transformation": lambda row: ( 
                ((row["ast"] / row["pass"]) *  # Focus on how often passes turn into assists
                row["pass"] * row["frequency"] *  # Factor in total passes and frequency
                (0.5 + ((row["fg2m"] / row["fg2a"]) if row["fg2a"] > 0 else 0)) *  # FG2 conversion rate
                (0.5 + ((row["fg3m"] / row["fg3a"]) if row["fg3a"] > 0 else 0)) *  # FG3 conversion rate
                ((row["fg2_pct"] if "fg2_pct" in row and row["fg2_pct"] > 0 else 0.5) +  # FG2% efficiency
                (row["fg3_pct"] if "fg3_pct" in row and row["fg3_pct"] > 0 else 0.5)))  # FG3% efficiency
                if row["pass"] > 0 else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,  
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "pass", "ast", "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_teammate_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_teammate_player_id", 
            "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_full_name", "standard_team_abb", "standard_pass_passesmade",               
            "standard_coach_name", "standard_teammate_player_name"          
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_pass.passes_made",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_pass_passes_made_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_pass_passes_made.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_pass_passes_made.parquet"
    },

    "playerdashptpass_passesreceived": {
        "name": "Player Dash PT Pass - Passes Received",
        "requires_injection": True,  
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],  
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_team_id": ["TEAM_ID"],  
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_teammate_player_id": ["PASS_TEAMMATE_PLAYER_ID"],  
            "standard_teammate_player_name": ["PASS_FROM"],
            "standard_pass_passesmade": ["PASS_TYPE"], 
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "frequency", "pass", "ast", "fgm", "fga", "fg_pct",
            "fg2m", "fg2a", "fg2_pct", "fg3m", "fg3a", "fg3_pct",

            "pass_per_game", "ast_per_game", "fgm_per_game", "fga_per_game", 
            "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "assist_points_received",
            "type": "regression",
            "transformation": lambda row: (
                np.log1p(  # Log-scaling to prevent extreme values
                    row["pass"] * row["frequency"] *  
                    ((row["ast"] / max(row["pass"], 5)) if row["pass"] > 0 else 0) *  # Prevents extreme scaling
                    (row["fg2_pct"] * row["fg2a"] + (row["fg3_pct"] * row["fg3a"] * 1.5))  # Weight 3PTs 1.5x
                ) if row["pass"] > 0 else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,  
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "pass", "ast", "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_teammate_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_teammate_player_id", 
            "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_full_name", "standard_team_abb", "standard_pass_passesmade",               
            "standard_coach_name", "standard_teammate_player_name"          
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_pass.passes_received",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_pass_passes_received_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_pass_passes_received.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_pass_passes_received.parquet"
    },

# PLAYER DASH PT REB
    "playerdashptreb_overall": {
        "name": "Player Dash PT Rebound - Overall",
        "requires_injection": True,  
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_reb_overall": ["OVERALL"],
            "gp": ["G"],  
        },
        "feature_columns": [
            "gp", "reb_frequency", "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "c_reb_pct", 
            "uc_oreb", "uc_dreb", "uc_reb", "uc_reb_pct",

            "oreb_per_game", "dreb_per_game", "reb_per_game", "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game", 
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "rebound_points",
            "type": "regression",
            "transformation": lambda row: (
                (
                    row["reb_frequency"] * # How often player is involved in rebounds
                    ((row["oreb"] * 1.2) + row["dreb"]) *
                    (0.5 + row["c_reb_pct"]) * # Adjust by contested rebounding percentage
                    (0.5 + row["uc_reb_pct"]) *
                    1.25 # Fantasy multiplier (assuming 1.2 fantasy points per rebound)
                ) / row["gp"]
                if row["reb_frequency"] > 0 and row["gp"] > 0 else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,  
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id",  "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_reb_overall", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_reb.overall",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_reb_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_reb_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_reb_overall.parquet"
    },

    "playerdashptreb_numcontested": {
        "name": "Player Dash PT Rebound - Num Contested",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_reb_numcontested": ["REB_NUM_CONTESTING_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "reb_frequency", "oreb", "dreb", "reb",
            "c_oreb", "c_dreb", "c_reb", "c_reb_pct", "uc_oreb", "uc_dreb", "uc_reb", "uc_reb_pct",

            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "rebound_points",
            "type": "regression",
            "transformation": lambda row: (
                row["reb_frequency"] * (
                    ((row["oreb"] * 1.2) + row["dreb"])
                ) * (0.5 + row["c_reb_pct"]) * 
                (0.5 + row["uc_reb_pct"])
            ) * 1.2  # Fantasy multiplier (1.2 per rebound)
            if row["reb_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb",
                "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_reb_numcontested", "standard_coach_name", "standard_sort_order"
        ],
        "profile_tracking": True,
        "profile_section": "player_dash_pt_reb.num_contested",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_reb_num_contested_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_reb_num_contested.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_reb_num_contested.parquet"
    },

    "playerdashptreb_shottype": {
        "name": "Player Dash PT Rebound - Shot Type",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_reb_shottype": ["SHOT_TYPE_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "reb_frequency", "oreb", "dreb", "reb",
            "c_oreb", "c_dreb", "c_reb", "c_reb_pct",
            "uc_oreb", "uc_dreb", "uc_reb", "uc_reb_pct",

            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "rebound_points",
            "type": "regression",
            "transformation": lambda row: (
                row["reb_frequency"] * (
                    (row["oreb"] * 1.2) + row["dreb"]
                ) * (0.5 + row["c_reb_pct"]) * 
                (0.5 + row["uc_reb_pct"])
            ) * 1.2  # Fantasy multiplier (1.2 pts per rebound)
            if row["reb_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb",
                "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_reb_shottype", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_reb.shot_type",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_reb_shot_type_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_reb_shot_type.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_reb_shot_type.parquet"
    },

    "playerdashptreb_shotdistance": {
        "name": "Player Dash PT Rebound - Shot Distance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_reb_shotdistance": ["SHOT_DIST_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "reb_frequency", "oreb", "dreb", "reb",
            "c_oreb", "c_dreb", "c_reb", "c_reb_pct",
            "uc_oreb", "uc_dreb", "uc_reb", "uc_reb_pct",

            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "rebound_points",
            "type": "regression",
            "transformation": lambda row: (
                row["reb_frequency"] * (
                    (row["oreb"] * 1.2) + row["dreb"]
                ) * (0.5 + row["c_reb_pct"]) * 
                (0.5 + row["uc_reb_pct"])
            ) * 1.2  # Fantasy multiplier for rebounds
            if row["reb_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb",
                "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_reb_shotdistance", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_reb.shot_distance",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_reb_shot_distance_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_reb_shot_distance.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_reb_shot_distance.parquet"
    },

    "playerdashptreb_rebdistance": {
        "name": "Player Dash PT Rebound - Rebound Distance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_reb_rebdistance": ["REB_DIST_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "reb_frequency", "oreb", "dreb", "reb",
            "c_oreb", "c_dreb", "c_reb", "c_reb_pct",
            "uc_oreb", "uc_dreb", "uc_reb", "uc_reb_pct",

            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "rebound_points",
            "type": "regression",
            "transformation": lambda row: (
                row["reb_frequency"] * (
                    (row["oreb"] * 1.2) + row["dreb"]
                ) * (0.5 + row["c_reb_pct"]) * 
                (0.5 + row["uc_reb_pct"])
            ) * 1.2  # Fantasy multiplier for rebounds
            if row["reb_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb",
                "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_reb_rebdistance", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_reb.rebound_distance",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_reb_rebound_distance_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_reb_rebound_distance.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_reb_rebound_distance.parquet"
    },

# PLAYER DASH PT SHOTS
    "playerdashptshots_overall": {
        "name": "Player Dash PT Shots - Overall",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_shots_overall": ["SHOT_TYPE"],
            "standard_sort_order": ["SORT_ORDER"],
        },
        "columns_to_drop": ["G"],
        "feature_columns": [
            "gp", "fga_frequency", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game",
            "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shots_points",
            "type": "regression",
            "transformation": lambda row: (
                (row["fg2a_frequency"] * row["fg2_pct"] * 2) +
                (row["fg3a_frequency"] * row["fg3_pct"] * 3)
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_shots_overall", "standard_sort_order", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shots.overall",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shots_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shots_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shots_overall.parquet"
    },

    "playerdashptshots_assistedshot": {
        "name": "Player Dash PT Shots - Assisted Shot",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_shots_assistedshot": ["SHOT_TYPE"],
            "standard_sort_order": ["SORT_ORDER"],
        },
        "columns_to_drop": ["G"],
        "feature_columns": [
            "gp", "fga_frequency", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", 
            "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shots_points",
            "type": "regression",
            "transformation": lambda row: (
                (row["fg2a_frequency"] * row["fg2_pct"] * 2) +   
                (row["fg3a_frequency"] * row["fg3_pct"] * 3) +   
                (row["fg3a_frequency"] * row["fg3_pct"])         
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_shots_assistedshot", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shots.assisted_shot",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shots_assisted_shot_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shots_assisted_shot.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shots_assisted_shot.parquet"
    },

    "playerdashptshots_shotclockrange": {
        "name": "Player Dash PT Shots - Shot Clock Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_shots_shotclockrange": ["SHOT_CLOCK_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
        },
        "columns_to_drop": ["G"],
        "feature_columns": [
            "gp", "fga_frequency", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", 
            "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shots_points",
            "type": "regression",
            "transformation": lambda row: (
                (row["fg2a_frequency"] * row["fg2_pct"] * 2) +    # Expected 2PT fantasy points
                (row["fg3a_frequency"] * row["fg3_pct"] * 3) +    # Expected 3PT fantasy points
                (row["fg3a_frequency"] * row["fg3_pct"])          # Bonus fantasy point per 3PT made
            ) if row["fga_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_shots_shotclockrange", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shots.shot_clock_range",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shots_shot_clock_range_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shots_shot_clock_range.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shots_shot_clock_range.parquet"
    },

    "playerdashptshots_dribblerange": {
        "name": "Player Dash PT Shots - Dribble Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_shots_dribblerange": ["DRIBBLE_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
        },
        "columns_to_drop": ["G"],
        "feature_columns": [
            "gp", "fga_frequency", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", 
            "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shots_points",
            "type": "regression",
            "transformation": lambda row: (
                (row["fg2a_frequency"] * row["fg2_pct"] * 2) +   # Expected 2PT scoring
                (row["fg3a_frequency"] * row["fg3_pct"] * 3) +   # Expected 3PT scoring
                (row["fg3a_frequency"] * row["fg3_pct"])         # Bonus fantasy point for 3PT made
            ) if row["fga_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_shots_dribblerange", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shots.dribble_range",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shots_dribble_range_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shots_dribble_range.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shots_dribble_range.parquet"
    },

    "playerdashptshots_closedefdistrange": {
        "name": "Player Dash PT Shots - Close Defender Distance Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_shots_closedefdistrange": ["CLOSE_DEF_DIST_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
        },
        "columns_to_drop": ["G"],  
        "feature_columns": [
            "gp", "fga_frequency", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", 
            "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shots_points",
            "type": "regression",
            "transformation": lambda row: (
                (row["fg2a_frequency"] * row["fg2_pct"] * 2) +   # Expected 2PT scoring
                (row["fg3a_frequency"] * row["fg3_pct"] * 3) +   # Expected 3PT scoring
                (row["fg3a_frequency"] * row["fg3_pct"])         # Bonus fantasy point for made 3s
            ) if row["fga_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_shots_closedefdistrange", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shots.close_defender_distance",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shots_closedefdistrange_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shots_closedefdistrange.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shots_closedefdistrange.parquet"
    },

    "playerdashptshots_touchtimerange": {
        "name": "Player Dash PT Shots - Touch Time Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME_LAST_FIRST"],
            "standard_shots_touchtimerange": ["TOUCH_TIME_RANGE"],
            "standard_sort_order": ["SORT_ORDER"],
        },
        "columns_to_drop": ["G"], 
        "feature_columns": [
            "gp", "fga_frequency", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", 
            "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shots_points",
            "type": "regression",
            "transformation": lambda row: (
                (row["fg2a_frequency"] * row["fg2_pct"] * 2) +   # 2PT impact
                (row["fg3a_frequency"] * row["fg3_pct"] * 3) +   # 3PT impact
                (row["fg3a_frequency"] * row["fg3_pct"])         # Bonus for 3PT made (fantasy bonus)
            ) if row["fga_frequency"] > 0 else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_sort_order", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_shots_touchtimerange", "standard_sort_order", "standard_coach_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shots.touch_time_range",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shots_touchtimerange_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shots_touchtimerange.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shots_touchtimerange.parquet"
    },

# PLAYER DASH PT SHOT DEFEND
    "playerdashptshotdefend_defendingshots": {
        "name": "Player Defensive Impact on Shot Attempts",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["CLOSE_DEF_playerId"],
            "standard_defend": ["DEFENSE_CATEGORY"],
                },
        "columns_to_drop": ["G"],  
        "feature_columns": [
            "gp", "freq", "d_fgm", "d_fga", "d_fg_pct", "normal_fg_pct", "pct_plusminus",

            "d_fgm_per_game", "d_fga_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "defensive_impact",
            "type": "regression",
            "transformation": lambda row: (
                row["freq"] * (row["normal_fg_pct"] - row["d_fg_pct"])  # Weighted impact difference
                if "d_fg_pct" in row and "normal_fg_pct" in row and row["freq"] > 0 else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,  
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["d_fgm", "d_fga"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_defend", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_defend", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "player_dash_pt_shot_defend.defending_shots",
        "save_model_path": "saved_models_fpwl/players/player_dash_pt_shot_defend_defending_shots_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_dash_pt_shot_defend_defending_shots.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_dash_pt_shot_defend_defending_shots.parquet"
    },

# PLAYER ESTIMATED METRICS 
    "playerestimatedmetrics_estimatedmetrics": {
        "name": "Player Estimated Metrics",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "e_off_rating", "e_def_rating", "e_net_rating",
            "e_ast_ratio", "e_oreb_pct", "e_dreb_pct", "e_reb_pct", 
            "e_tov_pct", "e_usg_pct", "e_pace"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "estimated_fantasy_impact",
            "type": "regression",
            "transformation": lambda row: (
                (row["e_off_rating"] * 0.4) - (row["e_def_rating"] * 0.2) +   # Offense boosts, defense impact
                (row["e_reb_pct"] * 1.5) +  # Rebounding adds fantasy impact
                (row["e_usg_pct"] * 1.2) -  # Usage rate affects fantasy ceiling
                (row["e_tov_pct"] * 1.0) +  # Turnovers hurt
                (row["e_ast_ratio"] * 1.3)   # Playmaking adds points
                if all(col in row and row[col] is not None for col in ["e_off_rating", "e_def_rating", "e_reb_pct", "e_usg_pct", "e_tov_pct", "e_ast_ratio"])
                else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_estimated_metrics.estimated_metrics",
        "save_model_path": "saved_models_fpwl/players/player_estimated_metrics_estimated_metrics_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_estimated_metrics_estimated_metrics.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_estimated_metrics_estimated_metrics.parquet"
    },

    "playerfantasyprofile_opponent": {
        "name": "Player Fantasy Profile - Opponent",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_vs_team_full_name": ["GROUP_VALUE"],
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game", 
            "fta_per_game", "reb_per_game", "ast_per_game", "stl_per_game", "blk_per_game", 
            "tov_per_game", "pts_per_game", "oreb_per_game", "dreb_per_game", "blka_per_game", "pf_per_game", "pfd_per_game", 
            
            "fgm_per_min", "fga_per_min", "fg3m_per_min", "oreb_per_min", "dreb_per_min",
            "fg3a_per_min", "ftm_per_min", "fta_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "pts_per_min", "blka_per_min", "pf_per_min", "pfd_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["gp"] )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_vs_team_full_name", "standard_vs_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_vs_team_full_name"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_fantasy_profile.opponent",
        "save_model_path": "saved_models_fpwl/players/player_fantasy_profile_opponent_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_fantasy_profile_opponent.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_fantasy_profile_opponent.parquet"
    },

    "playerfantasyprofile_lastngames": {
        "name": "Player Fantasy Profile - Last N Games",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_last_n_games": ["GROUP_VALUE"], 
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game",
            "fta_per_game", "reb_per_game", "ast_per_game", "stl_per_game", "blk_per_game",
            "tov_per_game", "pts_per_game", "oreb_per_game", "dreb_per_game", "blka_per_game", "pf_per_game", "pfd_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "oreb_per_min", "dreb_per_min",
            "fg3a_per_min", "ftm_per_min", "fta_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pts_per_min", "blka_per_min", "pf_per_min", "pfd_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            )  / row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: (row["nba_fantasy_pts"] / row["gp"] if "nba_fantasy_pts" in row and row["gp"] > 0 else None)
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "stl", "tov", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "stl", "tov", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_last_n_games", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_last_n_games"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_fantasy_profile.last_n_games",
        "save_model_path": "saved_models_fpwl/players/player_fantasy_profile_last_n_games_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_fantasy_profile_last_n_games.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_fantasy_profile_last_n_games.parquet"
    },

# similar to playerdashboardbygeneralsplits_daysrest. double check to use. Didn't use in multi branch using generalsplits.
    "playerfantasyprofile_daysrestmodified": {
        "name": "Player Fantasy Profile - Days Rest Modified",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_days_rest": ["GROUP_VALUE"],
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game", 
            "fta_per_game", "reb_per_game", "ast_per_game", "stl_per_game", "blk_per_game", 
            "tov_per_game", "pts_per_game", "oreb_per_game", "dreb_per_game", "blka_per_game", "pf_per_game", "pfd_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "oreb_per_min", "dreb_per_min",
            "fg3a_per_min", "ftm_per_min", "fta_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pts_per_min", "blka_per_min", "pf_per_min", "pfd_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row["nba_fantasy_pts"] / row["gp"] if "nba_fantasy_pts" in row and row["gp"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "player_id": [
                2544, 101108, 200768, 201142, 201143, 201144, 201566, 201567, 
                201569, 201572, 201587, 201599, 201935, 201939, 201942, 201950, 
                201959, 202331, 202681
            ],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "stl", "tov", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "stl", "tov", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_days_rest", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_days_rest", "standard_season"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_fantasy_profile.days_rest",
        "save_model_path": "saved_models_fpwl/players/player_fantasy_profile_days_rest_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_fantasy_profile_days_rest.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_fantasy_profile_days_rest.parquet"
    },

# PLAYER FANTASY PROFILE BAR GRAPH. check to use. Similar to fantasywidget. Not using in multi branch. only using fantasywidget.
    "playerfantasyprofilebargraph_seasonavg": {
        "name": "Player Fantasy Profile - Bar Graph Season Avg",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
        },
        "columns_to_drop": [],
        "feature_columns": [
            "pts", "reb", "ast", "fg3m", "ft_pct", "stl", "blk", "tov", "fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row["nba_fantasy_pts"] if "nba_fantasy_pts" in row else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "player_id": [
                2544, 101108, 200768, 201142, 201143, 201144, 201566, 201567, 
                201569, 201572, 201587, 201599, 201935, 201939, 201942, 201950, 
                201959, 202331, 202681
            ],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_player_name", "standard_team_id", 
            "standard_team_abb", "standard_season"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_fantasy_profile_bar_graph.season_avg",
        "save_model_path": "saved_models_fpwl/players/player_fantasy_profile_bar_graph_season_avg_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_fantasy_profile_bar_graph_season_avg.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_fantasy_profile_bar_graph_season_avg.parquet"
    },

# PLAYER INDEX
    "playerindex_playerindex": {
        "name": "Player Index Dataset",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PERSON_ID"],
            "standard_player_last_name": ["PLAYER_LAST_NAME"],
            "standard_player_first_name": ["PLAYER_FIRST_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_jersey_number": ["JERSEY_NUMBER"],
            "standard_player_position": ["POSITION"],
            "standard_college": ["COLLEGE"],
            "standard_country": ["COUNTRY"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "pts", "reb", "ast"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "career_weighted_performance",
            "type": "regression",
            "transformation": lambda row: (
                (row["pts"] * 1.0 + row["reb"] * 1.25 + row["ast"] * 1.5)
                if all(col in row and pd.notnull(row[col]) for col in ["pts", "reb", "ast"]) else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", "standard_college", 
            "standard_country", "standard_season", "height", "weight", "draft_year", "draft_round", "draft_number",
            "roster_status", "from_year", "to_year"
        ],
        "branch_categorical_features": [
            "standard_player_first_name", "standard_player_last_name", "standard_team_full_name",
            "standard_team_abb", "standard_jersey_number"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_index.player_index",
        "save_model_path": "saved_models_fpwl/players/player_index_player_index_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_index_player_index.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_index_player_index.parquet"
    },

# PLAYER GAME LOG
    "playergamelog_gamelog": {
        "name": "Player Game Log",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["Player_ID"],
            "standard_game_id": ["Game_ID"],
            "standard_game_date": ["GAME_DATE"],
            "standard_matchup": ["MATCHUP"]
        },
        "columns_to_drop": ["VIDEO_AVAILABLE", "SEASON_ID"],
        "feature_columns": [
            "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct",
            "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts", "plus_minus",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) #/ row["gp"] if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_id", "standard_season", "standard_game_type",
            "standard_team_id", "standard_vs_team_id", "is_home_game",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "wl", "standard_team_abb", "standard_vs_team_abb"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_game_log.game_log",
        "save_model_path": "saved_models_fpwl/players/player_game_log_game_log_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_game_log_game_log.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_game_log_game_log.parquet"
    },

# PLAYER PROFILE V2. check to use. Not using.
    "playerprofilev2_seasontotalsallstarseason": {
        "name": "Player Profile V2 - Season Totals All-Star Season",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_season": ["SEASON_ID"]
        },
        "columns_to_drop": [],
        "add_columns": {"standard_game_type": "all_star_season"},
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                (row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5) +
                (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +
                (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +
                (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3
                ) / row["gp"]
                if all(stat in row and pd.notnull(row[stat]) for stat in ["pts", "fg3m", "reb", "ast", "stl", "blk", "tov", "gp"]) and row["gp"] > 0
                else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": [2544, 201939, 1629029],
            "timeout": 60,
            "dataset_index": 4  # Assuming correct index for all-star data
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_team_abb", "standard_season", "standard_game_type"
        ],
        "profile_tracking": True,
        "profile_section": "player_profile_v2.season_totals_all_star_season",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_season_totals_all_star_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_season_totals_all_star_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_season_totals_all_star_season.parquet"
    },

# check to use. Not using.
    "playerprofilev2_careertotalallstarseason": {
        "name": "Player Profile V2 - Career Totals All-Star Season",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
        },
        "columns_to_drop": [],
        "add_columns": {"standard_game_type": "all_star_season"},
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                (row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5) +
                (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +
                (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +
                (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3
                ) / row["gp"]
                if all(stat in row and pd.notnull(row[stat]) for stat in ["pts", "fg3m", "reb", "ast", "stl", "blk", "tov", "gp"]) and row["gp"] > 0
                else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": [2544, 201939, 1629029],
            "timeout": 60,
            "dataset_index": 5  # Adjust index based on where All-Star Career dataset is in your pipeline
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_game_type"
        ],
        "profile_tracking": True,
        "profile_section": "player_profile_v2.career_totals_all_star_season",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_career_totals_all_star_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_career_totals_all_star_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_career_totals_all_star_season.parquet"
    },

# check to use.
    "playerprofilev2_seasontotalspreseason": {
        "name": "Player Profile V2 - Season Totals Preseason",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_season": ["SEASON_ID"]
        },
        "columns_to_drop": ["SEASON_ID", "LEAGUE_ID", "GS"],  
        "add_columns": {"standard_game_type": "pre_season"},
        "feature_columns": [
            "player_age", "gp", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", "ast_per_game",
            "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                    (row["pts"] +
                    row["fg3m"] * 0.5 +
                    row["reb"] * 1.25 +
                    row["ast"] * 1.5 +
                    row["stl"] * 2 +
                    row["blk"] * 2 +
                    row["tov"] * (-0.5) +
                    (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +
                    (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +
                    (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3
                ) / row["gp"]
                if all(stat in row and pd.notnull(row[stat]) for stat in ["pts", "fg3m", "reb", "ast", "stl", "blk", "tov", "gp"]) and row["gp"] > 0
                else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": [2544, 201939, 1629029],  # Example IDs, replace as needed
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_team_abb", "standard_season", "standard_game_type"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_profile_v2.season_totals_pre_season",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_season_totals_pre_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_season_totals_pre_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_season_totals_pre_season.parquet"
    },

# check to use.
    "playerprofilev2_careertotalspreseason": {
        "name": "Player Profile V2 Career Totals - Preseason",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"]
        },
        "columns_to_drop": [],
        "add_columns": {"standard_game_type": "pre_season"},
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", "ast_per_game",
            "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                    (row["pts"] +
                    row["fg3m"] * 0.5 +
                    row["reb"] * 1.25 +
                    row["ast"] * 1.5 +
                    row["stl"] * 2 +
                    row["blk"] * 2 +
                    row["tov"] * (-0.5) +
                    (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +
                    (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +
                    (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3
                ) / row["gp"]
                if all(stat in row and pd.notnull(row[stat]) for stat in ["pts", "fg3m", "reb", "ast", "stl", "blk", "tov", "gp"]) and row["gp"] > 0
                else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": [2544, 201939, 1629029],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_team_abb", "standard_season", "standard_game_type"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_profile_v2.career_totals_pre_season",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_career_totals_pre_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_career_totals_pre_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_career_totals_pre_season.parquet"
    },

    "playerprofilev2_seasonrankingsregularseason": {
        "name": "Player Profile V2 - Season Rankings Regular Season",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_season": ["SEASON_ID"]
        },
        "columns_to_drop": [],
        "add_columns": {"standard_game_type": "regular_season"},
        "feature_columns": [
            "rank_min", "rank_fgm", "rank_fga", "rank_fg_pct",
            "rank_fg3m", "rank_fg3a", "rank_fg3_pct", "rank_ftm", "rank_fta", "rank_ft_pct",
            "rank_oreb", "rank_dreb", "rank_reb", "rank_ast", "rank_stl", "rank_blk",
            "rank_tov", "rank_pts", "rank_eff"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "overall_player_rank_score",
            "type": "regression",
            "transformation": lambda row: (
                (row["rank_pts"] * 0.4) +
                (row["rank_ast"] * 0.25) +
                (row["rank_reb"] * 0.2) +
                (row["rank_stl"] * 0.075) +
                (row["rank_blk"] * 0.075) -
                (row["rank_tov"] * 0.1)
            ) if all(pd.notnull(row[stat]) for stat in ["rank_pts", "rank_ast", "rank_reb", "rank_stl", "rank_blk", "rank_tov"]) else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_game_type"
        ],
        "branch_categorical_features": [
            "standard_team_abb"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_profile_v2.season_rankings_regular_season",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_season_rankings_regular_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_season_rankings_regular_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_season_rankings_regular_season.parquet"
    },

    "playerprofilev2_seasonrankingspostseason": {
        "name": "Player Profile V2 Season Rankings - Postseason",
        "requires_injection": False,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_season": ["SEASON_ID"]
        },
        "columns_to_drop": [],
        "add_columns": {"standard_game_type": "post_season"},
        "feature_columns": [
            "rank_min", "rank_fgm", "rank_fga", "rank_fg_pct",
            "rank_fg3m", "rank_fg3a", "rank_fg3_pct", "rank_ftm", "rank_fta", "rank_ft_pct",
            "rank_oreb", "rank_dreb", "rank_reb", "rank_ast", "rank_stl", "rank_blk",
            "rank_tov", "rank_pts", "rank_eff"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "overall_player_rank_score",
            "type": "regression",
            "transformation": lambda row: (
                (row["rank_pts"] * 0.4) +
                (row["rank_ast"] * 0.25) +
                (row["rank_reb"] * 0.2) +
                (row["rank_stl"] * 0.075) +
                (row["rank_blk"] * 0.075) -
                (row["rank_tov"] * 0.1)
            ) if all(pd.notnull(row[stat]) for stat in ["rank_pts", "rank_ast", "rank_reb", "rank_stl", "rank_blk", "rank_tov"]) else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_game_type"
        ],
        "branch_categorical_features": [
            "standard_team_abb"
        ],
        # --- Dynamic Profile Updates ---
        "profile_tracking": True,
        "profile_section": "player_profile_v2.season_rankings_post_season",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_season_rankings_post_season_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_season_rankings_post_season.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_season_rankings_post_season.parquet"
    },

# check to use.
    "playerprofilev2_seasonhighs": {
        "name": "Player Profile V2 - Season Highs",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_game_date": ["GAME_DATE"],
            "standard_vs_team_id": ["VS_TEAM_ID"],
            "standard_vs_team_city": ["VS_TEAM_CITY"],
            "standard_vs_team_name": ["VS_TEAM_NAME"],
            "standard_vs_team_abb": ["VS_TEAM_ABBREVIATION"],
            "standard_game_date": ["DATE_EST"],
        },
        "columns_to_drop": [],
        "feature_columns": [
            "stat_value", "stat_order",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "season_high_score",
            "type": "regression",
            "transformation": lambda row: (
                (float(row["stat_value"]) * 1.5) if row["stat"] == "AST" else
                (float(row["stat_value"]) * 1.25) if row["stat"] == "REB" else
                (float(row["stat_value"]) * 2.0) if row["stat"] in ["STL", "BLK"] else
                (float(row["stat_value"]) * -0.5) if row["stat"] == "TOV" else
                float(row["stat_value"])  # PTS and others
            ) if pd.notnull(row["stat_value"]) else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 6  # Adjust based on your sequence
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "standard_vs_team_id", "stat_order"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_id", "standard_vs_team_id", "standard_game_type",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "stat",  # e.g., PTS, REB — defines row meaning
            "standard_vs_team_city", "standard_vs_team_name", "standard_vs_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "player_profile_v2.season_highs",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_season_highs_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_season_highs.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_season_highs.parquet"
    },

# check to use.
    "playerprofilev2_careerhighs": {
        "name": "Player Profile V2 - Career Highs",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_game_date": ["GAME_DATE"],
            "standard_vs_team_id": ["VS_TEAM_ID"],
            "standard_vs_team_city": ["VS_TEAM_CITY"],
            "standard_vs_team_name": ["VS_TEAM_NAME"],
            "standard_vs_team_abb": ["VS_TEAM_ABBREVIATION"],
            "standard_game_date": ["DATE_EST"],
        },
        "columns_to_drop": [],
        "feature_columns": [
            "stat_value", "stat_order",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "career_high_score",
            "type": "regression",
            "transformation": lambda row: (
                (float(row["stat_value"]) * 1.5) if row["stat"] == "AST" else
                (float(row["stat_value"]) * 1.25) if row["stat"] == "REB" else
                (float(row["stat_value"]) * 2.0) if row["stat"] in ["STL", "BLK"] else
                (float(row["stat_value"]) * -0.5) if row["stat"] == "TOV" else
                float(row["stat_value"])  # PTS and others
            ) if pd.notnull(row["stat_value"]) else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "timeout": 60,
            "dataset_index": 7  # Adjust based on pipeline order
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "standard_vs_team_id", "stat_order"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_id", "standard_vs_team_id", "standard_game_type",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "stat",  # Defines row meaning (PTS, REB, etc.)
            "standard_vs_team_city", "standard_vs_team_name", "standard_vs_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "player_profile_v2.career_highs",
        "save_model_path": "saved_models_fpwl/players/player_profile_v2_career_highs_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_profile_v2_career_highs.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_profile_v2_career_highs.parquet"
    },

# PLAYER VS PLAYER. check to use.
    "playervsplayer_overall": {
        "name": "Player vs Player Overall Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
        },
        "columns_to_drop": ["GROUP_SET", "GROUP_VALUE"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", 
            
            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game",
            "fta_per_game", "reb_per_game", "ast_per_game", "stl_per_game", "blk_per_game",
            "tov_per_game", "pts_per_game", "oreb_per_game", "dreb_per_game", "blka_per_game", "pf_per_game", "pfd_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "oreb_per_min", "dreb_per_min",
            "fg3a_per_min", "ftm_per_min", "fta_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pts_per_min", "blka_per_min", "pf_per_min", "pfd_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row["nba_fantasy_pts"] / row["gp"] if "nba_fantasy_pts" in row else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_season", "comparison_id"]
        },
        "context_id_features": [
        "standard_player_id", "standard_player_name", "standard_season", "comparison_id"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.overall",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_overall.parquet"
    },

    "playervsplayer_onoffcourt": {
        "name": "Player vs Player On/Off Court Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_vs_player_id": ["VS_PLAYER_ID"],
            "standard_vs_player_name": ["VS_PLAYER_NAME"],
            "standard_court_status": ["COURT_STATUS"]
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus",

            "vs_player_gp", "vs_player_w", "vs_player_l", "vs_player_w_pct", "vs_player_min", 
            "vs_player_fgm", "vs_player_fga", "vs_player_fg_pct", "vs_player_fg3m", "vs_player_fg3a", "vs_player_fg3_pct",
            "vs_player_ftm", "vs_player_fta", "vs_player_ft_pct", "vs_player_oreb", "vs_player_dreb", "vs_player_reb",
            "vs_player_ast", "vs_player_tov", "vs_player_stl", "vs_player_blk", "vs_player_blka", "vs_player_pf",
            "vs_player_pfd", "vs_player_pts", "vs_player_plus_minus", "vs_player_nba_fantasy_pts",
            
            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game",
            "fta_per_game", "reb_per_game", "ast_per_game", "stl_per_game", "blk_per_game",
            "tov_per_game", "pts_per_game", "oreb_per_game", "dreb_per_game", "blka_per_game", "pf_per_game", "pfd_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "oreb_per_min", "dreb_per_min",
            "fg3a_per_min", "ftm_per_min", "fta_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pts_per_min", "blka_per_min", "pf_per_min", "pfd_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "fantasy_impact_vs_opponent",
            "type": "regression",
            "transformation": lambda row: (
                (row["nba_fantasy_pts"] / row["gp"]) - (row["opponent_nba_fantasy_pts"] / row["opponent_gp"])
                if "nba_fantasy_pts" in row and "opponent_nba_fantasy_pts" in row and row["gp"] > 0 and row["opponent_gp"] > 0
                else None
            )
            # lambda row: (row["nba_fantasy_pts"] / row["gp"] if "nba_fantasy_pts" in row else None) # Can use per min too. check to use.
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_vs_player_id", "standard_court_status", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_vs_player_name", "standard_court_status" #"comparison_id"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.on_off_court",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_on_off_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_on_off_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_on_off_court.parquet"
    },

    "playervsplayer_shotdistanceoverall": {
        "name": "Player vs Player - Shot Distance Overall",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_shot_distance_overall": ["GROUP_VALUE"],
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "fgm", "fga", "fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                (row["fgm"] / row["fga"]) if row["fga"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_distance_overall", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_shot_distance_overall"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.shot_distance",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_shot_distance_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_shot_distance.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_shot_distance.parquet"
    },

    "playervsplayer_shotdistanceoncourt": {
        "name": "Player vs Player - Shot Distance On Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_vs_player_id": ["VS_PLAYER_ID"],
            "standard_vs_player_name": ["VS_PLAYER_NAME"],
            "standard_shot_distance_oncourt": ["GROUP_VALUE"],
            "standard_court_status": ["COURT_STATUS"]
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "fgm", "fga", "fg_pct",

            "vs_player_fgm", "vs_player_fga", "vs_player_fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                (row["fgm"] / row["fga"]) if row["fga"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_vs_player_id", "standard_shot_distance_oncourt", 
                                  "standard_court_status", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_vs_player_name", "standard_shot_distance_oncourt", 
            "standard_court_status"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.shot_distance_on_court",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_shot_distance_on_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_shot_distance_on_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_shot_distance_on_court.parquet"
    },

    "playervsplayer_shotdistanceoffcourt": {
        "name": "Player vs Player - Shot Distance Off Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_vs_player_id": ["VS_PLAYER_ID"],
            "standard_vs_player_name": ["VS_PLAYER_NAME"],
            "standard_shot_distance_offcourt": ["GROUP_VALUE"],
            "standard_court_status": ["COURT_STATUS"]
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "fgm", "fga", "fg_pct",

            "vs_player_fgm", "vs_player_fga", "vs_player_fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                (row["fgm"] / row["fga"]) if row["fga"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": [
                "standard_player_id", "standard_vs_player_id", "standard_shot_distance_offcourt",
                "standard_court_status", "standard_season"
            ]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_vs_player_name", 
            "standard_shot_distance_offcourt", "standard_court_status"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.shot_distance_off_court",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_shot_distance_off_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_shot_distance_off_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_shot_distance_off_court.parquet"
    },

    "playervsplayer_shotareaoverall": {
        "name": "Player vs Player - Shot Area Overall",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_shot_area_overall": ["GROUP_VALUE"]
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "fgm", "fga", "fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                (row["fgm"] / row["fga"]) if row["fga"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_shot_area_overall", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_player_name", "standard_shot_area_overall", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.shot_area_overall",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_shot_area_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_shot_area_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_shot_area_overall.parquet"
    },

    "playervsplayer_shotareaoncourt": {
        "name": "Player vs Player - Shot Area On Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_vs_player_id": ["VS_PLAYER_ID"],
            "standard_vs_player_name": ["VS_PLAYER_NAME"],
            "standard_shot_area_oncourt": ["GROUP_VALUE"],
            "standard_court_status": ["COURT_STATUS"]
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "fgm", "fga", "fg_pct",

            "vs_player_fgm", "vs_player_fga", "vs_player_fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                (row["fgm"] / row["fga"]) if row["fga"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": [
                "standard_player_id", "standard_vs_player_id",
                "standard_shot_area_oncourt", "standard_court_status", "standard_season"
            ]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_vs_player_name", 
            "standard_shot_area_oncourt", "standard_court_status"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.shot_area_on_court",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_shot_area_on_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_shot_area_on_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_shot_area_on_court.parquet"
    },

    "playervsplayer_shotareaoffcourt": {
        "name": "Player vs Player - Shot Area Off Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_vs_player_id": ["VS_PLAYER_ID"],
            "standard_vs_player_name": ["VS_PLAYER_NAME"],
            "standard_shot_area_offcourt": ["GROUP_VALUE"],
            "standard_court_status": ["COURT_STATUS"]
        },
        "columns_to_drop": ["GROUP_SET"],
        "feature_columns": [
            "fgm", "fga", "fg_pct",

            "vs_player_fgm", "vs_player_fga", "vs_player_fg_pct"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                (row["fgm"] / row["fga"]) if row["fga"] > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "player_id": player_id_all, 
            "vs_player_id": vs_player_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": [
                "standard_player_id", "standard_vs_player_id",
                "standard_shot_area_offcourt", "standard_court_status", "standard_season"
            ]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_vs_player_name", 
            "standard_shot_area_offcourt", "standard_court_status"
        ],
        "profile_tracking": True,
        "profile_section": "player_vs_player.shot_area_off_court",
        "save_model_path": "saved_models_fpwl/players/player_vs_player_shot_area_off_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/player_vs_player_shot_area_off_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/player_vs_player_shot_area_off_court.parquet"
    },

# PLAYOFF PICTURE. Maybe try to enrich with playoffpicture for playoff training.
    "playoffpicture_eastconfstandings": {
        "name": "Team Standings - Eastern Conference",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_season": ["SEASON_ID"],  # If available
            "standard_rank": ["RANK"],
            "div_special": ["DIV"],
            "conf_special": ["CONF"],
            "home_special": ["HOME"],
            "away_special": ["AWAY"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "wins", "losses", "pct", "div_special_wins", "div_special_losses",
            "conf_special_wins", "conf_special_losses", "home_special_wins", "home_special_losses",
            "away_special_wins", "away_special_losses", 

            "clinched_playoffs", "clinched_conference", "clinched_division", "standard_rank",
            
            # only for current seasons
            #"gb", "gr_over_500", "gr_over_500_home", "gr_over_500_away", "gr_under_500", "gr_under_500_home", 
            #"gr_under_500_away", "ranking_criteria", "eliminated_playoffs", "sosa_remaining"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "win_probability",
            "type": "regression",
            "transformation": lambda row: row["wins"] / (row["wins"] + row["losses"]) if (row["wins"] + row["losses"]) > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "league_id": "00",
            "season_id": "22024",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "playoff_picture.east_conf_standings",
        "save_model_path": "saved_models_fpwl/teams/playoff_picture_east_conf_standings_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/playoff_picture_east_conf_standings.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/playoff_picture_east_conf_standings.parquet"
    },

    "playoffpicture_westconfstandings": {
        "name": "Team Standings - Western Conference",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_season": ["SEASON_ID"],
            "standard_rank": ["RANK"],
            "div_special": ["DIV"],
            "conf_special": ["CONF"],
            "home_special": ["HOME"],
            "away_special": ["AWAY"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "wins", "losses", "pct", "div_special_wins", "div_special_losses",
            "conf_special_wins", "conf_special_losses", "home_special_wins", "home_special_losses",
            "away_special_wins", "away_special_losses",

            "clinched_playoffs", "clinched_conference", "clinched_division", "standard_rank",

            # Optional future season-only features (commented out for now)
            # "gb", "gr_over_500", "gr_over_500_home", "gr_over_500_away",
            # "gr_under_500", "gr_under_500_home", "gr_under_500_away", 
            # "ranking_criteria", "eliminated_playoffs", "sosa_remaining"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "win_probability",
            "type": "regression",
            "transformation": lambda row: row["wins"] / (row["wins"] + row["losses"]) if (row["wins"] + row["losses"]) > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "league_id": "00",
            "season_id": "22024",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "playoff_picture.west_conf_standings",
        "save_model_path": "saved_models_fpwl/teams/playoff_picture_west_conf_standings_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/playoff_picture_west_conf_standings.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/playoff_picture_west_conf_standings.parquet"
    },

# SHOT CHART DETAIL
    "shotchartdetail_shotchartdetail": {
        "name": "Player Shot Chart Detail",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_full_name": ["TEAM_NAME"],
            "standard_game_id": ["GAME_ID"],
            "game_event_id": ["GAME_EVENT_ID"],  # NEW: required for per-shot merge
            "standard_event_type": ["EVENT_TYPE"],
            "standard_action_type": ["ACTION_TYPE"],
            "standard_shot_type": ["SHOT_TYPE"],
            "standard_shot_zone_basic": ["SHOT_ZONE_BASIC"],
            "standard_shot_zone_area": ["SHOT_ZONE_AREA"],
            "standard_shot_zone_range": ["SHOT_ZONE_RANGE"],
            "standard_game_date": ["GAME_DATE"],
            "standard_home_team": ["HTM"],
            "standard_visitor_team": ["VTM"],
            "locationx": ["loc_x"],
            "locationy": ["loc_y"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "shot_distance", "locationx", "locationy",
            "period", "minutes_remaining", "seconds_remaining",

            "game_event_id",
            
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shot_difficulty_score",
            "type": "regression",
            "transformation": lambda row: (
                (3 if "3PT" in row.get("standard_shot_type", "") else 2) +
                (1 if row.get("shot_distance", 0) >= 27 else 0) +
                (1 if any(
                    kw in row.get("standard_action_type", "")
                    for kw in [
                        "Step Back", "Fadeaway", "Pullup", "Pull-up", "Turnaround", "Floating",
                        "Reverse", "Running", "Bank", "Hook", "Finger Roll", "Alley Oop"
                    ]
                ) else 0)
            )
        },

        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        
        "fetch_params": {
            "season_nullable": seasons,
            "player_id": player_id_all,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },

        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "game_event_id", "standard_season"]
        },

        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_game_id",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "standard_vs_team_id"
        ],

        "branch_categorical_features": [
            "standard_player_name", "standard_team_full_name",
            "standard_action_type", "standard_shot_type",
            "standard_shot_zone_basic", "standard_shot_zone_area", "standard_shot_zone_range"
        ],

        "profile_tracking": True,
        "profile_section": "shot_chart_detail.shot_chart_detail",
        "save_model_path": "saved_models_fpwl/players/shot_chart_detail_shot_chart_detail_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/shot_chart_detail_shot_chart_detail.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/shot_chart_detail_shot_chart_detail.parquet"
    },

# shotchartdetail Aggregation version - not using for this project. above/ normal option is better.
    "shotchartdetail_shotchartdetail_agg": {
        "name": "Player Shot Chart Detail",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_full_name": ["TEAM_NAME"],
            "standard_game_id": ["GAME_ID"],
            "standard_event_id": ["GAME_EVENT_ID"],
            "standard_event_type": ["EVENT_TYPE"],
            "standard_action_type": ["ACTION_TYPE"],
            "standard_shot_type": ["SHOT_TYPE"],
            "standard_shot_zone_basic": ["SHOT_ZONE_BASIC"],
            "standard_shot_zone_area": ["SHOT_ZONE_AREA"],
            "standard_shot_zone_range": ["SHOT_ZONE_RANGE"],
            "standard_game_date": ["GAME_DATE"],
            "standard_home_team": ["HTM"],
            "standard_visitor_team": ["VTM"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "num_total_shots",         
            "avg_shot_distance",
            "std_shot_distance",
            "loc_x_mean", "loc_y_mean",
            "num_periods_played",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "shot_difficulty_score",
            "type": "regression",
            "transformation": lambda row: (
                (3 if "3PT" in row["standard_shot_type"] else 2) +
                (1 if row.get("shot_distance", 0) >= 27 else 0) +
                (1 if any(
                    kw in row["standard_action_type"]
                    for kw in [
                        "Step Back", "Fadeaway", "Pullup", "Pull-up", "Turnaround", "Floating",
                        "Reverse", "Running", "Bank", "Hook", "Finger Roll", "Alley Oop"
                    ]
                ) else 0)
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season_nullable": seasons,
            "player_id": player_id_all,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "game_event_id", "standard_season"]
        },
        #"analysis_params": {
        #    "top_shots_func": analyze_top_made_shots
        #},
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_game_id",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_full_name", "standard_action_type", "standard_shot_type",
            "standard_shot_zone_basic", "standard_shot_zone_area", "standard_shot_zone_range"
        ],
        "profile_tracking": True,
        "profile_section": "shot_chart_detail.shot_chart_detail",
        "save_model_path": "saved_models_fpwl/players/shot_chart_detail_shot_chart_detail_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/shot_chart_detail_shot_chart_detail.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/shot_chart_detail_shot_chart_detail.parquet"
    },

    "shotchartleaguewide_leaguewide": {
        "name": "League-Wide Shot Chart Trends",
        "requires_injection": True,
        "column_mappings": {
            "standard_shot_zone_basic": ["SHOT_ZONE_BASIC"],
            "standard_shot_zone_area": ["SHOT_ZONE_AREA"],
            "standard_shot_zone_range": ["SHOT_ZONE_RANGE"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "weighted_shot_efficiency",
            "type": "regression",
            "transformation": lambda row: row["fga"] * row["fg_pct"]

        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": [
                "standard_shot_zone_basic", "standard_shot_zone_area", "standard_shot_zone_range", "standard_season"
            ]
        },
        "context_id_features": [
            "standard_shot_zone_basic", "standard_shot_zone_area", "standard_shot_zone_range", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "shot_chart_league_wide.league_wide",
        "save_model_path": "saved_models_fpwl/global/shot_chart_league_wide_league_wide_model.pt",
        "profile_save_json": "saved_profiles_fpwl/global_json/shot_chart_league_wide_league_wide.json",
        "profile_save_parquet": "saved_profiles_fpwl/global_parquet/shot_chart_league_wide_league_wide.parquet"
    },

# TEAM DASHBOARD BY GENERAL SPLITS
    "teamdashboardbygeneralsplits_daysrest": {
        "name": "Team Performance by Days Rest",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_general_splits_daysrest": ["GROUP_VALUE"],
            "standard_general_splits_type": ["GROUP_SET"],
            "w_pct": ["WIN_PCT"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: (
                row["w"] / (row["w"] + row["l"]) if (row.get("w", 0) + row.get("l", 0)) > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_general_splits_daysrest", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_general_splits_daysrest", "standard_general_splits_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_general_splits.days_rest",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_general_splits_days_rest_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_general_splits_days_rest.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_general_splits_days_rest.parquet"
    },

    "teamdashboardbygeneralsplits_location": {
        "name": "Team Performance by Location",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_general_splits_location": ["GROUP_VALUE"],
            "standard_general_splits_type": ["GROUP_SET"],
            "w_pct": ["WIN_PCT"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: (
                row["w"] / (row["w"] + row["l"]) if (row.get("w", 0) + row.get("l", 0)) > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_general_splits_location", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_general_splits_location", "standard_general_splits_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_general_splits.location",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_general_splits_location_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_general_splits_location.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_general_splits_location.parquet"
    },

    "teamdashboardbygeneralsplits_month": {
        "name": "Team Performance by Month",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_general_splits_month": ["GROUP_VALUE"],
            "standard_general_splits_type": ["GROUP_SET"],
            "w_pct": ["WIN_PCT"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: (
                row["w"] / (row["w"] + row["l"]) if (row.get("w", 0) + row.get("l", 0)) > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_general_splits_month", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_general_splits_month", "standard_general_splits_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_general_splits.month",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_general_splits_month_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_general_splits_month.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_general_splits_month.parquet"
    },

    "teamdashboardbygeneralsplits_prepostallstar": {
        "name": "Team Performance Pre/Post All-Star",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_general_splits_prepostallstar": ["GROUP_VALUE"],
            "standard_general_splits_type": ["GROUP_SET"],
            "w_pct": ["WIN_PCT"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: (
                row["w"] / (row["w"] + row["l"]) if (row.get("w", 0) + row.get("l", 0)) > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_general_splits_prepostallstar", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_general_splits_prepostallstar", "standard_general_splits_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_general_splits.prepost_allstar",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_general_splits_prepost_allstar_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_general_splits_prepost_allstar.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_general_splits_prepost_allstar.parquet"
    },

    "teamdashboardbygeneralsplits_winslosses": {
        "name": "Team Performance by Wins and Losses",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_general_splits_winslosses": ["GROUP_VALUE"],
            "standard_general_splits_type": ["GROUP_SET"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "win_label",
            "type": "classification",
            "transformation": lambda row: 1 if row.get("standard_team_general_splits_winslosses", "").lower() == "wins" else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_general_splits_winslosses", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_general_splits_winslosses", "standard_general_splits_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_general_splits.wins_losses",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_general_splits_winslosses_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_general_splits_winslosses.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_general_splits_winslosses.parquet"
    },

    "teamdashboardbygeneralsplits_overall": {
        "name": "Team Overall Season Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits_type": ["GROUP_SET"],
            "w_pct": ["WIN_PCT"]
        },
        "columns_to_drop": ["SEASON_YEAR"],
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: (
                row["w"] / (row["w"] + row["l"]) if (row.get("w", 0) + row.get("l", 0)) > 0 else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_general_splits.overall",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_general_splits_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_general_splits_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_general_splits_overall.parquet"
    },

# TEAM DASHBOARD BY SHOOTING SPLITS
    "teamdashboardbyshootingsplits_assistedby": {
        "name": "Team Dashboard by Shooting Splits - Assisted By",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
            "standard_assisted_by_player_id": ["PLAYER_ID"],
            "standard_assisted_by_player_name": ["PLAYER_NAME"],
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "efg_pct",

            "fgm_rank", "fga_rank","fg3m_rank", "fg3a_rank", "efg_pct_rank"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_assist_contribution",
            "type": "regression",
            "transformation": None
            #lambda row: (((row["fgm"] - row["fg3m"]) * 2) + (row["fg3m"] * 3))
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612739, 1610612737, 1610612738, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 7
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_assisted_by_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_assisted_by_player_id", 
            "standard_assisted_by_player_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.assisted_by",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_assisted_by_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_assisted_by.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_assisted_by.parquet"
    },

    "teamdashboardbyshootingsplits_assistedshot": {
        "name": "Team Dashboard by Shooting Splits - Assisted Shot",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
            "standard_team_assisted_unassisted": ["GROUP_VALUE"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "efg_pct",
            "blka", "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_assist_contribution",
            "type": "regression",
            "transformation": None  # Calculated during preprocessing
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612739, 1610612737, 1610612738, 1610612740,
                #1610612741, 1610612742, 1610612743, 1610612744,
                #1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": [
                "standard_team_id", "standard_team_assisted_unassisted", "standard_season"
            ]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_team_assisted_unassisted",
            "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.assisted_shot",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_assisted_shot_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_assisted_shot.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_assisted_shot.parquet"
    },

    "teamdashboardbyshootingsplits_overall": {
        "name": "Team Dashboard by Shooting Splits - Overall",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
        },
        "columns_to_drop": ["GROUP_VALUE"],
        "feature_columns": [
            "fgm", "fga", "fg3m", "fg3a", "fg_pct", "fg3_pct", "efg_pct", "blka",
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm",
            "pct_ast_fgm", "pct_uast_fgm"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_assist_contribution",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.overall",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_overall_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_overall.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_overall.parquet"
    },

    "teamdashboardbyshootingsplits_shot5ft": {
        "name": "Team Shooting Performance by Shot Distance",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
            "standard_team_shot_distance_5ft": ["GROUP_VALUE"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "efg_pct",
            "blka", "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", 
            "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm",

            "fgm_rank", "fga_rank", "fg3m_rank", "fg3a_rank", "efg_pct_rank",
            "blka_rank", "pct_ast_2pm_rank", "pct_uast_2pm_rank",
            "pct_ast_3pm_rank", "pct_uast_3pm_rank", "pct_ast_fgm_rank", "pct_uast_fgm_rank"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_shot_distance",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_shot_distance_5ft", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_team_shot_distance_5ft", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.shot_distance_5ft",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_shot5ft_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_shot5ft.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_shot5ft.parquet"
    },

    "teamdashboardbyshootingsplits_shot8ft": {
        "name": "Team Shooting Performance by Shot Distance (8ft)",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
            "standard_team_shot_distance_8ft": ["GROUP_VALUE"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "efg_pct",
            "blka", "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", 
            "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm",

            "fgm_rank", "fga_rank", "fg3m_rank", "fg3a_rank", "efg_pct_rank",
            "blka_rank", "pct_ast_2pm_rank", "pct_uast_2pm_rank",
            "pct_ast_3pm_rank", "pct_uast_3pm_rank", "pct_ast_fgm_rank", "pct_uast_fgm_rank"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_shot_distance",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 6
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_shot_distance_8ft", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_team_shot_distance_8ft", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.shot_distance_8ft",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_shot8ft_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_shot8ft.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_shot8ft.parquet"
    },

    "teamdashboardbyshootingsplits_shotarea": {
        "name": "Team Shooting Performance by Shot Area",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
            "standard_team_shot_area": ["GROUP_VALUE"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "efg_pct",
            "blka", "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", 
            "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm",

            "fgm_rank", "fga_rank", "fg3m_rank", "fg3a_rank", "efg_pct_rank",
            "blka_rank", "pct_ast_2pm_rank", "pct_uast_2pm_rank",
            "pct_ast_3pm_rank", "pct_uast_3pm_rank", "pct_ast_fgm_rank", "pct_uast_fgm_rank"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_shot_area",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 7
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_shot_area", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_team_shot_area", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.shot_area",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_shotarea_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_shotarea.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_shotarea.parquet"
    },

    "teamdashboardbyshootingsplits_shottype": {
        "name": "Team Shooting Performance by Shot Type",
        "requires_injection": True,
        "column_mappings": {
            "standard_shooting_splits": ["GROUP_SET"],
            "standard_team_shot_type": ["GROUP_VALUE"]
        },
        "columns_to_drop": [],
        "feature_columns": [
            "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "efg_pct",
            "blka", "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", 
            "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm",

            "fgm_rank", "fga_rank", "fg3m_rank", "fg3a_rank", "efg_pct_rank",
            "blka_rank", "pct_ast_2pm_rank", "pct_uast_2pm_rank",
            "pct_ast_3pm_rank", "pct_uast_3pm_rank", "pct_ast_fgm_rank", "pct_uast_fgm_rank"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "w_pct_shot_type",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 9
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_shot_type", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_shooting_splits", "standard_team_shot_type", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_dashboard_by_shooting_splits.shot_type",
        "save_model_path": "saved_models_fpwl/teams/team_dashboard_by_shooting_splits_shottype_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dashboard_by_shooting_splits_shottype.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dashboard_by_shooting_splits_shottype.parquet"
    },

# TEAM DASH PT PASS
    "teamdashptpass_passesmade": {
        "name": "Team Dash PT Pass - Passes Made",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_teammate_player_id": ["PASS_TEAMMATE_PLAYER_ID"],
            "standard_pass": ["PASS_TYPE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "frequency", "pass", "ast", "fgm", "fga", "fg_pct",
            "fg2m", "fg2a", "fg2_pct", "fg3m", "fg3a", "fg3_pct",

            "pass_per_game", "ast_per_game", "fgm_per_game", "fga_per_game",
            "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "assist_points",
            "type": "regression",
            "transformation": lambda row: (
                np.log1p(
                    ((row["ast"] / max(row["pass"], 5)) *
                    row["pass"] * row["frequency"] *
                    (0.5 + ((row["fg2m"] / max(row["fg2a"], 1)) if row["fg2a"] > 0 else 0)) *
                    (0.5 + ((row["fg3m"] / max(row["fg3a"], 1)) if row["fg3a"] > 0 else 0)) *
                    ((row["fg2_pct"] if row.get("fg2_pct", 0) > 0 else 0.5) +
                    (row["fg3_pct"] if row.get("fg3_pct", 0) > 0 else 0.5)))
                ) if row["pass"] > 0 else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["pass", "ast", "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_teammate_player_id", "standard_pass", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_teammate_player_id", "standard_pass", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_pass.passes_made",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_pass_passes_made_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_pass_passes_made.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_pass_passes_made.parquet"
    },

    "teamdashptpass_passesreceived": {
        "name": "Team Dash PT Pass - Passes Received",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"], 
            "standard_team_name": ["TEAM_NAME"],
            "standard_teammate_player_id": ["PASS_TEAMMATE_PLAYER_ID"],  
            "standard_pass": ["PASS_TYPE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "gp", "frequency", "pass", "ast", "fgm", "fga", "fg_pct",
            "fg2m", "fg2a", "fg2_pct", "fg3m", "fg3a", "fg3_pct",

            "pass_per_game", "ast_per_game", "fgm_per_game", "fga_per_game",
            "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "assist_points",
            "type": "regression",
            "transformation": lambda row: (
                np.log1p(
                    row["pass"] * row["frequency"] *
                    ((row["ast"] / max(row["pass"], 5)) if row["pass"] > 0 else 0) *
                    (row["fg2_pct"] * row["fg2a"] + (row["fg3_pct"] * row["fg3a"] * 1.5))
                ) if row["pass"] > 0 else 0
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 3
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["pass", "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_teammate_player_id", "standard_pass", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_teammate_player_id", "standard_pass", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_pass.passes_received",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_pass_passes_received_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_pass_passes_received.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_pass_passes_received.parquet"
    },

# TEAM DASH PT REB
    "teamdashptreb_numcontestedrebounding": {
        "name": "Team Rebounding Performance by Contesting Rebounders",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_reb": ["REB_NUM_CONTESTING_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb", 
            #"c_reb_pct", "uc_reb_pct", # maybe use. not sure.
            "oreb_per_game", "dreb_per_game", "reb_per_game", "c_oreb_per_game", "c_dreb_per_game", 
            "c_reb_per_game", "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "reb_impact_score",
            "type": "regression",
            "transformation": None
            #"transformation": lambda row: row["reb_frequency"]
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_reb", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_reb", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_reb.num_contested_rebounding",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_reb_num_contested_rebounding_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_reb_nnum_contested_rebounding.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_reb_num_contested_rebounding.parquet"
    },

    "teamdashptreb_rebdistancerebounding": {
        "name": "Team Rebounding Performance by Rebound Distance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_reb": ["REB_DIST_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb", 
            #"c_reb_pct", "uc_reb_pct", # maybe use. not sure.
            "oreb_per_game", "dreb_per_game", "reb_per_game", "c_oreb_per_game", "c_dreb_per_game", 
            "c_reb_per_game", "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "reb_impact_score",
            "type": "regression",
            "transformation": None
            #"transformation": lambda row: row["reb_frequency"]
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_reb", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_reb", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_reb.reb_distance_rebounding",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_reb_reb_distance_rebounding_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_reb_reb_distance_rebounding.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_reb_reb_distance_rebounding.parquet"
    },

    "teamdashptreb_shotdistancerebounding": {
        "name": "Team Rebounding Performance by Shot Distance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_reb": ["SHOT_DIST_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb",
            # "c_reb_pct", "uc_reb_pct",  # Optional if useful
            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "reb_impact_score",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_reb", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_reb", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_reb.shot_distance_rebounding",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_reb_shot_distance_rebounding_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_reb_shot_distance_rebounding.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_reb_shot_distance_rebounding.parquet"
    },

    "teamdashptreb_shottyperebounding": {
        "name": "Team Rebounding Performance by Shot Type",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_reb": ["SHOT_TYPE_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb",
            # "c_reb_pct", "uc_reb_pct",  # Optional, can be added back if needed
            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "reb_impact_score",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_reb", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_reb", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_reb.shot_type_rebounding",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_reb_shot_type_rebounding_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_reb_shot_type_rebounding.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_reb_shot_type_rebounding.parquet"
    },

    "teamdashptreb_overallrebounding": {
        "name": "Team Rebounding Performance - Overall",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_reb": ["OVERALL"],
            "gp": ["G"]
        },
        "feature_columns": [
            "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb",
            "uc_oreb", "uc_dreb", "uc_reb", "c_reb_pct", "uc_reb_pct",
            "oreb_per_game", "dreb_per_game", "reb_per_game",
            "c_oreb_per_game", "c_dreb_per_game", "c_reb_per_game",
            "uc_oreb_per_game", "uc_dreb_per_game", "uc_reb_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "reb_impact_score",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "oreb", "dreb", "reb", "c_oreb", "c_dreb", "c_reb", "uc_oreb", "uc_dreb", "uc_reb"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_reb", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_reb", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_reb.overall_rebounding",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_reb_overall_rebounding_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_reb_overall_rebounding.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_reb_overall_rebounding.parquet"
    },

# TEAM DASH PT SHOTS
    "teamdashptshots_closestdefendersshootingtotal": {
        "name": "Team Shooting Performance by Closest Defender Distance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_shots": ["CLOSE_DEF_DIST_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "fgm", "fga", "fg_pct", "efg_pct",
            "fg2m", "fg2a", "fg2_pct", "fg3m", "fg3a", "fg3_pct",
            "fga_frequency", "fg2a_frequency", "fg3a_frequency",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "shots_impact_score",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_shots", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_shots", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_shots.closest_defenders_total",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_shots_closest_defenders_total_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_shots_closest_defenders_total.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_shots_closest_defenders_total.parquet"
    },

    "teamdashptshots_closestdefendershooting": {
        "name": "Team Shooting Performance by Closest Defender Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_shots": ["CLOSE_DEF_DIST_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "fga_frequency", "fgm", "fga", "fg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "shots_impact_score",
            "type": "regression",
            "transformation": None  # Calculated in post-merge function
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_shots", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_shots", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_shots.closest_defender_shooting",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_shots_closest_defender_shooting_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_shots_closest_defender_shooting.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_shots_closest_defender_shooting.parquet"
    },

    "teamdashptshots_dribbleshooting": {
        "name": "Team Shooting Performance by Dribble Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_shots": ["DRIBBLE_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "fga_frequency", "fgm", "fga", "fg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "shots_impact_score",
            "type": "regression",
            "transformation": None  # Calculated via calculate_dribble_efficiency_score()
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_shots", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_shots", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_shots.dribble_shooting",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_shots_dribble_shooting_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_shots_dribble_shooting.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_shots_dribble_shooting.parquet"
    }, 

    "teamdashptshots_generalshooting": {
        "name": "Team Shooting Performance by General Shot Type",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_shots": ["SHOT_TYPE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "fga_frequency", "fgm", "fga", "fg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "shots_impact_score",
            "type": "regression",
            "transformation": None  # Defined below
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_shots", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_shots", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_shots.general_shooting",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_shots_general_shooting_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_shots_general_shooting.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_shots_general_shooting.parquet"
    },

    "teamdashptshots_shotclockshooting": {
        "name": "Team Shooting Performance by Shot Clock Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_shots": ["SHOT_CLOCK_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "fga_frequency", "fgm", "fga", "fg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "shots_impact_score",
            "type": "regression",
            "transformation": None  # Computed with win percentage
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_shots", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_shots", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_shots.shot_clock_shooting",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_shots_shot_clock_shooting_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_shots_shot_clock_shooting.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_shots_shot_clock_shooting.parquet"
    },

    "teamdashptshots_touchtimeshooting": {
        "name": "Team Shooting Performance by Touch Time Range",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_dash_pt_shots": ["TOUCH_TIME_RANGE"],
            "gp": ["G"]
        },
        "feature_columns": [
            "fga_frequency", "fgm", "fga", "fg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            "fgm_per_game", "fga_per_game", "fg2m_per_game", "fg2a_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_dataset_keys": ["teamdashboardbygeneralsplits_overall"],
        "target_variable_config": {
            "variable": "shots_impact_score",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 4
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_team_dash_pt_shots", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_dash_pt_shots", "standard_season", 
            "standard_coach_id", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_dash_pt_shots.touch_time_shooting",
        "save_model_path": "saved_models_fpwl/teams/team_dash_pt_shots_touch_time_shooting_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_dash_pt_shots_touch_time_shooting.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_dash_pt_shots_touch_time_shooting.parquet"
    },

# TEAM ESTIMATED METRICS
    "teamestimatedmetrics_teamestimatedmetrics": {
        "name": "Team Estimated Metrics",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
        },
        "feature_columns": [
            "gp", "w", "l", "min",
            "e_off_rating", "e_def_rating", "e_net_rating", "e_pace", "e_ast_ratio",
            "e_oreb_pct", "e_dreb_pct", "e_reb_pct", "e_tm_tov_pct",

            "w_pct_rank", "e_off_rating_rank", "e_def_rating_rank", "e_net_rating_rank",
            "e_ast_ratio_rank", "e_oreb_pct_rank", "e_dreb_pct_rank", "e_reb_pct_rank", "e_tm_tov_pct_rank",

            "min_per_game"
        ],
        "target_dataset_keys": [],  # No external target fetch required
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None  # Use raw net rating directly
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["min"]  # All features are season-level, no per-game needed
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_estimated_metrics.team_estimated_metrics",
        "save_model_path": "saved_models_fpwl/teams/team_estimated_metrics_team_estimated_metrics_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_estimated_metrics_team_estimated_metrics.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_estimated_metrics_team_estimated_metrics.parquet"
    },

# TEAM GAME LOG
    "teamgamelog_teamgamelog": {
        "name": "Team Game Logs",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_game_id": ["Game_ID"],
            "standard_game_date": ["GAME_DATE"],
            "standard_matchup": ["MATCHUP"]
        },
        "feature_columns": [
            #"wl", "w", "l", # maybe use.
            "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct",
            "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min",
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min",
            "stl_per_min", "blk_per_min", "tov_per_min", "pf_per_min", "pts_per_min",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: row["w_pct"]
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": ["2023-24"],
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740,
                1610612741, 1610612742, 1610612743, 1610612744,
                1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                "ast", "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_game_id", "standard_matchup", "is_home_game", "standard_season", 
            "standard_game_type", "standard_coach_id", "standard_coach_name",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "profile_tracking": True,
        "profile_section": "team_game_log.team_game_log",
        "save_model_path": "saved_models_fpwl/teams/team_game_log_team_game_log_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_game_log_team_game_log.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_game_log_team_game_log.parquet"
    },

# TEAM PLAYER DASHBOARD
    "teamplayerdashboard_playersseasontotals": {
        "name": "Team Player Season Totals",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
        },
        "feature_columns": [
            "gp", "w", "l", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "w_pct_rank", "min_rank", "fgm_rank", "fga_rank", "fg_pct_rank",
            "fg3m_rank", "fg3a_rank", "fg3_pct_rank", "ftm_rank", "fta_rank", "ft_pct_rank",
            "oreb_rank", "dreb_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank",
            "blk_rank", "blka_rank", "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank",
            "nba_fantasy_pts_rank", "dd2_rank", "td3_rank",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
            # transformation": None
        },
        #"target_dataset_keys": [],
        #"target_variable_config": {
        #    "variable": "w_pct",
        #    "type": "regression",
        #    "transformation": None
        #},
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 5
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_player_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_player_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_player_dashboard.players_season_totals",
        "save_model_path": "saved_models_fpwl/teams/team_player_dashboard_players_season_totals_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_player_dashboard_players_season_totals.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_player_dashboard_players_season_totals.parquet"
    },

# TEAM PLAYER ON OFF DETAILS 
    "teamplayeronoffdetails_playersoffcourt": {
        "name": "Team Player On/Off Details - Players Off Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_full_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_id": ["VS_PLAYER_ID"],
            "standard_player_name": ["VS_PLAYER_NAME"],
            "standard_on_off_details": ["COURT_STATUS"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", 
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", 
            "blka", "pf", "pfd", "pts", #"plus_minus",

            "w_pct_rank", "min_rank", "fgm_rank", "fga_rank", "fg_pct_rank",
            "fg3m_rank", "fg3a_rank", "fg3_pct_rank", "ftm_rank", "fta_rank", "ft_pct_rank",
            "oreb_rank", "dreb_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank",
            "blk_rank", "blka_rank", "pf_rank", "pfd_rank", "pts_rank", #"plus_minus_rank",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game", 
            "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", "ast_per_game", 
            "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game", "pf_per_game", 
            "pfd_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "plus_minus",  
            "type": "regression", 
            "transformation": lambda row: row["plus_minus"] if "plus_minus" in row else None
            #"transformation": lambda row: row["w_pct"] if "w_pct" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 5 
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts"
            ],
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]  # Align by player and team ID
        },
        "context_id_features": [
            "standard_team_id", "standard_player_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name", 
            "standard_coach_name", "standard_on_off_details"
        ],
        "profile_tracking": True,
        "profile_section": "team_player_on_off_details.players_off_court", 
        "save_model_path": "saved_models/teams/team_player_on_off_details_players_off_court_model.pt",
        "profile_save_json": "saved_profiles/teams_json/team_player_on_off_details_players_off_court.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/team_player_on_off_details_players_off_court.parquet"
    },

    "teamplayeronoffdetails_playersoncourt": {
        "name": "Team Player On/Off Details - Players On Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_full_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_id": ["VS_PLAYER_ID"],
            "standard_player_name": ["VS_PLAYER_NAME"],
            "standard_on_off_details": ["COURT_STATUS"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", 
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", 
            "blka", "pf", "pfd", "pts",

            "w_pct_rank", "min_rank", "fgm_rank", "fga_rank", "fg_pct_rank",
            "fg3m_rank", "fg3a_rank", "fg3_pct_rank", "ftm_rank", "fta_rank", "ft_pct_rank",
            "oreb_rank", "dreb_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank",
            "blk_rank", "blka_rank", "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game", 
            "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", "ast_per_game", 
            "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game", "pf_per_game", 
            "pfd_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts", # or team_fantasy_pts
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None 
            #"transformation": lambda row: row["w_pct"] if "w_pct" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 0 
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts"
            ],
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]  # Align by player and team ID
        },
        "context_id_features": [
            "standard_team_id", "standard_player_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name", 
            "standard_coach_name", "standard_on_off_details"
        ],
        "profile_tracking": True,
        "profile_section": "team_player_on_off_details.players_on_court", 
        "save_model_path": "saved_models/teams/team_player_on_off_details_players_on_court_model.pt",
        "profile_save_json": "saved_profiles/teams_json/team_player_on_off_details_players_on_court.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/team_player_on_off_details_players_on_court.parquet"
    },

# TEAM PLAYER ON OFF SUMMARY
    "teamplayeronoffsummary_playersoncourt": {
        "name": "Team Player On-Court Summary",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_full_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_id": ["VS_PLAYER_ID"],
            "standard_player_name": ["VS_PLAYER_NAME"],
            "standard_on_off_summary": ["COURT_STATUS"]
        },
        "feature_columns": [
            "gp", "min", "off_rating", "def_rating", "plus_minus"
        ],
        "target_variable_config": {
            "variable": "net_rating",
            "type": "regression",
            "transformation": lambda row: row["net_rating"]
            # Optional alternative:
            # "transformation": lambda row: row["plus_minus"] if "plus_minus" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 6
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_player_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_team_full_name", "standard_team_abb", "standard_player_name",
            "standard_on_off_summary", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_player_on_off_summary.players_on_court",
        "save_model_path": "saved_models/teams/team_player_on_off_summary_players_on_court_model.pt",
        "profile_save_json": "saved_profiles/teams_json/team_player_on_off_summary_players_on_court.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/team_player_on_off_summary_players_on_court.parquet"
    },

    "teamplayeronoffsummary_playersoffcourt": {
        "name": "Team Player On/Off Summary - Players Off Court",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_full_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_id": ["VS_PLAYER_ID"],
            "standard_player_name": ["VS_PLAYER_NAME"],
            "standard_on_off_summary": ["COURT_STATUS"]
        },
        "feature_columns": [
            "gp", "min", "off_rating", "def_rating", "plus_minus"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "net_rating",
            "type": "regression",
            "transformation": lambda row: row["net_rating"]
            # Optional alternatives:
            # "transformation": lambda row: row["plus_minus"]
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "season": seasons,
            "team_id": team_id_all,
            "timeout": 60,
            "dataset_index": 7
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_player_id", "standard_season", "standard_coach_id"
        ],
        "branch_categorical_features": [
            "standard_team_full_name", "standard_team_abb", "standard_player_name",
            "standard_on_off_summary", "standard_coach_name"
        ],
        "profile_tracking": True,
        "profile_section": "team_player_on_off_summary.players_off_court",
        "save_model_path": "saved_models_fpwl/teams/team_player_on_off_summary_players_off_court_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_player_on_off_summary_players_off_court.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_player_on_off_summary_players_off_court.parquet"
    },

# TEAM YEAR BY YEAR STATS
    "teamyearbyyearstats_teamstats": {
        "name": "Team Year-by-Year Stats",
        "requires_injection": False,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_season": ["YEAR"],
            "standard_nba_finals_appearance": ["NBA_FINALS_APPEARANCE"],
            "w_pct": ["WIN_PCT"]
        },
        "feature_columns": [
            "gp", "wins", "losses", "po_wins", "po_losses", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "pf", "stl", "tov", "blk", "pts",

            "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "ftm_per_game",
            "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", "ast_per_game",
            "pf_per_game", "stl_per_game", "tov_per_game", "blk_per_game", "pts_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: row["w_pct"]
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 8
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "pf", "stl", "tov", "blk", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_nba_finals_appearance", 
            "conf_rank", "div_rank", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "team_year_by_year_stats.team_stats",
        "save_model_path": "saved_models_fpwl/teams/team_year_by_year_stats_team_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/teams_json/team_year_by_year_stats_team_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/teams_parquet/team_year_by_year_stats_team_stats.parquet"
    },

# WIN PROBABILITY PBP
    "winprobabilitypbp_winprobpbp": {
        "name": "Win Probability Play-by-Play",
        "requires_injection": False,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_description": ["DESCRIPTION"],
            "eventnum": ["EVENT_NUM"],
            "play_home_or_away_team": ["location"],
        },
        "feature_columns": [
            #"home_pct", "visitor_pct",
            "home_pts", "visitor_pts", "home_score_margin", "seconds_remaining", "home_poss_ind", 
            "points_gained", "play_success", "total_seconds_remaining", "game_progress", "is_home_event", 
            "possession_change", "next_home_pct", "win_prob_delta_next", "score_changed", 
            "period_progress_pct", "is_clutch_time",

            "score_margin", # double check. may just need home score margin

            # "pctimestring", # already tracked by seconds remaining
            # "isvisible", # not sure it is beneficial to the model only is 1 or null
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "change_h_v_win_pct",
            "type": "regression",
            "transformation": lambda row: (
                row["home_pct"] - row["visitor_pct"]
                if "home_pct" in row and "visitor_pct" in row
                else None
            )
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": "0042300172",  # Replace with desired game ID
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": [
                "standard_team_id", "standard_game_id", "eventnum", "seconds_remaining"
            ]
        },
        "context_id_features": [
            "standard_team_id", "standard_game_id", "standard_description", "standard_game_type",

            "eventnum", # optional. categorical or raw.
            "period", "location", "play_home_or_away_team",

            "event_type", "shot_type", "result", "point_type", "player_involved",
            "event_type_secondary", "player_secondary", "score_diff_bin", 
            "time_bucket", "game_flow", "momentum_flag"
        ],
        "profile_tracking": True,
        "profile_section": "win_probability_pbp.win_prob_pbp",
        "save_model_path": "saved_models/teams/win_probability_pbp_win_prob_pbp_model.pt",
        "profile_save_json": "saved_profiles/teams_json/win_probability_pbp_win_prob_pbp.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/win_probability_pbp_win_prob_pbp.parquet"
    },

# BOXSCORE DATASETS
    "boxscoreadvancedv2_playerstats": { 
        "name": "Box Score Advanced - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_player_position": ["START_POSITION"]
        },
        "feature_columns": [
            "min", "net_rating", "off_rating", "def_rating",
            "ast_pct", "ast_tov", "ast_ratio", "oreb_pct", "dreb_pct", "reb_pct",
            "tm_tov_pct", "efg_pct", "ts_pct", "usg_pct",
            "pace", "pace_per40", "poss", "pie",

            #"e_net_rating", "e_off_rating", "e_def_rating", "e_usg_pct", "e_pace",

            "poss_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",
            
            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
            #lambda row: row["net_rating"] if "net_rating" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": game_id_all, 
            "timeout": 60,
            "dataset_index": 0  
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": ["poss"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_game_id",
            "standard_season", "standard_game_type", "standard_player_position",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id",
            "last_game_home_team_id", "last_game_visitor_team_id",
            "standard_home_team_id", "standard_visitor_team_id",
            # Broadcast / series info
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
            # "game_status_id"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb", 
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb"
            #"game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_advanced_v2.player_stats", 
        "save_model_path": "saved_models/players/boxscore_advanced_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_advanced_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_advanced_v2_player_stats.parquet",
    },

    "boxscorefourfactorsv2_playerstats": {
        "name": "Box Score Four Factors - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_name": ["TEAM_CITY"],
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_player_position": ["START_POSITION"]
        },
        "feature_columns": [
            "min", "efg_pct", "fta_rate", "tm_tov_pct", "oreb_pct",
            "opp_efg_pct", "opp_fta_rate", "opp_tov_pct", "opp_oreb_pct",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": []
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season",]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", 
            "standard_game_id", "standard_season", "standard_game_type",
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id", 
            "last_game_visitor_team_id",
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_four_factors_v2.player_stats",
        "save_model_path": "saved_models/players/boxscore_four_factors_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_four_factors_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_four_factors_v2_player_stats.parquet",
    },

    "boxscorehustlev2_playerstats": {
        "name": "Box Score Hustle - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["gameId"],
            "standard_team_id": ["teamId"],
            "standard_team_abb": ["teamTricode"],
            "standard_team_city": ["teamCity"],
            "standard_team_name": ["teamName"],
            "standard_player_id": ["personId"],
            "standard_player_name": ["nameI"],
            "standard_player_position": ["position"],
            "min": ["minutes"],
            "pts": ["points"]
        },
        "feature_columns": [
            "min", "pts", "contestedshots", "contestedshots2pt", "contestedshots3pt", 
            "deflections", "chargesdrawn", "screenassists", "screenassistpoints", 
            "looseballsrecoveredoffensive", "looseballsrecovereddefensive", "looseballsrecoveredtotal", 
            "offensiveboxouts", "defensiveboxouts", "boxoutplayerteamrebounds", 
            "boxoutplayerrebounds", "boxouts",

            "contestedshots_per_min", "contestedshots2pt_per_min", "contestedshots3pt_per_min", 
            "deflections_per_min", "chargesdrawn_per_min", "screenassists_per_min", 
            "screenassistpoints_per_min", "looseballsrecoveredoffensive_per_min", 
            "looseballsrecovereddefensive_per_min", "looseballsrecoveredtotal_per_min", 
            "offensiveboxouts_per_min", "defensiveboxouts_per_min", "boxoutplayerteamrebounds_per_min", 
            "boxoutplayerrebounds_per_min", "boxouts_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "contestedshots", "contestedshots2pt", "contestedshots3pt", 
                "deflections", "chargesdrawn", "screenassists", "screenassistpoints", 
                "looseballsrecoveredoffensive", "looseballsrecovereddefensive", "looseballsrecoveredtotal", 
                "offensiveboxouts", "defensiveboxouts", "boxoutplayerteamrebounds", 
                "boxoutplayerrebounds", "boxouts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", 
            "standard_game_id", "standard_season", "standard_game_type",

            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id",
            "last_game_visitor_team_id",
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_hustle_v2.player_stats",
        "save_model_path": "saved_models/players/boxscore_hustle_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_hustle_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_hustle_v2_player_stats.parquet"
    },

    "boxscoremiscv2_playerstats": {
        "name": "Box Score Miscellaneous - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_player_id": ["player_id"],
            "standard_player_name": ["player_name"],
            "standard_player_position": ["start_position"]
        },
        "feature_columns": [
            "min", "pts_off_tov", "pts_2nd_chance", "pts_fb", "pts_paint",
            "opp_pts_off_tov", "opp_pts_2nd_chance", "opp_pts_fb", "opp_pts_paint",
            "blk", "blka", "pf", "pfd",

            "pts_off_tov_per_min", "pts_2nd_chance_per_min", "pts_fb_per_min", "pts_paint_per_min",
            "opp_pts_off_tov_per_min", "opp_pts_2nd_chance_per_min", "opp_pts_fb_per_min", "opp_pts_paint_per_min",
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "pts_off_tov", "pts_2nd_chance", "pts_fb", "pts_paint",
                "opp_pts_off_tov", "opp_pts_2nd_chance", "opp_pts_fb", "opp_pts_paint",
                "blk", "blka", "pf", "pfd"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", 
            "standard_game_id", "standard_season", "standard_game_type",
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id", 
            "last_game_visitor_team_id", 
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_misc_v2.player_stats",
        "save_model_path": "saved_models/players/boxscore_misc_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_misc_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_misc_v2_player_stats.parquet"
    },

    "boxscoreplayertrackv2_playerstats": {
        "name": "Box Score Player Tracking - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_player_id": ["player_id"],
            "standard_player_name": ["player_name"],
            "standard_player_position": ["start_position"]
        },
        "feature_columns": [
            "min", "spd", "dist", "orbc", "drbc", "rbc", "tchs", "sast", "ftast", 
            "pass", "ast", "cfgm", "cfga", "cfg_pct", "ufgm", "ufga", "ufg_pct", 
            "fg_pct", "dfgm", "dfga", "dfg_pct",

            # Per-minute versions
            "spd_per_min", "dist_per_min", "orbc_per_min", "drbc_per_min", "rbc_per_min",
            "tchs_per_min", "sast_per_min", "ftast_per_min", "pass_per_min", "ast_per_min",
            "cfgm_per_min", "cfga_per_min", "ufgm_per_min", "ufga_per_min",
            "dfgm_per_min", "dfga_per_min", 

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "spd", "dist", "orbc", "drbc", "rbc", "tchs", "sast", "ftast", 
                "pass", "ast", "cfgm", "cfga", "ufgm", "ufga", "dfgm", "dfga", 
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", 
            "standard_game_id", "standard_season", "standard_game_type",
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id", 
            "last_game_visitor_team_id", 
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_player_track_v2.player_stats",
        "save_model_path": "saved_models/players/boxscore_player_track_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_player_track_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_player_track_v2_player_stats.parquet"
    },

    "boxscorescoringv2_playerstats": {
        "name": "Box Score Scoring - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_player_id": ["player_id"],
            "standard_player_name": ["player_name"],
            "standard_player_position": ["start_position"]
        },
        "feature_columns": [
            "min", "pct_fga_2pt", "pct_fga_3pt", "pct_pts_2pt", "pct_pts_2pt_mr", 
            "pct_pts_3pt", "pct_pts_fb", "pct_pts_ft", "pct_pts_off_tov", "pct_pts_paint", 
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [] 
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", 
            "standard_game_id", "standard_season", "standard_game_type",
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id",
            "last_game_visitor_team_id", 
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_scoring_v2.player_stats",
        "save_model_path": "saved_models/players/boxscore_scoring_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_scoring_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_scoring_v2_player_stats.parquet"
    },

    "boxscoreusagev2_playerstats": {
        "name": "Box Score Usage - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_player_id": ["player_id"],
            "standard_player_name": ["player_name"],
            "standard_player_position": ["start_position"]
        },
        "feature_columns": [
            "min", "usg_pct", "pct_fgm", "pct_fga", "pct_fg3m", "pct_fg3a", "pct_ftm", "pct_fta", 
            "pct_oreb", "pct_dreb", "pct_reb", "pct_ast", "pct_tov", "pct_stl", "pct_blk", 
            "pct_blka", "pct_pf", "pct_pfd", "pct_pts",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": []
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", 
            "standard_game_id", "standard_season", "standard_game_type",
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id",
            "last_game_visitor_team_id",
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_usage_v2.player_stats",
        "save_model_path": "saved_models/players/boxscore_usage_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_usage_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_usage_v2_player_stats.parquet"
    },

    "boxscoredefensivestatsv2_playerstats": {
        "name": "Box Score Defensive Matchups - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["gameId"],
            "standard_team_id": ["teamId"],
            "standard_team_city": ["teamCity"],
            "standard_team_name": ["teamName"],
            "standard_team_abb": ["teamTricode"],
            "standard_player_id": ["personId"],
            "standard_player_name": ["nameI"],
            "standard_player_position": ["position"],
            "min": ["matchupMinutes"]
        },
        "feature_columns": [
            "min", "partialpossessions", "switcheson", "playerpoints",
            "defensiverebounds", "matchupassists", "matchupturnovers",
            "steals", "blocks", "matchupfieldgoalsmade", "matchupfieldgoalsattempted",
            "matchupfieldgoalpercentage", "matchupthreepointersmade", "matchupthreepointersattempted",
            "matchupthreepointerpercentage",

            "partialpossessions_per_min", "switcheson_per_min", "playerpoints_per_min",
            "defensiverebounds_per_min", "matchupassists_per_min", "matchupturnovers_per_min",
            "steals_per_min", "blocks_per_min", "matchupfieldgoalsmade_per_min",
            "matchupfieldgoalsattempted_per_min", "matchupthreepointersmade_per_min",
            "matchupthreepointersattempted_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "partialpossessions", "switcheson", "playerpoints",
                "defensiverebounds", "matchupassists", "matchupturnovers",
                "steals", "blocks", "matchupfieldgoalsmade", "matchupfieldgoalsattempted",
                "matchupthreepointersmade", "matchupthreepointersattempted"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_id", "standard_team_id", "standard_player_position",
            "standard_season", "standard_game_type", 
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id",
            "last_game_visitor_team_id",
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name", "standard_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb"
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_defensive_matchups.player_stats",
        "save_model_path": "saved_models/players/boxscore_defensive_matchups_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_defensive_matchups_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_defensive_matchups_player_stats.parquet"
    },

    "boxscorematchupsv3_playerstats": {
        "name": "Box Score Matchups v3 - Player Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["gameId"],
            "standard_team_id": ["teamId"],
            "standard_team_city": ["teamCity"],
            "standard_team_name": ["teamName"],
            "standard_team_abb": ["teamTricode"],
            "standard_player_id": ["personIdOff"],
            "standard_player_first_name_off": ["firstNameOff"],
            "standard_player_last_name_off": ["familyNameOff"],
            #"standard_player_name": ["nameIOff"],
            "standard_player_position": ["positionOff"],
            "standard_vs_player_id": ["personIdDef"],
            "standard_player_first_name_def": ["firstNameDef"],
            "standard_player_last_name_def": ["familyNameDef"],
            #"standard_vs_player_name": ["nameIDef"],
            "min": ["matchupMinutes"]
        },
        "feature_columns": [
            "min", "partialpossessions", "percentagedefendertotaltime",
            "percentageoffensivetotaltime", "percentagetotaltimebothon", "switcheson",
            "playerpoints", "teampoints", "matchupassists", "matchuppotentialassists",
            "matchupturnovers", "matchupblocks", "matchupfieldgoalsmade",
            "matchupfieldgoalsattempted", "matchupfieldgoalspercentage",
            "matchupthreepointersmade", "matchupthreepointersattempted",
            "matchupthreepointerspercentage", "helpblocks", "helpfieldgoalsmade",
            "helpfieldgoalsattempted", "helpfieldgoalspercentage", "matchupfreethrowsmade",
            "matchupfreethrowsattempted", "shootingfouls",

            # Per-minute versions (for numeric accumulation metrics)
            "partialpossessions_per_min", "playerpoints_per_min", "teampoints_per_min", "matchupassists_per_min", 
            "matchuppotentialassists_per_min", "matchupturnovers_per_min", 
            "matchupblocks_per_min", "matchupfieldgoalsmade_per_min", 
            "matchupfieldgoalsattempted_per_min", "matchupthreepointersmade_per_min",
            "matchupthreepointersattempted_per_min", "helpblocks_per_min", 
            "helpfieldgoalsmade_per_min", "helpfieldgoalsattempted_per_min", 
            "matchupfreethrowsmade_per_min", "matchupfreethrowsattempted_per_min", 
            "shootingfouls_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "no_enrichment_flag"
        ],
        "target_dataset_keys": [], #["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None,
            "custom_target_fetch_func": "fetch_and_calculate_dk_fp_from_infographic",
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "partialpossessions", "playerpoints", "teampoints", "matchupassists", "matchuppotentialassists",
                "matchupturnovers", "matchupblocks", "matchupfieldgoalsmade",
                "matchupfieldgoalsattempted", "matchupthreepointersmade",
                "matchupthreepointersattempted", "helpblocks", "helpfieldgoalsmade",
                "helpfieldgoalsattempted", "matchupfreethrowsmade",
                "matchupfreethrowsattempted", "shootingfouls"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_vs_player_id", "standard_game_id", "standard_team_id",
            "standard_player_position", "standard_game_type", "standard_season",
            
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            "ref_1_id", "ref_2_id", "ref_3_id",
            "inactive_context_ids",
            "standard_last_game_id", "last_game_home_team_id",
            "last_game_visitor_team_id",
            # "game_status_id",
            "standard_home_team_id", "standard_visitor_team_id",
            "natl_tv_broadcaster_abbreviation", "series_leader", "is_home_game"
        ],
        "branch_categorical_features": [
            "standard_team_abb", "standard_team_full_name",
            "standard_player_name", "standard_vs_player_name",
            "last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb"
            # "game_status_text"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_matchups_v3.player_stats",
        "save_model_path": "saved_models/players/boxscore_matchups_v3_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/boxscore_matchups_v3_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/boxscore_matchups_v3_player_stats.parquet"
    },

# BOXSCORE TEAM STATS
    "boxscoreadvancedv2_teamstats": {
        "name": "Box Score Advanced - Team Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_team_name": ["team_name"]
        },
        "feature_columns": [
            "min", "e_off_rating", "off_rating", "e_def_rating", "def_rating", 
            "e_net_rating", "net_rating", "ast_pct", "ast_tov", "ast_ratio", 
            "oreb_pct", "dreb_pct", "reb_pct", "e_tm_tov_pct", "tm_tov_pct", 
            "efg_pct", "ts_pct", "usg_pct", "e_usg_pct", "e_pace", "pace", 
            "pace_per40", "poss", "pie",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": ["0042300172"],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": []  
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name",
            "standard_game_id", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id", "last_game_home_team_abb", "last_game_visitor_team_id", 
            "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_advanced_v2.team_stats",
        "save_model_path": "saved_models/teams/boxscore_advanced_v2_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/boxscore_advanced_v2_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/boxscore_advanced_v2_team_stats.parquet"
    },

    "boxscorefourfactorsv2_teamstats": {
        "name": "Box Score Four Factors - Team Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_team_name": ["team_name"]
        },
        "feature_columns": [
            "min", "efg_pct", "fta_rate", "tm_tov_pct", "oreb_pct", 
            "opp_efg_pct", "opp_fta_rate", "opp_tov_pct", "opp_oreb_pct",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": ["0042300172"],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": []
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name",
            "standard_game_id", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id","last_game_home_team_full_name", "last_game_home_team_abb", 
            "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_four_factors_v2.team_stats",
        "save_model_path": "saved_models/teams/boxscore_four_factors_v2_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/boxscore_four_factors_v2_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/boxscore_four_factors_v2_team_stats.parquet"
    },

    "boxscorehustlev2_teamstats": {
        "name": "Box Score Hustle - Team Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["gameId"],
            "standard_team_id": ["teamId"],
            "standard_team_abb": ["teamTricode"],
            "standard_team_city": ["teamCity"],
            "standard_team_name": ["teamName"],
            "min": ["minutes"]
        },
        "feature_columns": [
            # Original hustle features
            "min", "contestedshots", "contestedshots2pt", "contestedshots3pt", 
            "deflections", "chargesdrawn", "screenassists", "screenassistpoints", 
            "looseballsrecoveredoffensive", "looseballsrecovereddefensive", "looseballsrecoveredtotal", 
            "offensiveboxouts", "defensiveboxouts", "boxoutplayerteamrebounds", 
            "boxoutplayerrebounds", "boxouts",

            "contestedshots_per_min", "contestedshots2pt_per_min", "contestedshots3pt_per_min", 
            "deflections_per_min", "chargesdrawn_per_min", "screenassists_per_min", 
            "screenassistpoints_per_min", "looseballsrecoveredoffensive_per_min", 
            "looseballsrecovereddefensive_per_min", "looseballsrecoveredtotal_per_min", 
            "offensiveboxouts_per_min", "defensiveboxouts_per_min", "boxoutplayerteamrebounds_per_min", 
            "boxoutplayerrebounds_per_min", "boxuts_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": ["0042300172"],
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "contestedshots", "contestedshots2pt", "contestedshots3pt", 
                "deflections", "chargesdrawn", "screenassists", "screenassistpoints", 
                "looseballsrecoveredoffensive", "looseballsrecovereddefensive", "looseballsrecoveredtotal", 
                "offensiveboxouts", "defensiveboxouts", "boxoutplayerteamrebounds", 
                "boxoutplayerrebounds", "boxouts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name",
            "standard_game_id", "standard_game_type",
            
            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id","last_game_home_team_full_name", "last_game_home_team_abb", 
            "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_hustlev2.team_stats",
        "save_model_path": "saved_models/teams/boxscore_hustlev2_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/boxscore_hustlev2_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/boxscore_hustlev2_team_stats.parquet"
    },

    "boxscoremiscv2_teamstats": {
        "name": "Box Score Miscellaneous - Team Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_team_name": ["team_name"]
        },
        "feature_columns": [
            # Original stats
            "min", "pts_off_tov", "pts_2nd_chance", "pts_fb", "pts_paint", 
            "opp_pts_off_tov", "opp_pts_2nd_chance", "opp_pts_fb", "opp_pts_paint", 
            "blk", "blka", "pf", "pfd",

            # Per-minute
            "pts_off_tov_per_min", "pts_2nd_chance_per_min", "pts_fb_per_min", "pts_paint_per_min", 
            "opp_pts_off_tov_per_min", "opp_pts_2nd_chance_per_min", "opp_pts_fb_per_min", "opp_pts_paint_per_min", 
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": ["0042300172"],
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "pts_off_tov", "pts_2nd_chance", "pts_fb", "pts_paint", 
                "opp_pts_off_tov", "opp_pts_2nd_chance", "opp_pts_fb", "opp_pts_paint", 
                "blk", "blka", "pf", "pfd"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name",
            "standard_game_id", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id","last_game_home_team_full_name", "last_game_home_team_abb",
            "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_misc_v2.team_stats",
        "save_model_path": "saved_models/teams/boxscore_misc_v2_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/boxscore_misc_v2_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/boxscore_misc_v2_team_stats.parquet"
    },

    "boxscoreplayertrackv2_teamstats": {
        "name": "Box Score Player Tracking - Team Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_team_name": ["team_name"]
        },
        "feature_columns": [
            # Raw and per-minute tracking stats
            "min", "dist", "orbc", "drbc", "rbc", "tchs", "sast", "ftast", 
            "pass", "ast", "cfgm", "cfga", "cfg_pct", "ufgm", "ufga", "ufg_pct", 
            "fg_pct", "dfgm", "dfga", "dfg_pct",

            "dist_per_min", "orbc_per_min", "drbc_per_min", "rbc_per_min", "tchs_per_min",
            "sast_per_min", "ftast_per_min", "pass_per_min", "ast_per_min",
            "cfgm_per_min", "cfga_per_min", "ufgm_per_min", "ufga_per_min",
            "dfgm_per_min", "dfga_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": ["0042300172"],
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "dist", "orbc", "drbc", "rbc", "tchs", "sast", "ftast", 
                "pass", "ast", "cfgm", "cfga", "ufgm", "ufga", 
                "dfgm", "dfga"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name",
            "standard_game_id", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id","last_game_home_team_full_name", "last_game_home_team_abb", 
            "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_playertrack_v2.team_stats",
        "save_model_path": "saved_models/teams/boxscore_playertrack_v2_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/boxscore_playertrack_v2_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/boxscore_playertrack_v2_team_stats.parquet"
    },

    "boxscorescoringv2_teamstats": {
        "name": "Box Score Scoring - Team Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["game_id"],
            "standard_team_id": ["team_id"],
            "standard_team_abb": ["team_abbreviation"],
            "standard_team_city": ["team_city"],
            "standard_team_name": ["team_name"]
        },
        "feature_columns": [
            # Scoring percentages and distribution
            "min", "pct_fga_2pt", "pct_fga_3pt", "pct_pts_2pt", "pct_pts_2pt_mr", 
            "pct_pts_3pt", "pct_pts_fb", "pct_pts_ft", "pct_pts_off_tov", "pct_pts_paint", 
            "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm",

            # Per-minute (though %s, retained for compatibility)
            "pct_fga_2pt_per_min", "pct_fga_3pt_per_min", "pct_pts_2pt_per_min", "pct_pts_2pt_mr_per_min", 
            "pct_pts_3pt_per_min", "pct_pts_fb_per_min", "pct_pts_ft_per_min", "pct_pts_off_tov_per_min",
            "pct_pts_paint_per_min", "pct_ast_2pm_per_min", "pct_uast_2pm_per_min", "pct_ast_3pm_per_min",
            "pct_uast_3pm_per_min", "pct_ast_fgm_per_min", "pct_uast_fgm_per_min",

            # Game info
            "attendance", "standard_game_time_seconds",
            # Linescore
            "pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            "pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            "num_inactives",
            # Last meeting scores
            "last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            "pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            "total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            "game_sequence", "live_period", "home_team_wins", "home_team_losses",
            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend",

            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
        ],
        "target_dataset_keys": ["boxscoresummaryv2_linescore"],
        "target_variable_config": {
            "variable": "win_loss_result",
            "type": "classification",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": ["0042300172"],
            "timeout": 60,
            "dataset_index": 1
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "pct_fga_2pt", "pct_fga_3pt", "pct_pts_2pt", "pct_pts_2pt_mr", 
                "pct_pts_3pt", "pct_pts_fb", "pct_pts_ft", "pct_pts_off_tov", "pct_pts_paint", 
                "pct_ast_2pm", "pct_uast_2pm", "pct_ast_3pm", "pct_uast_3pm", "pct_ast_fgm", "pct_uast_fgm"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name",
            "standard_game_id", "standard_game_type",

            # Game info
            "standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            "inactive_context_ids",
            # Last meeting context
            "standard_last_game_id", "last_game_home_team_id","last_game_home_team_full_name", "last_game_home_team_abb", 
            "last_game_visitor_team_id", "last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            "game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            "natl_tv_broadcaster_abbreviation", "series_leader"
        ],
        "profile_tracking": True,
        "profile_section": "boxscore_scoring_v2.team_stats",
        "save_model_path": "saved_models/teams/boxscore_scoring_v2_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/boxscore_scoring_v2_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/boxscore_scoring_v2_team_stats.parquet"
    },

# LEAGUE DASH PLAYER BIO STATS
    "leaguedashplayerbiostats_biostats": {
        "name": "League Dash Player Bio Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_college": ["COLLEGE"],
            "standard_country": ["COUNTRY"],
            "standard_age": ["AGE"],
            "height": ["PLAYER_HEIGHT_INCHES"],
            "weight": ["PLAYER_WEIGHT"]
        },
        "feature_columns": [
            "standard_age", "gp", "pts", "reb", "ast", "net_rating", 
            "oreb_pct", "dreb_pct", "usg_pct", "ts_pct", "ast_pct",

            "pts_per_game", "reb_per_game", "ast_per_game",
        ],
        "target_variable_config": {
            "variable": "offensive_impact_score",
            "type": "regression",
            "transformation": lambda row: row["usg_pct"] * row["ts_pct"] if "usg_pct" in row and "ts_pct" in row else 0
        },
        #"target_dataset_keys": [], #["fantasywidget_fantasywidgetresult"],
        #"target_variable_config": {
        #    "variable": "nba_fantasy_pts_fantasywidgetresult",
        #    "type": "regression",
        #    "transformation": None
        #},
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "pts", "reb", "ast"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_college",     
            "standard_country", "height", "weight", "draft_year", "draft_round", "draft_number"                
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"           
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_player_bio_stats.bio_stats",
        "save_model_path": "saved_models/players/league_dash_player_bio_stats_bio_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_dash_player_bio_stats_bio_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_dash_player_bio_stats_bio_stats.parquet"
    },

    "leaguedashplayerptshot_ptshots": {
        "name": "League Dash Player Shot Tracking - Shot Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_last_team_id": ["PLAYER_LAST_TEAM_ID"],
            "standard_last_team_abb": ["PLAYER_LAST_TEAM_ABBREVIATION"],
            "standard_age": ["AGE"]
        },
        "feature_columns": [
            "standard_age", "gp", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            # Per-game features
            "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game"
        ],
        "target_variable_config": {
            "variable": "offensive_shooting_score",
            "type": "regression",
            "transformation": lambda row: (
                row["efg_pct"] * (row["fg2a_frequency"] + row["fg3a_frequency"])
                if all(k in row for k in ["efg_pct", "fg2a_frequency", "fg3a_frequency"]) else 0
            )
        },
        #"target_dataset_keys": [], #["fantasywidget_fantasywidgetresult"],
        #"target_variable_config": {
        #    "variable": "nba_fantasy_pts_fantasywidgetresult",
        #    "type": "regression",
        #    "transformation": None
        #},
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg3m", "fg3a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_last_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_last_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_last_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_player_pt_shot.pt_shots",
        "save_model_path": "saved_models/players/league_dash_player_pt_shot_pt_shots_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_dash_player_pt_shot_pt_shots.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_dash_player_pt_shot_pt_shots.parquet"
    },

    "leaguedashplayershotlocations_shotlocations": {
        "name": "League Dash Player Shot Locations",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_age": ["AGE"]
        },
        "feature_columns": [
            "standard_age",
            # Shot zone FG% and volume
            "restricted_area_fgm", "restricted_area_fga", "restricted_area_fg_pct",
            "in_the_paint_(non-ra)_fgm", "in_the_paint_(non-ra)_fga", "in_the_paint_(non-ra)_fg_pct",
            "mid-range_fgm", "mid-range_fga", "mid-range_fg_pct",
            "left_corner_3_fgm", "left_corner_3_fga", "left_corner_3_fg_pct",
            "right_corner_3_fgm", "right_corner_3_fga", "right_corner_3_fg_pct",
            "above_the_break_3_fgm", "above_the_break_3_fga", "above_the_break_3_fg_pct",
            "backcourt_fgm", "backcourt_fga", "backcourt_fg_pct",
            "corner_3_fgm", "corner_3_fga", "corner_3_fg_pct",

            "gp", "min"
        ],
        "target_variable_config": {
            "variable": "weighted_shot_zone_efficiency",
            "type": "regression",
            "transformation": lambda row: (
                sum([
                    row["restricted_area_fga"] * row["restricted_area_fg_pct"],
                    row["in_the_paint_(non-ra)_fga"] * row["in_the_paint_(non-ra)_fg_pct"],
                    row["mid-range_fga"] * row["mid-range_fg_pct"],
                    row["left_corner_3_fga"] * row["left_corner_3_fg_pct"],
                    row["right_corner_3_fga"] * row["right_corner_3_fg_pct"],
                    row["above_the_break_3_fga"] * row["above_the_break_3_fg_pct"],
                    row["backcourt_fga"] * row["backcourt_fg_pct"],
                ]) / max(1, sum([
                    row["restricted_area_fga"],
                    row["in_the_paint_(non-ra)_fga"],
                    row["mid-range_fga"],
                    row["left_corner_3_fga"],
                    row["right_corner_3_fga"],
                    row["above_the_break_3_fga"],
                    row["backcourt_fga"],
                ]))
                if all(k in row for k in [
                    "restricted_area_fga", "restricted_area_fg_pct",
                    "in_the_paint_(non-ra)_fga", "in_the_paint_(non-ra)_fg_pct",
                    "mid-range_fga", "mid-range_fg_pct",
                    "left_corner_3_fga", "left_corner_3_fg_pct",
                    "right_corner_3_fga", "right_corner_3_fg_pct",
                    "above_the_break_3_fga", "above_the_break_3_fg_pct",
                    "backcourt_fga", "backcourt_fg_pct"
                ]) else 0
            )
        },
        #"target_dataset_keys": [], #["fantasywidget_fantasywidgetresult"],
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_player_shot_locations.shot_locations",
        "save_model_path": "saved_models/players/league_dash_player_shot_locations_shot_locations_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_dash_player_shot_locations_shot_locations.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_dash_player_shot_locations_shot_locations.parquet"
    },

    "leaguedashplayerstats_playerstats": {
        "name": "League Dash Player Stats - Player Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_age": ["AGE"]
        },
        "feature_columns": [
            "standard_age", "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "blka",
            "pf", "pfd", "pts", "plus_minus", "dd2", "td3",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "dd2_per_game", "td3_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", 
            "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", 
            "stl_per_min", "blk_per_min", "tov_per_min", "blka_per_min", "pf_per_min", 
            "pfd_per_min", "pts_per_min", "dd2_per_min", "td3_per_min",

            "gp_rank", "min_rank", "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank", "fg3_pct_rank",
            "ftm_rank", "fta_rank", "ft_pct_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank", "blk_rank",
            "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank", "dd2_rank", "td3_rank" # "nba_fantasy_pts_rank"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) / row["gp"] if row["gp"] > 0 else None
            #"transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "blk", "tov", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
                "stl", "tov", "blk", "blka", "pf", "pfd", "pts", "dd2", "td3"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_player_stats.player_stats",
        "save_model_path": "saved_models/players/league_dash_player_stats_player_stats_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_dash_player_stats_player_stats.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_dash_player_stats_player_stats.parquet"
    },

    "leaguedashptdefend_ptdefend": {
        "name": "League Dash Player Tracking - Defensive Impact",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["CLOSE_DEF_PERSON_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_last_team_id": ["PLAYER_LAST_TEAM_ID"],
            "standard_last_team_abb": ["PLAYER_LAST_TEAM_ABBREVIATION"],
            "standard_player_position": ["PLAYER_POSITION"],
            "standard_age": ["AGE"]
        },
        "feature_columns": [
            "standard_age", "gp", "d_fgm", "d_fga", "d_fg_pct", "normal_fg_pct", #"pct_plusminus",

            "d_fgm_per_game", "d_fga_per_game"
        ],
        "target_variable_config": {
            "variable": "defensive_impact_pct",
            "type": "regression",
            "transformation": lambda row: row["pct_plusminus"] if "pct_plusminus" in row else 0
        },
        #"target_dataset_keys": [], #["fantasywidget_fantasywidgetresult"],
        #"target_variable_config": {
        #    "variable": "nba_fantasy_pts_fantasywidgetresult",
        #    "type": "regression",
        #    "transformation": None
        #},
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "d_fgm", "d_fga"
            ],
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_last_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_last_team_id", "standard_season", "standard_player_position"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_last_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_pt_defend.pt_defend",
        "save_model_path": "saved_models/players/league_dash_pt_defend_pt_defend_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_dash_pt_defend_pt_defend.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_dash_pt_defend_pt_defend.parquet"
    },

    "leaguehustlestatsplayer_hustlestatsplayer": {
        "name": "League Hustle Stats - Player Hustle Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "gp": ["G"],
            "standard_age": ["AGE"]
        },
        "feature_columns": [
            "standard_age", "gp", "min", "contested_shots", "contested_shots_2pt", "contested_shots_3pt",
            "deflections", "charges_drawn", "screen_assists", "screen_ast_pts",
            "off_loose_balls_recovered", "def_loose_balls_recovered", "loose_balls_recovered",
            "pct_loose_balls_recovered_off", "pct_loose_balls_recovered_def", 
            "off_boxouts", "def_boxouts", "box_out_player_team_rebs", "box_out_player_rebs", "box_outs",
            "pct_box_outs_off", "pct_box_outs_def", "pct_box_outs_team_reb", "pct_box_outs_reb",

            "min_per_game", "contested_shots_per_game", "contested_shots_2pt_per_game", "contested_shots_3pt_per_game", 
            "deflections_per_game", "charges_drawn_per_game", "screen_assists_per_game",
            "screen_ast_pts_per_game", "off_loose_balls_recovered_per_game", "def_loose_balls_recovered_per_game", 
            "loose_balls_recovered_per_game", "off_boxouts_per_game", "def_boxouts_per_game", 
            "box_out_player_team_rebs_per_game", "box_out_player_rebs_per_game", "box_outs_per_game",

            "contested_shots_per_min", "contested_shots_2pt_per_min", "contested_shots_3pt_per_min", 
            "deflections_per_min", "charges_drawn_per_min", "screen_assists_per_min",
            "screen_ast_pts_per_min", "off_loose_balls_recovered_per_min", "def_loose_balls_recovered_per_min", 
            "loose_balls_recovered_per_min", "off_boxouts_per_min", "def_boxouts_per_min", 
            "box_out_player_team_rebs_per_min", "box_out_player_rebs_per_min", "box_outs_per_min",
        ],
        "target_variable_config": {
            "variable": "weighted_hustle_impact",
            "type": "regression",
            "transformation": lambda row: (
                (
                    (row.get("contested_shots_per_min", 0) * 0.25) +
                    (row.get("deflections_per_min", 0) * 0.20) +
                    (row.get("charges_drawn_per_min", 0) * 0.15) +
                    (row.get("loose_balls_recovered_per_min", 0) * 0.15) +
                    (row.get("screen_assists_per_min", 0) * 0.10) +
                    (row.get("box_outs_per_min", 0) * 0.15)
                )
                if all(k in row for k in [
                    "contested_shots_per_min", "deflections_per_min", "charges_drawn_per_min",
                    "loose_balls_recovered_per_min", "screen_assists_per_min", "box_outs_per_min"
                ]) else 0
            )
        },
        #"target_dataset_keys": [], #["fantasywidget_fantasywidgetresult"],
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "contested_shots", "contested_shots_2pt", "contested_shots_3pt",
                "deflections", "charges_drawn", "screen_assists", "screen_ast_pts",
                "off_loose_balls_recovered", "def_loose_balls_recovered", "loose_balls_recovered",
                "off_boxouts", "def_boxouts", "box_out_player_team_rebs", "box_out_player_rebs", "box_outs",
            ],
            "columns_to_minute_average": [
                "contested_shots", "contested_shots_2pt", "contested_shots_3pt",
                "deflections", "charges_drawn", "screen_assists", "screen_ast_pts",
                "off_loose_balls_recovered", "def_loose_balls_recovered", "loose_balls_recovered",
                "off_boxouts", "def_boxouts", "box_out_player_team_rebs", "box_out_player_rebs", "box_outs",
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "league_hustle_stats_player.hustle_stats_player",
        "save_model_path": "saved_models/players/league_hustle_stats_player_hustle_stats_player_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_hustle_stats_player_hustle_stats_player.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_hustle_stats_player_hustle_stats_player.parquet"
    },

    "leagueleaders_leagueleaders": {
        "name": "League Leaders - Player Rankings & Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM"]
        },
        "feature_columns": [
            "gp", "min", "rank", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
            "tov", "pf", "pts", "eff", "ast_tov", "stl_tov",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game", "pf_per_game", "pts_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", "fta_per_min",
            "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", "stl_per_min", "blk_per_min",
            "tov_per_min", "pf_per_min", "pts_per_min"
        ],
        "target_variable_config": {
            "variable": "efficiency_above_expected",
            "type": "regression",
            "transformation": lambda row: (
                (
                    (row.get("eff", 0) * 0.6) + 
                    (row.get("ast_tov", 0) * 0.25) + 
                    (row.get("stl_tov", 0) * 0.15)
                )
                if all(k in row for k in ["eff", "ast_tov", "stl_tov"]) else 0
            )
        },
        #"target_dataset_keys": [], #["fantasywidget_fantasywidgetresult"],
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"
        ],
        "profile_tracking": True,
        "profile_section": "league_leaders.league_leaders",
        "save_model_path": "saved_models/players/league_leaders_league_leaders_model.pt",
        "profile_save_json": "saved_profiles/players_json/league_leaders_league_leaders.json",
        "profile_save_parquet": "saved_profiles/players_parquet/league_leaders_league_leaders.parquet"
    },

    "leaguedashoppptshot_oppptshots": {
        "name": "League Dash Opponent Shot Profile - Team Defense",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"]
        },
        "feature_columns": [
            "gp", "fgm", "fga", "fg_pct", "efg_pct",
            "fg2a_frequency", "fg2m", "fg2a", "fg2_pct",
            "fg3a_frequency", "fg3m", "fg3a", "fg3_pct",

            # Per-game stats
            "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", "fg2m_per_game", "fg2a_per_game"
        ],
        "target_dataset_keys": ["teamplayerdashboard_teamoverall"],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
            #lambda row: ((row["fg_pct"] + row["efg_pct"]) +
            #(row["fg2a_frequency"] - row["fg3a_frequency"]) + (row["fg2_pct"] - row["fg3_pct"])
            #) if all(k in row and row[k] is not None for k in [
            #"fg_pct", "efg_pct", "fg2a_frequency", "fg3a_frequency", "fg2_pct", "fg3_pct"]) else None
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg3m", "fg3a", "fg2m", "fg2a"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_abb", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_opp_pt_shot.opp_pt_shots",
        "save_model_path": "saved_models/teams/league_dash_opp_pt_shot_opp_pt_shots_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_opp_pt_shot_opp_pt_shots.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_opp_pt_shot_opp_pt_shots.parquet"
    },

    "leaguedashptstats_ptstats": {
        "name": "League Dash Team Pace & Movement Stats",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_name": ["TEAM_NAME"]
        },
        "feature_columns": [
            "gp", "min", "dist_feet", "dist_miles", "dist_miles_off", "dist_miles_def",
            "avg_speed", "avg_speed_off", "avg_speed_def",

            "min_per_game", "dist_feet_per_game", "dist_miles_per_game", "dist_miles_off_per_game",
            "dist_miles_def_per_game",

            "dist_feet_per_min", "dist_miles_per_min", "dist_miles_off_per_min", "dist_miles_def_per_min"

        ],
        "target_dataset_keys": ["teamplayerdashboard_teamoverall"],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "dist_feet", "dist_miles", "dist_miles_off", "dist_miles_def"
            ],
            "columns_to_minute_average": [
                "dist_feet", "dist_miles", "dist_miles_off", "dist_miles_def"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_team_full_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_pt_stats.pt_stats",
        "save_model_path": "saved_models/teams/league_dash_pt_stats_pt_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_pt_stats_pt_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_pt_stats_pt_stats.parquet"
    },

    "leaguedashptteamdefend_ptteamdefend": {
        "name": "League Dash Team Defense - Opponent Shot Containment",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"]
        },
        "feature_columns": [
            "gp", "d_fgm", "d_fga", "d_fg_pct", "normal_fg_pct", "pct_plusminus",

            "d_fgm_per_game", "d_fga_per_game"
        ],
        "target_dataset_keys": ["teamplayerdashboard_teamoverall"],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": ["d_fgm", "d_fga"]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_abb", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_pt_team_defend.pt_team_defend",
        "save_model_path": "saved_models/teams/league_dash_pt_team_defend_pt_team_defend_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_pt_team_defend_pt_team_defend.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_pt_team_defend_pt_team_defend.parquet"
    },

    "leaguedashteamshotlocations_shotlocations": {
        "name": "League Dash Team Shot Locations - Team Shooting Efficiency",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"]
        },
        "feature_columns": [
            "restricted_area_fgm", "restricted_area_fga", "restricted_area_fg_pct",
            "in_the_paint_(non-ra)_fgm", "in_the_paint_(non-ra)_fga", "in_the_paint_(non-ra)_fg_pct",
            "mid-range_fgm", "mid-range_fga", "mid-range_fg_pct",
            "left_corner_3_fgm", "left_corner_3_fga", "left_corner_3_fg_pct",
            "right_corner_3_fgm", "right_corner_3_fga", "right_corner_3_fg_pct",
            "above_the_break_3_fgm", "above_the_break_3_fga", "above_the_break_3_fg_pct",
            "backcourt_fgm", "backcourt_fga", "backcourt_fg_pct",
            "corner_3_fgm", "corner_3_fga", "corner_3_fg_pct"
        ],
        "target_dataset_keys": ["teamplayerdashboard_teamoverall"],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_team_shot_locations.shot_locations",
        "save_model_path": "saved_models/teams/league_dash_team_shot_locations_shot_locations_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_team_shot_locations_shot_locations.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_team_shot_locations_shot_locations.parquet"
    },

    "leaguedashteamstats_teamstats": {
        "name": "League Dash Team Stats - Overall Team Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"]
        },
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg_pct",
            "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct",
            "oreb", "dreb", "reb", "ast", "tov", "stl", "blk",
            "blka", "pf", "pfd", "pts", "plus_minus",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game",
            "ast_per_game", "tov_per_game", "stl_per_game", "blk_per_game", "blka_per_game",
            "pf_per_game", "pfd_per_game", "pts_per_game", "plus_minus_per_game",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min",
            "ast_per_min", "tov_per_min", "stl_per_min", "blk_per_min", "blka_per_min",
            "pf_per_min", "pfd_per_min", "pts_per_min", "plus_minus_per_min",

            "gp_rank", "min_rank",
            "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank", "fg3_pct_rank",
            "ftm_rank", "fta_rank", "ft_pct_rank", "oreb_rank", "dreb_rank", "reb_rank",
            "ast_rank", "tov_rank", "stl_rank", "blk_rank", "blka_rank", "pf_rank",
            "pfd_rank", "pts_rank", "plus_minus_rank"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts", "plus_minus"
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts", "plus_minus"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_team_stats.team_stats",
        "save_model_path": "saved_models/teams/league_dash_team_stats_team_stats_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_team_stats_team_stats.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_team_stats_team_stats.parquet"
    },

    "leaguehustlestatsteam_hustlestatsteam": {
        "name": "League Hustle Stats - Team Hustle Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"]
        },
        "feature_columns": [
            "min", "contested_shots", "contested_shots_2pt", "contested_shots_3pt",
            "deflections", "charges_drawn", "screen_assists", "screen_ast_pts",
            "off_loose_balls_recovered", "def_loose_balls_recovered", "loose_balls_recovered",
            "pct_loose_balls_recovered_off", "pct_loose_balls_recovered_def", 
            "off_boxouts", "def_boxouts", "box_out_player_team_rebs", "box_out_player_rebs", "box_outs",
            "pct_box_outs_off", "pct_box_outs_def", "pct_box_outs_team_reb", "pct_box_outs_reb",

            "contested_shots_per_min", "contested_shots_2pt_per_min", "contested_shots_3pt_per_min", 
            "deflections_per_min", "charges_drawn_per_min", "screen_assists_per_min",
            "screen_ast_pts_per_min", "off_loose_balls_recovered_per_min", "def_loose_balls_recovered_per_min", 
            "loose_balls_recovered_per_min", "off_boxouts_per_min", "def_boxouts_per_min", 
            "box_out_player_team_rebs_per_min", "box_out_player_rebs_per_min", "box_outs_per_min",
        ],
        "target_dataset_keys": ["teamplayerdashboard_teamoverall"],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "contested_shots", "contested_shots_2pt", "contested_shots_3pt",
                "deflections", "charges_drawn", "screen_assists", "screen_ast_pts",
                "off_loose_balls_recovered", "def_loose_balls_recovered", "loose_balls_recovered",
                "off_boxouts", "def_boxouts", "box_out_player_team_rebs", "box_out_player_rebs", "box_outs",
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_hustle_stats_team.hustle_stats_team",
        "save_model_path": "saved_models/teams/league_hustle_stats_team_hustle_stats_team_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_hustle_stats_team_hustle_stats_team.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_hustle_stats_team_hustle_stats_team.parquet"
    },

    "leaguestandings_standings": {
        "name": "League Standings - Team Success and Rankings",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TeamId"],
            "standard_team_city": ["TeamCity"],
            "standard_team_name": ["TeamName"],
            "w_pct": ["WIN_PCT"]
        },
        "feature_columns": [
            "playoffrank", "divisionrank", "leaguerank", "longhomestreak", "longroadstreak", "longwinstreak",
            "longlossstreak", "currenthomestreak", "currentroadstreak", "currentstreak", "conferencegamesback",
            "divisiongamesback", "clinchedconferencetitle", "clincheddivisiontitle", "clinchedplayoffbirth",
            "eliminatedconference", "eliminateddivision", "pointspg", "opppointspg", "diffpointspg",

            # Converted win/loss ratio columns
            "conference_record_win_ratio", "division_record_win_ratio", "record_win_ratio", "home_win_ratio",
            "road_win_ratio", "l10_win_ratio", "last10home_win_ratio", "last10road_win_ratio", "ot_win_ratio",
            "threeptsorless_win_ratio", "tenptsormore_win_ratio", "aheadathalf_win_ratio", "behindathalf_win_ratio",
            "tiedathalf_win_ratio", "aheadatthird_win_ratio", "behindatthird_win_ratio", "tiedatthird_win_ratio",
            "score100pts_win_ratio", "oppscore100pts_win_ratio", "oppover500_win_ratio", "leadinfgpct_win_ratio",
            "leadinreb_win_ratio", "fewerturnovers_win_ratio", "vseast_win_ratio", "vsatlantic_win_ratio",
            "vscentral_win_ratio", "vssoutheast_win_ratio", "vswest_win_ratio", "vsnorthwest_win_ratio",
            "vspacific_win_ratio", "vssouthwest_win_ratio", "jan_win_ratio", "feb_win_ratio", "mar_win_ratio",
            "apr_win_ratio", "may_win_ratio", "jun_win_ratio", "jul_win_ratio", "aug_win_ratio", "sep_win_ratio",
            "oct_win_ratio", "nov_win_ratio", "dec_win_ratio", "preas_win_ratio", "postas_win_ratio"

            # "wins", "losses", "w_pct", "record"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_season",
            "conference", "division",

            "clinchindicator", "strlonghomestreak",
            "strlongroadstreak", "strcurrenthomestreak", "strcurrentroadstreak", "strcurrentstreak",
        ],
        "profile_tracking": True,
        "profile_section": "league_standings.standings",
        "save_model_path": "saved_models/teams/league_standings_standings_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_standings_standings.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_standings_standings.parquet"
    },

    "leaguestandingsv3_standings": {
        "name": "League Standings V3 - Team Performance and Playoff Positioning",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TeamID"],
            "standard_team_city": ["TeamCity"],
            "standard_team_name": ["TeamName"],
            "w_pct": ["WIN_PCT"]
        },
        "feature_columns": [
            # Rankings, performance metrics
            "playoffrank", "divisionrank", "leaguerank", "longhomestreak", "longroadstreak", "longwinstreak",
            "longlossstreak", "currenthomestreak", "currentroadstreak", "currentstreak", "conferencegamesback",
            "divisiongamesback", "leaguegamesback", "playoffseeding",
            
            # Clinch binary indicators (numeric)
            "clinchedconferencetitle", "clincheddivisiontitle", "clinchedplayoffbirth", "clinchedplayin", 
            "clinchedpostseason", "eliminatedconference", "eliminateddivision", 
            
            # Scoring differentials
            "pointspg", "opppointspg", "diffpointspg", "totalpoints_win_ratio", "opptotalpoints_win_ratio", 
            "difftotalpoints_win_ratio",

            # Scoring band ratios
            "score_80_plus_win_ratio", "opp_score_80_plus_win_ratio",
            "score_below_80_win_ratio", "opp_score_below_80_win_ratio",

            # Win ratio columns (main predictors)
            "conference_record_win_ratio", "division_record_win_ratio", "record_win_ratio", "home_win_ratio",
            "road_win_ratio", "l10_win_ratio", "last10home_win_ratio", "last10road_win_ratio", "ot_win_ratio",
            "threeptsorless_win_ratio", "tenptsormore_win_ratio", "aheadathalf_win_ratio", "behindathalf_win_ratio",
            "tiedathalf_win_ratio", "aheadatthird_win_ratio", "behindatthird_win_ratio", "tiedatthird_win_ratio",
            "score100pts_win_ratio", "oppscore100pts_win_ratio", "oppover500_win_ratio", "leadinfgpct_win_ratio",
            "leadinreb_win_ratio", "fewerturnovers_win_ratio", "vseast_win_ratio", "vsatlantic_win_ratio",
            "vscentral_win_ratio", "vssoutheast_win_ratio", "vswest_win_ratio", "vsnorthwest_win_ratio",
            "vspacific_win_ratio", "vssouthwest_win_ratio", "jan_win_ratio", "feb_win_ratio", "mar_win_ratio",
            "apr_win_ratio", "may_win_ratio", "jun_win_ratio", "jul_win_ratio", "aug_win_ratio", "sep_win_ratio",
            "oct_win_ratio", "nov_win_ratio", "dec_win_ratio", "preas_win_ratio", "postas_win_ratio"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            # ID and static identity
            "standard_team_id", "standard_team_full_name", "standard_season",
            "conference", "division",

            # Qualitative string flags (categorical streaks & clinch states)
            "clinchindicator", "strlonghomestreak", "strlongroadstreak",
            "strcurrenthomestreak", "strcurrentroadstreak", "strcurrentstreak"
        ],
        "profile_tracking": True,
        "profile_section": "league_standings_v3.standings",
        "save_model_path": "saved_models/teams/league_standings_v3_standings_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_standings_v3_standings.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_standings_v3_standings.parquet"
    },

# FRANCHISE HISTORY
    "franchisehistory_franchisehistory": {
        "name": "Franchise History - Historical Team Success",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_team_name": ["TEAM_NAME"],
            "w_pct": ["WIN_PCT"]
        },
        "feature_columns": [
            # Franchise timespan
            "start_year", "end_year", "years", "games",

            # Achievements
            "po_appearances", "div_titles", "conf_titles", "league_titles",

            # Normalized versions
            "po_appearances_per_game", "div_titles_per_game", "conf_titles_per_game", "league_titles_per_game"

            # "wins", "losses", "w_pct" # Add back in if not using w_pct as target variable
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "games",
            "columns_to_average": [
                "po_appearances", "div_titles", "conf_titles", "league_titles"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name"
        ],
        "profile_tracking": True,
        "profile_section": "franchise_history.franchise_history",
        "save_model_path": "saved_models/teams/franchise_history_franchise_history_model.pt",
        "profile_save_json": "saved_profiles/teams_json/franchise_history_franchise_history.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/franchise_history_franchise_history.parquet"
    },

    "franchiseplayers_franchiseplayers": {
        "name": "Franchise Players - Historical Player Impact on Franchise",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM"],
            "standard_player_id": ["PERSON_ID"],
            "standard_player_name": ["PLAYER"],
            "standard_game_type": ["SEASON_TYPE"]
        },
        "feature_columns": [
            # Career stats
            "gp", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "pf",
            "stl", "tov", "blk", "pts",

            # Derived per-game stats
            "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game",
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game",
            "reb_per_game", "ast_per_game", "pf_per_game", "stl_per_game",
            "tov_per_game", "blk_per_game", "pts_per_game"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "adjusted_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                (row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5)
            ) / row["gp"]) if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "team_id": [
                1610612737, 1610612738, 1610612739, 1610612740, 1610612741, 1610612742,
                1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612748
            ],
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "columns_to_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "reb", "ast", "pf", "stl", "tov", "blk", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_player_id", "standard_game_type"]
        },
        "context_id_features": [
            "standard_team_id", "standard_player_id", "standard_team_full_name", "standard_player_name", "standard_game_type",

            "season_type", "active_with_team" 
        ],
        "profile_tracking": True,
        "profile_section": "franchise_players.franchise_players",
        "save_model_path": "saved_models/players/franchise_players_franchise_players_model.pt",
        "profile_save_json": "saved_profiles/players_json/franchise_players_franchise_players.json",
        "profile_save_parquet": "saved_profiles/players_parquet/franchise_players_franchise_players.parquet"
    },

    "leaguegamefinder_gamefinderresults": {
        "name": "Game Finder - Team Game Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_game_id": ["GAME_ID"],
            "standard_game_date": ["GAME_DATE"],
            "standard_matchup": ["MATCHUP"]
        },
        "columns_to_drop": ["SEASON_ID"],
        "feature_columns": [
            # Core box score stats
            "min", "pts", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
            "tov", "pf", "plus_minus",

            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "standard_win_loss",
            "type": "classification",
            "transformation": lambda row: 1 if row["wl"] == "W" else 0
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season_nullable": "2024-25",
            "league_id_nullable": "00",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "columns_to_average": [
                "min", "pts", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
                "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
                "tov", "pf", "plus_minus"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_full_name", "standard_team_abb", "standard_game_id", 
            "standard_matchup", "is_home_game", "standard_season", "standard_game_type",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "profile_tracking": True,
        "profile_section": "league_game_finder.game_finder_results",
        "save_model_path": "saved_models/teams/league_game_finder_game_finder_results_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_game_finder_game_finder_results.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_game_finder_game_finder_results.parquet"
    },

# LEAGUE DASH LINEUPS
    "leaguedashlineups_lineups": {
        "name": "Lineups - Team Lineup Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_group_id": ["GROUP_ID"],
            "standard_group_name": ["GROUP_NAME"]
        },
        "feature_columns": [
            "gp", "w", "l", "w_pct", "min", "fgm", "fga", "fg_pct",
            "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct",
            "oreb", "dreb", "reb", "ast", "tov", "stl", "blk",
            "blka", "pf", "pfd", "pts", "plus_minus",

            "gp_rank", "w_rank", "l_rank", "w_pct_rank", "min_rank",
            "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank",
            "fg3_pct_rank", "ftm_rank", "fta_rank", "ft_pct_rank", "oreb_rank",
            "dreb_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank",
            "blk_rank", "blka_rank", "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", 
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", 
            "ast_per_game", "tov_per_game",  "stl_per_game", "blk_per_game", "blka_per_game", 
            "pf_per_game", "pfd_per_game", "pts_per_game", 

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", "fta_per_min", 
            "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", "tov_per_min", "stl_per_min",
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min", "pts_per_min",
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "adjusted_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                (row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5)
            ) / row["gp"]) if row["gp"] > 0 else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", 
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts" 
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_group_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_group_id", "standard_group_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_lineups.lineups",
        "save_model_path": "saved_models/teams/league_dash_lineups_lineups_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_lineups_lineups.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_lineups_lineups.parquet"
    },

    "leaguedashlineups_lineups": {
        "name": "Lineups - Team Lineup Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_group_id": ["GROUP_ID"],
            "standard_group_name": ["GROUP_NAME"]
        },
        "feature_columns": [
            "gp", "min", "fgm", "fga", "fg_pct",
            "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct",
            "oreb", "dreb", "reb", "ast", "tov", "stl", "blk",
            "blka", "pf", "pfd", "pts", "plus_minus",

            "gp_rank", "min_rank",
            "fgm_rank", "fga_rank", "fg_pct_rank", "fg3m_rank", "fg3a_rank",
            "fg3_pct_rank", "ftm_rank", "fta_rank", "ft_pct_rank", "oreb_rank",
            "dreb_rank", "reb_rank", "ast_rank", "tov_rank", "stl_rank",
            "blk_rank", "blka_rank", "pf_rank", "pfd_rank", "pts_rank", "plus_minus_rank",

            "min_per_game", "fgm_per_game", "fga_per_game", "fg3m_per_game", "fg3a_per_game", 
            "ftm_per_game", "fta_per_game", "oreb_per_game", "dreb_per_game", "reb_per_game", 
            "ast_per_game", "tov_per_game",  "stl_per_game", "blk_per_game", "blka_per_game", 
            "pf_per_game", "pfd_per_game", "pts_per_game", 

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min", "ftm_per_min", "fta_per_min", 
            "oreb_per_min", "dreb_per_min", "reb_per_min", "ast_per_min", "tov_per_min", "stl_per_min",
            "blk_per_min", "blka_per_min", "pf_per_min", "pfd_per_min", "pts_per_min",
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "gp_column": "gp",
            "min_column": "min",
            "columns_to_average": [
                "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", 
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts" 
            ],
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", 
                "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_group_id", "standard_season"]
        },
        "context_id_features": [
            "standard_team_id", "standard_team_abb", "standard_group_id", "standard_group_name", "standard_season"
        ],
        "profile_tracking": True,
        "profile_section": "league_dash_lineups.lineups",
        "save_model_path": "saved_models/teams/league_dash_lineups_lineups_model.pt",
        "profile_save_json": "saved_profiles/teams_json/league_dash_lineups_lineups.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/league_dash_lineups_lineups.parquet"
    },

# FANTASY WIDGET
    "fantasywidget_fantasywidgetresult": {
        "name": "Fantasy Widget - Player Fantasy Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_position": ["PLAYER_POSITION"],
            "nba_fantasy_pts_fantasywidgetresult": ["NBA_FANTASY_PTS"]
        },
        "feature_columns": [
            # Raw stats
            #"gp", #everything is already per game. gp isn't needed.
            "min", "pts", "reb", "ast", "blk", "stl", "tov",
            "fg3m", "fga", "fg_pct", "fta", "ft_pct",

            #"min_per_game", "pts_per_game", "reb_per_game", "ast_per_game", "blk_per_game", "stl_per_game", 
            #"tov_per_game", "fg3m_per_game", "fga_per_game", "fta_per_game",

            # Derived per-minute stats
            "pts_per_min", "reb_per_min", "ast_per_min", "blk_per_min", "stl_per_min", "tov_per_min",
            "fg3m_per_min", "fga_per_min", "fta_per_min"
        ],
        "target_dataset_keys": ["fantasywidget_fantasywidgetresult"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts_fantasywidgetresult",
            "type": "regression",
            "transformation": lambda row: (
                row["pts"] +
                row["fg3m"] * 0.5 +
                row["reb"] * 1.25 +
                row["ast"] * 1.5 +
                row["stl"] * 2 +
                row["blk"] * 2 +
                row["tov"] * (-0.5) +
                (int(row["pts"] >= 10 and row["reb"] >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row["pts"] >= 10 and row["ast"] >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row["pts"] >= 10 and row["reb"] >= 10 and row["ast"] >= 10)) * 3  # Triple-Double Bonus
            )  #/ row["gp"] if row["gp"] > 0 else None
            #"transformation": lambda row: row["nba_fantasy_pts_fantasywidgetresult"] if "nba_fantasy_pts_fantasywidgetresult" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": seasons,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            #"gp_column": "gp",
            "min_column": "min",
            #"columns_to_average": [
            #    "min", "pts", "reb", "ast", "blk", "stl", "tov", "fg3m", "fga", "fta"
            #],
            "columns_to_minute_average": [
                "pts", "reb", "ast", "blk", "stl", "tov", "fg3m", "fga", "fta"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_player_position", "standard_season"          
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb"         
        ],
        "profile_tracking": True,
        "profile_section": "fantasy_widget.fantasy_widget_result",
        "save_model_path": "saved_models/players/fantasy_widget_fantasy_widget_result_model.pt",
        "profile_save_json": "saved_profiles/players_json/fantasy_widget_fantasy_widget_result.json",
        "profile_save_parquet": "saved_profiles/players_parquet/fantasy_widget_fantasy_widget_result.parquet"
    },

    "infographicfanduelplayer_fanduelplayer": {
        "name": "FanDuel Player Fantasy Performance",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_player_position": ["PLAYER_POSITION"]
        },
        "feature_columns": [
            "usg_pct", "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
            "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "tov",
            "stl", "blk", "blka", "pf", "pfd", "pts", "plus_minus",

            "fgm_per_min", "fga_per_min", "fg3m_per_min", "fg3a_per_min",
            "ftm_per_min", "fta_per_min", "oreb_per_min", "dreb_per_min", "reb_per_min",
            "ast_per_min", "tov_per_min", "stl_per_min", "blk_per_min", "blka_per_min",
            "pf_per_min", "pfd_per_min", "pts_per_min"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": lambda row: (
                row.get("pts", 0) +
                row.get("fg3m", 0) * 0.5 +
                row.get("reb", 0) * 1.25 +
                row.get("ast", 0) * 1.5 +
                row.get("stl", 0) * 2 +
                row.get("blk", 0) * 2 +
                (row.get("tov", row.get("to", 0))) * (-0.5) +
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("ast", 0) >= 10)) * 1.5 +  # Double-Double Bonus
                (int(row.get("pts", 0) >= 10 and row.get("reb", 0) >= 10 and row.get("ast", 0) >= 10)) * 3  # Triple-Double Bonus
            ) #/ row["gp"] if row["gp"] > 0 else None

            #"transformation": lambda row: row["nba_fantasy_pts"] if "nba_fantasy_pts" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all,
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                "ast", "tov", "stl", "blk", "blka", "pf", "pfd", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_team_id", "standard_season", "standard_game_id", "standard_game_type", 
            "location"
        ],
        "branch_categorical_features": [
            "standard_player_name", "standard_team_abb", "standard_team_full_name",
            "standard_player_position"
        ],
        "profile_tracking": True,
        "profile_section": "infographic_fan_duel_player.fan_duel_player",
        "save_model_path": "saved_models/players/infographic_fan_duel_player_fan_duel_player_model.pt",
        "profile_save_json": "saved_profiles/players_json/infographic_fan_duel_player_fan_duel_player.json",
        "profile_save_parquet": "saved_profiles/players_parquet/infographic_fan_duel_player_fan_duel_player.parquet"
    },

    "iststandings_standings": {
        "name": "In-Season Tournament Standings",
        "requires_injection": True,
        "column_mappings": {
            "standard_team_id": ["teamId"],
            "standard_team_name": ["teamName"],
            "standard_team_city": ["teamCity"],
            "standard_team_abb": ["teamAbbreviation"],
            "standard_season": ["seasonYear"],
            "w_pct": ["pct"]
        },
        "feature_columns": [
            # Performance & standings
            "istgroupgb", "istwildcardgb", "diff", "pts", "opppts",
            "istwildcardrank", "istgrouprank", "istknockoutrank",

            # Derived metrics
            "diff_per_game", "pts_per_game", "opppts_per_game"

            # "wins", "losses", "w_pct", 
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "w_pct",
            "type": "regression",
            "transformation": lambda row: row["w_pct"] if "w_pct" in row else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "season": "2023-24",
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "columns_to_average": [
                "diff", "pts", "opppts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_team_id", "standard_season"]
        },
        "context_id_features": [
            # Identifiers
            "standard_team_id", "standard_team_full_name", "standard_team_abb", "standard_season",
            # Grouping
            "conference", "istgroup",
            # Flags
            "clinchindicator", "clinchedistknockout", "clinchedistgroup", "clinchedistwildcard",
            # Game Outcomes (categorical strings)
            "gameid1", "opponentteamabbreviation1", "location1", "gamestatus1", "gamestatustext1", "outcome1",
            "gameid2", "opponentteamabbreviation2", "location2", "gamestatus2", "gamestatustext2", "outcome2",
            "gameid3", "opponentteamabbreviation3", "location3", "gamestatus3", "gamestatustext3", "outcome3",
            "gameid4", "opponentteamabbreviation4", "location4", "gamestatus4", "gamestatustext4", "outcome4"
        ],
        "profile_tracking": True,
        "profile_section": "ist_standings.standings",
        "save_model_path": "saved_models/teams/ist_standings_standings_model.pt",
        "profile_save_json": "saved_profiles/teams_json/ist_standings_standings.json",
        "profile_save_parquet": "saved_profiles/teams_parquet/ist_standings_standings.parquet"
    },

# GAME ROTATION
    "gamerotation_hometeam": {
        "name": "Game Rotation - Home Team Player Impact",
        "requires_injection": True,
        "column_mappings": {
            "standard_home_team_id": ["TEAM_ID"],
            "standard_player_id": ["PERSON_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_player_first": ["PLAYER_FIRST"],
            "standard_player_last": ["PLAYER_LAST"]
        },
        "feature_columns": [
            # Raw rotation stats
            "in_time_real", "out_time_real", "player_pts", "pt_diff", "usg_pct",

            # Derived duration
            "shift_duration"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "adjusted_rotation_impact",
            "type": "regression",
            "transformation": lambda row: (
                row["player_pts"] +
                (row["pt_diff"] * 1.5) +
                (row["usg_pct"] * 50)
            ) if all(k in row and row[k] is not None for k in ["player_pts", "pt_diff", "usg_pct"]) else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all, 
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_home_team_id", "standard_game_id", "standard_game_type", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_team_full_name", "standard_player_name"
        ],
        "profile_tracking": True,
        "profile_section": "game_rotation.home_team",
        "save_model_path": "saved_models/players/game_rotation_home_team_model.pt",
        "profile_save_json": "saved_profiles/players_json/game_rotation_home_team.json",
        "profile_save_parquet": "saved_profiles/players_parquet/game_rotation_home_team.parquet"
    },

    "gamerotation_awayteam": {
        "name": "Game Rotation - Away Team Player Impact",
        "requires_injection": True,
        "column_mappings": {
            "standard_visitor_team_id": ["TEAM_ID"],
            "standard_player_id": ["PERSON_ID"],
            "standard_game_id": ["GAME_ID"],
            "standard_team_name": ["TEAM_NAME"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_player_first": ["PLAYER_FIRST"],
            "standard_player_last": ["PLAYER_LAST"]
        },
        "feature_columns": [
            # Raw rotation stats
            "in_time_real", "out_time_real", "player_pts", "pt_diff", "usg_pct",

            # Derived duration
            "shift_duration"
        ],
        "target_dataset_keys": [],
        "target_variable_config": {
            "variable": "adjusted_rotation_impact",
            "type": "regression",
            "transformation": lambda row: (
                row["player_pts"] +
                (row["pt_diff"] * 1.5) +
                (row["usg_pct"] * 50)
            ) if all(k in row and row[k] is not None for k in ["player_pts", "pt_diff", "usg_pct"]) else None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001
        },
        "fetch_params": {
            "game_id": game_id_all, 
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_visitor_team_id", "standard_game_id", "standard_game_type", "standard_season"
        ],
        "branch_categorical_features": [
            "standard_team_full_name", "standard_player_name"
        ],
        "profile_tracking": True,
        "profile_section": "game_rotation.away_team",
        "save_model_path": "saved_models/players/game_rotation_away_team_model.pt",
        "profile_save_json": "saved_profiles/players_json/game_rotation_away_team.json",
        "profile_save_parquet": "saved_profiles/players_parquet/game_rotation_away_team.parquet"
    },

# CUME STATS PLAYER
    "cumestatsplayer_gamebygamestats": {
        "name": "Cumulative Stats Player - Game By Game",
        "requires_injection": True,
        "column_mappings": {
            "standard_home_team_name": ["HOME_TEAM"],  # Home team assumed to be player's team
            "standard_visitor_team_name": ["VISITOR_TEAM"],
            "standard_game_date": ["DATE_EST"]
        },
        "feature_columns": [
            "gp", "gs", "actual_duration_seconds", "fg", "fga", "fg_pct", 
            "fg3", "fg3a", "fg3_pct", "ft", "fta", "ft_pct", "off_reb", "def_reb", 
            "tot_reb", "ast", "pf", "dq", "stl", "turnovers", "blk", 
            "pts", #"avg_pts", "avg_tot_reb",

            "fg_per_min", "fga_per_min", "fg3_per_min", "fg3a_per_min", "ft_per_min", "fta_per_min",
            "off_reb_per_min", "def_reb_per_min", "tot_reb_per_min", "ast_per_min", "pf_per_min",
            "turnovers_per_min", "stl_per_min", "blk_per_min", "pts_per_min",

            # Game info
            #"attendance", "standard_game_time_seconds",
            # Linescore
            #"pts_qtr1", "pts_qtr2", "pts_qtr3", "pts_qtr4", 
            #"pts_ot1", "pts_ot2", "pts_ot3", "pts_ot4",  # optionally pts_ot5, pts_ot6
            # Inactives
            #"num_inactives",
            # Last meeting scores
            #"last_game_home_team_points", "last_game_visitor_team_points",
            # Other stats
            #"pts_paint_team", "pts_2nd_chance_team", "pts_fb_team", "largest_lead", "lead_changes", "times_tied", "team_turnovers", 
            #"total_turnovers", "team_rebounds", "pts_off_to",
            # Game summary
            #"game_sequence", "live_period", "home_team_wins", "home_team_losses",

            # Calendar features
            "standard_game_date_ordinal", 
            "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
        ],
        "target_dataset_keys": ["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "game_ids": game_id_all,
            "season": seasons,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "actual_minutes",
            "columns_to_minute_average": [
                "fg", "fga", "fg3", "fg3a", "ft", "fta", "off_reb", "def_reb", "tot_reb", 
                "ast", "pf", "turnovers", "stl", "blk", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "standard_home_team_id", "standard_visitor_team_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_id", "standard_season", "standard_game_type",
            "standard_home_team_id", "standard_visitor_team_id",
            "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month"
        ],
        "branch_categorical_features": [
            "standard_home_team_full_name", "standard_visitor_team_full_name"
        ],
            # Game info
            #"standard_game_time_bucket", "standard_game_day_bucket", "standard_game_date_dayofweek", "standard_game_date_month",
            # Officials
            #"ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id",
            # Inactives
            #"inactive_context_ids",
            # Last meeting context
            #"standard_last_game_id", "last_game_home_team_id",
            #"last_game_home_team_full_name", "last_game_home_team_abb", "last_game_visitor_team_id", 
            #"last_game_visitor_team_full_name", "last_game_vistior_team_abb",
            # Game summary
            #"game_status_id", "game_status_text", "standard_home_team_id", "standard_visitor_team_id", 
            #"natl_tv_broadcaster_abbreviation", "series_leader"
        "profile_section": "cume_stats_player.game_by_game_stats",
        "save_model_path": "saved_models_fpwl/players/cume_stats_player_game_by_game_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/cume_stats_playerr_game_by_game_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/cume_stats_player_game_by_game_stats.parquet",
        "profile_tracking": True
    },

    "cumestatsplayer_totalplayerstats": {
        "name": "Cumulative Stats Player - Totals",
        "requires_injection": True,
        "column_mappings": {
            "standard_player_id": ["PERSON_ID"],
            "standard_player_name2": ["DISPLAY_FI_LAST"],
            "standard_jersey_number": ["JERSEY_NUMBER"]
        },
        "feature_columns": [
            "gp", "gs", "actual_duration_seconds", "fg", "fga", "fg_pct", 
            "fg3", "fg3a", "fg3_pct", "ft", "fta", "ft_pct", "off_reb", "def_reb", 
            "tot_reb", "ast", "pf", "dq", "stl", "turnovers", "blk", "pts",

            #"max_actual_minutes", "max_actual_seconds", "max_reb", "max_ast", 
            #"max_stl", "max_turnovers", "max_blk", "max_pts",

            #"avg_actual_minutes", "avg_actual_seconds", "avg_tot_reb", "avg_ast", 
            #"avg_stl", "avg_turnovers", "avg_blk", "avg_pts",

            "per_min_tot_reb", "per_min_ast", "per_min_stl", 
            "per_min_turnovers", "per_min_blk", "per_min_pts",

            "fg_per_min", "fga_per_min", "fg3_per_min", "fg3a_per_min", "ft_per_min", "fta_per_min",
            "off_reb_per_min", "def_reb_per_min", "tot_reb_per_min", "ast_per_min", "pf_per_min",
            "turnovers_per_min", "stl_per_min", "blk_per_min", "pts_per_min",
        ],
        "target_dataset_keys": ["infographicfanduelplayer_fanduelplayer"],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001,
        },
        "fetch_params": {
            "player_id": player_id_all,
            "game_ids": game_id_all,
            "season": seasons,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "actual_minutes",
            "columns_to_minute_average": [
                "fg", "fga", "fg3", "fg3a", "ft", "fta", "off_reb", "def_reb", "tot_reb",
                "ast", "pf", "turnovers", "stl", "blk", "pts"
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_game_id", "standard_season"]
        },
        "context_id_features": [
            "standard_player_id", "standard_game_id", "standard_season", "standard_game_type"
        ],
        "branch_categorical_features": [
            "standard_player_name2", "standard_jersey_number"
        ],
        "profile_section": "cume_stats_player.total_stats",
        "save_model_path": "saved_models_fpwl/players/cume_stats_player_totalplayerstats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/cume_stats_player_totalplayerstats.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/cume_stats_player_totalplayerstats.parquet",
        "profile_tracking": True
    },

    "boxscorev2_playerstats_combined": {
        "name": "Box Score v2 - Player Stats",
        "datasets": [
            "boxscoretraditionalv2_playerstats",
            "boxscorescoringv2_playerstats",
            "boxscoreusagev2_playerstats",
            #"boxscoredefensivestatsv2_playerstats",
            "boxscoreplayertrackv2_playerstats",
            "boxscoremiscv2_playerstats",
            #"boxscorehustlev2_playerstats",
            "boxscorefourfactorsv2_playerstats",
            "boxscoreadvancedv2_playerstats"
        ],
        "requires_injection": True,
        "column_mappings": {
            "standard_game_id": ["GAME_ID"],
            "standard_player_id": ["PLAYER_ID"],
            "standard_team_id": ["TEAM_ID"],
            "standard_team_abb": ["TEAM_ABBREVIATION"],
            "standard_team_city": ["TEAM_CITY"],
            "standard_player_id": ["PLAYER_ID"],
            "standard_player_name": ["PLAYER_NAME"],
            "standard_player_position": ["START_POSITION"],
        },
        "feature_columns": [
            'min', 'fgm', 'fga', 'fg_pct', 'fg3m', 'fg3a', 'fg3_pct', 'ftm', 'fta', 'ft_pct',
            'oreb', 'dreb', 'reb', 'ast', 'stl', 'blk', 'to', 'pf', 'pts', 'plus_minus',
            'fgm_per_min', 'fga_per_min', 'fg3m_per_min', 'fg3a_per_min', 'fta_per_min',
            'oreb_per_min', 'dreb_per_min', 'reb_per_min', 'ast_per_min', 'blk_per_min',
            'to_per_min', 'pf_per_min', 'pts_per_min', 'e_off_rating', 'off_rating',
            'e_def_rating', 'def_rating', 'ast_pct', 'ast_tov', 'ast_ratio', 'oreb_pct',
            'dreb_pct', 'reb_pct', 'tm_tov_pct', 'efg_pct', 'ts_pct', 'usg_pct', 'e_usg_pct',
            'e_pace', 'pace', 'pace_per40', 'poss', 'pie', 'poss_per_min', 'standard_player_id',
            'standard_team_id', 'standard_team_abb', 'standard_team_city', 'standard_player_name',
            'standard_player_position', 'standard_game_id',  'standard_game_type', 'fta_rate', 'opp_efg_pct',
            'opp_fta_rate', 'opp_tov_pct', 'opp_oreb_pct', 'standard_team_name', 'minutes',
            'points', 'contestedShots', 'contestedShots2pt', 'contestedShots3pt', 'deflections',
            'chargesDrawn', 'screenAssists', 'screenAssistPoints', 'looseBallsRecoveredOffensive',
            'looseBallsRecoveredDefensive', 'looseBallsRecoveredTotal', 'offensiveBoxOuts',
            'defensiveBoxOuts', 'boxOutPlayerTeamRebounds', 'boxOutPlayerRebounds', 'boxOuts',
            'points_per_min', 'contestedshots_per_min', 'contestedshots2pt_per_min', 'contestedshots3pt_per_min',
            'deflections_per_min', 'chargesdrawn_per_min', 'screenassists_per_min',
            'screenassistpoints_per_min', 'looseballsrecoveredoffensive_per_min',
            'looseballsrecovereddefensive_per_min', 'looseballsrecoveredtotal_per_min',
            'offensiveboxouts_per_min', 'defensiveboxouts_per_min', 'boxoutplayerteamrebounds_per_min',
            'boxoutplayerrebounds_per_min', 'boxouts_per_min', 'pts_off_tov', 'pts_2nd_chance',
            'pts_fb', 'pts_paint', 'opp_pts_off_tov', 'opp_pts_2nd_chance', 'opp_pts_fb',
            'opp_pts_paint', 'blka', 'pfd', 'pts_off_tov_per_min', 'pts_2nd_chance_per_min',
            'pts_fb_per_min', 'pts_paint_per_min', 'opp_pts_off_tov_per_min',
            'opp_pts_2nd_chance_per_min', 'opp_pts_fb_per_min', 'opp_pts_paint_per_min',
            'blka_per_min', 'pfd_per_min', 'spd', 'dist', 'orbc', 'drbc', 'rbc', 'tchs', 'sast',
            'ftast', 'pass', 'cfgm', 'cfga', 'cfg_pct', 'ufgm', 'ufga', 'ufg_pct', 'dfgm', 'dfga',
            'dfg_pct', 'spd_per_min', 'dist_per_min', 'orbc_per_min', 'drbc_per_min',
            'rbc_per_min', 'tchs_per_min', 'sast_per_min', 'ftast_per_min', 'pass_per_min',
            'cfgm_per_min', 'cfga_per_min', 'ufgm_per_min', 'ufga_per_min', 'dfgm_per_min',
            'dfga_per_min', 'pct_fga_2pt', 'pct_fga_3pt', 'pct_pts_2pt', 'pct_pts_2pt_mr',
            'pct_pts_3pt', 'pct_pts_fb', 'pct_pts_ft', 'pct_pts_off_tov', 'pct_pts_paint',
            'pct_ast_2pm', 'pct_uast_2pm', 'pct_ast_3pm', 'pct_uast_3pm', 'pct_ast_fgm',
            'pct_uast_fgm', 'pct_fgm', 'pct_fga', 'pct_fg3m', 'pct_fg3a', 'pct_ftm', 'pct_fta',
            'pct_oreb', 'pct_dreb', 'pct_reb', 'pct_ast', 'pct_tov', 'pct_stl', 'pct_blk',
            'pct_blka', 'pct_pf', 'pct_pfd', 'pct_pts', 'partialPossessions', 'switchesOn',
            'playerPoints', 'defensiveRebounds', 'matchupAssists', 'matchupTurnovers', 'steals',
            'blocks', 'matchupFieldGoalsMade', 'matchupFieldGoalsAttempted',
            'matchupFieldGoalPercentage', 'matchupThreePointersMade',
            'matchupThreePointersAttempted', 'matchupThreePointerPercentage',
            'partialPossessions_per_min', 'switchesOn_per_min', 'playerPoints_per_min',
            'defensiveRebounds_per_min', 'matchupAssists_per_min', 'matchupTurnovers_per_min',
            'steals_per_min', 'blocks_per_min', 'matchupFieldGoalsMade_per_min',
            'matchupFieldGoalsAttempted_per_min', 'matchupThreePointersMade_per_min',
            'matchupThreePointersAttempted_per_min', 'standard_game_date', 'standard_game_time',
            'attendance', 'ref_1_name', 'ref_2_name', 'ref_3_name', 'ref_1_id', 'ref_2_id',
            'ref_3_id', 'pts_qtr1', 'pts_qtr2', 'pts_qtr3', 'pts_qtr4', 'pts_ot1', 'pts_ot2',
            'pts_ot3', 'pts_ot4', 'inactive_context_ids', 'num_inactives', 'standard_last_game_id',
            'standard_last_game_date', 'last_game_home_team_id', 'last_game_home_team_city',
            'last_game_home_team_name', 'last_game_home_team_abb',
            'last_game_home_team_points', 'last_game_visitor_team_id',
            'last_game_visitor_team_city', 'last_game_visitor_team_name',
            'last_game_vistior_team_abb', 'last_game_visitor_team_points',
            "standard_game_date_ordinal", "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_ordinal", "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend",
            "is_home_game"
        ],
        "target_dataset_keys": ["infographicfanduelplayer_fanduelplayer"  ],
        "target_variable_config": {
            "variable": "nba_fantasy_pts",
            "type": "regression",
            "transformation": None
        },
        "model_params": {
            "batch_size": 32,
            "branch_hidden_size": 32,
            "combined_hidden_size": 64,
            "num_epochs": 100,
            "learning_rate": 0.001, 
        },
        "fetch_params": {
            "game_id": [
                "0042300172", "0042300173", #"0042300174", "0022300001", 
                #"0022300002", "0022300003", "0022300004", "0022300005", 
                #"0022300006", "0022300007"
            ],  
            "timeout": 60,
            "dataset_index": 0
        },
        "preprocess_params": {
            "preprocess_func": preprocess_general_dataset_fpwl,
            "min_column": "min",
            "columns_to_minute_average": [
                "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", 
                "oreb", "dreb", "reb", "ast", "stl", "blk", "to", "pf", "pts",

                "poss",

                "points", "contestedShots", "contestedShots2pt", "contestedShots3pt", 
                "deflections", "chargesDrawn", "screenAssists", "screenAssistPoints", 
                "looseBallsRecoveredOffensive", "looseBallsRecoveredDefensive", "looseBallsRecoveredTotal", 
                "offensiveBoxOuts", "defensiveBoxOuts", "boxOutPlayerTeamRebounds", 
                "boxOutPlayerRebounds", "boxOuts",

                "pts_off_tov", "pts_2nd_chance", "pts_fb", "pts_paint",
                "opp_pts_off_tov", "opp_pts_2nd_chance", "opp_pts_fb", "opp_pts_paint",
                "blka",

                "spd", "dist", "orbc", "drbc", "rbc", "tchs", "sast", "ftast", 
                "pass", "ast", "cfgm", "cfga",  "ufgm", "ufga", "dfgm", "dfga", 

                "partialPossessions", "switchesOn", "playerPoints",
                "defensiveRebounds", "matchupAssists", "matchupTurnovers",
                "steals", "blocks", "matchupFieldGoalsMade", "matchupFieldGoalsAttempted",
                "matchupFieldGoalPercentage", "matchupThreePointersMade", "matchupThreePointersAttempted",      
            ]
        },
        "merge_config": {
            "custom_merge_keys": ["standard_player_id", "standard_team_id", "standard_game_id"]
        },
        "context_id_features": [
            'standard_player_id',
            'standard_team_id', 'standard_team_abb', 'standard_team_city', 'standard_player_name',
            'standard_player_position', 'standard_game_id', 'standard_game_type',

            # Summary V2 categorical columns
            "standard_game_date", "standard_game_time", "attendance", # from gameinfo
            "ref_1_name", "ref_2_name", "ref_3_name", "ref_1_id", "ref_2_id", "ref_3_id", # from officials
            "team_abbreviation", "team_city_name", "team_nickname",  # from linescore
            "inactive_context_ids", "num_inactives", # inactive players + dynamic 
            "standard_last_game_id", "last_game_home_team_id", "last_game_home_team_city",
            "last_game_home_team_name", "last_game_home_team_abb",
            "last_game_visitor_team_id", "last_game_visitor_team_city", "last_game_visitor_team_name",
            "last_game_vistior_team_abb", # last meeting

            "standard_game_date_ordinal", "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_ordinal", "standard_game_date_month_num", "standard_game_date_dayofweek_num", 
            "standard_game_date_dayofyear", "standard_game_date_day", "standard_game_date_is_weekend"
            "standard_last_game_date_ordinal", "standard_last_game_date_month_num", "standard_last_game_date_dayofweek_num", 
            "standard_last_game_date_dayofyear", "standard_last_game_date_day", "standard_last_game_date_is_weekend"
        ],
        # --- Dynamic Profile Updates ---
        "profile_section": "boxscore_traditional_v2.player_stats",
        "save_model_path": "saved_models_fpwl/players/boxscore_traditional_v2_player_stats_model.pt",
        "profile_save_json": "saved_profiles_fpwl/players_json/boxscore_traditional_v2_player_stats.json",
        "profile_save_parquet": "saved_profiles_fpwl/players_parquet/boxscore_traditional_v2_player_stats.parquet",
        "profile_tracking": True
    },


}


# To fetch and train = python general_model.py
# To load from parquet and train = python general_model.py --load_from_parquet  
# To fetch and save only, no training = python general_model.py --fetch_only  # CHECK SAVE = TRUE BEFORE RUN - DELETE COMMENTED OUT PART
# To fetch fresh data but skip training = python general_model.py --skip_training

# Single season
#python temp.py --load_from_parquet --seasons 2024-25

# Multiple seasons
#python temp.py --load_from_parquet --seasons 2022-23,2023-24,2024-25

# Skip training
#python temp.py --load_from_parquet --seasons 2023-24 --skip_training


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