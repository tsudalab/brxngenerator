# core.py - Consolidated core utilities: config and device management

import torch
import os

# === DEVICE UTILITIES ===

# Cache the device to avoid repeated detection
_cached_device = None

def safe_to_device(tensor_or_model, device):
    """
    Safely move tensor or model to device, handling MPS-specific issues
    """
    if device.type == 'mps':
        # For MPS, ensure proper tensor types
        if hasattr(tensor_or_model, 'to'):
            # For models and tensors
            result = tensor_or_model.to(device)
            # Force synchronization for MPS
            if torch.is_tensor(result):
                torch.mps.synchronize()
            return result
        else:
            return tensor_or_model
    else:
        # For CUDA and CPU, use standard .to()
        if hasattr(tensor_or_model, 'to'):
            return tensor_or_model.to(device)
        else:
            return tensor_or_model

def get_compatible_device():
    """Select device: BRXN_DEVICE env override > cuda > MPS > cpu."""
    global _cached_device
    if _cached_device is not None:
        return _cached_device

    override = os.environ.get("BRXN_DEVICE", "").strip().lower()
    if override:
        if override not in ("cpu", "mps", "cuda"):
            raise ValueError(f"BRXN_DEVICE must be one of cpu|mps|cuda, got {override!r}")
        _cached_device = torch.device("cuda:0" if override == "cuda" else override)
        return _cached_device

    if torch.cuda.is_available():
        _cached_device = torch.device("cuda:0")
    elif torch.backends.mps.is_available() and os.environ.get("DISABLE_MPS", "0") != "1":
        print("🚀 MPS detected! Using Apple Silicon acceleration.")
        print("💡 Note: set BRXN_DEVICE=cpu (or DISABLE_MPS=1) to force CPU")
        _cached_device = torch.device("mps")
    else:
        _cached_device = torch.device("cpu")

    return _cached_device

# === CONFIGURATION ===

# --- General Settings ---
RANDOM_SEED = 42

def get_device():
    """Get the active device: BRXN_DEVICE override > cuda > MPS > CPU."""
    return get_compatible_device()

DEVICE = get_device()

# --- Directory and Path Settings ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "Results")
DATA_DIR = os.path.join(BASE_DIR, "data")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")

DATA_FILENAME = os.path.join(DATA_DIR, "data.txt")
LOGP_VALUES_PATH = os.path.join(DATA_DIR, "logP_values.txt")
SA_SCORES_PATH = os.path.join(DATA_DIR, "SA_scores.txt")
CYCLE_SCORES_PATH = os.path.join(DATA_DIR, "cycle_scores.txt")

# --- B-VAE Model Architecture ---
# Defaults match the checkpoint that ships with the repository (parameter set 0).
HIDDEN_SIZE = 100
LATENT_SIZE = 100
DEPTH = 2
WEIGHTS_SAVE_PATH = os.path.join(WEIGHTS_DIR, "hidden_size_100_latent_size_100_depth_2_beta_1.0_lr_0.001/bvae_best_model_with.pt")

# --- Factorization Machine Surrogate Model ---
FACTOR_NUM = 8      # 'k' for Factorization Machine
PARAM_INIT = 0.03
PROP = "QED"        # Property being optimized, used for model naming

# --- Training & Optimization Settings ---
METRIC = "qed"          # "qed" or "logp"
MAX_EPOCH = 10000
BATCH_SIZE = 3000
LR = 0.001
DECAY_WEIGHT = 0.01
PATIENCE = 300
OPTIMIZE_NUM = 100 # Number of optimization iterations

# --- Solver Settings ---
# "ising" -> local Ising-machine solver (simulated annealing, no licence required)
# "gurobi" -> optional, only if gurobipy + a valid licence are installed
CLIENT = "ising"

# Gurobi is optional and never required for local runs.
GUROBI_OPTIONS = {}