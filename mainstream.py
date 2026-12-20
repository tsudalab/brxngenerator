# main.py

import argparse
import time
import os
import torch
import numpy as np
import random
import logging
from tqdm import tqdm
import sys

# Configuration and optimization utilities
from brxngenerator.utils import core as config
from brxngenerator.core import binary_vae_utils

# Reaction trees, fragment vocabularies and the VAE
# Run from the repository root so the package is importable.
from brxngenerator.chemistry.reactions.reaction import ReactionTree, extract_starting_reactants, StartingReactants, Templates, extract_templates
from brxngenerator.chemistry.fragments.fragment import FragmentVocab, FragmentTree
from brxngenerator.core.vae import bFTRXNVAE
from brxngenerator.chemistry.reactions.reaction_utils import read_multistep_rxns


def seed_all(seed):
    """Sets the random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def load_routes(filename, subset=None):
    routes, _ = read_multistep_rxns(filename)
    rxn_trees = [ReactionTree(route) for route in routes]
    if subset is not None and len(rxn_trees) > subset:
        rxn_trees = rxn_trees[:subset]
        logging.info(f"Using subset of {subset} reactions")
    reactants = extract_starting_reactants(rxn_trees)
    templates, n_reacts = extract_templates(rxn_trees)
    reactantDic = StartingReactants(reactants)
    templateDic = Templates(templates, n_reacts)

    logging.info("Building fragment trees...")
    fgm_trees, valid_rxn_trees = [], []
    for tree in tqdm(rxn_trees, desc="Fragmenting molecules"):
        try:
            fgm_trees.append(FragmentTree(tree.molecule_nodes[0].smiles))
            valid_rxn_trees.append(tree)
        except Exception:
            continue
    
    data_pairs = list(zip(fgm_trees, valid_rxn_trees))
    cset = {node.smiles for fgm_tree in fgm_trees for node in fgm_tree.nodes}
    fragmentDic = FragmentVocab(sorted(cset))
    logging.info(f"Dictionaries created. Reactants: {reactantDic.size()}, Templates: {templateDic.size()}, Fragments: {fragmentDic.size()}")

    return fragmentDic, reactantDic, templateDic, data_pairs


def main(seed_to_run, subset=None, iterations=None, weights=None, fm_epochs=None, fm_patience=None):
    """Main execution function."""
    # --- 0. Setup ---
    config.RANDOM_SEED = seed_to_run
    seed_all(config.RANDOM_SEED)
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # --- 1. Load Data and Pre-trained B-VAE Model ---
    logging.info("Loading data and pre-trained models...")
    fragmentDic, reactantDic, templateDic, data_pairs = load_routes(config.DATA_FILENAME, subset)
    model = bFTRXNVAE(fragmentDic, reactantDic, templateDic, config.HIDDEN_SIZE, config.LATENT_SIZE, config.DEPTH, config.DEVICE).to(config.DEVICE)
    weights_path = weights or config.WEIGHTS_SAVE_PATH
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weight file not found at {weights_path}")
    checkpoint = torch.load(weights_path, map_location=config.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint)
    model.eval()
    logging.info("Finished loading B-VAE model.")

    # --- 2. Prepare Initial Dataset for Surrogate Model ---
    logp_paths = {
        'logP': config.LOGP_VALUES_PATH,
        'SA': config.SA_SCORES_PATH,
        'cycle': config.CYCLE_SCORES_PATH
    }
    X_train, y_train, X_test, y_test = binary_vae_utils.prepare_dataset(
        model=model, data_pairs=data_pairs, latent_size=config.LATENT_SIZE, metric=config.METRIC, logp_paths=logp_paths
    )
    X_train, y_train = torch.Tensor(X_train), torch.Tensor(y_train)
    X_test, y_test = torch.Tensor(X_test), torch.Tensor(y_test)
    
    # --- 3. Initialize Components based on Configuration ---
    logging.info("Initializing components for optimization...")
    # Use actual feature size from X_train
    n_features = X_train.shape[1]
    print(f"[FM Surrogate] Using n_binary={n_features} (adapted from X_train shape)")
    fm_surrogate = binary_vae_utils.FactorizationMachineSurrogate(
        n_binary=n_features, k_factors=config.FACTOR_NUM, lr=config.LR,
        decay_weight=config.DECAY_WEIGHT, batch_size=config.BATCH_SIZE, max_epoch=fm_epochs or config.MAX_EPOCH,
        patience=fm_patience if fm_patience is not None else config.PATIENCE, param_init=config.PARAM_INIT,
        cache_dir=config.CACHE_DIR,
        prop=config.PROP, client=config.CLIENT, random_seed=config.RANDOM_SEED, device=config.DEVICE
    )
    # Default local solver: Ising-machine style simulated annealing (no licence needed).
    if (config.CLIENT or "ising").lower() == "gurobi":
        qubo_solver = binary_vae_utils.GurobiQuboSolver(options=config.GUROBI_OPTIONS)
    else:
        qubo_solver = binary_vae_utils.IsingMachineSolver(seed=config.RANDOM_SEED, device=config.DEVICE)
    optimizer = binary_vae_utils.MoleculeOptimizer(
        bvae_model=model, surrogate_model=fm_surrogate, qubo_solver=qubo_solver,
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        optimize_num=iterations or config.OPTIMIZE_NUM, metric=config.METRIC, random_seed=config.RANDOM_SEED,
        results_dir=config.RESULTS_DIR, logp_paths=logp_paths, device=config.DEVICE
    )

    # --- 4. Start Optimization ---
    logging.info("Starting optimization process...")
    start_time = time.time()
    optimizer.optimize()
    end_time = time.time()
    
    logging.info(f"Total Running Time: {end_time - start_time:.2f} seconds")
    print(f"\nOptimization finished. Total time: {end_time - start_time:.2f} seconds")

# Command-line entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Molecule Optimization with a specific random seed.")
    parser.add_argument('--seed', type=int, required=True, help='The random seed to use for the experiment.')
    parser.add_argument('--subset', type=int, default=None, help='Limit dataset size for a quick local run.')
    parser.add_argument('--iterations', type=int, default=None, help='Number of optimization iterations (default: config.OPTIMIZE_NUM).')
    parser.add_argument('--weights', type=str, default=None, help='Path to B-VAE weights (default: config.WEIGHTS_SAVE_PATH).')
    parser.add_argument('--fm-epochs', type=int, default=None, help='Max epochs for the FM surrogate (default: config.MAX_EPOCH).')
    parser.add_argument('--fm-patience', type=int, default=None, help='Patience for the FM surrogate (default: config.PATIENCE).')

    args = parser.parse_args()

    print("="*60)
    print(f"--- Starting experiment with RANDOM_SEED = {args.seed} ---")
    print("="*60)
    main(seed_to_run=args.seed, subset=args.subset, iterations=args.iterations, weights=args.weights,
         fm_epochs=args.fm_epochs, fm_patience=args.fm_patience)
    print(f"\nExperiment with seed {args.seed} finished.")