"""Run template-constrained local search with a matching VAE and fitted FM."""

import argparse
import csv
import time
from pathlib import Path

import torch
from rdkit import Chem

from brxngenerator.chemistry.fragments.fragment import FragmentVocab
from brxngenerator.chemistry.reactions.reaction import (
    ReactionTree,
    StartingReactants,
    Templates,
    extract_starting_reactants,
    extract_templates,
)
from brxngenerator.chemistry.reactions.reaction_utils import read_multistep_rxns
from brxngenerator.core.binary_vae_utils import TorchFM
from brxngenerator.core.guided_search import library, search
from brxngenerator.core.vae import bFTRXNVAE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--fm", type=Path, required=True)
    parser.add_argument("--data", default="data/data.txt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--modes", choices=["guided", "proxy", "random"], nargs="+", default=["guided"]
    )
    parser.add_argument(
        "--train-reference",
        type=Path,
        help="Canonical training product SMILES, one per line",
    )
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    torch.set_num_threads(1)
    start = time.perf_counter()
    routes, _ = read_multistep_rxns(args.data)
    trees = [ReactionTree(route) for route in routes]
    vocab = FragmentVocab(
        args.weights.with_name("fragment_vocab.txt").read_text().splitlines()
    )
    model = bFTRXNVAE(
        vocab,
        StartingReactants(extract_starting_reactants(trees)),
        Templates(*extract_templates(trees)),
        100,
        100,
        2,
        "cpu",
    )
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    model.eval()
    state = torch.load(args.fm, map_location="cpu", weights_only=True)
    fm = TorchFM(*state["factor_matrix"].shape)
    fm.load_state_dict(state)
    allowed = None
    if args.train_reference:
        known = set(args.train_reference.read_text().splitlines())
        trees = [
            t
            for t in trees
            if Chem.MolToSmiles(Chem.MolFromSmiles(t.molecule_nodes[0].smiles)) in known
        ]
        routes = [t.route for t in trees]
        allowed = set(extract_starting_reactants(trees))
        print("Reference routes", len(routes), "reactants", len(allowed))
    index = library(model, routes, allowed)
    print("Prepared", len(index[1]), "templates in", time.perf_counter() - start)
    for mode, seed in ((m, s) for m in args.modes for s in args.seeds):
        folder = args.out / mode / str(seed)
        folder.mkdir(parents=True, exist_ok=False)
        seen = {}
        tick = time.perf_counter()
        with (
            (folder / "attempts.csv").open("w") as log,
            (folder / f"{seed}_qed.txt").open("w") as output,
        ):
            w = csv.writer(log)
            w.writerow(["round", "estimated", "smiles", "qed", "route"])
            for row in search(model, fm, index, seed, args.iterations, mode=mode):
                w.writerow(row)
                _, _, s, q, route = row
                if s and s not in seen:
                    seen[s] = q
                    print(s, route, q, file=output)
        print(
            mode,
            seed,
            len(seen),
            sum(seen.values()) / max(1, len(seen)),
            max(seen.values(), default=None),
            time.perf_counter() - tick,
        )


if __name__ == "__main__":
    main()
