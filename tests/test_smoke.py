"""Fast smoke tests for brxngenerator (run with: pytest -q).

All tests run on CPU unless a device override is set; they do not need
Gurobi, network access or the full dataset.
"""
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _tiny_dataset(n_routes=12):
    from brxngenerator.chemistry.reactions.reaction_utils import read_multistep_rxns
    from brxngenerator.chemistry.reactions.reaction import (
        ReactionTree, extract_starting_reactants, StartingReactants, Templates, extract_templates)
    from brxngenerator.chemistry.fragments.fragment import FragmentVocab, FragmentTree

    routes, _ = read_multistep_rxns(str(ROOT / "data" / "data.txt"))
    rxn_trees = [ReactionTree(r) for r in routes[:n_routes]]
    reactants = extract_starting_reactants(rxn_trees)
    templates, n_reacts = extract_templates(rxn_trees)
    reactantDic = StartingReactants(reactants)
    templateDic = Templates(templates, n_reacts)
    fgm, pairs = [], []
    for t in rxn_trees:
        try:
            f = FragmentTree(t.molecule_nodes[0].smiles)
        except Exception:
            continue
        fgm.append(f)
        pairs.append((f, t))
    cset = sorted({n.smiles for f in fgm for n in f.nodes})
    fragmentDic = FragmentVocab(cset)
    return fragmentDic, reactantDic, templateDic, pairs


def test_import_and_device():
    import brxngenerator
    from brxngenerator.utils.core import get_device

    dev = get_device()
    assert dev.type in ("cpu", "mps", "cuda")
    assert hasattr(brxngenerator, "bFTRXNVAE")
    assert hasattr(brxngenerator, "Evaluator")


def test_device_override(monkeypatch):
    import brxngenerator.utils.core as core
    monkeypatch.setattr(core, "_cached_device", None)
    monkeypatch.setenv("BRXN_DEVICE", "cpu")
    assert core.get_device().type == "cpu"


def test_ising_solver_matches_bruteforce():
    from brxngenerator.core.binary_vae_utils import IsingMachineSolver

    torch.manual_seed(0)
    n = 8

    class DummyFM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(n, 1, bias=False)
            self.factor_matrix = nn.Parameter(torch.randn(n, 3))

    fm = DummyFM()
    Q = (fm.factor_matrix.detach() @ fm.factor_matrix.detach().T).clone()
    Q.fill_diagonal_(0)
    Q += torch.diag(fm.lin.weight.detach().view(-1))

    bits = torch.tensor([[int(b) for b in format(s, f"0{n}b")] for s in range(1 << n)], dtype=torch.float32)
    brute = ((bits @ Q) * bits).sum(dim=1).max().item()

    solver = IsingMachineSolver(seed=0, device=torch.device("cpu"))
    sol, energies = solver.solve(fm)
    assert sol.shape == (1, n)
    assert abs(float(energies.max()) - brute) < 1e-3


def test_vae_forward_backward():
    from brxngenerator.core.vae import bFTRXNVAE
    from brxngenerator.utils.core import get_device

    device = get_device()
    fragmentDic, reactantDic, templateDic, pairs = _tiny_dataset()
    batch = pairs[:4]
    torch.manual_seed(0)
    model = bFTRXNVAE(fragmentDic, reactantDic, templateDic, 16, 16, 2, device).to(device)
    out = model(batch, 0.0, temp=0.8)
    assert len(out) == 11
    assert all(torch.isfinite(v).all() for v in out if torch.is_tensor(v))
    out[0].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    enc = model.encode(batch)
    assert enc.shape == (4, 16)
    assert set(enc.unique().tolist()).issubset({0.0, 1.0})
    post = model.encode_posteriors(batch)
    assert post.shape == (4, 16)
    assert float(post.min()) >= 0.0 and float(post.max()) <= 1.0


def test_vocab_order_is_deterministic():
    from brxngenerator.chemistry.fragments.fragment import FragmentVocab

    a = FragmentVocab(sorted({"CCO", "CCN", "c1ccccc1"}))
    b = FragmentVocab(sorted({"c1ccccc1", "CCN", "CCO"}))
    assert [a.get_smiles(i) for i in range(a.size())] == [b.get_smiles(i) for i in range(b.size())]


def test_tracked_checkpoint_loads_strict():
    ckpt = ROOT / "weights" / "hidden_size_100_latent_size_100_depth_2_beta_1.0_lr_0.001" / "bvae_best_model_with.pt"
    if not ckpt.exists():
        pytest.skip("tracked checkpoint not present")
    from brxngenerator.core.vae import bFTRXNVAE

    class V:
        def __init__(self, n):
            self.n = n

        def size(self):
            return self.n

    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = bFTRXNVAE(
        V(sd["fragment_embedding.weight"].shape[0]),
        V(sd["reactant_embedding.weight"].shape[0]),
        V(sd["template_embedding.weight"].shape[0]),
        100, 100, 2, torch.device("cpu"),
    )
    model.load_state_dict(sd, strict=True)
