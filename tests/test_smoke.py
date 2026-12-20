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

    from brxngenerator.core.binary_vae_utils import TorchFM
    fm = TorchFM(n, 3)
    bits = torch.tensor([[int(b) for b in format(s, f"0{n}b")] for s in range(1 << n)], dtype=torch.float32)
    brute = (fm(bits) - fm.lin.bias).max().item()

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


def test_all_qubo_forms_match_fm():
    from brxngenerator.core.binary_vae_utils import TorchFM, _build_qubo_matrix, _build_qubo_tensor
    torch.manual_seed(0)
    fm = TorchFM(3, 2)
    x = torch.cartesian_prod(*([torch.arange(2.)] * 3))
    padded, offset = fm.to_qubo()
    for q in (_build_qubo_tensor(fm), torch.tensor(_build_qubo_matrix(fm)),
              torch.tensor(padded[:-1, :-1])):
        torch.testing.assert_close((x @ q * x).sum(1) + offset.item(), fm(x).flatten())


@pytest.mark.parametrize("ecc", ["none", "repetition"])
def test_latent_pairs_and_reconstruction_gradients(ecc):
    from brxngenerator.core.vae import bFTRXNVAE
    from brxngenerator.chemistry.utils.evaluate import Evaluator
    from brxngenerator.utils.core import get_device
    torch.manual_seed(0)
    f, r, t, pairs = _tiny_dataset()
    device = get_device()
    model = bFTRXNVAE(f, r, t, 16, 12, 2, device, ecc_type=ecc).to(device)
    out = model(pairs[:4], 0.)
    sum(out[1:5]).backward()
    for head in (model.FT_mean, model.RXN_mean):
        assert head.weight.grad.abs().sum().item() > 0
    evaluator = Evaluator(12, model, ecc)
    for method in ("gumbel", "bernoulli"):
        sample = evaluator.generate_discrete_latent(12, method)
        assert sample.shape == (1, 12)
        bits = sample.reshape(6, 2)
        assert (bits.sum(1) == 1).all()
        if ecc == "repetition":
            groups = bits[:, 1].reshape(2, 3)
            assert (groups == groups[:, :1]).all()


def test_novelty_and_duplicates():
    from brxngenerator.chemistry.utils.evaluate import Evaluator
    evaluator = Evaluator(4, nn.Linear(1, 1))
    products = iter(["CCO", "OCC", "CC"])
    evaluator.decode_from_prior = lambda *a, **kw: (next(products), "")
    metrics = evaluator._compute_molecule_metrics(3, ["C(C)O"])
    assert metrics["uniqueness"] == pytest.approx(2/3)
    assert metrics["novelty"] == 0.5


def test_real_calibration_labels():
    from brxngenerator.metrics.latent.latent_metrics import LatentMetrics
    model = nn.Identity()
    model.encode_posteriors = lambda batch: torch.tensor([[.9, .1]])
    compute = LatentMetrics().compute_calibration_metrics
    assert compute(model, [])["ece"] is None
    assert compute(model, [], ground_truth=torch.tensor([0, 1]))["ece"] == pytest.approx(.9)


def test_elements_and_legacy_projection():
    from brxngenerator.models.networks.mpn import MPN, atom_features, ELEM_LIST
    from rdkit import Chem
    layer = MPN(8, 2)
    sd = layer.state_dict()
    for key in ("W_i.weight", "W_o.weight"):
        sd[key] = sd[key][:, :-1].clone()
    layer.load_state_dict(sd)
    for symbol in ("S", "F"):
        feat = atom_features(Chem.MolFromSmiles(symbol).GetAtomWithIdx(0))
        idx = ELEM_LIST.index(symbol)
        assert feat[idx] == 1 and feat[ELEM_LIST.index("unknown")] == 0
        for key in ("W_i.weight", "W_o.weight"):
            torch.testing.assert_close(layer.state_dict()[key][:, idx], sd[key][:, ELEM_LIST.index("unknown") - 1])


def test_fm_score_direction(tmp_path):
    from brxngenerator.core.binary_vae_utils import prepare_dataset, MoleculeOptimizer
    _, _, _, pairs = _tiny_dataset()
    model = nn.Identity()
    model.encode = lambda batch: torch.ones(1, 4)
    x, y, xt, yt = prepare_dataset(model, pairs, 4, "qed", {})
    assert (y > 0).all() and (yt > 0).all()
    opt = MoleculeOptimizer(model, None, None, *map(torch.Tensor, (x, y, xt, yt)),
                            1, "qed", 1, tmp_path, {}, "cpu")
    opt.decode_many_times = lambda bits: [("CCO", "route")]
    opt._update(x[:1])
    assert opt.y_train[-1].item() > 0
    assert float((tmp_path / "1_qed.txt").read_text().split()[-1]) == pytest.approx(opt.y_train[-1].item())


def test_fm_training_cache(tmp_path):
    from brxngenerator.core.binary_vae_utils import FactorizationMachineSurrogate
    torch.manual_seed(1)
    fm = FactorizationMachineSurrogate(3, 2, .01, 0, 3, 5, 2, .1,
                                       tmp_path, "QED", "ising", 1, "cpu")
    x = torch.cartesian_prod(*([torch.arange(2.)] * 3))
    y = x.mean(1, keepdim=True)
    fm.train(x[:5], y[:5], x[5:], y[5:])
    saved = torch.load(next(tmp_path.iterdir()), map_location="cpu", weights_only=True)
    for key, value in fm.model.state_dict().items():
        torch.testing.assert_close(value, saved[key])


def test_shuffled_graph_batches_are_not_retained():
    from brxngenerator.models.networks.mpn import MPN
    model = MPN(8, 2)
    model._cached_graph(["C", "CC"])
    assert not model._graph_cache
    first = model._cached_graph(["CC"])
    assert model._cached_graph(["CC"]) is first


def test_packed_fm_matches_autograd_and_adam():
    from brxngenerator.core.binary_vae_utils import TorchFM
    from brxngenerator.core.binary_fm import BinaryAdam, binary_gradient
    torch.manual_seed(42)
    model = TorchFM(5, 3)
    packed = BinaryAdam(model, .001, .01)
    adam = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    for size in (12, 7, 1, 9):
        x = torch.randint(0, 2, (size, 5)).float()
        y = torch.rand(size, 1)
        adam.zero_grad()
        torch.testing.assert_close(packed.predict(x), model(x))
        (model(x)-y).square().mean().backward()
        expected = torch.cat([p.grad.flatten() for p in model.parameters()])
        torch.testing.assert_close(binary_gradient(x, y, *packed.views), expected, atol=2e-5, rtol=1e-5)
        adam.step()
        packed.update(x, y)
        for key, val in model.state_dict().items():
            torch.testing.assert_close(packed.state_dict()[key], val)
