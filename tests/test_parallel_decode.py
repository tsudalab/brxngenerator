"""Check the CPU batching path against scalar decoding under fixed choices."""
import torch
import pytest
from types import SimpleNamespace
from brxngenerator.models.decoders import parallel_decode as fast
from brxngenerator.chemistry.fragments.fragment import FragmentVocab
from brxngenerator.chemistry.reactions.reaction import StartingReactants, Templates
from brxngenerator.core.vae import bFTRXNVAE


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr("brxngenerator.utils.core.get_device", lambda: torch.device("cpu"))
    torch.manual_seed(42)
    vocab = FragmentVocab(["C", "CC", "CO", "CN", "CCC", "O"])
    inputs = StartingReactants(["C", "CC"])
    templates = Templates(["[C:1]>>[C:1]"], [1])
    return bFTRXNVAE(vocab, inputs, templates, 8, 8, 2, torch.device("cpu")).eval()


@torch.inference_mode()
def test_fragment_replay(model, monkeypatch):
    decoder = model.fragment_decoder
    z = torch.rand(1, 8)
    # Force one successful extension, backtrack and finish.
    decoder.W_o.weight.zero_()
    decoder.W_o.bias.zero_()
    decoder.W_o.bias[1] = 1
    decoder.U_s.weight.zero_()
    decoder.U_s.bias.zero_()
    draws = iter([0., 1., 1.])
    monkeypatch.setattr(torch, "bernoulli", lambda prob: torch.tensor(next(draws)))
    monkeypatch.setattr(torch, "multinomial", lambda p, k: torch.tensor([[1, 2, 3, 4, 5]]).expand(p.size(0), -1))
    tree = decoder.decode(z)
    assert len(tree.nodes) == 2
    reference = model.fragment_encoder([tree])[0][0]
    draws = iter([.9, .1, .1])
    monkeypatch.setattr(torch, "rand", lambda n: torch.full((n,), next(draws)))
    sampler = fast.FragmentSampler(model, z)
    for encoded in sampler.draw(4):
        torch.testing.assert_close(encoded, reference)


@torch.inference_mode()
def test_reaction_replay(model, monkeypatch):
    d = model.rxn_decoder
    z = torch.rand(2, 8)
    memory = [torch.rand(2, 8), torch.rand(5, 8)]
    expected = []
    for i in range(2):
        # First choose a template, then draw sibling and expansion labels
        # independently. Label 2 expands one additional level.
        draws = iter([0, 0, 2, 0, i])
        monkeypatch.setattr(torch, "multinomial", lambda p, k: torch.tensor([next(draws)]))
        expected.append(d.decode(z[i:i+1], memory[i][None]))
    choices = iter([[[0], [0]], [[0, 2], [0, 2]], [[0, 0], [0, 1]]])
    monkeypatch.setattr(fast, "_sample", lambda *args: torch.tensor(next(choices)))
    assert fast.decode_reactions(d, z, memory) == expected
    assert [v[0] for v in expected] == ["C", "CC"]


def test_budget_and_order(monkeypatch):
    calls = []
    def batch(d, z, enc):
        calls.append(len(z))
        return [(str(len(calls)), "route")] * len(z)
    monkeypatch.setattr(fast, "decode_reactions", batch)
    monkeypatch.setattr(fast, "FragmentSampler", lambda *args: SimpleNamespace(draw=lambda n: None))
    model = SimpleNamespace(binary_size=4, rxn_decoder=None)
    bits = torch.zeros(4, dtype=torch.long)
    out = fast.decode_candidates(model, bits, attempts=7, batch_size=4)
    assert calls == [4, 3]
    assert [s for s, _ in out] == ["1"] * 4 + ["2"] * 2


def test_categorical_draws_are_independent():
    torch.manual_seed(7)
    logits = torch.tensor([0.0, 1.0]).expand(16000, -1)
    choices = fast._sample(logits, 2).float()
    expected = torch.sigmoid(torch.tensor(1.0)).item()
    assert choices.mean().item() == pytest.approx(expected, abs=.015)
    assert choices.prod(dim=1).mean().item() == pytest.approx(expected**2, abs=.015)


@pytest.mark.parametrize("center,neighbor", [("CC", "CC"), ("C", "O"), ("c1ccccc1", "CO")])
def test_first_assembly_preserves_feasibility(center, neighbor):
    from brxngenerator.chemistry.fragments.fragment import FragmentNode
    from brxngenerator.chemistry.utils.chemutils import enum_assemble
    x, y = FragmentNode(center), FragmentNode(neighbor)
    x.nid, y.nid = 1, 2
    x.is_leaf, y.is_leaf = False, True
    full = enum_assemble(x, [y])
    first = enum_assemble(x, [y], first_only=True)
    assert [row[0] for row in first] == [row[0] for row in full[:1]]
