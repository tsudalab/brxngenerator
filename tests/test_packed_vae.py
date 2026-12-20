import pytest
import torch
from test_smoke import _tiny_dataset
from brxngenerator.core.vae import bFTRXNVAE
from brxngenerator.core.packed_vae import RouteDataset, packed_forward


@pytest.mark.parametrize("ecc", ["none", "repetition"])
@pytest.mark.parametrize("padded", [False, True])
def test_packed_matches_tree_forward_and_backward(monkeypatch, ecc, padded):
    monkeypatch.setattr("brxngenerator.utils.core.get_device", lambda: torch.device("cpu"))
    torch.manual_seed(5)
    f, r, t, pairs = _tiny_dataset(35)
    model = bFTRXNVAE(f, r, t, 16, 12, 2, torch.device("cpu"), ecc_type=ecc)
    dataset = RouteDataset(pairs, model)
    for ids in [[5, 2, 9, 0, 7], [3], [4, 1, 2]]:
        model.zero_grad()
        torch.manual_seed(8)
        reference = model([pairs[i] for i in ids], .25)
        reference[0].backward()
        gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        torch.manual_seed(8)
        actual = packed_forward(model, dataset, dataset.batch(ids, (dataset.capacity(len(pairs))[0], (800, 1600, 100)) if padded else None), .25)
        actual[0].backward()
        for a, b in zip(actual, reference):
            torch.testing.assert_close(torch.as_tensor(a), torch.as_tensor(b), atol=2e-5, rtol=1e-5)
        for name, param in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(param.grad, gradients[name], atol=1e-5, rtol=1e-4, msg=lambda s: name+' '+s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA attention kernel")
def test_attention_shared_memory_gradient():
    from brxngenerator.core.cuda_attention import Attention
    torch.manual_seed(9)
    memory = torch.randn(4, 78, 100, device="cuda", requires_grad=True)
    mask = torch.arange(78, device="cuda") >= 51
    attention = Attention(memory, mask)
    expected, actual = [], []
    queries = []
    for owners in [[0, 0, 1, 3], [3, 2, 3]]:
        ids = torch.tensor(owners, device="cuda")
        q = torch.randn(len(ids), 100, device="cuda", requires_grad=True)
        queries.append(q)
        m = memory[ids]
        scores = (m * q[:, None]).sum(-1).masked_fill(mask, -torch.inf)
        expected.append((m * scores.softmax(1).unsqueeze(-1)).sum(1))
        actual.append(attention(ids, q))
    a, b = torch.cat(actual), torch.cat(expected)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    grad = torch.randn_like(a)
    gradients = [torch.autograd.grad(x, [memory, *queries], grad) for x in (a, b)]
    torch.testing.assert_close(*gradients, atol=1e-4, rtol=1e-4)
