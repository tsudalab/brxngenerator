import itertools

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import QED

from brxngenerator.core.binary_vae_utils import IsingMachineSolver
from brxngenerator.core.guided_search import estimate, propose, select


def test_matrix_objective_against_exhaustive_search():
    q = torch.tensor([[1.0, -2.0, -1.0], [0.0, 1.0, 3.0], [0.0, 2.0, -1.0]])
    x, e = IsingMachineSolver(n_steps=100, seed=7).solve_matrix(q)
    states = torch.tensor(list(itertools.product([0.0, 1.0], repeat=3)))
    expected = ((states @ q) * states).sum(1).max()
    assert e.item() == pytest.approx(expected.item())
    assert (x @ q.numpy() @ x.T).item() == pytest.approx(e.item())
    with pytest.raises(ValueError):
        IsingMachineSolver().solve_matrix(torch.zeros(2, 3))


def test_estimate_agrees_with_rdkit_on_exact_descriptors():
    molecules = [Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1", "OCCO", "CNCCO"]]
    props = np.array([QED.properties(m) for m in molecules])
    np.testing.assert_allclose(
        estimate(props), [QED.qed(m) for m in molecules], atol=1e-10
    )


def test_proposal_budget_and_batch_selection():
    index = (np.ones((10, 8)), [(1, np.arange(4), np.arange(4, 10), np.zeros(8))])
    proposals = propose(index, np.random.default_rng(17), 100)
    assert len(proposals) == 100
    pool = list(dict.fromkeys(proposals))
    choice = select(pool, np.zeros(len(pool)), 1)
    assert len(set(choice)) == 6
    assert set(choice) <= set(pool)
