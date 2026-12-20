"""One-step, template-constrained QED search with a binary VAE and local Ising solver."""

from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED

from ..models.decoders.parallel_decode import FragmentSampler, _product
from .binary_vae_utils import IsingMachineSolver


def estimate(properties):
    """QED desirabilities applied to predicted descriptors, before decoding."""
    weights = np.array(QED.WEIGHT_MEAN)
    logs = []
    for x, key in zip(properties.T, QED.WEIGHT_MEAN._fields):
        p = QED.adsParameters[key]
        x = np.maximum(x, 0) if key != "ALOGP" else x
        left = 1 + np.exp(-(x - p.C + p.D / 2) / p.E)
        right = 1 + np.exp(-(x - p.C - p.D / 2) / p.F)
        logs.append(np.log((p.A + p.B / left * (1 - 1 / right)) / p.DMAX))
    return np.exp(weights @ np.array(logs) / weights.sum())


def library(model, routes, allowed=None):
    """Index legal decoder labels by their role. Estimate descriptor changes on examples."""
    vocab = model.reactant_vocab.reactant_list[:-1]
    mols = [Chem.MolFromSmiles(s) for s in vocab]
    descriptors = np.array([QED.properties(m) for m in mols])
    counts = Counter()
    examples = {}
    for route in routes:
        for product, raw, template in route:
            if raw.count(".") == 1 and template.split(">>")[1].count(".") == 1:
                counts[template] += 1
                examples.setdefault(template, {})[(product, raw)] = None

    @lru_cache(None)
    def features(s):
        return np.array(QED.properties(Chem.MolFromSmiles(s)))

    @lru_cache(None)
    def matches(smarts):
        query = Chem.MolFromSmarts(smarts)
        return np.array(
            [
                i
                for i, m in enumerate(mols)
                if (allowed is None or vocab[i] in allowed)
                and 60 < descriptors[i, 0] < 390
                and m.HasSubstructMatch(query)
            ],
            dtype=int,
        )

    groups = []
    for template, count in counts.most_common(60):
        if len(examples[template]) < 8:
            continue
        a, b = map(matches, template.split(">>")[1].split("."))
        if len(a) * len(b) < 2000:
            continue
        changes = []
        for product, raw in list(examples[template])[:24]:
            x, y = raw.split(".")
            changes.append(features(product) - features(x) - features(y))
        delta = np.median(changes, axis=0)
        groups.append((model.template_vocab.get_index(template), a, b, delta))
    if not groups:
        raise ValueError("No supported two-reactant templates in data")
    return descriptors, groups


def propose(index, rng, size):
    descriptors, groups = index
    rows = []
    for (tid, a, b, delta), n in zip(
        groups, rng.multinomial(size, np.full(len(groups), 1 / len(groups)))
    ):
        x, y = rng.choice(a, n), rng.choice(b, n)
        pred = estimate(descriptors[x] + descriptors[y] + delta)
        rows.extend(zip(pred, [tid] * n, x, y))
    return sorted(rows, reverse=True)


@torch.inference_mode()
def log_prior(decoder, memory, z, candidates):
    """Teacher-forced log likelihood of root template and both leaves."""
    n = len(candidates)
    t, a, b = torch.tensor([row[1:] for row in candidates], dtype=torch.long).T
    z = z.expand(n, -1)
    product = decoder.W_root(z).relu()

    def context(h):
        return (h @ memory.T).softmax(1) @ memory

    def logp(logits, ids):
        return logits.log_softmax(1)[torch.arange(n), ids]

    inp = torch.cat((z, context(product)), 1)
    h = decoder.gru_template(inp[None], product[None])[1][0]
    ctx = context(h)
    score = logp(decoder.W_template(torch.cat((z, ctx, h), 1)), t)
    embed = decoder.template_embedding(t)
    for label in (a, b):
        inp = torch.cat((z, ctx, embed, product), 1)
        h = decoder.gru(inp[None], h[None])[1][0]
        ctx = context(h)
        out = decoder.W_reactant_out(torch.cat((z, ctx, h), 1)).relu()
        score += logp(decoder.W_label(out), label)
        embed = decoder.molecule_embedding(label)
    return score.numpy()


def select(pool, prior, seed, limit=6):
    """Choose a diverse batch under a quadratic cardinality penalty."""
    ids = np.array([r[1:] for r in pool])
    value = np.array([r[0] for r in pool]) + 0.00045 * (prior - prior.mean())
    shared = ids[:, None, :] == ids[None, :, :]
    cost = shared @ np.array([0.002, 0.012, 0.012])
    np.fill_diagonal(cost, 0)
    k = min(limit, len(pool))
    penalty = 0.08
    q = -0.5 * cost - penalty
    q[np.diag_indices(len(pool))] += value - value.mean() + 2 * k * penalty
    chosen, _ = IsingMachineSolver(seed=seed, t_init=0.08, t_final=0.0001).solve_matrix(
        torch.tensor(q)
    )
    order = np.argsort(-(chosen[0] * 2 + value))
    return [pool[i] for i in order[:k]]


@torch.inference_mode()
def search(model, fm, index, seed, rounds, budget=5000, mode="guided"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if mode == "guided":
        bits = IsingMachineSolver(seed=seed).solve(fm)[0][0]
        latent = (
            torch.nn.functional.one_hot(torch.tensor(bits).long(), 2)
            .float()
            .view(1, -1)
        )
        sampler = FragmentSampler(model, latent)
    used = set()
    control_rng = np.random.default_rng(seed + 10000)
    for step in range(rounds):
        pool = []
        proposals = propose(index, rng, budget)
        if mode == "random":
            control_rng.shuffle(proposals)
        for candidate in proposals:
            if candidate[1:] not in used:
                used.add(candidate[1:])
                pool.append(candidate)
            if len(pool) == 32:
                break
        if not pool:
            raise ValueError("Candidate library exhausted")
        if mode == "guided":
            z = (
                torch.nn.functional.one_hot(torch.randint(2, (model.binary_size,)), 2)
                .float()
                .view(1, -1)
            )
            prior = log_prior(model.rxn_decoder, sampler.draw(1)[0], z, pool)
            batch = select(pool, prior, seed + step)
        else:
            batch = pool[:6]
        for pred, t, a, b in batch:
            template = model.template_vocab.get_template(t)
            pair = tuple(model.reactant_vocab.get_reactant(i) for i in (a, b))
            raw = _product(template, pair)
            mol = Chem.MolFromSmiles(raw) if raw else None
            smi = Chem.MolToSmiles(mol) if mol else ""
            yield (
                step + 1,
                pred,
                smi,
                QED.qed(mol) if mol else None,
                "*".join((smi, ".".join(pair), template)),
            )
