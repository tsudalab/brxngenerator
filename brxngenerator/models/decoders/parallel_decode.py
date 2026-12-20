"""Batched CPU inference for repeated draws at a fixed fragment latent."""
from collections import defaultdict
from functools import lru_cache

import torch
from rdkit import Chem
from rdkit.Chem import AllChem, rdChemReactions

from .ftdecoder import can_assemble, have_slots, MAX_DECODING_LEN
from ..networks.nnutils import GRU
from ...chemistry.fragments.fragment import FragmentNode, FragmentTree
from ...chemistry.reactions.reaction_utils import reverse_template


@lru_cache(maxsize=32768)
def _compatible(smiles, neighbors, candidate):
    # can_assemble reads adjacent molecules and uses degree only for leaf flags.
    center = FragmentNode(smiles)
    for name, leaf in neighbors:
        node = FragmentNode(name)
        node.neighbors = [None] if leaf else [None, None]
        center.neighbors.append(node)
    return can_assemble(center, FragmentNode(candidate))


class FragmentSampler:
    """Reuse the deterministic parts of DFS while drawing fresh choices per row."""

    def __init__(self, model, latent):
        self.decoder = d = model.fragment_decoder
        self.encoder = model.fragment_encoder
        self.z = latent
        self.vocab = d.ftvocab
        self.zero = latent.new_zeros(1, 1, d.hidden_size)
        root = d.W_o(d.W(torch.cat((self.zero[:, 0], latent), 1)).relu()).argmax().item()
        # Stack frames hold the node index, remaining slots and incoming messages.
        self.start = (((root, -1),), ((0, tuple(self.vocab.slots[root]), ()),))
        self.states = {}
        self.outputs = {}

    def _message(self, x, neighbors):
        d = self.decoder
        h = torch.stack([m for _, _, m in neighbors], 1) if neighbors else self.zero
        return GRU(x, h, d.W_z, d.W_r, d.U_r, d.W_h)

    def _state(self, state):
        if state in self.states:
            return self.states[state]
        tree, stack = state
        idx, slots, neighbors = stack[-1]
        wid = tree[idx][0]
        d = self.decoder
        x = d.embedding.weight[wid:wid+1]
        total = torch.stack([m for _, _, m in neighbors], 1).sum(1) if neighbors else self.zero[:, 0]
        stop = d.U_s(d.U(torch.cat((x, total, self.z), 1)).relu()).mul(20).sigmoid()
        down = self._message(x, neighbors)
        pred = d.W_o(d.W(torch.cat((down, self.z), 1)).relu()).mul(20).softmax(1)
        if len(stack) == 1:
            back = tree, ()
        else:
            up = self._message(x, neighbors[1:])
            parent, free, msgs = stack[-2]
            back = tree, stack[:-2] + ((parent, free, msgs + ((wid, len(neighbors) <= 1, up),)),)
        result = (1 - stop.item(), pred, down, back, {})
        self.states[state] = result
        return result

    def _child(self, state, down, options, choices):
        tree, stack = state
        idx, free, neighbors = stack[-1]
        wid = tree[idx][0]
        for candidate in choices:
            key = (free, candidate)
            if key not in options:
                left, right = list(free), list(self.vocab.slots[candidate])
                possible = have_slots(left, right)
                name = self.vocab.get_smiles
                child = None
                if possible and _compatible(name(wid), tuple((name(w), leaf) for w, leaf, _ in neighbors), name(candidate)):
                    parent = (idx, tuple(left), neighbors)
                    frame = (len(tree), tuple(right), ((wid, len(neighbors) <= 1, down),))
                    child = tree + ((candidate, idx),), stack[:-1] + (parent, frame)
                options[key] = tuple(left), child
            free, child = options[key]
            if child is not None:
                return child
        return None

    def _encode(self, tree):
        if tree not in self.outputs:
            obj = FragmentTree(smiles=None)
            for i, (wid, parent) in enumerate(tree):
                node = FragmentNode(self.vocab.get_smiles(wid))
                node.wid, node.idx = wid, i
                obj.nodes.append(node)
                if parent >= 0:
                    obj.nodes[parent].neighbors.append(node)
                    node.neighbors.append(obj.nodes[parent])
            self.outputs[tree] = self.encoder([obj])[0][0]
        return self.outputs[tree]

    def draw(self, size):
        groups = {self.start: list(range(size))}
        result = [None] * size
        for step in range(MAX_DECODING_LEN):
            pending = defaultdict(list)
            destinations = {}
            for state, rows in groups.items():
                stop, pred, down, back, options = self._state(state)
                stopping = torch.rand(len(rows)).lt(stop).tolist()
                k = len(rows) - sum(stopping)
                choices = iter(torch.multinomial(pred.expand(k, -1), 5).tolist()) if k else None
                for i, end in zip(rows, stopping):
                    dest = back if end else self._child(state, down, options, next(choices)) or back
                    if not dest[1] or step == MAX_DECODING_LEN - 1:
                        result[i] = self._encode(dest[0])
                    else:
                        destinations[id(dest)] = dest
                        pending[id(dest)].append(i)
            groups = {destinations[key]: rows for key, rows in pending.items()}
            if not groups:
                break
        return result


@lru_cache(maxsize=8192)
def _reaction(smarts):
    rxn = rdChemReactions.ReactionFromSmarts(smarts)
    AllChem.SanitizeRxn(rxn)
    rxn.Initialize()
    return rxn


@lru_cache(maxsize=32768)
def _molecule(smiles):
    return Chem.MolFromSmiles(smiles)


@lru_cache(maxsize=65536)
def _product(template, reactants):
    mols = tuple(map(_molecule, reactants))
    for smarts in reverse_template(template):
        products = _reaction(smarts).RunReactants(mols)
        if products:
            return Chem.MolToSmiles(products[0][0])
    return None


def _assemble(d, route):
    products = {}
    steps = []
    for node, template_id, children in reversed(route):
        template = d.templateDic.get_template(template_id)
        reactants = tuple(products[idx] if label == d.reactantDic.size()-1
                          else d.reactantDic.get_reactant(label) for idx, label in children)
        product = _product(template, reactants)
        if not product:
            return None
        products[node] = product
        steps.append('*'.join((product, '.'.join(reactants), template)))
    return products[0], ' '.join(reversed(steps))


def _sample(logits, count=1):
    # One CDF serves both independent draws. Scale by the computed final
    # value so floating-point roundoff cannot put a draw beyond the last bin.
    cdf = logits.softmax(1).cumsum(1)
    draws = torch.rand((len(logits), count), dtype=logits.dtype) * cdf[:, -1:]
    return torch.searchsorted(cdf, draws, right=True).clamp_max_(logits.size(1) - 1)


def decode_reactions(d, latent, encodings):
    """Expand one breadth-first level at a time, masking the ragged attention."""
    size = latent.shape[0]
    lengths = torch.tensor([len(e) for e in encodings])
    memory = torch.nn.utils.rnn.pad_sequence(encodings, batch_first=True)
    mask = torch.arange(memory.size(1))[None, :] >= lengths[:, None]
    roots = torch.arange(size)
    ids = torch.zeros(size, dtype=torch.long)
    counts = [0] * size
    routes = [[] for _ in range(size)]
    product = d.W_root(latent).relu()
    first = True
    while roots.numel():
        z = latent[roots]
        mem = memory[roots]
        pad = mask[roots]

        def context(h):
            scores = torch.bmm(mem, h.unsqueeze(2)).squeeze(2).masked_fill(pad, -torch.inf)
            return torch.bmm(scores.softmax(1).unsqueeze(1), mem).squeeze(1)

        inp = torch.cat((z, context(product)), 1)
        h = d.gru_template(inp[None], product[None])[1][0]
        ctx = context(h)
        logits = d.W_template(torch.cat((z, ctx, h), 1))
        templates = _sample(logits).flatten() if first else logits.argmax(1)
        first = False
        arities = [d.templateDic.get_n_reacts(t) for t in templates.tolist()]
        entries = []
        for root, node, tid, n in zip(roots.tolist(), ids.tolist(), templates.tolist(), arities):
            entry = []
            routes[root].append((node, tid, entry))
            entries.append(entry)
        embed = d.template_embedding(templates)
        layers = []
        for j in range(max(arities)):
            inp = torch.cat((z, ctx, embed, product), 1)
            h = d.gru(inp[None], h[None])[1][0]
            ctx = context(h)
            # The scalar decoder draws independently for the next sibling and
            # for the decision to expand this molecule. Reuse the logits only.
            active = torch.tensor([i for i, n in enumerate(arities) if j < n])
            out = d.W_reactant_out(torch.cat((z, ctx, h), 1)[active]).relu()
            labels = _sample(d.W_label(out), 2)
            full = torch.zeros((len(arities), 2), dtype=torch.long)
            full[active] = labels
            embed = d.molecule_embedding(full[:, 0])
            layers.append((h, full[:, 1].tolist()))
        next_rows, next_ids, next_h = [], [], []
        for i, (root, n) in enumerate(zip(roots.tolist(), arities)):
            for j in range(n):
                counts[root] += 1
                node = counts[root]
                label = layers[j][1][i]
                entries[i].append((node, label))
                if label == d.reactantDic.size()-1 and node < 20:
                    next_rows.append(root)
                    next_ids.append(node)
                    next_h.append(layers[j][0][i])
        if not next_rows:
            break
        roots = torch.tensor(next_rows)
        keep = torch.tensor([counts[i] < 20 for i in next_rows])
        roots, ids = roots[keep], torch.tensor(next_ids)[keep]
        product = torch.stack(next_h)[keep]
    return [_assemble(d, route) if count < 20 else None for count, route in zip(counts, routes)]


@torch.inference_mode()
def decode_candidates(model, fragment_bits, attempts=5000, batch_size=512, limit=6):
    """Keep the first successful draws in order, stopping at the original budget."""
    codec = getattr(model, "ecc_codec", None)
    width = model.binary_size
    info = codec.get_info_size(width) if codec else width
    sampler = FragmentSampler(model, torch.nn.functional.one_hot(fragment_bits, 2).float().view(1, -1))
    results = []
    for start in range(0, attempts, batch_size):
        k = min(attempts - start, batch_size)
        bits = torch.randint(0, 2, (k, info))
        if codec:
            bits = codec.encode(bits)
        rxn = torch.nn.functional.one_hot(bits, 2).float().reshape(k, -1)
        for result in decode_reactions(model.rxn_decoder, rxn, sampler.draw(k)):
            if result:
                results.append(result)
                if len(results) == limit:
                    return results
    return results or None
