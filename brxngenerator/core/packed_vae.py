"""Static route topology and differentiable batched VAE training.

Rows are local to one route. ID zero is reserved for padding. Each batch
reindexes the local IDs after packing rows by their earliest execution level.
No trainable features or activations are cached across optimizer steps.
"""
import numpy as np
import torch
import torch.nn.functional as F

from ..models.networks.mpn import mol2graph
from ..models.decoders.ftdecoder import dfs
from ..models.decoders.rxndecoder import get_template_order
from ..models.encoders.rxnencoder import MAX_REACTANTS
from ..models.networks.nnutils import gru_precompute_x, attention


def _fragment(tree, vocab):
    nodes = tree.nodes
    for i, node in enumerate(nodes, 1):
        node.idx = i
    trace = []
    dfs(trace, nodes[0], type("Parent", (), {"idx": -1}))
    words = [vocab.get_index(node.smiles) for node in nodes]
    result = []
    for encoding in (True, False):
        messages, arcs, known = [], [], {}
        incoming = [[] for _ in nodes]
        prediction = [0] * len(nodes)
        # For the encoder, all upward messages precede downward messages.
        # The decoder only sees previously visited neighbours in the DFS.
        steps = sorted(trace, key=lambda step: step[2]) if encoding else trace
        for idx, (src, dst, direction) in enumerate(steps, 1):
            i, j = src.idx, dst.idx
            deps = [(k, level) for n, k, level in incoming[i-1] if n != j]
            level = max((l + 1 for _, l in deps), default=0)
            arcs.extend((level, k, idx) for k, _ in deps)
            extra = known.get((j, i), 0)
            messages.append((level, idx, words[i-1], j, extra, direction))
            if direction:
                prediction[j-1] = idx
            incoming[j-1].append((i, idx, level))
            known[i, j] = idx
        result.extend((messages, arcs))
    # Node rows are also the decoder's prediction targets.
    result.append([(0, i, word, prediction[i-1]) for i, word in enumerate(words, 1)])
    return result


def _reaction(tree, reactants, templates):
    products, children, leaves = [], [], []
    order = get_template_order(tree)
    unknown = reactants.size() - 1
    for depth, indices in order.items():
        for i in indices:
            t = tree.template_nodes[i]
            tid = templates.get_index(t.template)
            src = []
            prev = 0
            for j, child in enumerate(t.children):
                label = unknown
                if child.children:
                    src.append(child.children[0].id + 1)
                else:
                    label = reactants.vmap.get(child.smiles, unknown)
                    leaves.append(label)
                    src.append(-label - 1)
                children.append((depth * MAX_REACTANTS + j, child.id + 1, i + 1, prev, label))
                prev = child.id + 1
            products.append((depth, i + 1, tid, t.parents[0].id + 1, *src, *([0]*(MAX_REACTANTS-len(src)))))
    return products, children, leaves


def _transfer(array, device):
    x = torch.from_numpy(array)
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True)
    return x.to(device)


class Rows:
    """Compact source rows with variable counts per route and execution level."""

    def __init__(self, routes, columns, device):
        levels = 1 + max((r[0] for route in routes for r in route), default=0)
        self.stride = 1 + max((r[1] for route in routes for r in route), default=0)
        self.counts = np.zeros((len(routes), levels), dtype=np.int32)
        values = []
        for i, route in enumerate(routes):
            if route:
                self.counts[i] = np.bincount([r[0] for r in route], minlength=levels)
                values.extend(sorted(route, key=lambda r: r[0]))
        data = np.asarray(values, dtype=np.int32).reshape(-1, columns+1)
        self.values = torch.as_tensor(data[:, 1:].copy(), device=device)
        self.starts = np.cumsum(self.counts, dtype=np.int32).reshape(self.counts.shape) - self.counts
        self.columns = columns

    def pack(self, ids, capacity, index=True):
        # Search the prefix sums once for all levels. Padding at the end of
        # each level never participates in a reduction or supervised loss.
        device = self.values.device
        b = len(ids)
        counts = self.counts[ids].T.copy()
        sizes = counts.sum(1)
        starts = self.starts[ids].T.copy()
        cap = np.asarray(capacity)
        offsets = np.cumsum(cap) - cap
        group = np.repeat(np.arange(len(cap)), cap)
        rows = np.arange(len(group)) - offsets[group]
        valid = rows < sizes[group]
        rows += (np.cumsum(sizes)-sizes)[group]
        ends = counts.ravel().cumsum()
        pos = np.searchsorted(ends, rows, side='right').clip(max=len(ends)-1)
        owner = pos % b
        # Distribute dummy rows so CUDA scatter-adds do not serialize on
        # one owner's gradient. All dummy targets are masked from the loss.
        owner[~valid] = rows[~valid] % b
        src = (starts.ravel()[pos] + rows - (ends-counts.ravel())[pos])
        src[~valid] = 0
        values = self.values.index_select(0, _transfer(src, device))
        owner = _transfer(owner, device)
        valid = _transfer(valid, device)
        values = values.long() * valid[:, None]
        if not index:
            return owner, values, valid
        slots = self.stride * owner + values[:, 0]
        lookup = torch.zeros(b*self.stride, dtype=torch.long, device=device)
        lookup.scatter_(0, slots, torch.arange(1, len(slots)+1, device=device)*valid)
        return owner, values, valid, lookup.view(b, self.stride)


def _graphs(vocab, device):
    # Build each distinct molecular graph once. Reuse its offsets, never its
    # embedding: W_i, W_h and W_o must still receive gradients at every step.
    atoms, bonds, agraph, bgraph, scope = mol2graph(vocab.reactant_list[:-1])
    return (atoms.to(device), bonds.to(device), agraph.numpy(), bgraph.numpy(), np.asarray(scope))


def _ranges(start, length):
    return np.arange(length.sum()) + np.repeat(start-length.cumsum()+length, length)


class RouteDataset:
    def __init__(self, pairs, model):
        self.device = next(model.parameters()).device
        tables = [[] for _ in range(7)]
        self.leaves = []
        for ft, rxn in pairs:
            frag = _fragment(ft, model.fragment_vocab)
            products, children, leaves = _reaction(rxn, model.reactant_vocab, model.template_vocab)
            for dst, src in zip(tables, [*frag, products, children]):
                dst.append(src)
            self.leaves.append(np.asarray(leaves, dtype=np.int32))
        self.tables = [Rows(rows, width, self.device) for rows, width in
                       zip(tables, (5, 2, 5, 2, 3, 3+MAX_REACTANTS, 4))]
        self.graphs = _graphs(model.reactant_vocab, self.device)
        self.max_nodes = self.tables[4].counts[:, 0]

    def molecules(self, ids, capacity=None):
        atoms, bonds, agraph, bgraph, scope = self.graphs
        used = np.unique(np.concatenate([self.leaves[i] for i in ids]))
        start, length = scope[used].T
        atom = _ranges(start, length)
        # Directed bonds appear consecutively by molecule, with row 0 padding.
        first = self.bond_start
        bond = _ranges(first[used], first[used+1]-first[used])
        bond = np.r_[0, bond]
        mapping = np.zeros(len(bgraph), dtype=np.int64)
        mapping[bond] = np.arange(len(bond))
        atom_owner = np.repeat(np.arange(len(used)), length)
        leaf_map = np.zeros(len(scope), dtype=np.int64)
        leaf_map[used] = np.arange(len(used))+1
        adj_a, adj_b = mapping[agraph[atom]], mapping[bgraph[bond]]
        if capacity is not None:
            na, nb, nm = capacity
            if len(atom)>na or len(bond)>nb or len(length)>=nm:
                raise OverflowError("Molecule capacity exceeded")
            adj_a = np.pad(adj_a, ((0,na-len(atom)),(0,0)))
            adj_b = np.pad(adj_b, ((0,nb-len(bond)),(0,0)))
            atom_owner = np.pad(atom_owner, (0,na-len(atom)), constant_values=nm-1)
            atom = np.pad(atom, (0,na-len(atom)))
            bond = np.pad(bond, (0,nb-len(bond)))
            length = np.pad(length,(0,nm-len(length)),constant_values=1)
        return tuple(_transfer(a, self.device) for a in
                     (atom, bond, adj_a, adj_b, atom_owner, length, leaf_map))

    @property
    def bond_start(self):
        if not hasattr(self, '_bond_start'):
            _, _, agraph, _, scope = self.graphs
            counts = np.add.reduceat((agraph != 0).sum(1), scope[:, 0])
            self._bond_start = np.r_[1, 1+counts.cumsum()]
        return self._bond_start

    def capacity(self, batch_size):
        # Reserve extra rows for variation in shuffled batches. An outlier
        # uses an exact-size eager batch; no route is ever dropped.
        frac = min(1., batch_size / len(self.leaves))
        capacities = []
        for table in self.tables:
            counts = table.counts
            total = counts.sum(0)
            bound = total*frac + 6 * np.sqrt(batch_size) * counts.std(0) + (16 if batch_size < 200 else 5)
            capacities.append(tuple(map(int, np.minimum(total, np.ceil(bound)))))
        factor = 28 if batch_size >= 900 else 55
        return capacities, (batch_size*factor, batch_size*factor*2+100, batch_size*5+1)

    def batch(self, indices, capacity=None):
        ids = np.asarray(indices, dtype=np.int64)
        sizes = [tuple(map(int, table.counts[ids].sum(0))) for table in self.tables]
        if capacity is not None:
            if any(np.any(np.greater(a, b)) for a,b in zip(sizes, capacity[0])):
                raise OverflowError("Route capacity exceeded")
            sizes = capacity[0]
        packed = [table.pack(ids, cap, index=i not in (1, 3))
                  for i, (table, cap) in enumerate(zip(self.tables, sizes))]
        width = int(self.max_nodes[ids].max())
        mask = None
        if capacity is not None:
            mask = torch.arange(self.max_nodes.max(), device=self.device) >= width
            width = int(self.max_nodes.max())
        return (len(ids), width, sizes, packed, self.molecules(ids, capacity[1] if capacity else None), mask)


def _gather(x, index):
    # Advanced indexing on a heavily repeated padding row serializes CUDA backward.
    # Row 0 is always the zero vector. Spread padding over unrelated rows
    # and mask it out so atomics do not all contend on one memory location.
    flat = index.reshape(-1)
    pad = flat == 0
    safe = torch.where(pad, torch.arange(len(flat), device=x.device) % len(x), flat)
    values = x.index_select(0, safe).masked_fill(pad[:, None], 0)
    return values.view(*index.shape, x.size(1))


def _sum(values, index, size):
    return values.new_zeros(size, values.size(1)).index_add_(0, index, values)


def _pad(x):
    return torch.cat([x.new_zeros(1, x.size(1)), x])


def _mpn(m, graphs, batch):
    atoms, bonds, *_ = graphs
    a, b, adj_a, adj_b, owner, length, lookup = batch
    inp = m.W_i(bonds.index_select(0, b))
    messages = inp.relu()
    for _ in range(m.depth-1):
        messages = (inp + m.W_h(_gather(messages, adj_b).sum(1))).relu()
    x = torch.cat((atoms.index_select(0, a), _gather(messages, adj_a).sum(1)), 1)
    h = m.W_o(x).relu()
    return _pad(_sum(h.float(), owner, len(length))/length[:, None]).to(h.dtype), lookup


class _History:
    """Append-only message storage for one forward/backward pass."""
    def __init__(self, template, n):
        self.values = template.new_zeros(n+1, template.size(1))
        self.gradients = torch.zeros_like(self.values)


class _Read(torch.autograd.Function):
    """Gather earlier messages without copying the whole history per level.

    Each read consumes the previous level, imposing reverse traversal in
    backward. Contributions from later reads accumulate until a level is
    reached. The separate final concatenation supplies direct loss gradients.
    """

    @staticmethod
    def forward(ctx, previous, history, start, indices):
        ctx.history = history
        ctx.start, ctx.end = start, start + len(previous)
        ctx.save_for_backward(indices)
        history.values[ctx.start:ctx.end].copy_(previous)
        return history.values.index_select(0, indices)

    @staticmethod
    def backward(ctx, grad):
        indices, = ctx.saved_tensors
        buffer = ctx.history.gradients
        buffer.index_add_(0, indices, grad)
        return buffer[ctx.start:ctx.end], None, None, None


def _messages(module, sizes, edge_sizes, messages, arcs):
    _, fields, message_valid, lookup = messages
    owner, edges, arc_valid = arcs
    sources = lookup[owner, edges[:, 0]]
    targets = lookup[owner, edges[:, 1]]
    word = fields[:, 1]
    h = module.hidden_size
    # A projected vocabulary can be shared across all occurrences in a batch.
    proj = gru_precompute_x(module.embedding.weight, module.W_z, module.W_r, module.W_h)
    xr, xz, xh = (v.index_select(0, word) for v in proj)
    states = [module.embedding.weight.new_zeros(1, h)]
    history = _History(states[0], len(fields))
    projections = zip(xr.split(sizes), xz.split(sizes), xh.split(sizes))
    row = arc = 0
    for level, (r, z0, h0) in enumerate(projections):
        n = len(r)
        if n == 0:
            continue
        k = edge_sizes[level] if level < len(edge_sizes) else 0
        rows = slice(row, row+n)
        if k:
            prev = states[-1]
            incoming = _Read.apply(prev, history, row+1-len(prev), sources[arc:arc+k])
            dst = (targets[arc:arc+k] - row - 1).clamp_min(0)
            reset = torch.sigmoid(r.index_select(0, dst) + module.U_r(incoming))
            total = _sum(incoming, dst, n)
            gated = _sum(reset*incoming, dst, n)
            z = torch.sigmoid(z0 + F.linear(total, module.W_z.weight[:, h:]))
            pre = torch.tanh(h0 + F.linear(gated, module.W_h.weight[:, h:]))
            new = total + z * (pre-total)
        else:
            new = (z0.sigmoid() * h0.tanh()).float()
        states.append(new)
        row += n
        arc += k
    return torch.cat(states) * F.pad(message_valid, (1, 0))[:, None]


def _fragment_encode(m, batch):
    b, width, sizes, tables, _, _ = batch
    messages, arcs, _, _, nodes = tables[:5]
    states = _messages(m, sizes[0], sizes[1], messages, arcs)
    owner, fields, _, _ = messages
    _, n, _, lookup = nodes
    targets = lookup[owner, fields[:, 2]]
    incoming = _sum(states[1:], targets, len(n)+1)[1:]
    h = m.W(torch.cat([m.embedding(n[:, 1]), incoming], 1)).relu().float()
    out = _gather(_pad(h), lookup[:, 1:width+1])
    return out, out[:, 0]


def _fragment_decode(m, batch, z):
    b, _, sizes, tables, _, _ = batch
    messages, arcs, nodes = tables[2:5]
    states = _messages(m, sizes[2], sizes[3], messages, arcs)
    owner, fields, _, lookup = messages
    n_owner, n, valid, _ = nodes
    pred = states.index_select(0, lookup[n_owner, n[:, 2]])
    scores = m.W_o(m.W(torch.cat([pred, z.index_select(0, n_owner)], 1)).relu())
    target = n[:, 1]
    loss = m.pred_loss(scores, target.masked_fill(~valid, -100)) / b
    accuracy = ((scores.argmax(1) == target) & valid).sum() / valid.sum()
    # The stop decision includes the parent message even on a backtrack.
    src_owner, edges, _ = arcs
    incoming = states.index_select(0, lookup[src_owner, edges[:, 0]])
    summed = _sum(incoming, lookup[src_owner, edges[:, 1]], len(fields)+1)[1:]
    summed = summed + _gather(states, lookup[owner, fields[:, 3]])
    roots = _sum(states[1:] * (fields[:, 2] == 1)[:, None], owner, b)
    root_words = n[nodes[3][:, 1]-1, 1]
    stop_x = m.embedding(torch.cat([fields[:, 1], root_words]))
    stop_z = torch.cat([z.index_select(0, owner), z])
    stop_input = torch.cat((stop_x, torch.cat((summed, roots)), stop_z), 1)
    logits = m.U_s(m.U(stop_input).relu()).flatten()
    stop_targets = F.pad(fields[:, 4], (0, b)).float()
    stop_valid = F.pad(messages[2], (0, b), value=True)
    stop_loss = F.binary_cross_entropy_with_logits(logits, stop_targets, reduction='none')
    stop_loss = (stop_loss * stop_valid).sum() / b
    stop_acc = (((logits >= 0) == stop_targets) & stop_valid).sum() / stop_valid.sum()
    return loss, stop_loss, accuracy, stop_acc


def _reaction_encode(m, batch, graphs):
    _, _, sizes, tables, molecules, _ = batch
    owner, fields, _, lookup = tables[5]
    leaves, leaf_map = _mpn(m.r_embedding, graphs, molecules)
    src = fields[:, 3:]
    # Products are stored root first, but evaluated bottom up.
    product = lookup[owner[:, None], src.clamp_min(0)]
    leaf = leaf_map[(-src-1).clamp_min(0)]
    h = leaves.new_zeros(1, m.hidden_size, dtype=torch.float32)
    end = len(fields)
    tem = m.W_t(m.t_embedding(fields[:, 1]))
    for n in reversed(sizes[5]):
        if not n:
            continue
        sl = slice(end-n, end)
        indices = (product[sl] - end).clamp_min(0)
        features = torch.where((src[sl]<0).unsqueeze(-1), _gather(leaves, leaf[sl]), _gather(h, indices))
        current = (tem[sl] + m.W_m(features).sum(1)).relu()
        h = torch.cat((h[:1], current, h[1:]))
        end -= n
    return h.index_select(0, lookup[:, 1])


def _reaction_decode(m, batch, z, memory):
    _, _, sizes, tables, _, mask = batch
    owner, templates, t_valid, t_lookup = tables[5]
    child_owner, children, c_valid, c_lookup = tables[6]
    if mask is not None and memory.is_cuda and memory.size(1)<=128 and memory.size(2)<=128:
        from .cuda_attention import Attention
        context_for = Attention(memory, mask)
    else:
        def context_for(ids, h):
            mem = memory.index_select(0, ids)
            if mask is None:
                return attention(mem, h)
            # Exclude only the extra nodes introduced for graph replay.
            scores = torch.bmm(mem, h.unsqueeze(-1)).squeeze(-1).masked_fill(mask, -torch.inf)
            return (mem * scores.softmax(1).unsqueeze(-1)).sum(1)

    parent = c_lookup[owner, templates[:, 2]]
    previous = c_lookup[child_owner, children[:, 2]]
    related = t_lookup[child_owner, children[:, 1]]
    labels = children[:, 3]
    targets = templates[:, 1]
    templates_x = m.template_embedding(targets)
    prior_x = m.molecule_embedding(F.pad(labels, (1, 0)).index_select(0, previous))
    root = m.W_root(z).relu()
    H = z.new_zeros(1, m.hidden_size)
    t_inputs, c_inputs = [], []
    t = c = 0
    for depth, count in enumerate(sizes[5]):
        if not count:
            continue
        sl = slice(t, t+count)
        ids = owner[sl]
        product = root.index_select(0, ids) if depth == 0 else H.index_select(0, parent[sl])
        latent, mem = z.index_select(0, ids), ids
        context = context_for(mem, product)
        x = torch.cat([latent, context], 1)
        state = m.gru_template(x[None], product[None])[1][0]
        ctx = context_for(mem, state)
        t_inputs.append(torch.cat((latent, ctx, state), 1))
        offset = depth * MAX_REACTANTS
        for j, n in enumerate(sizes[6][offset:offset+MAX_REACTANTS]):
            if not n:
                continue
            sub = slice(c, c+n)
            sel = (related[sub] - t - 1).clamp_min(0)
            child_mem = child_owner[sub]
            child_z = latent.index_select(0, sel)
            if j:
                prev = H.index_select(0, previous[sub])
                emb = prior_x[sub]
                cur_ctx = context_for(child_mem, prev)
            else:
                prev = state.index_select(0, sel)
                emb = templates_x[sl].index_select(0, sel)
                cur_ctx = ctx.index_select(0, sel)
            x = torch.cat([child_z, cur_ctx, emb, product.index_select(0, sel)], 1)
            new = m.gru(x[None], prev[None])[1][0]
            H = torch.cat([H, new])
            c_inputs.append(torch.cat([child_z, context_for(child_mem, new), new], 1))
            c += n
        t += count
    t_logits = m.W_template(torch.cat(t_inputs))
    c_logits = m.W_label(m.W_reactant_out(torch.cat(c_inputs)).relu())
    return (0.0, m.template_loss(t_logits, targets.masked_fill(~t_valid, -100))/t_valid.sum(),
            m.molecule_label_loss(c_logits, labels.masked_fill(~c_valid, -100))/c_valid.sum(),
            ((t_logits.argmax(1)==targets) & t_valid).sum()/t_valid.sum(),
            ((c_logits.argmax(1)==labels) & c_valid).sum()/c_valid.sum())


def packed_forward(model, dataset, batch, beta, temp=0.8):
    memory, root = _fragment_encode(model.fragment_encoder, batch)
    reaction = _reaction_encode(model.rxn_encoder, batch, dataset.graphs)
    ft, rxn, kl, consistency = model.sample_latents(root, reaction, temp)
    fragment_losses = _fragment_decode(model.fragment_decoder, batch, ft)
    rxn_losses = _reaction_decode(model.rxn_decoder, batch, rxn, memory)
    return model.combine_losses(fragment_losses, rxn_losses, kl, consistency, beta)
