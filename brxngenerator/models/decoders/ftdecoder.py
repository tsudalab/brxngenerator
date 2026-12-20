import torch
import torch.nn as nn
import torch.nn.functional as F
from ..networks.nnutils import create_var, long_var, zeros_var, float_var, GRU, gru_precompute_x, gru_step
from ...chemistry.fragments.fragment import FragmentVocab, FragmentTree, FragmentNode
from ...chemistry.utils.chemutils import set_atommap, enum_assemble, enum_attach
import copy


MAX_NB = 16
MAX_DECODING_LEN = 100

class FTDecoder(nn.Module):
	def __init__(self, ftvocab, hidden_size, latent_size, embedding=None):
		super(FTDecoder, self).__init__()
		self.hidden_size = hidden_size
		self.ftvocab = ftvocab
		self.ftvocab_size = ftvocab.size()

		if embedding is None:
			self.embedding = nn.Embedding(self.ftvocab_size, hidden_size)
		else:
			self.embedding = embedding
		self.W_z = nn.Linear(2 * hidden_size, hidden_size)
		self.U_r = nn.Linear(hidden_size, hidden_size, bias=False)
		self.W_r = nn.Linear(hidden_size, hidden_size)
		self.W_h = nn.Linear(2 * hidden_size, hidden_size)

		self.W = nn.Linear(latent_size + hidden_size, hidden_size)
		self.U = nn.Linear(latent_size + 2 *hidden_size, hidden_size)

		self.W_o = nn.Linear(hidden_size, self.ftvocab_size)
		self.U_s = nn.Linear(hidden_size, 1)

		self.pred_loss = nn.CrossEntropyLoss(reduction='sum')
		self.stop_loss = nn.BCEWithLogitsLoss(reduction='sum')

	def get_trace(self, node):
		super_root = FragmentNode("")
		super_root.idx = -1
		trace =[]
		dfs(trace, node, super_root)
		return [(x.smiles, y.smiles, z) for x, y, z in trace]

	def decode(self, tree_vec, prob_decode=True):
		device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
		stack, trace =[],[]
		init_hidden = zeros_var(1, self.hidden_size)
		zero_pad = zeros_var(1,1,self.hidden_size)

		root_hidden = torch.cat([init_hidden, tree_vec], dim=1)

		root_hidden = nn.ReLU()(self.W(root_hidden))
		root_score = self.W_o(root_hidden)
		_, root_wid = torch.max(root_score, dim=1)
		root_wid = root_wid.item()
		id = 0
		nodes={}
		edges=[]
		nodes[id] = self.ftvocab.get_smiles(root_wid)
		id+=1

		root = FragmentNode(self.ftvocab.get_smiles(root_wid))
		root.wid = root_wid
		root.idx = 0
		stack.append((root, self.ftvocab.get_slots(root.wid)))


		all_nodes = [root]
		h={}
		for step in range(MAX_DECODING_LEN):
			node_x, fa_slot = stack[-1]
			cur_h_nei = [h[(node_y.idx, node_x.idx)] for node_y in node_x.neighbors]
			if len(cur_h_nei) > 0:
				cur_h_nei=torch.stack(cur_h_nei, dim=0).view(1, -1, self.hidden_size)
			else:
				cur_h_nei = zero_pad
			cur_x = long_var([node_x.wid])
			cur_x = self.embedding(cur_x)

			cur_h = cur_h_nei.sum(dim=1)
			stop_hidden = torch.cat([cur_x, cur_h, tree_vec], dim=1)
			stop_hidden = nn.ReLU()(self.U(stop_hidden))
			stop_score = nn.Sigmoid()(self.U_s(stop_hidden)*20).squeeze()

			if prob_decode:
				backtrack = (torch.bernoulli(1.0 - stop_score)==1)
			else:
				backtrack = (stop_score.item() < 0.5)
			if not backtrack:
				new_h = GRU(cur_x, cur_h_nei, self.W_z, self.W_r, self.U_r, self.W_h)
				pred_hidden = torch.cat([new_h, tree_vec], dim=1)
				pred_hidden = nn.ReLU()(self.W(pred_hidden))
				pred_score = nn.Softmax(dim=-1)(self.W_o(pred_hidden)*20)
				if prob_decode:
					sort_wid = torch.multinomial(pred_score, 5)
					sort_wid=sort_wid[0,:]
					# sort_wid = sort_wid.numpy()
					sort_wid = sort_wid.cpu().numpy()  # Move to CPU before converting to NumPy.
				else:
					_, sort_wid = torch.sort(pred_score, dim=1, descending=True)
					sort_wid = sort_wid[0,:].numpy()
				next_wid = None
				for wid in sort_wid[:5]:
					slots = self.ftvocab.get_slots(wid)
					node_y = FragmentNode(self.ftvocab.get_smiles(wid))
					if have_slots(fa_slot, slots) and can_assemble(node_x, node_y):
						next_wid = wid
						next_slots = slots
						break
				if next_wid is None:
					backtrack = True
				else:
					node_y = FragmentNode(self.ftvocab.get_smiles(next_wid))
					node_y.wid = next_wid
					node_y.idx = len(all_nodes)
					node_y.neighbors.append(node_x)
					h[(node_x.idx, node_y.idx)] = new_h[0]
					stack.append((node_y, next_slots))
					all_nodes.append(node_y)
					nodes[id] = self.ftvocab.get_smiles(next_wid)
					id+=1
					edges.append((node_x.idx, node_y.idx))
					edges.append((node_y.idx, node_x.idx))
			if backtrack:
				if len(stack) == 1:
					break
				node_fa, _ = stack[-2]
				cur_h_nei = [ h[(node_y.idx,node_x.idx)] for node_y in node_x.neighbors if node_y.idx != node_fa.idx ]
				if len(cur_h_nei) > 0:
					cur_h_nei = torch.stack(cur_h_nei, dim=0).view(1,-1,self.hidden_size)
				else:
					cur_h_nei = zero_pad
				new_h = GRU(cur_x, cur_h_nei, self.W_z, self.W_r, self.U_r, self.W_h)
				h[(node_x.idx, node_fa.idx)] = new_h[0]
				node_fa.neighbors.append(node_x)
				stack.pop()
		tree = FragmentTree(smiles=None)
		for id, node in nodes.items():
			n = FragmentNode(node)
			n.wid = self.ftvocab.get_index(node)
			n.idx = id
			tree.nodes.append(n)
		for edge in edges:
			idx, idy = edge[0], edge[1]
			tree.nodes[idx].add_neighbor(tree.nodes[idy])					
		return tree








	def forward(self, tree_batch, tree_vecs):
		super_root = FragmentNode("")
		super_root.idx = -1

		n_batch = len(tree_batch)
		traces = []
		for tree in tree_batch:
			s = []
			dfs(s, tree.nodes[0], super_root)
			traces.append(s)
			for node in tree.nodes:
				node.neighbors = []

		# ------------------------------------------------------------------
		# [PERF] Build integer index tables on CPU once, then run the whole
		# propagation with batched gathers on the device. Previously the loop
		# built neighbour blocks from Python lists of per-edge tensors and
		# stacked them (thousands of tiny kernels -> very slow on MPS).
		# Row 0 of the dense message table H is permanent zero padding; rows
		# 1..E are created in propagation-step order and appended with cat.
		# ------------------------------------------------------------------
		max_iter = max([len(tr) for tr in traces]) if traces else 0
		# per step entries: (tree_index, node_x, node_y, direction)
		steps = []
		for t in range(max_iter):
			cur = []
			for i, tr in enumerate(traces):
				if len(tr) > t:
					cur.append((i, tr[t][0], tr[t][1], tr[t][2]))
			steps.append(cur)

		row_of = {}
		row_cnt = 0
		all_wids = []
		all_nei_h = []
		all_nei_o = []
		step_sizes = []
		step_h_ranges = []
		step_o_ranges = []
		all_batch_ids = []
		pred_rows = []
		pred_tree_ids = []
		pred_targets_list = [tree.nodes[0].wid for tree in tree_batch]
		stop_targets_list = []

		for t in range(max_iter):
			entries = steps[t]
			h_start = len(all_nei_h)
			o_start = len(all_nei_o)
			step_sizes.append(len(entries))
			# reads happen before this step's writes and neighbour mutations
			for i, node_x, node_y, direction in entries:
				all_wids.append(node_x.wid)
				all_batch_ids.append(min(i, n_batch - 1))
				cnt_h = 0
				for node_z in node_x.neighbors:
					if node_z.idx == node_y.idx:
						continue
					all_nei_h.append(row_of[(node_z.idx, node_x.idx)])
					cnt_h += 1
				all_nei_h.extend([0] * (MAX_NB - cnt_h))
				cnt_o = 0
				for node_z in node_x.neighbors:
					all_nei_o.append(row_of[(node_z.idx, node_x.idx)])
					cnt_o += 1
				all_nei_o.extend([0] * (MAX_NB - cnt_o))
			step_h_ranges.append((h_start, len(all_nei_h)))
			step_o_ranges.append((o_start, len(all_nei_o)))
			# writes + neighbour bookkeeping, in the original order
			dirs_t = []
			for i, node_x, node_y, direction in entries:
				row_cnt += 1
				row_of[(node_x.idx, node_y.idx)] = row_cnt
				dirs_t.append(direction)
				node_y.neighbors.append(node_x)
				if direction == 1:
					pred_rows.append(row_cnt)
					pred_tree_ids.append(min(i, n_batch - 1))
					pred_targets_list.append(node_y.wid)
			stop_targets_list.extend(dirs_t)

		n_entries = len(all_wids)
		# root aggregation reads (after all neighbour mutations)
		root_wids = []
		root_o_start = len(all_nei_o)
		for tree in tree_batch:
			r = tree.nodes[0]
			root_wids.append(r.wid)
			cnt_o = 0
			for node_z in r.neighbors:
				all_nei_o.append(row_of[(node_z.idx, r.idx)])
				cnt_o += 1
			all_nei_o.extend([0] * (MAX_NB - cnt_o))
		root_o_range = (root_o_start, len(all_nei_o))

		# --- pack index lists into a few device transfers ---
		wids_all_dev = long_var(all_wids + root_wids)
		emb_all = self.embedding(wids_all_dev)
		proj = gru_precompute_x(emb_all, self.W_z, self.W_r, self.W_h)
		nei_h_dev = long_var(all_nei_h).view(-1, MAX_NB) if all_nei_h else None
		nei_o_dev = long_var(all_nei_o).view(-1, MAX_NB)
		tree_ids_dev = long_var(all_batch_ids + pred_tree_ids) if pred_tree_ids else long_var(all_batch_ids)
		n_batch_ids = len(all_batch_ids)

		# ------------------------- device forward -------------------------
		hidden_size = self.hidden_size
		H = zeros_var(1, hidden_size)  # row 0 = zero padding
		stop_hiddens = []
		row_cursor = 0
		rid_cursor = 0
		for t in range(max_iter):
			cnt = step_sizes[t]
			if cnt == 0:
				continue
			cur_x = emb_all[row_cursor:row_cursor + cnt]
			x_proj = tuple(p[row_cursor:row_cursor + cnt] for p in proj)
			row_cursor += cnt
			s, e = step_h_ranges[t]
			cur_h_nei = H.index_select(0, nei_h_dev[s // MAX_NB:e // MAX_NB].reshape(-1)).view(cnt, MAX_NB, hidden_size)
			new_h = gru_step(x_proj, cur_h_nei, self.W_z, self.U_r, self.W_h)
			s, e = step_o_ranges[t]
			cur_o = H.index_select(0, nei_o_dev[s // MAX_NB:e // MAX_NB].reshape(-1)).view(cnt, MAX_NB, hidden_size).sum(dim=1)
			H = torch.cat([H, new_h], dim=0)
			cur_batch = tree_ids_dev[rid_cursor:rid_cursor + cnt]
			rid_cursor += cnt
			cur_tree_vec = tree_vecs.index_select(0, cur_batch)
			stop_hiddens.append(torch.cat([cur_x, cur_o, cur_tree_vec], dim=1))

		root_x = emb_all[n_entries:]
		s, e = root_o_range
		root_o = H.index_select(0, nei_o_dev[s // MAX_NB:e // MAX_NB].reshape(-1)).view(n_batch, MAX_NB, hidden_size).sum(dim=1)
		stop_hiddens.append(torch.cat([root_x, root_o, tree_vecs], dim=1))
		stop_targets_list.extend([0] * n_batch)

		if pred_rows:
			pred_hiddens = torch.cat([zeros_var(n_batch, hidden_size), H.index_select(0, long_var(pred_rows))], dim=0)
			pred_tree_vecs = torch.cat([tree_vecs, tree_vecs.index_select(0, tree_ids_dev[n_batch_ids:])], dim=0)
		else:
			pred_hiddens = zeros_var(n_batch, hidden_size)
			pred_tree_vecs = tree_vecs

		pred_vecs = torch.cat([pred_hiddens, pred_tree_vecs], dim=1)
		pred_vecs = F.relu(self.W(pred_vecs))
		pred_scores = self.W_o(pred_vecs)
		pred_targets = long_var(pred_targets_list)

		pred_loss = self.pred_loss(pred_scores, pred_targets) / n_batch
		_, preds = torch.max(pred_scores, dim=1)
		pred_acc = torch.eq(preds, pred_targets).float()
		pred_acc = torch.sum(pred_acc) / pred_targets.nelement()

		stop_hiddens = torch.cat(stop_hiddens, dim=0)
		stop_vecs = F.relu(self.U(stop_hiddens))
		stop_scores = self.U_s(stop_vecs).squeeze()
		stop_targets = float_var(stop_targets_list)

		stop_loss = self.stop_loss(stop_scores, stop_targets) / n_batch
		stops = torch.ge(stop_scores, 0).float()
		stop_acc = torch.eq(stops, stop_targets).float()
		stop_acc = torch.sum(stop_acc) / stop_targets.nelement()

		return pred_loss, stop_loss, pred_acc.item(), stop_acc.item()


def dfs(stack, x, fa):
	for y in x.neighbors:
		if y.idx == fa.idx:
			continue
		stack.append((x, y, 1))
		dfs(stack, y, x)
		stack.append((y, x, 0))

def have_slots(fa_slots, ch_slots):
    if len(fa_slots) > 2 and len(ch_slots) > 2:
        return True
    matches = []
    for i,s1 in enumerate(fa_slots):
        a1,c1,h1 = s1
        for j,s2 in enumerate(ch_slots):
            a2,c2,h2 = s2
            if a1 == a2 and c1 == c2 and (a1 != "C" or h1 + h2 >= 4):
                matches.append( (i,j) )

    if len(matches) == 0: return False

    fa_match,ch_match = zip(*matches)
    if len(set(fa_match)) == 1 and 1 < len(fa_slots) <= 2: #never remove atom from ring
        fa_slots.pop(fa_match[0])
    if len(set(ch_match)) == 1 and 1 < len(ch_slots) <= 2: #never remove atom from ring
        ch_slots.pop(ch_match[0])

    return True

def can_assemble(node_x, node_y):
    node_x.nid = 1
    node_x.is_leaf = False
    set_atommap(node_x.mol, node_x.nid)

    neis = node_x.neighbors + [node_y]
    for i,nei in enumerate(neis):
        nei.nid = i + 2
        nei.is_leaf = (len(nei.neighbors) <= 1)
        if nei.is_leaf:
            set_atommap(nei.mol, 0)
        else:
            set_atommap(nei.mol, nei.nid)

    neighbors = [nei for nei in neis if nei.mol.GetNumAtoms() > 1]
    neighbors = sorted(neighbors, key=lambda x:x.mol.GetNumAtoms(), reverse=True)
    singletons = [nei for nei in neis if nei.mol.GetNumAtoms() == 1]
    neighbors = singletons + neighbors
    cands = enum_assemble(node_x, neighbors, first_only=True)
    return len(cands) > 0# and sum(aroma_scores) >= 0


