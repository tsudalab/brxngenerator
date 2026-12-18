import torch
import torch.nn as nn
import torch.nn.functional as F
from ..networks.nnutils import create_var, long_var, zeros_var, GRU, gru_precompute_x, gru_step
from ...chemistry.fragments.fragment import FragmentVocab, FragmentTree
from collections import deque


MAX_NB = 16


class FTEncoder(nn.Module):

	def __init__(self, ftvocab, hidden_size, embedding=None):
		super(FTEncoder, self).__init__()
		self.hidden_size = hidden_size
		self.ftvocab = ftvocab
		self.ftvocab_size = ftvocab.size()

		if embedding is None:
			self.embedding = nn.Embedding(self.ftvocab_size, hidden_size)
		else:
			self.embedding = embedding
		self.W_z = nn.Linear(2 * hidden_size, hidden_size)
		self.W_r = nn.Linear(hidden_size, hidden_size, bias=False)
		self.U_r = nn.Linear(hidden_size, hidden_size)
		self.W_h = nn.Linear(2 * hidden_size, hidden_size)
		self.W = nn.Linear(2* hidden_size, hidden_size)

	def forward(self, tree_batch):
		orders = []
		n_nodes = []
		for tree in tree_batch:
			orders.append(get_prop_order(tree.nodes[0]))
			n_nodes.append(len(tree.nodes))
		max_n_nodes = max(n_nodes)
		max_depth = max(len(o) for o in orders)

		# --- build CPU index tables (everything is gathered on device in batches) ---
		# Row 0 of the message table is the permanent zero padding row, so real
		# message rows are numbered 1..E in propagation-step order. Because rows
		# are created in step order, each step's rows are simply appended to the
		# table with torch.cat (index_copy is not implemented on MPS).
		row_of = {}   # (x.idx, y.idx) -> row in the message table
		wids = []
		step_sizes = []
		for t in range(max_depth):
			cnt = 0
			for order in orders:
				if len(order) > t:
					for nx, ny in order[t]:
						key = (nx.idx, ny.idx)
						r = row_of.get(key)
						if r is None:
							r = len(wids) + 1
							row_of[key] = r
							wids.append(nx.wid)
						cnt += 1
			step_sizes.append(cnt)

		n_rows = len(wids)
		pad_row = 0  # zero row kept at the front of the message table

		all_nei = []
		step_nei_ranges = []
		for t in range(max_depth):
			start = len(all_nei)
			for order in orders:
				if len(order) > t:
					for nx, ny in order[t]:
						cnt = 0
						for nz in nx.neighbors:
							if nz.idx == ny.idx:
								continue
							all_nei.append(row_of[(nz.idx, nx.idx)])
							cnt += 1
						all_nei.extend([pad_row] * (MAX_NB - cnt))
			step_nei_ranges.append((start, len(all_nei)))

		all_nodes = [node for tree in tree_batch for node in tree.nodes]
		agg_wids = []
		agg_nei = []
		for node in all_nodes:
			agg_wids.append(node.wid)
			cnt = 0
			for nz in node.neighbors:
				agg_nei.append(row_of[(nz.idx, node.idx)])
				cnt += 1
			agg_nei.extend([pad_row] * (MAX_NB - cnt))

		B = len(tree_batch)
		# slot map: padded layout slot -> flat row (+1; 0 is the zero row)
		pos = []
		root_flat_pos = []
		offset = 0
		for i, n in enumerate(n_nodes):
			for j in range(n):
				pos.append(offset + j + 1)
			pos.extend([0] * (max_n_nodes - n))
			root_flat_pos.append(offset + 1)
			offset += n

		# pack all integer index lists into a single device transfer each
		idx_pack = long_var(pos + root_flat_pos)
		n_slots = len(pos)
		pos_dev = idx_pack[:n_slots]
		root_idx_dev = idx_pack[n_slots:]
		nei_dev_flat = long_var(all_nei) if all_nei else None
		agg_nei_dev = long_var(agg_nei).view(-1, MAX_NB)
		wids_dev = long_var(wids) if n_rows > 0 else None
		agg_wids_dev = long_var(agg_wids)

		# --- device forward ---
		hidden_size = self.hidden_size
		H = zeros_var(1, hidden_size)  # row 0 stays zero (neighbour padding)
		row_emb = self.embedding(wids_dev) if n_rows > 0 else zeros_var(0, hidden_size)
		proj = gru_precompute_x(row_emb, self.W_z, self.W_r, self.W_h)
		row_cursor = 0
		for t in range(max_depth):
			cnt = step_sizes[t]
			if cnt == 0:
				continue
			x_proj = tuple(p[row_cursor:row_cursor + cnt] for p in proj)
			row_cursor += cnt
			s, e = step_nei_ranges[t]
			cur_h_nei = H.index_select(0, nei_dev_flat[s:e]).view(-1, MAX_NB, hidden_size)
			new_h = gru_step(x_proj, cur_h_nei, self.W_z, self.U_r, self.W_h)
			H = torch.cat([H, new_h], dim=0)

		# aggregate every node in one shot (roots are just rows of the same table)
		agg_emb = self.embedding(agg_wids_dev)
		sum_h_nei = H.index_select(0, agg_nei_dev.reshape(-1)).view(-1, MAX_NB, hidden_size).sum(dim=1)
		node_vec = torch.cat([agg_emb, sum_h_nei], dim=1)
		flat = F.relu(self.W(node_vec))

		flat_with_pad = torch.cat([zeros_var(1, hidden_size), flat], dim=0)
		root_vecs = flat_with_pad.index_select(0, root_idx_dev)
		encoder_outputs = flat_with_pad.index_select(0, pos_dev).view(B, max_n_nodes, hidden_size)
		return encoder_outputs, root_vecs

def get_prop_order(root):
	queue = deque([root])
	visited = set([root.idx])
	root.depth = 0
	order1, order2 =[],[]

	while len(queue) > 0:
		x = queue.popleft()
		for y in x.neighbors:
			if y.idx not in visited:
				queue.append(y)
				visited.add(y.idx)
				y.depth = x.depth + 1
				if y.depth > len(order1):
					order1.append([])
					order2.append([])
				order1[y.depth-1].append((x,y))
				order2[y.depth-1].append((y,x))
	order = order2[::-1] + order1
	return order

def node_aggregate(nodes, h, embedding, W, padding=None):
	x_idx =[]
	h_nei=[]
	hidden_size = embedding.embedding_dim
	if padding is None:
		padding = zeros_var(hidden_size, requires_grad=False)
	for node_x in nodes:
		x_idx.append(node_x.wid)
		nei = [h[(node_y.idx, node_x.idx)] for node_y in node_x.neighbors]
		pad_len = MAX_NB - len(nei)
		nei.extend([padding]*pad_len)
		h_nei.extend(nei)
	h_nei = torch.cat(h_nei, dim=0).view(-1, MAX_NB, hidden_size)
	sum_h_nei = h_nei.sum(dim=1)
	x_vec = embedding(long_var(x_idx))
	node_vec = torch.cat([x_vec, sum_h_nei], dim=1)
	return F.relu(W(node_vec))










