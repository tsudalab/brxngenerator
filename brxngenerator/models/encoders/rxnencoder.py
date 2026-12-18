import rdkit
import rdkit.Chem as Chem
from ...chemistry.reactions.reaction_utils import get_mol_from_smiles, get_smiles_from_mol,read_multistep_rxns, get_template_order
from ...chemistry.reactions.reaction import ReactionTree, extract_starting_reactants, StartingReactants, Templates
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..networks.nnutils import create_var, long_var, zeros_var
MAX_REACTANTS = 7


class RXNEncoder(nn.Module):
	def __init__(self, hidden_size, latent_size,reactantDic, templateDic, r_embedding = None, t_embedding=None):
		super(RXNEncoder, self).__init__()
		self.hidden_size = hidden_size
		self.latent_size = latent_size
		self.reactantDic = reactantDic
		self.templateDic = templateDic
		self.has_mpn = False
		if r_embedding is None:
			self.r_embedding = nn.Embedding(reactantDic.size(), hidden_size)
			self.has_mpn = False
		else:
			self.r_embedding = r_embedding
			self.has_mpn=True
		if t_embedding is None:
			self.t_embedding = nn.Embedding(templateDic.size(), hidden_size)
		else:
			self.t_embedding = t_embedding

		self.W_m = nn.Linear(self.hidden_size, self.hidden_size)
		self.W_t = nn.Linear(self.hidden_size, self.hidden_size)
		self.W_l = nn. Linear(self.hidden_size, self.latent_size)



	def forward(self, rxn_tree_batch):
		orders = []
		for rxn_tree in rxn_tree_batch:
			order = get_template_order(rxn_tree)
			orders.append(order)
		max_depth = max([len(order) for order in orders])
		hidden_size = self.hidden_size

		# [PERF] Build a dense row table H (row 0 = zero padding). Rows are
		# appended in level order: leaves first, then template products, so
		# every propagation level is one cat + one gather instead of stacking
		# thousands of per-node tensors (very slow on MPS).
		row_of = {}   # (rxn_id, mol_id) -> row in H (1-based)
		row_cnt = 0
		level_plans = []
		for t in range(max_depth - 1, -1, -1):
			template_ids = []
			rxn_ids = []
			for i, order in enumerate(orders):
				if t < len(order):
					template_ids.extend(order[t])
					rxn_ids.extend([i] * len(order[t]))
			leaf_smiles = []
			leaf_keys = []
			level_nodes = []
			for template_id, rxn_id in zip(template_ids, rxn_ids):
				template_node = rxn_tree_batch[rxn_id].template_nodes[template_id]
				entries = []
				for reactant in template_node.children:
					if len(reactant.children) == 0:  # leaf node
						entries.append(('leaf', len(leaf_smiles)))
						leaf_smiles.append(reactant.smiles)
						leaf_keys.append((rxn_id, reactant.id))
					else:
						entries.append(('inner', (rxn_id, reactant.id)))
				level_nodes.append((template_id, rxn_id, entries))

			leaf_rows = []
			for key in leaf_keys:
				row_cnt += 1
				leaf_rows.append(row_cnt)
				row_of[key] = row_cnt
			prod_rows = []
			temp_ids = []
			for template_id, rxn_id, entries in level_nodes:
				template_node = rxn_tree_batch[rxn_id].template_nodes[template_id]
				product = template_node.parents[0]
				row_cnt += 1
				prod_rows.append(row_cnt)
				row_of[(rxn_id, product.id)] = row_cnt
				temp_ids.append(self.templateDic.get_index(template_node.template))

			# gather indices for the W_m input (T * MAX_REACTANTS, 0 = padding)
			mol_idx = []
			for template_id, rxn_id, entries in level_nodes:
				cnt = 0
				for kind, ref in entries:
					if kind == 'leaf':
						mol_idx.append(leaf_rows[ref])
					else:
						mol_idx.append(row_of[ref])
					cnt += 1
				mol_idx.extend([0] * (MAX_REACTANTS - cnt))
			level_plans.append((leaf_smiles, mol_idx, temp_ids))

		final_rows = [row_of[(i, 0)] for i in range(len(rxn_tree_batch))]

		# --- device forward ---
		H = zeros_var(1, hidden_size)
		for leaf_smiles, mol_idx, temp_ids in level_plans:
			if leaf_smiles:
				if self.has_mpn:
					leaf_feats = self.r_embedding(leaf_smiles)
				else:
					leaf_ids = [self.reactantDic.get_index(s) for s in leaf_smiles]
					leaf_feats = self.r_embedding(long_var(leaf_ids))
				H = torch.cat([H, leaf_feats], dim=0)
			cur_mols = H.index_select(0, long_var(mol_idx)).view(-1, MAX_REACTANTS, hidden_size)
			cur_tems_emb = self.t_embedding(long_var(temp_ids))
			o_tems = self.W_t(cur_tems_emb)
			o_mols = self.W_m(cur_mols).sum(dim=1)
			new_h = F.relu(o_tems + o_mols)
			H = torch.cat([H, new_h], dim=0)

		return H.index_select(0, long_var(final_rows))







'''

print("test")
routes, templates = read_multistep_rxns("synthetic_routes.txt")
rxn_tree_batch = [ReactionTree(route) for route in routes[:10]]
reactants = extract_starting_reactants(rxn_tree_batch)

reactantDic = StartingReactants(reactants)
templateDic = Templates(templates)

hidden_size = 10
n_reactants = len(reactants)
n_templates = len(templates)

print(len(reactants), len(templates))

encoder = Encoder( hidden_size, reactantDic, templateDic)
encoder.forward(rxn_tree_batch)

'''












