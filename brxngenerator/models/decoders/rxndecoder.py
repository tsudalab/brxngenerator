import rdkit
import rdkit.Chem as Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import MolFromSmiles, MolToSmiles
from rdkit.Chem import rdmolops
import torch
import torch.nn as nn
from ..networks.nnutils import create_var, long_var, zeros_var, float_var, attention
import math
import torch.nn.functional as F
from rdkit.Chem import rdChemReactions
from collections import deque
from ..networks.mpn import MPN
from ...chemistry.reactions.reaction import MoleculeNode, TemplateNode
from ...chemistry.reactions.reaction_utils import *
from rdkit.Chem import AllChem

def get_template_order(rxn):
	mol_nodes = rxn.molecule_nodes
	tem_nodes = rxn.template_nodes

	order={}
	root = tem_nodes[0]
	queue = deque([root])
	visisted = set([root.id])
	root.depth = 0
	order[0] =[root.id]
	
	while len(queue) > 0:
		x = queue.popleft()
		for y in x.children:
			if len(y.children) == 0: # starting molecule
				continue
			template = y.children[0] 
			if template.id not in visisted:
				queue.append(template)
				visisted.add(template.id)
				template.depth = x.depth + 1
				if template.depth not in order:
					order[template.depth] = [template.id]
				else:
					order[template.depth].append(template.id)
	return order




class RXNDecoder1(nn.Module):
	def __init__(self, hidden_size, latent_size, reactantDic, templateDic, r_embedding=None, t_embedding=None):
		super(RXNDecoder1, self).__init__()
		self.hidden_size = hidden_size
		self.latent_size = latent_size
		self.reactantDic = reactantDic
		self.templateDic = templateDic
		if r_embedding is None:
			self.r_embedding = nn.Embedding(self.reactantDic.size(), hidden_size)
		else:
			self.r_embedding = r_embedding
		if t_embedding is None:
			self.t_embedding = nn.Embedding(self.templateDic.size(), hidden_size)
		else:
			self.t_embedding = t_embedding


		self.W_root = nn.Linear(self.latent_size, self.hidden_size)
		self.W_template = nn.Linear(self.latent_size+self.hidden_size*2, self.templateDic.size())
		self.W_reactant = nn.Linear(self.latent_size + 4 * self.hidden_size, self.hidden_size)
		self.W_starting_react = nn.Linear(self.latent_size + 3 * self.hidden_size, self.reactantDic.size())
		self.W_is_leaf = nn.Linear(self.latent_size + 3 * self.hidden_size, 1)


		self.molecule_loss = nn.MSELoss(reduction='sum')
		self.is_leaf_loss = nn.BCEWithLogitsLoss(reduction='sum')
		self.starting_react_loss = nn.CrossEntropyLoss(reduction='sum')
		self.template_loss = nn.CrossEntropyLoss(reduction='sum')
		self.stop_loss = nn.BCEWithLogitsLoss(reduction='sum')

	def forward(self, rxn_tree_batch, latent_vecs, encoder_outputs):
		orders = []
		B = len(rxn_tree_batch)
		for rxn_tree in rxn_tree_batch:
			order = get_template_order(rxn_tree)
			orders.append(order)
		max_depth = max([len(order) for order in orders])

		target_molecules = []
		target_templates =[]

		is_leaf ={}
		leaf_nodes ={}

		for rxn_id in range(len(rxn_tree_batch)):
			molecule_nodes = rxn_tree_batch[rxn_id].molecule_nodes
			template_nodes = rxn_tree_batch[rxn_id].template_nodes
			for ind, molecule_node in enumerate(molecule_nodes):
				target_molecules.append(molecule_node.smiles)

				if len(molecule_node.children) == 0:
					is_leaf[(rxn_id, ind)] = 1
					leaf_nodes[(rxn_id, ind)] = self.reactantDic.get_index(molecule_node.smiles)
				else:

					is_leaf[(rxn_id, ind)] = 0
					if molecule_node.id ==0:
						continue
					leaf_nodes[(rxn_id, ind)] = self.reactantDic.get_index("unknown")
			for template_node in template_nodes:
				target_templates.append(self.templateDic.get_index(template_node.template))
		target_mol_embeddings = self.r_embedding(target_molecules)
		i=0
		h_target ={}
		l_target ={}
		for rxn_id in range(len(rxn_tree_batch)):
			for j in range(len(rxn_tree_batch[rxn_id].molecule_nodes)):
				h_target[(rxn_id, j)] = target_mol_embeddings[i]
				i+=1
		i=0
		for rxn_id in range(len(rxn_tree_batch)):
			for j in range(len(rxn_tree_batch[rxn_id].template_nodes)):
				l_target[(rxn_id, j)] = target_templates[i]
				i+=1

		root_embeddings = self.W_root(latent_vecs)
		root_embeddings = nn.ReLU()(root_embeddings)


		h_pred={}# vectors for molecule nodes
		l_pred={}# vectors for template nodes
		logits_pred={}
		
		for rxn_id in range(B):
			h_pred[(rxn_id, 0)] = root_embeddings[rxn_id]


		debug=[]
		debug_tempaltes = []

		
		template_loss = 0.0



		for t in range(max_depth):
			template_targets =[]
			template_ids = []
			rxn_ids = []
			template2reactants = {}
			for i, order in enumerate(orders):
				if t < len(order):
					template_ids.extend(order[t])
					rxn_ids.extend([i]*len(order[t]))

			cur_hiddens = []
			cur_latents =[]
			n_reactants = []
			cur_enc_outputs_t =[]


			for template_id, rxn_id in zip(template_ids, rxn_ids):
				cur_enc_outputs_t.append(encoder_outputs[rxn_id])
				template_node = rxn_tree_batch[rxn_id].template_nodes[template_id]
				product_id = template_node.parents[0].id
				cur_hiddens.append(h_pred[(rxn_id, product_id)])
				cur_latents.append(latent_vecs[rxn_id])
				template_targets.append(self.templateDic.get_index(template_node.template))
				template2reactants[(rxn_id, template_id)] = []
				for child in template_node.children:
					template2reactants[(rxn_id, template_id)].append(child.id)
				n_reactants.append(len(template_node.children))

			cur_hiddens = torch.stack(cur_hiddens, dim=0)
			cur_latents = torch.stack(cur_latents, dim = 0)
			context = attention(cur_enc_outputs_t, cur_hiddens)
			input = torch.cat([cur_latents, cur_hiddens, context], dim=1)
			logits = self.W_template(input)
			

			i=0
			for template_id, rxn_id in zip(template_ids, rxn_ids):
				logits_pred[(rxn_id, template_id)] = logits[i]
				i+=1
			
			


			output = F.gumbel_softmax(logits, tau=0.5, hard=True, eps=1e-10, dim=-1)
			_, ind = output.max(dim=-1)
			template_vecs = long_var(ind.cpu())


			template_vecs = self.t_embedding(template_vecs)
			i = 0
			for template_id, rxn_id in zip(template_ids, rxn_ids):
				l_pred[(rxn_id, template_id)] = template_vecs[i]
				i+=1


			max_n_reactants = max(n_reactants)
			for n in range(max_n_reactants):
				rxn_tem_mols= []
				prev_vectors_t = []
				latent_vectors_t = []
				product_vectors_t = []
				template_vectors_t = []
				cur_enc_outputs_t=[]
				
				
				for template_id, rxn_id in zip(template_ids, rxn_ids):
					template_node = rxn_tree_batch[rxn_id].template_nodes[template_id]
					if len(template_node.children) > n:
						mol_id = template_node.children[n].id
						product_id = template_node.parents[0].id
						rxn_tem_mols.append((rxn_id, template_id, mol_id))

						latent_vectors_t.append(latent_vecs[rxn_id])
						product_vectors_t.append(h_pred[(rxn_id, product_id)])
						cur_enc_outputs_t.append(encoder_outputs[rxn_id])
						template_vectors_t.append(l_target[(rxn_id, template_id)])
						if n == 0:
							prev_vectors_t.append(zeros_var(self.hidden_size))
						else:
							prev_mol_id = template_node.children[n-1].id
							prev_vectors_t.append(h_pred[(rxn_id, prev_mol_id)])
				prev_vectors_t = torch.stack(prev_vectors_t, dim=0)
				latent_vectors_t = torch.stack(latent_vectors_t, dim = 0)
				product_vectors_t = torch.stack(product_vectors_t, dim=0)
				template_vectors_t = self.t_embedding(long_var(template_vectors_t))
				context = attention(cur_enc_outputs_t, product_vectors_t)
				cur_input = torch.cat([prev_vectors_t,latent_vectors_t, product_vectors_t, template_vectors_t, context], dim=1)
				cur_output = self.W_reactant(cur_input)
				cur_output = nn.ReLU()(cur_output)



				for i in range(len(rxn_tem_mols)):
					rxn_id, template_id, mol_id = rxn_tem_mols[i]
					h_pred[(rxn_id, mol_id)] = cur_output[i]
		starting_react_vecs=[]
		starting_react_ids =[]
		latents =[]
		product_vecs = []
		template_vecs =[]
		for rxn_id, mol_id in leaf_nodes.keys():
			molecule_nodes = rxn_tree_batch[rxn_id].molecule_nodes
			template_id = molecule_nodes[mol_id].parents[0].id
			product_id = molecule_nodes[mol_id].parents[0].parents[0].id
			starting_react_vecs.append(h_pred[(rxn_id, mol_id)])
			starting_react_ids.append(leaf_nodes[(rxn_id, mol_id)])
			latents.append(latent_vecs[rxn_id])
			template_vecs.append(l_pred[(rxn_id, template_id)])
			product_vecs.append(h_pred[(rxn_id, product_id)])
		latents = torch.stack(latents, dim = 0)
		template_vecs =torch.stack(template_vecs, dim=0)
		product_vecs = torch.stack(product_vecs, dim=0)
		starting_react_vecs = torch.stack(starting_react_vecs, dim=0)
		starting_react_vecs = torch.cat([latents, starting_react_vecs, template_vecs, product_vecs],dim=1)
		starting_react_vecs = self.W_starting_react(starting_react_vecs)
		starting_react_ids = long_var(starting_react_ids)
		starting_react_loss = self.starting_react_loss(starting_react_vecs, starting_react_ids)
		starting_react_vecs = F.softmax(starting_react_vecs, dim=1)
		_, starting_react_vecs = starting_react_vecs.max(dim=-1)
		starting_react_correct = (starting_react_vecs == starting_react_ids).float().sum()

		tem_targets = []
		tem_pred = []
		for rxn_id in range(len(rxn_tree_batch)):
			template_nodes = rxn_tree_batch[rxn_id].template_nodes
			for tem_id, tem_node in enumerate(template_nodes):
				tem_targets.append(l_target[(rxn_id, tem_id)])
				tem_pred.append(logits_pred[(rxn_id,tem_id)])
		tem_pred = torch.stack(tem_pred,dim=0)
		tem_targets = long_var(tem_targets)
		template_loss = self.template_loss(tem_pred, tem_targets)
		output = F.softmax(tem_pred, dim=1)
		_, output = output.max(dim=-1)
		correct = (output == tem_targets).float().sum()


		return 0.0,template_loss/len(rxn_tree_batch), starting_react_loss/len(rxn_tree_batch), correct/tem_targets.shape[0], starting_react_correct/starting_react_vecs.shape[0]




class RXNDecoder(nn.Module):
	def __init__(self, hidden_size, latent_size, reactantDic, templateDic, molecule_embedding=None, template_embedding=None, mpn = None):
		super(RXNDecoder, self).__init__()
		self.hidden_size = hidden_size
		self.latent_size = latent_size
		self.reactantDic = reactantDic
		self.templateDic = templateDic

		if template_embedding is None:
			self.template_embedding = nn.Embedding(self.templateDic.size(), self.hidden_size)
		else:
			self.template_embedding = template_embedding

		if molecule_embedding is None:
			self.molecule_embedding = nn.Embedding(self.reactantDic.size(), self.hidden_size)
		else:
			self.molecule_embedding = molecule_embedding
		if mpn is None:
			self.mpn = MPN(self.hidden_size, 2)
		else:
			self.mpn = mpn

		self.molecule_distance_loss = nn.MSELoss(reduction='sum')
		self.template_loss = nn.CrossEntropyLoss(reduction='sum')
		self.molecule_label_loss = nn.CrossEntropyLoss(reduction='sum') 

		self.W_root = nn.Linear(self.latent_size, self.hidden_size)
		self.W_template = nn.Linear(2 * self.hidden_size + self.latent_size, self.templateDic.size())
		self.W_reactant = nn.Linear(3 * self.hidden_size + self.latent_size, self.hidden_size)
		self.W_reactant_out = nn.Linear(2 * self.hidden_size + self.latent_size, self.hidden_size)
		self.W_label = nn.Linear(self.hidden_size, self.reactantDic.size())



		self.gru = nn.GRU(3 * self.hidden_size + self.latent_size, self.hidden_size, dropout=0.0)  # dropout=0 when num_layers=1
		self.gru_template = nn.GRU(1 * self.hidden_size + self.latent_size, self.hidden_size, dropout=0.0)  # dropout=0 when num_layers=1


	def decode_many_time(self, latent_vector, encoder_outputs, n):
		results =[]
  
		for i in range(n):
      
			res1, res2 = self.decode(latent_vector, encoder_outputs)
   
			if res1 != None:
				return res1, res2

		return None, None


	def decode(self, latent_vector, encoder_outputs, prob_decode=True):
     
		root_embedding = self.W_root(torch.cat([latent_vector], dim=1))
		root_embedding = nn.ReLU()(root_embedding)

		molecule_labels ={}
		template_labels ={}
		molecule_hs ={}
		template_hs ={}
		
		queue = deque([])
		molecule_nodes =[]
		template_nodes =[]
		molecule_counter = 0
		template_counter = 0
		tree_root = MoleculeNode("", molecule_counter)
		molecule_hs[molecule_counter] = root_embedding
		molecule_nodes.append(tree_root)
		molecule_labels[molecule_counter] = self.reactantDic.get_index("unknown")
		molecule_counter += 1


		product_vector = molecule_hs[0]
		context = attention(encoder_outputs, product_vector)
		prev_xs = torch.cat([latent_vector, context], dim=1).unsqueeze(0)
		os, hs = self.gru_template(prev_xs, product_vector.unsqueeze(0))
		hs = hs[0,:,:]

		context = attention(encoder_outputs, hs)
		logits = self.W_template(torch.cat([latent_vector, context, hs], dim=1))
		output = F.softmax(logits, dim=1)
		if prob_decode:
			template_type = torch.multinomial(output[0], 1)
		else:
			_, template_type = torch.max(output, dim=1)
		template_node = TemplateNode("", template_counter)
		template_node.template_type = template_type
		template_node.parents.append(tree_root)
		tree_root.children.append(template_node)
		template_nodes.append(template_node)
		template_hs[template_counter] = hs
		template_labels[template_counter] = template_type
		template_counter += 1

		n_reactants = self.templateDic.get_n_reacts(template_type.item())
		product_id = template_node.parents[0].id
		for n in range(n_reactants):
			if n == 0:
				cpu_data = template_node.template_type.cpu()  # Move the template ID to CPU.
				temp_id = long_var(cpu_data)
				# temp_id = long_var(template_node.template_type)
				pre_xs = self.template_embedding(temp_id)
				pre_hs = template_hs[template_node.id]
			else:
				prev_mol_id = template_node.children[n-1].id
				mol_label =molecule_labels[prev_mol_id]
				pre_xs = self.molecule_embedding(mol_label)
				pre_hs = molecule_hs[prev_mol_id]
			context = attention(encoder_outputs, pre_hs)
			pre_xs = torch.cat([latent_vector, context, pre_xs, molecule_hs[product_id]], dim=1)
			os, hs = self.gru(pre_xs.unsqueeze(0), pre_hs.unsqueeze(0))
			hs = hs[0,:,:]
			molecule_hs[molecule_counter] = hs
			context = attention(encoder_outputs, hs)
			input = torch.cat([latent_vector, context, hs], dim = 1)
			output = nn.ReLU()(self.W_reactant_out(input))
			output = self.W_label(output)
			output = F.softmax(output, dim=1)
			
			if prob_decode:
				label = torch.multinomial(output[0], 1)
			else:
				_, label = torch.max(output, dim=1)
			molecule_labels[molecule_counter] = label
			reactant_node = MoleculeNode("", molecule_counter)
			reactant_node.parents.append(template_node)
			template_node.children.append(reactant_node)
			queue.append(reactant_node)
			molecule_counter+=1
		count =1
		while len(queue)> 0:
			count +=1
			if count > 20:
				return None, None
			cur_molecule_node = queue.popleft()
			molecule_nodes.append(cur_molecule_node)
			template_node = cur_molecule_node.parents[0]
			pre_molecule_node = template_node.parents[0]

			temp_id = template_node.id
			pre_molecule_id = pre_molecule_node.id

			cur_molecule_vec = molecule_hs[cur_molecule_node.id]
			pre_molecule_vec = molecule_hs[pre_molecule_node.id]
			template_vec = template_hs[template_node.id]

			context = attention(encoder_outputs, cur_molecule_vec)
			input = torch.cat([latent_vector, context, cur_molecule_vec], dim=1)
			output = nn.ReLU()(self.W_reactant_out(input))
			output = self.W_label(output)
			output = F.softmax(output, dim=1)
			if prob_decode:
				output = torch.multinomial(output[0], 1)
			else:
				_, output = torch.max(output, dim=1)
			if output.item()== self.reactantDic.size()-1:
				context = attention(encoder_outputs, cur_molecule_vec)
				pre_xs  = torch.cat([latent_vector, context], dim=1).unsqueeze(0)
				os, hs = self.gru_template(pre_xs, cur_molecule_vec.unsqueeze(0))
				hs = hs[0,:,:]

				context = attention(encoder_outputs, hs)
				logits = self.W_template(torch.cat([latent_vector, context, hs], dim=1))
				output = F.softmax(logits, dim=1)
				_, template_type = torch.max(output, dim=1)

				template_node = TemplateNode("", template_counter)
				template_node.parents.append(cur_molecule_node)
				template_node.template_type = template_type
				cur_molecule_node.children.append(template_node)
				template_nodes.append(template_node)
				template_labels[template_counter] = template_type
				template_hs[template_counter] = hs
				n_reactants = self.templateDic.get_n_reacts(template_type.item())
				for n in range(n_reactants):
					if n==0:
						cpu_data = template_node.template_type.cpu()  # Move the template ID to CPU.
						temp_id = long_var(cpu_data)
						# temp_id = long_var(template_node.template_type)
						pre_xs = self.template_embedding(temp_id)
						pre_hs = template_hs[template_node.id]
					else:
						prev_mol_id = template_node.children[n-1].id
						mol_label =molecule_labels[prev_mol_id]
						pre_xs = self.molecule_embedding(mol_label)
						pre_hs = molecule_hs[prev_mol_id]
					context = attention(encoder_outputs, pre_hs)
					pre_xs = torch.cat([latent_vector, context, pre_xs, cur_molecule_vec], dim=1)
					os, hs = self.gru(pre_xs.unsqueeze(0), pre_hs.unsqueeze(0))
					hs = hs[0,:,:]
					molecule_hs[molecule_counter] = hs
					context = attention(encoder_outputs, hs)
					input = torch.cat([latent_vector, context, hs], dim = 1)
					output = nn.ReLU()(self.W_reactant_out(input))
					output = self.W_label(output)
					output = F.softmax(output, dim=1)
					
					if prob_decode:
						label = torch.multinomial(output[0], 1)
					else:
						_, label = torch.max(output, dim=1)
					molecule_labels[molecule_counter] = label
					reactant_node = MoleculeNode("", molecule_counter)
					reactant_node.parents.append(template_node)
					template_node.children.append(reactant_node)

					queue.append(reactant_node)
					molecule_counter+=1
				template_counter +=1
			else:
				cur_molecule_node.reactant_id = output[0].item()



		node2smiles ={}
		root = template_nodes[0]
		queue = deque([root])
		visited = set([root.id])
		root.depth = 0
		order ={}
		order[0] = [root.id]
		while len(queue) > 0:
			x = queue.popleft()
			for y in x.children:
				if len(y.children) == 0:
					continue
				template = y.children[0]
				if template.id not in visited:
					queue.append(template)
					visited.add(template.id)
					template.depth = x.depth + 1
					if template.depth not in order:
						order[template.depth] = [template.id]
					else:
						order[template.depth].append(template.id)
		max_depth = len(order) - 1
		for t in range(max_depth, -1, -1):
			for template_id in order[t]:
				template_node = template_nodes[template_id]
				template_type = template_node.template_type.item()
				template = self.templateDic.get_template(template_type)
				reactants = []
				for reactant_node in template_node.children:
					if len(reactant_node.children) == 0:
						reactant = self.reactantDic.get_reactant(reactant_node.reactant_id)
						reactants.append(reactant)
						node2smiles[reactant_node.id] = reactant
					else:
						reactant = node2smiles[reactant_node.id]
						reactants.append(reactant)
				possible_templates = reverse_template(template)
				possible_products = []
				reacts = [Chem.MolFromSmiles(reactant) for reactant in reactants]
				for template in possible_templates:
					rxn = rdChemReactions.ReactionFromSmarts(template)
					AllChem.SanitizeRxn(rxn)
					products = rxn.RunReactants(reacts)
					if len(products) > 0:
						n = len(products)
						for i in range(n):
							product = products[i]
							possible_products.append(product[0])
				if len(possible_products) > 0:
					product_id = template_node.parents[0].id
					node2smiles[product_id] = Chem.MolToSmiles(possible_products[0])
				else:
					success = False
					return None, None
		str_reactions=[]
		for t in range(len(order)):
			for template_id in order[t]:
				template_node = template_nodes[template_id]
				template_type = template_node.template_type.item()
				template = self.templateDic.get_template(template_type)
				reactants =[]
				for reactant_node in template_node.children:
					reactant = node2smiles[reactant_node.id]
					reactants.append(reactant)
				product_id = template_node.parents[0].id
				product = node2smiles[product_id]
				reactants =".".join(reactants)
				reaction = "*".join([product, reactants, template])
				str_reactions.append(reaction)
		str_reactions = " ".join(str_reactions)
		return node2smiles[0], str_reactions


	def forward(self, rxn_tree_batch, latent_vectors, encoder_outputs):
		template_loss = 0
		template_acc = 0
		n_templates = 0
		molecule_distance_loss = 0
		n_molecules = 0
		molecule_label_loss = 0
		label_acc = 0

		orders = []
		B = len(rxn_tree_batch)
		for rxn_tree in rxn_tree_batch:
			order = get_template_order(rxn_tree)
			orders.append(order)
		max_depth = max([len(order) for order in orders])

		molecule_labels = {}
		for rxn_id in range(B):
			molecule_nodes = rxn_tree_batch[rxn_id].molecule_nodes
			for ind, molecule_node in enumerate(molecule_nodes):
				if len(molecule_node.children) == 0:
					molecule_labels[(rxn_id, ind)] = self.reactantDic.get_index(molecule_node.smiles)
				else:
					molecule_labels[(rxn_id, ind)] = self.reactantDic.get_index("unknown")

		# ------------------------------------------------------------------
		# [PERF] CPU planning pass: assign dense row ids for every molecule
		# (row 0 = zero padding, rows 1..B = roots) and collect every index
		# list, then pack them into a handful of device transfers. The device
		# loop then only does gathers/index_select instead of stacking
		# per-template Python lists (thousands of tiny kernels on MPS).
		# ------------------------------------------------------------------
		row_pred = {(rxn_id, 0): rxn_id + 1 for rxn_id in range(B)}
		row_cnt = B
		depth_plans = []
		for t in range(max_depth):
			template_ids = []
			rxn_ids = []
			for i, order in enumerate(orders):
				if len(order) > t:
					template_ids.extend(order[t])
					rxn_ids.extend([i] * len(order[t]))
			if not template_ids:
				continue
			template_nodes = [rxn_tree_batch[rxn_id].template_nodes[tid]
			                  for tid, rxn_id in zip(template_ids, rxn_ids)]
			product_rows = [row_pred[(rxn_id, tn.parents[0].id)]
			                for tn, rxn_id in zip(template_nodes, rxn_ids)]
			tem_targets = [self.templateDic.get_index(tn.template) for tn in template_nodes]
			n_reactants = [len(tn.children) for tn in template_nodes]
			T = len(template_nodes)
			n_plans = []
			for n in range(max(n_reactants)):
				active = [j for j in range(T) if n_reactants[j] > n]
				if not active:
					continue
				sel_tn = [template_nodes[j] for j in active]
				sel_rids = [rxn_ids[j] for j in active]
				prev_emb_ids = []
				prev_hs_rows = []
				if n > 0:
					for tn, rid in zip(sel_tn, sel_rids):
						prev_node = tn.children[n - 1]
						if len(prev_node.children) == 0:
							prev_emb_ids.append(self.reactantDic.get_index(prev_node.smiles))
						else:
							prev_emb_ids.append(self.reactantDic.get_index("unknown"))
						prev_hs_rows.append(row_pred[(rid, prev_node.id)])
				target_labels = []
				for tn, rid in zip(sel_tn, sel_rids):
					mol_node = tn.children[n]
					target_labels.append(molecule_labels[(rid, mol_node.id)])
					row_cnt += 1
					row_pred[(rid, mol_node.id)] = row_cnt
				n_plans.append({'active': active, 'prev_emb_ids': prev_emb_ids,
				                'prev_hs_rows': prev_hs_rows, 'target_labels': target_labels})
			depth_plans.append({'rxn_ids': rxn_ids, 'product_rows': product_rows,
			                    'tem_targets': tem_targets, 'n_plans': n_plans})

		# --- pack all integer index lists into a few device transfers ---
		def pack(lists):
			flat = []
			spans = []
			for lst in lists:
				s0 = len(flat)
				flat.extend(lst)
				spans.append((s0, len(flat)))
			return long_var(flat), spans

		all_rxn_ids = [d['rxn_ids'] for d in depth_plans]
		all_prod_rows = [d['product_rows'] for d in depth_plans]
		all_tem_targets = [d['tem_targets'] for d in depth_plans]
		all_active = [p['active'] for d in depth_plans for p in d['n_plans']]
		all_prev_emb = [p['prev_emb_ids'] for d in depth_plans for p in d['n_plans']]
		all_prev_hs = [p['prev_hs_rows'] for d in depth_plans for p in d['n_plans']]
		all_labels = [p['target_labels'] for d in depth_plans for p in d['n_plans']]
		packed_rxn_ids, spans_rxn_ids = pack(all_rxn_ids)
		packed_prod_rows, spans_prod_rows = pack(all_prod_rows)
		packed_tem_targets, spans_tem_targets = pack(all_tem_targets)
		packed_active, spans_active = pack(all_active)
		packed_prev_emb, spans_prev_emb = pack(all_prev_emb)
		packed_prev_hs, spans_prev_hs = pack(all_prev_hs)
		packed_labels, spans_labels = pack(all_labels)

		# ------------------------- device forward -------------------------
		hidden_size = self.hidden_size
		root_embeddings = F.relu(self.W_root(latent_vectors))
		H_pred = torch.cat([zeros_var(1, hidden_size), root_embeddings], dim=0)

		n_idx = 0
		for d_i, plan in enumerate(depth_plans):
			def sl(packed, spans, i):
				s0, s1 = spans[i]
				return packed[s0:s1]
			rxn_ids_dev = sl(packed_rxn_ids, spans_rxn_ids, d_i)
			product_rows_dev = sl(packed_prod_rows, spans_prod_rows, d_i)
			tem_targets_dev = sl(packed_tem_targets, spans_tem_targets, d_i)
			T = len(plan['rxn_ids'])

			product_vectors_t = H_pred.index_select(0, product_rows_dev)
			latent_vectors_t = latent_vectors.index_select(0, rxn_ids_dev)
			cur_enc_outputs = encoder_outputs.index_select(0, rxn_ids_dev)
			context = attention(cur_enc_outputs, product_vectors_t)
			prev_xs = torch.cat([latent_vectors_t, context], dim=1).unsqueeze(0)
			_, hs = self.gru_template(prev_xs, product_vectors_t.unsqueeze(0))
			hs = hs[0, :, :]
			context = attention(cur_enc_outputs, hs)
			logits = self.W_template(torch.cat([latent_vectors_t, context, hs], dim=1))

			tem_vecs = self.template_embedding(tem_targets_dev)
			template_loss = template_loss + self.template_loss(logits, tem_targets_dev)
			output = F.softmax(logits, dim=1)
			_, output = output.max(dim=-1)
			template_acc = template_acc + (output == tem_targets_dev).float().sum()
			n_templates += T

			for n_plan in plan['n_plans']:
				sel = sl(packed_active, spans_active, n_idx)
				sel_latent = latent_vectors_t.index_select(0, sel)
				sel_prod = product_vectors_t.index_select(0, sel)
				sel_enc = cur_enc_outputs.index_select(0, sel)

				if not n_plan['prev_hs_rows']:
					prev_xs_n = tem_vecs.index_select(0, sel)
					prev_hs_n = hs.index_select(0, sel)
				else:
					prev_emb_ids = sl(packed_prev_emb, spans_prev_emb, n_idx)
					prev_hs_rows = sl(packed_prev_hs, spans_prev_hs, n_idx)
					prev_xs_n = self.molecule_embedding(prev_emb_ids)
					prev_hs_n = H_pred.index_select(0, prev_hs_rows)

				context = attention(sel_enc, prev_hs_n)
				prev_xs_cat = torch.cat([sel_latent, context, prev_xs_n, sel_prod], dim=1)
				_, hs_out = self.gru(prev_xs_cat.unsqueeze(0), prev_hs_n.unsqueeze(0))
				hs_n = hs_out[0, :, :]

				H_pred = torch.cat([H_pred, hs_n], dim=0)

				context = attention(sel_enc, hs_n)
				mol_preds = F.relu(self.W_reactant_out(torch.cat([sel_latent, context, hs_n], dim=1)))
				n_molecules += mol_preds.shape[0]

				pred_labels = self.W_label(mol_preds)
				target_labels_dev = sl(packed_labels, spans_labels, n_idx)
				molecule_label_loss = molecule_label_loss + self.molecule_label_loss(pred_labels, target_labels_dev)
				pred_labels = F.softmax(pred_labels, dim=1)
				_, pred_labels = pred_labels.max(dim=-1)
				label_acc = label_acc + (pred_labels == target_labels_dev).float().sum()
				n_idx += 1

		return 0.1 * molecule_distance_loss/n_molecules, template_loss/n_templates, molecule_label_loss/n_molecules, template_acc/n_templates, label_acc/n_molecules




























