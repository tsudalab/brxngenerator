# binary_vae_utils.py

import sys
from abc import ABC, abstractmethod
import os
from tqdm import tqdm
import torch
import torch.nn.functional as F
import rdkit
from rdkit.Chem import QED, MolFromSmiles
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np
from sklearn.metrics import r2_score


from ..chemistry.reactions.reaction_utils import get_qed_score, get_clogp_score
# [ECC] Import ECC utilities for latent processing
from .ecc import create_ecc_codec, extract_info_bits

class TorchFM(nn.Module):
    def __init__(self, n=None, k=None):
        super().__init__()
        self.factor_matrix = nn.Parameter(torch.randn(n, k), requires_grad=True)
        self.lin = nn.Linear(n, 1)

    def forward(self, x):
        out_1 = torch.matmul(x, self.factor_matrix).pow(2).sum(1, keepdim=True)
        out_2 = torch.matmul(x.pow(2), self.factor_matrix.pow(2)).sum(1, keepdim=True)
        out_inter = 0.5 * (out_1 - out_2)
        out_lin = self.lin(x)
        out = out_inter + out_lin
        return out
    
    def to_qubo(self):
        # Preserve the public padded matrix and separate intercept.
        q = np.pad(_build_qubo_matrix(self), ((0, 1), (0, 1)))
        f_E = self.lin.bias.detach().cpu().numpy().flatten()
        return (q, f_E)


class BaseQuboSolver(ABC):
    @abstractmethod
    def solve(self, model: TorchFM):
        pass


def _build_qubo_matrix(model: TorchFM):
    """QUBO matrix Q such that the surrogate objective is x^T Q x.

    Shared by every solver so they all optimise the exact same objective.
    """
    V = model.factor_matrix.detach().cpu().numpy()
    W = model.lin.weight.detach().cpu().numpy().flatten()
    Q = 0.5 * (V @ V.T)
    np.fill_diagonal(Q, W)
    return Q


def _build_qubo_tensor(model: TorchFM, device=None, dtype=torch.float32):
    """Same QUBO matrix as :func:`_build_qubo_matrix`, built on a device."""
    param = next(model.parameters())
    device = device or param.device
    V = model.factor_matrix.detach().to(device=device, dtype=dtype)
    W = model.lin.weight.detach().to(device=device, dtype=dtype).flatten()
    Q = 0.5 * (V @ V.T)
    idx = torch.arange(Q.shape[0], device=device)
    Q = Q.clone()
    Q[idx, idx] = W
    return Q


class IsingMachineSolver(BaseQuboSolver):
    """Local Ising-machine style QUBO solver on the model's device (MPS / CUDA / CPU).

    Maximises x^T Q x over x in {0,1}^n with vectorised multi-start simulated
    annealing: all restarts are kept in a single (n_restarts, n) tensor so the
    whole annealing loop runs on the device with no host round-trips.
    No external solver or licence is required.
    """

    def __init__(self, n_restarts=64, n_steps=2000, t_init=1.0, t_final=1e-3, seed=0, device=None):
        self.n_restarts = n_restarts
        self.n_steps = n_steps
        self.t_init = t_init
        self.t_final = t_final
        self.seed = seed
        self.device = torch.device(device) if device is not None else None

    def solve(self, model: TorchFM):
        device = self.device or next(model.parameters()).device
        Q = _build_qubo_tensor(model, device=device)
        return self.solve_matrix(Q)

    def solve_matrix(self, Q):
        """Maximize a symmetric quadratic objective, including explicit penalties."""
        device = self.device or Q.device
        Q = Q.detach().to(device=device, dtype=torch.float32)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1] or not Q.shape[0]:
            raise ValueError("Q must be a nonempty square matrix")
        Q = (Q + Q.T) * 0.5
        n = Q.shape[0]
        R = self.n_restarts
        # CPU generator keeps the random stream identical across devices (MPS has no Generator)
        rng = torch.Generator(device="cpu").manual_seed(int(self.seed))

        x = torch.randint(0, 2, (R, n), generator=rng).to(device=device, dtype=torch.float32)
        qx = x @ Q
        energy = (x * qx).sum(dim=1)
        best_x = x.clone()
        best_e = energy.clone()
        diag = Q.diagonal().contiguous()

        for step in range(self.n_steps):
            T = self.t_init * (self.t_final / self.t_init) ** (step / max(1, self.n_steps - 1))
            k = torch.randint(0, n, (R,), generator=rng).to(device)
            kcol = k.unsqueeze(1)
            xk = x.gather(1, kcol).squeeze(1)
            qxk = qx.gather(1, kcol).squeeze(1)
            qkk = diag.index_select(0, k)
            # E(x) = sum_ij Q_ij x_i x_j; flipping bit k changes
            # E by (1 - 2 x_k) * (2 (Q x)_k + Q_kk (1 - 2 x_k)).
            delta = (1.0 - 2.0 * xk) * (2.0 * qxk + qkk * (1.0 - 2.0 * xk))
            noise = torch.rand(R, generator=rng).to(device)
            accept = (delta >= 0.0) | (noise < torch.exp(torch.clamp(delta / max(T, 1e-12), max=0.0)))

            new_xk = torch.where(accept, 1.0 - xk, xk)
            dx = new_xk - xk
            qx = qx + dx.unsqueeze(1) * Q.index_select(1, k).transpose(0, 1)
            x = x.scatter(1, kcol, new_xk.unsqueeze(1))
            energy = (x * qx).sum(dim=1)

            better = energy > best_e
            best_x = torch.where(better.unsqueeze(1), x, best_x)
            best_e = torch.where(better, energy, best_e)

        e_max, idx = best_e.max(dim=0)
        solutions = best_x[idx].cpu().numpy().reshape(1, -1)
        energies = np.array([float(e_max.cpu())])
        return solutions, energies


class GurobiQuboSolver(BaseQuboSolver):
    """Optional Gurobi solver. Requires gurobipy and a valid licence."""

    def __init__(self, options=None):
        import gurobipy as gp
        self.gp = gp
        env_params = options or {}
        cloud_params = {k: v for k, v in env_params.items() if k in ["WLSACCESSID", "WLSSECRET", "LICENSEID"]}
        if cloud_params:
            print("Using Gurobi with provided parameters (Cloud/Env).")
            self.gurobi_env = gp.Env(params=cloud_params)
        else:
            print("Using Gurobi with local license or defaults.")
            self.gurobi_env = gp.Env()

    def solve(self, model: TorchFM):
        gp = self.gp
        Q_dense = _build_qubo_matrix(model)

        m = gp.Model("qubo_fm", env=self.gurobi_env)
        m.setParam('OutputFlag', 0)
        n_vars = Q_dense.shape[0]
        x = m.addMVar(shape=n_vars, vtype=gp.GRB.BINARY, name="x")

        m.setObjective(x @ Q_dense @ x, gp.GRB.MAXIMIZE)
        m.optimize()

        if m.status == gp.GRB.OPTIMAL:
            solutions = x.X.reshape(1, -1)
            energies = np.array([m.objVal])
            return solutions, energies
        else:
            print("Gurobi did not find an optimal solution. Status code:", m.status)
            return np.array([]), np.array([])


class FactorizationMachineSurrogate:
    def __init__(self, n_binary, k_factors, lr, decay_weight, batch_size, max_epoch, patience, param_init, cache_dir, prop, client, random_seed, device):
        self.device = device
        self.n_binary = n_binary
        self.k_factors = k_factors
        self.lr = lr
        self.decay_weight = decay_weight
        self.batch_size = batch_size
        self.max_epoch = max_epoch
        self.patience = patience
        self.param_init = param_init
        self.cache_dir = cache_dir
        self.prop = prop
        self.client = client
        self.random_seed = random_seed
        self.model = TorchFM(self.n_binary, self.k_factors).to(self.device)

    def train(self, X_train, y_train, X_test, y_test):
        os.makedirs(self.cache_dir, exist_ok=True)
        model = self.model
        for param in model.parameters():
            if param.dim() == 1: nn.init.constant_(param, 0)
            else: nn.init.uniform_(param, -self.param_init, self.param_init)

        # Keep the split resident and gather shuffled batches with one tensor index.
        x, y = X_train.to(self.device), y_train.to(self.device)
        xt, yt = X_test.to(self.device), y_test.to(self.device)
        if not len(x) or not len(xt):
            raise ValueError("Both FM splits must be nonempty")

        from .binary_fm import BinaryAdam
        binary = (x.device.type == "cpu" and bool(((x == 0) | (x == 1)).all())
                  and bool(((xt == 0) | (xt == 1)).all()))
        if binary:
            optimizer = BinaryAdam(model, self.lr, self.decay_weight)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.decay_weight)
        criterion = nn.MSELoss()
        best_state = None
        lowest_error, best_epoch = float('inf'), 0

        for epoch in range(self.max_epoch):
            model.train()
            order = torch.randperm(len(x)).to(self.device)
            for idx in order.split(self.batch_size):
                batch_x, batch_y = x.index_select(0, idx), y.index_select(0, idx)
                if binary:
                    optimizer.update(batch_x, batch_y)
                    continue
                optimizer.zero_grad()
                out = model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                predict = optimizer.predict if binary else model
                y_hat_test = torch.cat([predict(batch) for batch in xt.split(self.batch_size)])
                epoch_error = criterion(yt, y_hat_test).item()
                if epoch % 100 == 0:
                    r2_test = r2_score(y_test.cpu().numpy(), y_hat_test.cpu().numpy()) if len(y_test) > 1 else float("nan")
                    print(f"Model -- Epoch {epoch} error on validation set: {epoch_error:.4f}, r2 on validation set: {r2_test:.4f}")

                if epoch_error < lowest_error:
                    model_path = os.path.join(self.cache_dir, f"fm_model-{self.prop}-{self.client}-dim{self.n_binary}-seed{self.random_seed}")
                    best_state = (optimizer.state_dict() if binary else
                                  {key: value.detach().clone() for key, value in model.state_dict().items()})
                    lowest_error = epoch_error
                    best_epoch = epoch

                if epoch > best_epoch + self.patience:
                    print(f"Model -- Early stopping at epoch {epoch}. Best epoch was {best_epoch} with error {lowest_error:.4f}.")
                    break

        if best_state is None:
            raise RuntimeError("No finite validation loss during FM training")
        torch.save(best_state, model_path)
        self.model.load_state_dict(best_state)
        print("Best torchfm model loaded.")


class MoleculeOptimizer:
    def __init__(self, bvae_model, surrogate_model, qubo_solver, X_train, y_train, X_test, y_test, optimize_num, metric, random_seed, results_dir, logp_paths, device):
        self.device = device
        self.bvae_model = bvae_model.to(self.device)
        self.surrogate = surrogate_model
        self.solver = qubo_solver
        self.X_train, self.y_train = X_train.to(self.device), y_train.to(self.device)
        self.X_test, self.y_test = X_test.to(self.device), y_test.to(self.device)
        self.optimize_num, self.metric, self.random_seed, self.results_dir = optimize_num, metric, random_seed, results_dir
        self.logp_paths = logp_paths
        self.valid_smiles, self.full_rxn_strs, self.new_features = [], [], []

    def optimize(self):
        for i in range(self.optimize_num):
            self.iteration = i
            print(f"--- Starting Optimization Iteration {self.iteration + 1}/{self.optimize_num} ---")
            self.surrogate.train(self.X_train, self.y_train, self.X_test, self.y_test)
            solutions, _ = self.solver.solve(self.surrogate.model)
            if solutions.size == 0:
                print("Solver failed to find a solution. Skipping update.")
                continue
            self._update(solutions)

    def _update(self, solution):
        print('========Updating dataset with new solutions=========')
        binary_new = torch.from_numpy(solution).to(torch.float).to(self.device)
        print("Shape of new binary vector:", binary_new.shape)
        
        res = self.decode_many_times(binary_new[0]) # Assuming single solution
        if not res:
            print('========Decoding failed to produce valid molecules.=========')
            return

        new_smiles, new_rxn_strs = [], []
        for smiles, rxn_str in res:
            if smiles and smiles not in self.valid_smiles:
                self.valid_smiles.append(smiles)
                new_smiles.append(smiles)
                new_rxn_strs.append(rxn_str)
        
        if not new_smiles:
            print("No new valid molecules generated.")
            return

        print(f"Generated {len(new_smiles)} new unique and valid molecules.")
        self.new_features.append(binary_new) # Storing the feature vector
        
        scores = self.calculate_scores(new_smiles)
        if not scores:
            print("No valid scores could be calculated.")
            return

        # Use average score of newly generated molecules for the new data point
        avg_score = torch.tensor([[np.mean(scores)]], dtype=torch.float32, device=self.device)
        
        self.X_train = torch.cat([self.X_train, binary_new], dim=0)
        self.y_train = torch.cat([self.y_train, avg_score], dim=0)
        print('========Training set updated. New size:', self.X_train.shape[0])

        self.write_results(new_smiles, new_rxn_strs, scores)
    
    def calculate_scores(self, smiles_list):
        scores = []
        if self.metric == "logp":
            logP_values, SA_scores, cycle_scores = [np.loadtxt(p) for p in self.logp_paths.values()]
            logp_m, logp_s = np.mean(logP_values), np.std(logP_values)
            sascore_m, sascore_s = np.mean(SA_scores), np.std(SA_scores)
            cycle_m, cycle_s = np.mean(cycle_scores), np.std(cycle_scores)
            
        for smiles in smiles_list:
            mol = MolFromSmiles(smiles)
            if mol is None: continue
            if self.metric == "qed":
                scores.append(QED.qed(mol))
            elif self.metric == "logp":
                score = get_clogp_score(smiles, logp_m, logp_s, sascore_m, sascore_s, cycle_m, cycle_s)
                scores.append(score)
        return scores

    def write_results(self, smiles, rxns, scores):
        filename = os.path.join(self.results_dir, f"{self.random_seed}_{self.metric}.txt")
        print("Writing results to:", filename)
        with open(filename, "a") as writer:
            for i in range(len(smiles)):
                line = f"{smiles[i]} {rxns[i]} {scores[i]}"
                writer.write(line + "\n")

    def decode_many_times(self, latent_half):
        prob_decode = True
        binary_size = self.bvae_model.binary_size
        product_list = []

        # latent_half holds the known fragment-tree bits (feature vector of the
        # surrogate). If ECC is enabled it holds information bits -> expand to code bits.
        latent_feat = latent_half.reshape(-1).long()
        ecc_codec = getattr(self.bvae_model, "ecc_codec", None)
        if ecc_codec is not None and latent_feat.numel() != binary_size:
            latent_feat = ecc_codec.encode(latent_feat.unsqueeze(0)).reshape(-1).long()

        if (latent_feat.device.type == "cpu" and latent_feat.numel() == binary_size
                and os.getenv("BRXN_SERIAL_DECODE") != "1"):
            from ..models.decoders.parallel_decode import decode_candidates
            # Small FM batches favour a single CPU thread, whereas the large
            # decoder projections benefit from several. Restore caller settings.
            previous = torch.get_num_threads()
            threads = int(os.getenv("BRXN_DECODE_THREADS", previous))
            if threads == previous:
                return decode_candidates(self.bvae_model, latent_feat)
            try:
                torch.set_num_threads(threads)
                return decode_candidates(self.bvae_model, latent_feat)
            finally:
                torch.set_num_threads(previous)

        total_bits = 2 * binary_size  # fragment-tree bits + reaction-tree bits
        n_pad = total_bits - latent_feat.numel()

        with torch.no_grad():
            for _ in tqdm(range(5000), desc="Decoding Attempts"):
                if len(product_list) > 5: break

                pad = torch.randint(0, 2, (1, n_pad), device=self.device).long()
                if ecc_codec is not None:
                    pad = ecc_codec.encode(pad[:, :ecc_codec.get_info_size(n_pad)])
                latent_full = torch.cat([latent_feat.unsqueeze(0), pad], dim=1)  # (1, 2*binary_size)

                binary = F.one_hot(latent_full, num_classes=2).float().view(1, -1)
                ft_mean, rxn_mean = binary[:, :binary_size*2], binary[:, binary_size*2:]

                generated_tree = self.bvae_model.fragment_decoder.decode(ft_mean, prob_decode)
                g_encoder_output, _ = self.bvae_model.fragment_encoder([generated_tree])
                product, reactions = self.bvae_model.rxn_decoder.decode(rxn_mean, g_encoder_output, prob_decode)

                if product: product_list.append((product, reactions))

        return product_list if product_list else None


class MolData(Dataset):
    def __init__(self, binary, targets):
        self.binary, self.targets = binary, targets
    def __len__(self): return len(self.binary)
    def __getitem__(self, index): return self.binary[index], self.targets[index]


# [ECC] Helper function for ECC-aware latent processing
def extract_latent_info_bits(latent_tensor, ecc_codec=None):
    """
    Extract information bits from latent tensor with optional ECC decoding.
    
    Args:
        latent_tensor: Tensor of shape (batch_size, latent_size) 
        ecc_codec: ECC codec instance (None for no ECC)
        
    Returns:
        Information bits tensor
    """
    if ecc_codec is None:
        return latent_tensor
    else:
        # Decode each sample in the batch
        return extract_info_bits(latent_tensor, ecc_codec)


def prepare_dataset(model, data_pairs, latent_size, metric, logp_paths, ecc_type='none', ecc_R=3):
    print("Preparing dataset. Number of samples:", len(data_pairs))
    if len(data_pairs) < 2:
        raise ValueError("At least two routes are required for the FM split")
    latent_list, score_list = [], []
    
    # [ECC] Initialize ECC codec for latent processing
    ecc_codec = create_ecc_codec(ecc_type, R=ecc_R)
    if ecc_codec is not None:
        print(f"[ECC] Using {ecc_type} with R={ecc_R} for latent processing")

    if metric == "logp":
        logP_values, SA_scores, cycle_scores = [np.loadtxt(p) for p in logp_paths.values()]
        logp_m, logp_s = np.mean(logP_values), np.std(logP_values)
        sascore_m, sascore_s = np.mean(SA_scores), np.std(SA_scores)
        cycle_m, cycle_s = np.mean(cycle_scores), np.std(cycle_scores)

    for data_pair in tqdm(data_pairs, desc="Encoding data and getting scores"):
        latent = model.encode([data_pair])[0]
        latent_list.append(latent)
        smiles = data_pair[1].molecule_nodes[0].smiles
        if metric == "qed":
            score_list.append(get_qed_score(smiles))
        elif metric == "logp":
            score_list.append(get_clogp_score(smiles, logp_m, logp_s, sascore_m, sascore_s, cycle_m, cycle_s))

    latents = torch.stack(latent_list, dim=0)
    scores = np.array(score_list).reshape((-1, 1))
    
    # Use only the first half of the latent vector as per original logic
    half_latents = latents[:, : latent_size // 2]
    
    # [ECC] Apply ECC decoding if enabled to extract information bits
    if ecc_codec is not None:
        # Extract information bits from the first half
        half_latents = extract_latent_info_bits(half_latents, ecc_codec)
        print(f"[ECC] Extracted {half_latents.shape[1]} info bits from {latent_size // 2} code bits")
    
    latents = half_latents.detach().cpu().numpy()
    n = latents.shape[0]
    
    permutation = np.random.permutation(n)
    train_idx, test_idx = permutation[:int(0.9 * n)], permutation[int(0.9 * n):]
    
    X_train, X_test = latents[train_idx, :], latents[test_idx, :]
    y_train, y_test = scores[train_idx], scores[test_idx]
    
    print(f"Dataset prepared. Shapes: X_train={X_train.shape}, y_train={y_train.shape}, X_test={X_test.shape}, y_test={y_test.shape}")
    return X_train, y_train, X_test, y_test
