import torch
import torch.nn as nn
import torch.nn.functional as F


def create_var(tensor, requires_grad = None):
    # Use the single source of truth for device selection
    from ...utils.core import get_device
    device = get_device()

    result = tensor if tensor.device == device else tensor.to(device)
    if requires_grad is not None:
        result = result.requires_grad_(requires_grad)
    # NOTE: no torch.mps.synchronize() here - it forces a host sync on every
    # single tensor creation and dominated the MPS wall time.
    return result

def long_var(values):
    """Build a LongTensor on the active device (avoids a CPU->GPU copy)."""
    from ...utils.core import get_device
    device = get_device()
    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=torch.long)
    return torch.tensor(values, dtype=torch.long, device=device)

def zeros_var(*shape, requires_grad=False):
    """Build a float zero tensor directly on the active device."""
    from ...utils.core import get_device
    out = torch.zeros(*shape, device=get_device())
    return out.requires_grad_(requires_grad)

def index_select_ND(source, dim, index):
	index_size = index.size()
	suffix_dim = source.size()[1:]
	final_size = index_size + suffix_dim
	target = source.index_select(dim, index.view(-1))
	return target.view(final_size)

def GRU(x, h_nei, W_z, W_r, U_r, W_h):
    hidden_size = x.size()[-1]
    sum_h = h_nei.sum(dim=1)
    z_input = torch.cat([x,sum_h], dim=1)
    z = torch.sigmoid(W_z(z_input))

    r_1 = W_r(x).view(-1,1,hidden_size)
    r_2 = U_r(h_nei)
    r = torch.sigmoid(r_1 + r_2)
    
    gated_h = r * h_nei
    sum_gated_h = gated_h.sum(dim=1)
    h_input = torch.cat([x,sum_gated_h], dim=1)
    pre_h = torch.tanh(W_h(h_input))
    new_h = (1.0 - z) * sum_h + z * pre_h
    return new_h


def gru_precompute_x(x, W_z, W_r, W_h):
    """Input-side projections of the GRU, independent of the neighbour states.

    W_z and W_h are Linear(2*hidden, hidden); splitting their weights along the
    input dimension lets the x-half be computed once for all nodes/edges instead
    of once per propagation step. Mathematically identical to GRU().
    """
    h = W_r.out_features
    x_r = F.linear(x, W_r.weight, W_r.bias)
    x_z = F.linear(x, W_z.weight[:, :h], W_z.bias)
    x_h = F.linear(x, W_h.weight[:, :h], W_h.bias)
    return x_r, x_z, x_h


def gru_step(x_proj, h_nei, W_z, U_r, W_h):
    """One GRU step with precomputed input projections (see gru_precompute_x)."""
    x_r, x_z, x_h = x_proj
    h = x_r.size(-1)
    sum_h = h_nei.sum(dim=1)
    z = torch.sigmoid(x_z + F.linear(sum_h, W_z.weight[:, h:]))
    r = torch.sigmoid(x_r.unsqueeze(1) + U_r(h_nei))
    sum_gated_h = (r * h_nei).sum(dim=1)
    pre_h = torch.tanh(x_h + F.linear(sum_gated_h, W_h.weight[:, h:]))
    return sum_h + z * (pre_h - sum_h)
def attention(encoder_outputs, hiddens):
    # encoder_outputs: tensor (B, n_nodes, hidden) or list of (n_nodes, hidden) tensors
    if isinstance(encoder_outputs, (list, tuple)):
        encoder_hidden_outs = torch.stack(encoder_outputs, dim=0)
    else:
        encoder_hidden_outs = encoder_outputs
    hiddens = hiddens.unsqueeze(1) # hidden: B x 1 x d
    t_hiddens = torch.transpose(hiddens, 1, 2) # hidden: B x d x 1
    s = torch.bmm(encoder_hidden_outs, t_hiddens) # B x n x 1
    attention_weight = F.softmax(s, dim=1)
    unsq_weight = attention_weight[:,:, 0].unsqueeze(2)
    weighted_outputs = encoder_hidden_outs * unsq_weight
    weighted_sum = torch.sum(weighted_outputs, axis=1)

    return weighted_sum


def float_var(values):
    """Build a float tensor on the active device."""
    from ...utils.core import get_device
    device = get_device()
    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=torch.float)
    return torch.tensor(values, dtype=torch.float, device=device)
