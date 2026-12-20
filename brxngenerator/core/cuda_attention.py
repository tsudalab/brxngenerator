"""Single-query attention for the packed CUDA training path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _attention(M, Ids, Q, Mask, P, Out, N: tl.constexpr, H: tl.constexpr,
               BN: tl.constexpr, BH: tl.constexpr, AMP: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, BN)
    j = tl.arange(0, BH)
    valid = (i[:, None] < N) & (j[None, :] < H)
    owner = tl.load(Ids + b)
    m = tl.load(M + (owner*N+i[:, None])*H+j[None, :], valid, 0.).to(tl.float32)
    q = tl.load(Q + b*H+j, j < H, 0.).to(tl.float32)
    keep = tl.load(Mask + i, i < N, 1) == 0
    if AMP:
        score = tl.sum(m.to(tl.float16).to(tl.float32) * q.to(tl.float16).to(tl.float32)[None, :], 1)
        score = score.to(tl.float16).to(tl.float32)
    else:
        score = tl.sum(m * q[None, :], 1)
    prob = tl.softmax(tl.where(keep, score, -float('inf')))
    if AMP:
        prob = prob.to(tl.float16).to(tl.float32)
    tl.store(P + b*N+i, prob, i < N)
    tl.store(Out + b*H+j, tl.sum(m * prob[:, None], 0), j < H)


@triton.jit
def _backward(M, Ids, Q, P, Grad, DM, DQ, N: tl.constexpr, H: tl.constexpr,
              BN: tl.constexpr, BH: tl.constexpr, AMP: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, BN)
    j = tl.arange(0, BH)
    valid = (i[:, None] < N) & (j[None, :] < H)
    owner = tl.load(Ids + b)
    offset = (owner*N+i[:, None])*H+j[None, :]
    m = tl.load(M + offset, valid, 0.).to(tl.float32)
    q = tl.load(Q + b*H+j, j < H, 0.).to(tl.float32)
    g = tl.load(Grad + b*H+j, j < H, 0.).to(tl.float32)
    p = tl.load(P + b*N+i, i < N, 0.)
    dp = tl.sum(m * g[None, :], 1)
    if AMP:
        dp = dp.to(tl.float16).to(tl.float32)
        m = m.to(tl.float16).to(tl.float32)
        q = q.to(tl.float16).to(tl.float32)
    ds = p * (dp - tl.sum(dp*p, 0))
    if AMP:
        ds = ds.to(tl.float16).to(tl.float32)
    dm = ds[:, None] * q[None, :]
    if AMP:
        dm = dm.to(tl.float16).to(tl.float32)
    tl.atomic_add(DM + offset, dm + p[:, None]*g[None, :], valid, sem="relaxed")
    tl.store(DQ + b*H+j, tl.sum(ds[:, None]*m, 0), j < H)


class _MemoryGradient(torch.autograd.Function):
    """One gradient buffer for all recurrent reads of the same encoder output."""

    @staticmethod
    def forward(ctx, memory, buffer):
        ctx.buffer = buffer
        return memory.new_zeros(())

    @staticmethod
    def backward(ctx, _):
        return ctx.buffer, None


class _Query(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token, bank, ids, h):
        mem = bank.memory
        b, n, d = len(ids), mem.size(1), mem.size(2)
        h = h.contiguous()
        p = mem.new_empty(b, n)
        out = mem.new_empty(b, d)
        ctx.args = n, d, triton.next_power_of_2(n), triton.next_power_of_2(d), torch.is_autocast_enabled()
        _attention[(b,)](mem, ids, h, bank.mask, p, out, *ctx.args, num_warps=8)
        ctx.save_for_backward(mem, ids, h, p)
        ctx.buffer = bank.buffer
        return out

    @staticmethod
    def backward(ctx, grad):
        mem, ids, h, p = ctx.saved_tensors
        dh = torch.empty_like(h)
        _backward[(len(ids),)](mem, ids, h, p, grad.contiguous(), ctx.buffer, dh,
                               *ctx.args, num_warps=8)
        # The scalar dependency delays reading the buffer until all queries
        # have added their contributions, including repeated route IDs.
        return grad.new_zeros(()), None, None, dh


class Attention:
    def __init__(self, memory, mask):
        self.memory = memory.contiguous()
        self.buffer = torch.zeros_like(self.memory)
        self.token = _MemoryGradient.apply(self.memory, self.buffer)
        self.mask = mask

    def __call__(self, owner, h):
        return _Query.apply(self.token, self, owner, h)
