"""Swappable recurrent cores.

Contract (everything else in the code base only relies on this):
    class MyCore(RecurrentCore):
        def __init__(self, input_size, cfg): ... set self.output_size, self.state_size
        def forward(self, x_t, state) -> (y_t, new_state)
            x_t [B, input_size], state [B, state_size] (FLAT float tensor), y_t [B, output_size]
        def initial_state(self, batch) -> zeros [B, state_size]
    optional fast path: forward_packed(packed_x, state) -> (packed_y, final_state)
Register with @register_core("name"); select with --core=name.

NOTE Sample Factory stores the state as one flat float32 vector per env and ZEROES it at episode
boundaries, so initial_state must be all-zeros (put any learned init inside forward, e.g. as an
offset added to the state). Structured states (matrices, fast weights) must be flattened/reshaped
inside the core.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence

CORE_REGISTRY = {}


def register_core(name):
    def deco(cls):
        CORE_REGISTRY[name] = cls
        return cls
    return deco


class RecurrentCore(nn.Module):
    output_size: int
    state_size: int

    def initial_state(self, batch, device=None):
        return torch.zeros(batch, self.state_size, device=device)

    def forward(self, x_t, state):
        raise NotImplementedError


@register_core("lstm")
class LSTMCore(RecurrentCore):
    """Stock single-layer nn.LSTM. state = cat(h, c)."""

    def __init__(self, input_size, cfg):
        super().__init__()
        self.hidden = cfg.core_size
        self.lstm = nn.LSTM(input_size, self.hidden, 1)
        self.output_size, self.state_size = self.hidden, 2 * self.hidden

    def _split(self, state):
        h, c = state.unsqueeze(0).split(self.hidden, dim=2)
        return h.contiguous(), c.contiguous()

    def forward(self, x_t, state):
        y, (h, c) = self.lstm(x_t.unsqueeze(0), self._split(state))
        return y.squeeze(0), torch.cat((h, c), dim=2).squeeze(0)

    def forward_packed(self, packed_x, state):  # cuDNN path; nn.LSTM applies sorted_indices to the state itself
        y, (h, c) = self.lstm(packed_x, self._split(state))
        return y, torch.cat((h, c), dim=2).squeeze(0)


def run_packed_generic(core, packed_x, state):
    """Step any RecurrentCore through a PackedSequence using only core.forward (BPTT through all steps)."""
    data, batch_sizes = packed_x.data, packed_x.batch_sizes.tolist()
    if packed_x.sorted_indices is not None:
        state = state.index_select(0, packed_x.sorted_indices)
    outs, off = [], 0
    for bs in batch_sizes:
        y, new = core(data[off:off + bs], state[:bs])
        state = torch.cat((new, state[bs:]), dim=0) if bs < state.shape[0] else new
        outs.append(y)
        off += bs
    if packed_x.unsorted_indices is not None:
        state = state.index_select(0, packed_x.unsorted_indices)
    return PackedSequence(torch.cat(outs, 0), packed_x.batch_sizes, packed_x.sorted_indices, packed_x.unsorted_indices), state


# ---------------------------------------------------------------------------------------------------------------
# Bounded gated delta-rule cores (A5 `gdn`, A3 `hmem`) + the feed-forward reference (`ff`).
#
# A3 and A5 are THE SAME CLASS with one number changed: the write delay d.
#   o_t = S_t^T q_t,   S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t k_t v_t^T
#   A5 (gdn,  d = 0): (k, beta, alpha) come from the CURRENT input x_t  -> standard gated delta rule.
#   A3 (hmem, d > 0): (k, beta, alpha) come from x_{t-d}, the value from x_t -> the pair committed at t is
#                     (situation d steps ago -> what is observed now).
# Everything else (input projection, pre-norm, q/v projections, decay gate, head RMSNorm, output gate,
# state budget, code path, kernel) is identical, so the write rule is the only variable.
#
# PAST-ONLY WRITE: what is committed at t is a function of x_{<=t} only (values) and x_{<=t-d} (keys/gates);
# no candidate/future action ever enters the state.  The d pending (k, beta, log-alpha) triples are carried in
# the state and COUNT toward the state budget.
#
# STATE BUDGET: both cores carry exactly `state_size` floats:
#     budget = heads*dk*dv_ref + d_ref*(heads*dk + 2*heads)          (d_ref = --mem_delay, the A3 delay)
# A3 spends it on a heads x dk x dv_ref matrix plus its pending buffer; A5 has no pending buffer, so it spends
# the whole budget on a LARGER matrix (dv rounded down to a multiple of 16; the remainder stays as unused
# floats, printed by the tests).  A5 therefore gets >= the associative capacity of A3: conservative for us.
# `--mem_equal_params` instead keeps dv identical (exactly equal parameter count, A5 carries dead floats).
#
# IDENTITY AT INIT: y_t = relu(W_in x_t) + gate * W_o rmsnorm(o_t) with `gate` zero-initialised, so at init
# every core (and `ff`) computes exactly the same feed-forward function and the policy starts memoryless.
# RESET: the flat state is all-zeros at an episode boundary (Sample Factory zeroes it); zeros mean S = 0 and
# pending beta = 0 (no write), log-alpha = 0 (no decay), which is exactly "empty memory".
# ---------------------------------------------------------------------------------------------------------------
import math
from torch.nn import functional as F

try:  # flash-linear-attention Triton kernel (GPU only); CPU falls back to the sequential reference below
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
except Exception:  # pragma: no cover
    _fla_gdr = None


def _hp(t):  # high precision: float32 statistics, but honour a float64 module (used by the unit tests)
    return t if t.dtype == torch.float64 else t.float()


class _HeadRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):  # (..., d), float32 statistics
        x = _hp(x)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _delta_rule_torch(q, k, v, g, beta, S0=None):
    """Reference gated delta rule, sequential over T in float32 (same function as the fla kernel).
    q, k (B,T,H,K) L2-normalised; v (B,T,H,V); g (B,T,H) log-decay <= 0; beta (B,T,H) in [0,1).
    Writes at t, then reads at t.  Returns (o (B,T,H,V), S (B,H,K,V))."""
    q, k, v, a, beta = _hp(q), _hp(k), _hp(v), _hp(g).exp(), _hp(beta)
    S = q.new_zeros(q.size(0), q.size(2), q.size(3), v.size(3)) if S0 is None else _hp(S0).clone()
    out = []
    for t in range(q.size(1)):
        S = S * a[:, t, :, None, None]
        u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k[:, t]))
        S = S + k[:, t, :, :, None] * u[:, :, None, :]
        out.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))
    return torch.stack(out, 1), S


def _pad_from_packed(packed_x):
    """PackedSequence -> (padded (B,T,D) in SORTED order, mask (B,T) bool, flat index (B,T), lengths (B,))."""
    data, bs = packed_x.data, packed_x.batch_sizes.to(data_device := packed_x.data.device)
    B, T = int(bs[0]), int(bs.numel())
    offs = torch.cat((bs.new_zeros(1), bs.cumsum(0)[:-1]))
    rows = torch.arange(B, device=data_device)
    lengths = (bs[None, :] > rows[:, None]).sum(1)
    mask = torch.arange(T, device=data_device)[None, :] < lengths[:, None]
    idx = (offs[None, :] + rows[:, None]).clamp(max=data.shape[0] - 1)
    xpad = data[idx.reshape(-1)].view(B, T, -1) * mask[..., None]
    return xpad, mask, idx, lengths


@register_core("ff")
class FFCore(RecurrentCore):
    """Memoryless reference: exactly the feed-forward path of the memory cores (A3/A5 at init == this)."""

    def __init__(self, input_size, cfg):
        super().__init__()
        self.inp = nn.Linear(input_size, cfg.core_size)
        self.output_size, self.state_size = cfg.core_size, 1  # SF needs a non-empty state buffer

    def feedforward(self, x):
        return torch.relu(self.inp(x))

    def forward(self, x_t, state):
        return self.feedforward(x_t), state

    def forward_packed(self, packed_x, state):
        return PackedSequence(self.feedforward(packed_x.data), packed_x.batch_sizes,
                              packed_x.sorted_indices, packed_x.unsorted_indices), state


class DeltaCore(RecurrentCore):
    """Bounded gated delta-rule memory with write delay `WRITE_DELAY` (0 = A5 gdn, --mem_delay = A3 hmem)."""

    WRITE_DELAY = 0

    def __init__(self, input_size, cfg):
        super().__init__()
        d, H, dk = cfg.core_size, cfg.mem_heads, cfg.mem_dk
        d_ref = int(cfg.mem_delay)  # the A3 delay; defines the shared budget for BOTH arms
        assert d_ref >= 1, "--mem_delay >= 1"
        per_step = H * dk + 2 * H  # one pending (k, beta, log-alpha) triple
        budget = H * dk * cfg.mem_dv + d_ref * per_step
        self.delay = d_ref if self.WRITE_DELAY is None else int(self.WRITE_DELAY)
        if self.delay > 0 or cfg.mem_equal_params:
            dv = cfg.mem_dv
        else:  # A5 spends the pending-buffer budget on a larger matrix (multiple of 16 for the Triton kernel)
            dv = max(16, ((budget // (H * dk)) // 16) * 16)
        self.h, self.dk, self.dv = H, dk, dv
        self.mat_floats = H * dk * dv
        self.pend_floats = self.delay * per_step
        self.state_pad = budget - self.mat_floats - self.pend_floats
        assert self.state_pad >= 0, (budget, self.mat_floats, self.pend_floats)
        self.output_size, self.state_size = d, budget

        self.inp = nn.Linear(input_size, d)          # feed-forward path (identical to FFCore)
        self.ln = nn.LayerNorm(d)                    # pre-norm on the memory input
        self.qk = nn.Linear(d, 2 * H * dk, bias=False)
        self.v = nn.Linear(d, H * dv, bias=False)
        self.ab = nn.Linear(d, 2 * H, bias=False)    # decay-gate and beta logits
        self.A_log = nn.Parameter(torch.empty(H).uniform_(0, cfg.mem_a_max).clamp(min=1e-3).log())
        dt = torch.exp(torch.rand(H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus(dt_bias) = dt
        self.o_norm = _HeadRMSNorm(dv)
        self.out = nn.Linear(H * dv, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(d))     # zero-init output gate: identity (feed-forward) at init

    # ---- state layout: [ S | pending k | pending beta | pending log-alpha | zeros ] ------------------------
    def _unpack(self, state):
        B, H, dk, dv, n = state.shape[0], self.h, self.dk, self.dv, self.delay
        S = state[:, :self.mat_floats].view(B, H, dk, dv)
        if n == 0:
            return S, None, None, None
        o = self.mat_floats
        pk = state[:, o:o + n * H * dk].view(B, n, H, dk); o += n * H * dk
        pb = state[:, o:o + n * H].view(B, n, H); o += n * H
        pg = state[:, o:o + n * H].view(B, n, H)
        return S, pk, pb, pg

    def _pack(self, S, pk, pb, pg):
        B = S.shape[0]
        parts = [S.reshape(B, -1)]
        if self.delay > 0:
            parts += [pk.reshape(B, -1), pb.reshape(B, -1), pg.reshape(B, -1)]
        if self.state_pad:
            parts.append(S.new_zeros(B, self.state_pad))
        return torch.cat(parts, dim=1)

    def feedforward(self, x):
        return torch.relu(self.inp(x))

    def _project(self, u):
        """u (..., d) -> q, k (..., H, dk) L2-normalised; v (..., H, dv); beta, g (..., H)."""
        sh = u.shape[:-1]
        h = self.ln(u)
        q, k = F.silu(self.qk(h)).view(*sh, 2, self.h, self.dk).unbind(-3)
        v = F.silu(self.v(h)).view(*sh, self.h, self.dv)
        a, b = _hp(self.ab(h)).chunk(2, dim=-1)
        g = -_hp(self.A_log).exp() * F.softplus(a + _hp(self.dt_bias))  # log alpha_t
        return F.normalize(_hp(q), dim=-1), F.normalize(_hp(k), dim=-1), v, _hp(b).sigmoid(), g

    def _read_out(self, u, o):
        return u + self.gate * self.out(self.o_norm(o).flatten(-2).to(u.dtype))

    # ---- rollout: one step -------------------------------------------------------------------------------
    def forward(self, x_t, state):
        u = self.feedforward(x_t)
        q, k, v, beta, g = self._project(u)
        S, pk, pb, pg = self._unpack(state)
        if self.delay > 0:
            kw, bw, gw = pk[:, 0], pb[:, 0], pg[:, 0]  # the pair whose situation is d steps old
            pk = torch.cat((pk[:, 1:], k.unsqueeze(1)), 1)
            pb = torch.cat((pb[:, 1:], beta.unsqueeze(1)), 1)
            pg = torch.cat((pg[:, 1:], g.unsqueeze(1)), 1)
        else:
            kw, bw, gw = k, beta, g
        S = _hp(S) * gw.exp()[:, :, None, None]
        upd = bw[:, :, None] * (_hp(v) - torch.einsum("bhkv,bhk->bhv", S, kw))
        S = S + kw[:, :, :, None] * upd[:, :, None, :]
        o = torch.einsum("bhkv,bhk->bhv", S, q)
        return self._read_out(u, o), self._pack(S, pk, pb, pg)

    # ---- learner: chunked over a PackedSequence of segments ----------------------------------------------
    def forward_packed(self, packed_x, state):
        if packed_x.sorted_indices is not None:
            state = state.index_select(0, packed_x.sorted_indices)
        xpad, mask, idx, lengths = _pad_from_packed(packed_x)
        B, T = mask.shape
        u = self.feedforward(xpad)
        q, k, v, beta, g = self._project(u)
        S0, pk, pb, pg = self._unpack(state)
        if self.delay > 0:  # position t commits the pair of position t - delay; the prefix comes from the state
            kw = torch.cat((pk[:, :self.delay], k), 1)[:, :T]
            bw = torch.cat((pb[:, :self.delay], beta), 1)[:, :T]
            gw = torch.cat((pg[:, :self.delay], g), 1)[:, :T]
        else:
            kw, bw, gw = k, beta, g
        m = mask.float()
        bw, gw = bw * m[..., None], gw * m[..., None]  # padded steps: no write (beta=0), no decay (log-alpha=0)
        if xpad.is_cuda and _fla_gdr is not None:
            o, S = _fla_gdr(q.contiguous(), kw.contiguous(), v.float().contiguous(), gw.contiguous(),
                            bw.contiguous(), scale=1.0, initial_state=S0.float().contiguous(),
                            output_final_state=True)  # fla: float32 path
        else:
            o, S = _delta_rule_torch(q, kw, v, gw, bw, S0)
        if self.delay > 0:
            # New pending buffer = the projections of the last `delay` real positions, i.e. positions
            # len-delay .. len-1 of [previous pending (positions -delay..-1) ; this segment (0..T-1)];
            # for a segment shorter than `delay` the older entries carry over from the previous buffer.
            jg = lengths[:, None] + torch.arange(self.delay, device=xpad.device)[None, :]  # index into the concat

            def _take(cur, prev):
                cat = torch.cat((prev, cur), 1)
                sel = jg.view(B, self.delay, *([1] * (cat.dim() - 2))).expand(-1, -1, *cat.shape[2:])
                return cat.gather(1, sel)

            pk, pb, pg = _take(k, pk), _take(beta, pb), _take(g, pg)
        y = self._read_out(u, o)
        out = y.new_zeros(packed_x.data.shape[0], y.shape[-1])
        out[idx[mask]] = y[mask]
        new_state = self._pack(S, pk, pb, pg)
        if packed_x.unsorted_indices is not None:
            new_state = new_state.index_select(0, packed_x.unsorted_indices)
        return PackedSequence(out, packed_x.batch_sizes, packed_x.sorted_indices, packed_x.unsorted_indices), new_state


@register_core("gdn")
class GDNCore(DeltaCore):
    """A5: standard gated delta rule (write delay 0: key, beta and decay from the current input)."""
    WRITE_DELAY = 0


@register_core("hmem")
class HorizonMemCore(DeltaCore):
    """A3: horizon-matched write (key/beta/decay from the input --mem_delay steps ago, value from now)."""
    WRITE_DELAY = None  # -> cfg.mem_delay
