"""CPU (+ optional GPU) unit tests for the A3/A5 memory cores.  Run: python test_memory.py

(a) rollout step recurrence == chunked training-sequence forward, across a mid-sequence done
(b) chunked BPTT with carried state == one full-sequence forward
(c) gdn and hmem carry EQUAL state floats and near-equal parameters (printed)
(d) prefix invariance / causality: changing inputs after step j never changes the state committed at j
(e) identity at init: core output == the memoryless (ff) core, so the policy starts feed-forward
(f) GPU only: the fla chunked kernel == the sequential recurrence
"""
import types

import torch
from sample_factory.algo.learning.rnn_utils import build_core_out_from_seq, build_rnn_inputs

from cores import CORE_REGISTRY

torch.manual_seed(0)
TEST = dict(core_size=48, mem_heads=4, mem_dk=16, mem_dv=32, mem_delay=8, mem_a_max=16.0, mem_equal_params=False)
PROD = dict(core_size=256, mem_heads=4, mem_dk=32, mem_dv=64, mem_delay=16, mem_a_max=16.0, mem_equal_params=False)


def mk(name, D=12, dtype=torch.double, gate=True, **kw):
    """gate=True opens the zero-initialised output gate so the tests actually exercise the memory path
    (at init the core output is the feed-forward path by construction -- that is what test (e) checks)."""
    cfg = types.SimpleNamespace(**{**TEST, **kw})
    torch.manual_seed(7)  # identical init for gdn and hmem wherever shapes coincide
    core = CORE_REGISTRY[name](D, cfg).to(dtype)
    if gate and hasattr(core, "gate"):
        with torch.no_grad():
            core.gate.normal_(0.0, 1.0)
    return core


def rollout(core, x, dones, N, T):
    """Simulate SF sampling: per-step forward, state zeroed after a done (batched_sampling.py:327)."""
    states = x.new_zeros(N * T, core.state_size)
    s = x.new_zeros(N, core.state_size)
    ys = []
    for t in range(T):
        idx = torch.arange(N) * T + t
        states[idx] = s
        y, s_new = core(x[idx], s)
        ys.append(y)
        s = s_new * (1.0 - dones[idx])[:, None]
    out = x.new_zeros(N * T, core.output_size)
    for t, y in enumerate(ys):
        out[torch.arange(N) * T + t] = y
    return out, states


def test_a():
    N, T, D = 5, 24, 12
    for name in ("gdn", "hmem"):
        core = mk(name, D)
        x = torch.randn(N * T, D, dtype=torch.double)
        dones = torch.zeros(N * T, dtype=torch.double)
        dones[1 * T + 9] = dones[3 * T + 15] = dones[0 * T + T - 1] = 1.0  # mid-sequence + end-of-rollout
        y_step, states = rollout(core, x, dones, N, T)
        xs, st, inv = build_rnn_inputs(x, dones.float(), states, T)
        y_packed, _ = core.forward_packed(xs, st)
        y_chunk = build_core_out_from_seq(y_packed, inv)
        e = (y_step - y_chunk).abs().max().item()
        print(f"(a) {name:5s} max |rollout-step - chunked| = {e:.3e}")
        assert e < 1e-9, e  # fp64; includes 2-D vs 3-D matmul round-off


def test_b():
    N, T, D = 3, 32, 12
    for name in ("gdn", "hmem"):
        core = mk(name, D)
        x = torch.randn(N * T, D, dtype=torch.double)
        zeros = torch.zeros(N * T, dtype=torch.double)
        st0 = torch.zeros(N * T, core.state_size, dtype=torch.double)
        xs, st, inv = build_rnn_inputs(x, zeros.float(), st0, T)
        y_full, s_full = core.forward_packed(xs, st)
        y_full = build_core_out_from_seq(y_full, inv)
        # two chunks of T/2 with the carried state, the way SF carries state between rollouts
        H = T // 2
        xa = torch.cat([x[n * T:n * T + H] for n in range(N)])
        xb = torch.cat([x[n * T + H:(n + 1) * T] for n in range(N)])
        z = torch.zeros(N * H, dtype=torch.double)
        s0 = torch.zeros(N * H, core.state_size, dtype=torch.double)
        xs_a, st_a, inv_a = build_rnn_inputs(xa, z.float(), s0, H)
        ya, sa = core.forward_packed(xs_a, st_a)
        ya = build_core_out_from_seq(ya, inv_a)
        s1 = s0.clone()
        s1[torch.arange(N) * H] = sa  # carried state at the start of each second chunk
        xs_b, st_b, inv_b = build_rnn_inputs(xb, z.float(), s1, H)
        yb, sb = core.forward_packed(xs_b, st_b)
        yb = build_core_out_from_seq(yb, inv_b)
        y_cat = torch.cat([torch.cat((ya[n * H:(n + 1) * H], yb[n * H:(n + 1) * H])) for n in range(N)])
        e, es = (y_full - y_cat).abs().max().item(), (s_full - sb).abs().max().item()
        print(f"(b) {name:5s} max |carried-chunks - full| out {e:.3e} state {es:.3e}")
        assert e < 1e-9 and es < 1e-9


def test_c():
    rows = []
    for name in ("gdn", "hmem"):
        core = mk(name, 288, dtype=torch.float, **PROD)
        p = sum(q.numel() for q in core.parameters())
        rows.append((name, core.state_size, core.mat_floats, core.pend_floats, core.state_pad, core.dv, p))
        print(f"(c) {name:5s} state floats {core.state_size} = matrix {core.mat_floats} "
              f"(H{core.h} dk{core.dk} dv{core.dv}) + pending {core.pend_floats} + unused {core.state_pad}; "
              f"core params {p:,}")
    assert rows[0][1] == rows[1][1], rows
    rel = abs(rows[0][6] - rows[1][6]) / max(rows[0][6], rows[1][6])
    print(f"(c) equal state floats OK; core param difference {rel * 100:.2f}% "
          f"({rows[0][6] - rows[1][6]:+,} for gdn, which fills the pending-buffer budget with a larger matrix)")
    assert rel < 0.15, rel
    eq = [mk(n, 288, dtype=torch.float, **{**PROD, "mem_equal_params": True}) for n in ("gdn", "hmem")]
    print(f"(c) --mem_equal_params true variant: params {sum(q.numel() for q in eq[0].parameters()):,} vs "
          f"{sum(q.numel() for q in eq[1].parameters()):,} (exactly equal; gdn then carries "
          f"{eq[0].state_pad} dead floats instead of a larger matrix)")
    assert sum(q.numel() for q in eq[0].parameters()) == sum(q.numel() for q in eq[1].parameters())
    lstm = CORE_REGISTRY["lstm"](288, types.SimpleNamespace(**PROD))
    print(f"(c) reference lstm-{PROD['core_size']}: state floats {lstm.state_size}, "
          f"core params {sum(q.numel() for q in lstm.parameters()):,}")


def test_d():
    N, T, D, j = 4, 20, 12, 11
    for name in ("gdn", "hmem"):
        core = mk(name, D)
        x = torch.randn(N * T, D, dtype=torch.double)
        dones = torch.zeros(N * T, dtype=torch.double)
        _, s1 = rollout(core, x, dones, N, T)
        x2 = x.clone()
        for n in range(N):  # rewrite everything strictly after step j
            x2[n * T + j + 1:(n + 1) * T] = torch.randn(T - j - 1, D, dtype=torch.double)
        _, s2 = rollout(core, x2, dones, N, T)
        idx = torch.cat([torch.arange(n * T, n * T + j + 1) for n in range(N)])
        e = (s1[idx] - s2[idx]).abs().max().item()
        print(f"(d) {name:5s} max |state<=j difference| after changing all later inputs = {e:.3e}")
        assert e == 0.0


def test_e():
    D = 12
    ff = mk("ff", D, gate=False)
    x = torch.randn(9, D, dtype=torch.double)
    for name in ("gdn", "hmem"):
        core = mk(name, D, gate=False)
        core.inp.load_state_dict(ff.inp.state_dict())
        y, s = core(x, core.initial_state(9).double())
        e = (y - ff.feedforward(x)).abs().max().item()
        print(f"(e) {name:5s} max |core output - memoryless ff output| at init = {e:.3e}")
        assert e == 0.0, e


def test_f():
    if not torch.cuda.is_available():
        print("(f) no CUDA: fla kernel path not tested here")
        return
    import cores
    if cores._fla_gdr is None:
        print("(f) fla not installed: kernel path not tested")
        return
    N, T, D = 4, 64, 12
    for name in ("gdn", "hmem"):
        core = mk(name, D, dtype=torch.float).cuda()
        x = torch.randn(N * T, D, device="cuda")
        dones = torch.zeros(N * T, device="cuda")
        dones[2 * T + 30] = 1.0
        y_step, states = rollout(core, x, dones, N, T)
        xs, st, inv = build_rnn_inputs(x, dones.cpu(), states, T)
        y_packed, _ = core.forward_packed(xs, st)
        y_chunk = build_core_out_from_seq(y_packed, inv)
        e = (y_step - y_chunk).abs().max().item()
        scale = y_step.abs().max().item()
        print(f"(f) {name:5s} GPU fla-chunked vs step recurrence: max abs {e:.3e} (output scale {scale:.3e})")
        assert e < 2e-3 * max(scale, 1.0), e
        saved, cores._fla_gdr = cores._fla_gdr, None  # same inputs, sequential reference instead of the kernel
        y_ref, _ = core.forward_packed(xs, st)
        cores._fla_gdr = saved
        er = (y_packed.data - y_ref.data).abs().max().item()
        print(f"(f) {name:5s} GPU fla kernel vs sequential reference on identical inputs: max abs {er:.3e}")
        assert er < 1e-3 * max(scale, 1.0), er


if __name__ == "__main__":
    test_a(); test_b(); test_c(); test_d(); test_e(); test_f()
    print("OK")
