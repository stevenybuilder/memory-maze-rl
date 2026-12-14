"""CPU unit test: the generic step loop and the fused LSTM path agree on an SF-style PackedSequence."""
import types
import torch
from sample_factory.algo.learning.rnn_utils import build_core_out_from_seq, build_rnn_inputs
from cores import CORE_REGISTRY, run_packed_generic

torch.manual_seed(0)
N, T, D = 6, 16, 20
cfg = types.SimpleNamespace(core_size=32)
core = CORE_REGISTRY["lstm"](D, cfg).double()
x = torch.randn(N * T, D, dtype=torch.double)
dones = (torch.rand(N * T) < 0.1).float()
states = torch.randn(N * T, core.state_size, dtype=torch.double)
xs, st, inv = build_rnn_inputs(x, dones, states, T)
y_fused, s_fused = core.forward_packed(xs, st)
y_gen, s_gen = run_packed_generic(core, xs, st)
a, b = build_core_out_from_seq(y_fused, inv), build_core_out_from_seq(y_gen, inv)
print("max |fused-generic| out:", (a - b).abs().max().item(), "state:", (s_fused - s_gen).abs().max().item())
assert torch.allclose(a, b, atol=1e-10) and torch.allclose(s_fused, s_gen, atol=1e-10)
y1, s1 = core(x[:4], core.initial_state(4).double())
assert y1.shape == (4, core.output_size) and s1.shape == (4, core.state_size)
print("OK")
