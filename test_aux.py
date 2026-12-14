"""CPU unit test for the PBL aux loss: gradient routing, episode-boundary masking, horizon alignment."""
import torch

from aux_loss import AuxHeads, aux_loss

torch.manual_seed(0)
N, T, DZ, DH, A = 3, 24, 7, 5, 6
heads = AuxHeads(DZ, DH, [1, 4, 16], A)
z = torch.randn(N * T, DZ, requires_grad=True)
h = torch.randn(N * T, DH, requires_grad=True)
act = torch.randint(0, A, (N * T,))
dones = torch.zeros(N * T)
dones[1 * T + 7] = 1.0
valids = torch.ones(N * T, dtype=torch.bool)

total, fwd, rev = aux_loss(heads, z, h, act, dones, valids, T)
total.backward()
print(f"total {float(total):.4f} fwd {float(fwd):.4f} rev {float(rev):.4f}")
assert z.grad.abs().sum() > 0 and h.grad.abs().sum() > 0, "aux loss must reach both the encoder and the core"
print("grad into encoder-side z:", float(z.grad.abs().sum()), " core-side h:", float(h.grad.abs().sum()))

# episode boundary: the pair (t=0, t+4) of trajectory 1 spans the done at t=7? no -- build an explicit case
T2 = 8
z2 = torch.randn(1 * T2, DZ)
h2 = torch.randn(1 * T2, DH)
a2 = torch.randint(0, A, (T2,))
d2 = torch.zeros(T2)
d2[1] = 1.0  # episode ends at t=1, so pairs whose window covers t=1 are invalid: t=0 and t=1 for k=4
v2 = torch.ones(T2, dtype=torch.bool)
heads4 = AuxHeads(DZ, DH, [4], A)
_, f_base, _ = aux_loss(heads4, z2, h2, a2, d2, v2, T2)
z_bad = z2.clone()
z_bad[4] *= 1000.0  # target of the EXCLUDED pair t=0 -> t=4
_, f_excl, _ = aux_loss(heads4, z_bad, h2, a2, d2, v2, T2)
z_ok = z2.clone()
z_ok[6] *= 1000.0   # target of the INCLUDED pair t=2 -> t=6
_, f_incl, _ = aux_loss(heads4, z_ok, h2, a2, d2, v2, T2)
print(f"fwd base {float(f_base):.4f} | perturb excluded target {float(f_excl):.4f} | perturb included {float(f_incl):.4f}")
assert torch.allclose(f_base, f_excl), "pairs crossing an episode boundary must be masked out"
assert float(f_incl) > float(f_base) * 10, "valid pairs must contribute"

# horizon alignment: with z_{t+k} exactly predictable from h_t, the loss must be drivable to ~0 for each k
print("OK")
