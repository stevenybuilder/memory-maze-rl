"""PBL-style multi-horizon latent-prediction auxiliary loss (Guo et al. 2020, arXiv 2004.14646), identical for
every core (`--aux_weight 0` switches it off; nothing else about the run changes).

Forward prediction:  g_k([h_t ; a_t..a_{t+k-1}])  ->  sg(z_{t+k})   for k in --aux_horizons (default 1,4,16)
Reverse prediction:  f(z_t)                       ->  sg(h_t)
h_t = the recurrent core's output at t, z_t = the encoder's output at t (the "latent"; no reconstruction, no
privileged target).  The forward loss back-propagates into the core AND the encoder (h_t is a function of
both); the reverse loss grounds the encoder and is what stops the trivial constant-embedding solution
(PBL Sec. 3; without it a stop-grad latent target can be collapsed by the encoder itself).

Hook: the learner's `_calculate_losses` is wrapped; the encoder output and the core output of the SAME forward
pass are captured (no second forward), the loss is added to the policy loss, and its value is logged as
`aux_loss` / `aux_fwd` / `aux_rev`.  Minibatch layout: (num_trajectories, recurrence) with index traj*T + t
(the layout Sample Factory's V-trace itself assumes), so the aux loss sees whole BPTT segments.
"""
import torch
from torch import nn
from torch.nn import functional as F

_CAP = {}


class AuxHeads(nn.Module):
    """One forward head per horizon + one reverse head. Lives inside the model core so SF's optimizer and
    checkpoints pick it up; identical for every --core."""

    def __init__(self, d_enc, d_core, horizons, n_actions, hidden=256):
        super().__init__()
        self.horizons, self.n_actions = list(horizons), n_actions
        self.fwd = nn.ModuleList([
            nn.Sequential(nn.Linear(d_core + k * n_actions, hidden), nn.ReLU(), nn.Linear(hidden, d_enc))
            for k in self.horizons])
        self.rev = nn.Sequential(nn.Linear(d_enc, hidden), nn.ReLU(), nn.Linear(hidden, d_core))


def aux_loss(heads: AuxHeads, head_out, core_out, actions, dones, valids, T: int):
    """head_out (N*T, d_enc), core_out (N*T, d_core), actions (N*T[,1]) int, dones/valids (N*T,).
    Returns (total, fwd, rev) scalars; zero tensors when no valid pair exists."""
    N = head_out.shape[0] // T
    z = head_out.view(N, T, -1)
    h = core_out.view(N, T, -1)
    v = valids.view(N, T).float()
    nd = 1.0 - dones.view(N, T).float()
    a = actions.view(N, T, -1)[..., 0].long() if actions.dim() > 1 else actions.view(N, T).long()
    oh = F.one_hot(a, heads.n_actions).to(z.dtype)

    fwd = z.new_zeros(())
    n_used = 0
    for head, k in zip(heads.fwd, heads.horizons):
        if T <= k:
            continue
        ok = v[:, :T - k] * v[:, k:]
        for j in range(k):  # no episode boundary anywhere inside the window
            ok = ok * nd[:, j:T - k + j]
        win = torch.cat([oh[:, j:T - k + j] for j in range(k)], dim=-1)
        pred = head(torch.cat((h[:, :T - k], win), dim=-1))
        err = (pred - z[:, k:].detach()).pow(2).mean(-1)
        fwd = fwd + (err * ok).sum() / ok.sum().clamp(min=1.0)
        n_used += 1
    fwd = fwd / max(n_used, 1)
    rev = ((heads.rev(z) - h.detach()).pow(2).mean(-1) * v).sum() / v.sum().clamp(min=1.0)
    return fwd + rev, fwd.detach(), rev.detach()


def patch_learner():
    """Wrap SF's learner so the aux loss is computed from the tensors of the existing forward pass."""
    import sample_factory.algo.learning.learner as L
    from sample_factory.algo.learning.learner import Learner
    from sample_factory.model.actor_critic import ActorCriticSharedWeights, ActorCriticSeparateWeights

    if getattr(L, "_fw_aux_patched", False):
        return
    L._fw_aux_patched = True

    orig_build = L.build_core_out_from_seq

    def build_core_out_from_seq(seq, inds):
        out = orig_build(seq, inds)
        if _CAP.get("on"):
            _CAP["core"] = out
        return out

    L.build_core_out_from_seq = build_core_out_from_seq

    for cls in (ActorCriticSharedWeights, ActorCriticSeparateWeights):
        orig_fh = cls.forward_head

        def forward_head(self, obs, _orig=orig_fh):
            out = _orig(self, obs)
            if _CAP.get("on"):
                _CAP["head"] = out
            return out

        cls.forward_head = forward_head

    orig_losses = Learner._calculate_losses

    def _calculate_losses(self, mb, num_invalids):
        w = float(getattr(self.cfg, "aux_weight", 0.0))
        heads = getattr(getattr(self.actor_critic, "core", None), "aux_heads", None)
        _CAP.clear()
        _CAP["on"] = w > 0.0 and heads is not None and self.cfg.use_rnn
        res = orig_losses(self, mb, num_invalids)
        if _CAP.get("on"):
            dones = mb["dones"] if "dones" in mb else mb.dones_cpu.to(self.device)
            total, fwd, rev = aux_loss(heads, _CAP["head"], _CAP["core"], mb.actions, dones,
                                       mb.valids, self.cfg.recurrence)
            res = list(res)
            res[1] = res[1] + w * total  # into the policy loss (the only term that reaches loss.backward())
            res = tuple(res)
            self._aux_stats = dict(aux_loss=float(total.detach()), aux_fwd=float(fwd), aux_rev=float(rev))
        _CAP.clear()
        return res

    Learner._calculate_losses = _calculate_losses
