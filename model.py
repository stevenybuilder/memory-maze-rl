"""Sample Factory model pieces: IMPALA-ResNet + target-colour MLP encoder, and the core adapter."""
import torch
from torch import nn
from sample_factory.model.core import ModelCore
from sample_factory.model.encoder import Encoder

from aux_loss import AuxHeads
from cores import CORE_REGISTRY, run_packed_generic


class _ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(ch, ch, 3, padding=1), nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        y = self.c1(torch.relu(x))
        return x + self.c2(torch.relu(y))


class MemoryMazeEncoder(Encoder):
    """IMPALA 'deep' ResNet (Espeholt et al. 2018): 3 x [conv3x3, maxpool/2, 2 res blocks], channels 16/32/32,
    64x64 -> 8x8x32 -> FC 256; target_color -> MLP 32; outputs concat (288)."""

    def __init__(self, cfg, obs_space):
        super().__init__(cfg)
        layers, c_in = [], 3
        for c in (16, 32, 32):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.MaxPool2d(3, 2, 1), _ResBlock(c), _ResBlock(c)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(32 * 8 * 8, 256)
        self.color = nn.Sequential(nn.Linear(3, 32), nn.ReLU())
        self.out_size = 256 + 32

    def forward(self, obs_dict):
        x = obs_dict["obs"].permute(0, 3, 1, 2)  # env gives HWC; SF already scaled by obs_scale=255 -> [0,1]
        x = torch.relu(self.conv(x)).flatten(1)
        return torch.cat((torch.relu(self.fc(x)), self.color(obs_dict["target_color"])), dim=1)

    def get_out_size(self):
        return self.out_size


class CoreAdapter(ModelCore):
    """Sample Factory <-> RecurrentCore. Actors call with a [B, D] tensor, the learner with a PackedSequence
    (sequences split at episode boundaries, max length = --recurrence)."""

    def __init__(self, cfg, input_size):
        super().__init__(cfg)
        self.core = CORE_REGISTRY[cfg.core](input_size, cfg)
        assert self.core.state_size == cfg.rnn_size, (self.core.state_size, cfg.rnn_size)
        self.core_output_size = self.core.output_size
        # PBL aux heads live here so they are in actor_critic.parameters() / checkpoints; identical for every core.
        self.aux_heads = AuxHeads(input_size, self.core.output_size, aux_horizons(cfg), cfg.aux_action_dim) \
            if cfg.aux_weight > 0 else None

    def forward(self, head_output, rnn_states):
        if torch.is_tensor(head_output):
            return self.core(head_output, rnn_states)
        if hasattr(self.core, "forward_packed") and not self.cfg.core_force_generic:
            return self.core.forward_packed(head_output, rnn_states)
        return run_packed_generic(self.core, head_output, rnn_states)


def aux_horizons(cfg):
    return [int(k) for k in str(cfg.aux_horizons).split(",") if k.strip()]


def core_state_size(cfg, input_size=288):
    return CORE_REGISTRY[cfg.core](input_size, cfg).state_size
