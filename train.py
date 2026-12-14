"""APPO (Sample Factory 2.x) on Memory Maze with a swappable recurrent core.
    python train.py --env=MemoryMaze-9x9-v0 --core=lstm --experiment=lstm_9x9_s0 --seed=0
"""
import sys

from sample_factory.algo.utils.context import global_model_factory
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl
from sample_factory.utils.utils import str2bool

import aux_loss
import sf_patches  # noqa: F401  (SF 2.1.1 V-trace summary fix; must be imported at module top level)
import cores  # noqa: F401  (populates CORE_REGISTRY)
from mm_env import ENV_SIZES, make_memory_maze_env
from model import CoreAdapter, MemoryMazeEncoder, core_state_size

aux_loss.patch_learner()  # module level (like sf_patches): spawned SF processes re-import this module


def register_components():

    for name in ENV_SIZES:
        register_env(name, make_memory_maze_env)
    global_model_factory().register_encoder_factory(MemoryMazeEncoder)  # (cfg, obs_space); must be picklable
    global_model_factory().register_model_core_factory(CoreAdapter)  # (cfg, input_size)


def parse_args(argv=None, evaluation=False):
    parser, _ = parse_sf_args(argv=argv, evaluation=evaluation)
    parser.add_argument("--core", default="lstm", type=str, choices=sorted(cores.CORE_REGISTRY), help="Recurrent core")
    parser.add_argument("--aux_weight", default=0.0, type=float,
                        help="PBL-style multi-horizon latent-prediction aux loss weight (0 = off). Same code path "
                             "for every core; loss added to the policy loss, gradients into core AND encoder.")
    parser.add_argument("--aux_horizons", default="1,4,16", type=str, help="Aux prediction horizons k")
    parser.add_argument("--aux_action_dim", default=6, type=int, help="Action-window one-hot size (Memory Maze: 6)")
    parser.add_argument("--mem_heads", default=4, type=int, help="gdn/hmem: memory heads")
    parser.add_argument("--mem_dk", default=32, type=int, help="gdn/hmem: key dim per head")
    parser.add_argument("--mem_dv", default=64, type=int, help="hmem value dim per head (sets the shared state budget)")
    parser.add_argument("--mem_delay", default=16, type=int,
                        help="A3 write delay d: the pair committed at t is (situation at t-d -> latent at t). Also "
                             "defines the state budget of BOTH memory arms (the d pending writes are budgeted), so "
                             "--core=gdn spends the same floats on a larger matrix.")
    parser.add_argument("--mem_a_max", default=16.0, type=float, help="Decay-gate init range (fla default 16)")
    parser.add_argument("--mem_equal_params", default=False, type=str2bool,
                        help="Match parameters exactly instead of filling the budget (gdn then carries dead floats)")
    parser.add_argument("--color_input", default="border", type=str, choices=["border", "none"],
                        help="Goal-colour vector: mean of the image BORDER pixels (default) or zeros (pure-pixel arm)")
    parser.add_argument("--core_size", default=256, type=int, help="Core width (LSTM hidden units)")
    parser.add_argument("--core_force_generic", default=False, type=str2bool,
                        help="Use the step-by-step packed-sequence loop even if the core has a fused path (debug)")
    parser.set_defaults(
        env_frameskip=1, use_rnn=True, rollout=128, recurrence=128, with_vtrace=True, gamma=0.99,
        batch_size=4096, num_batches_per_epoch=1, num_epochs=1, learning_rate=2e-4, adam_eps=1e-7, max_grad_norm=4.0,
        exploration_loss_coeff=0.001, max_policy_lag=100, ppo_clip_ratio=0.1, value_loss_coeff=0.5,
        normalize_input=False, obs_subtract_mean=0.0, obs_scale=255.0, normalize_returns=False,  # SF: return normalisation unsupported with V-trace
        nonlinearity="relu", decoder_mlp_layers=[], actor_critic_share_weights=True, value_bootstrap=True,
        num_workers=24, num_envs_per_worker=4, worker_num_splits=2, policy_workers_per_policy=1,
        decorrelate_experience_max_seconds=0, decorrelate_envs_on_one_worker=False,
        set_workers_cpu_affinity=False, train_for_env_steps=100_000_000,
        save_every_sec=600, keep_checkpoints=2, stats_avg=100, with_wandb=False,
    )
    cfg = parse_full_cfg(parser, argv)
    # SF sizes its per-env state buffer from (rnn_type, rnn_num_layers, rnn_size); route the core's flat state size through it.
    cfg.rnn_type, cfg.rnn_num_layers, cfg.rnn_size = "gru", 1, core_state_size(cfg)
    return cfg


def main():
    register_components()
    cfg = parse_args()
    return run_rl(cfg)


if __name__ == "__main__":
    sys.exit(main())
