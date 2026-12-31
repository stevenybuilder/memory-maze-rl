# Memory Maze · World models and reinforcement learning

I trained a world model to predict what a robot would see 16 steps ahead. Giving the predictor a small, writable memory **cut prediction error by 12–14%** compared with attending to the full trajectory. Did it remember where objects were? A separate location test showed no clear improvement.

[Prediction study](#world-model-pretraining) · [JAX benchmark](#gated-deltanet-in-jax) · [PPO implementation](#navigation-policy) · [Training guide](TRAINING.md)

## World model pretraining

I pre-trained a vision transformer on 26,100 first-person navigation trajectories using PyTorch DDP and BF16 across eight GPUs. The predictor takes visual features and intervening actions and predicts the embedding of a future frame at three horizons, 1, 4 and 16 steps.

**What goes into memory?** The predictor attends to the latest 64 steps. A parallel set of fast-weight matrices holds older associations. For the 16-step head, I keep a key from the earlier view until the agent observes the outcome 16 steps later. I then bind that key to the observed value. The predictor adds the readout directly to its forecast.

I froze the visual encoder and varied the memory mechanism. The table shows 16-step prediction error on development examples where the relevant observation was 129–256 steps in the past, well outside the local window. Lower is better.

| Predictor | Seed 0 | Seed 1 | Seed 2 |
| :--- | ---: | ---: | ---: |
| Local attention only | 0.2297 | 0.2294 | 0.2291 |
| Gated DeltaNet | 0.2097 | 0.2081 | 0.2094 |
| Full-history attention | 0.2078 | 0.2089 | 0.2090 |
| Fast weights, one-step write | 0.1914 | 0.1939 | 0.1837 |
| Fast weights, horizon-matched write | **0.1825** | **0.1789** | **0.1808** |

**What changed my interpretation.** The advantage also appeared in places the agent had never visited. A model can make better forecasts without remembering more landmarks. Relative to the one-step write, the additional gain varied from 1.6% to 7.7% across seeds. The full 12–14% comparison is against full-history attention.

## Gated DeltaNet in JAX

In a separate agent experiment, a sequential scan through 1,024 time steps dominated training time. I ported Gated DeltaNet from PyTorch to JAX and parallelized updates within blocks of 64 steps. The new implementation loads the same weights and carries the same recurrent state across blocks.

| Implementation | Forward + backward pass | Speedup |
| :--- | ---: | ---: |
| Sequential scan | 793.2 ms | 1.00× |
| Unroll 16 steps | 298.9 ms | 2.65× |
| 32-step blocks | 109.8 ms | 7.22× |
| **64-step blocks** | **87.3 ms** | **9.09×** |
| 128-step blocks | 81.6 ms | 9.72× |

I chose 64 steps because doubling the block size saved only 5.7 ms and quadrupled the space needed for the block’s pairwise terms. Timings cover the recurrent observation pass on one A100 PCIe 40 GB, with five layers and four sequences of 1,024 steps each. Across two training runs on different hosts, end-to-end throughput rose from 46.8 to 100.4 frames/s, or **2.15×**.

[Prediction data](docs/prediction.csv) · [Timing data](docs/timing.csv) · [Recompute the comparisons](docs/compare.py) with `python docs/compare.py`. These are reported measurements. The runnable training code below covers the PPO experiment.

## Navigation policy

I tested delayed writes in a separate [Memory Maze](https://pypi.org/project/memory-maze/) navigation policy. In a 9 × 9 maze, the agent has 1,000 steps to find colored targets using first-person vision. I changed the recurrent core and kept the visual encoder architecture fixed.

![Illustrative maze route from A to B. A key from the earlier view is paired with the value observed 16 steps later.](docs/delayed-write.svg)

### Policy architecture

![The policy encodes RGB pixels and the target color separately, combines 288 features, and passes them through a recurrent core to the policy and value heads.](docs/policy.svg)

The [environment](mm_env.py) derives the target color from the two-pixel border of the 64 × 64 image. The [encoder](model.py) combines 256 image features from an IMPALA-style residual CNN with 32 color features. Both agents use the same encoder architecture and choose among six actions.

The [delayed-write core](cores.py) keeps a queue of keys and gates alongside four fast-weight matrices. At step *t*, it updates each matrix using the key and gates from *t* − 16 and the value from *t*. The current query reads the updated matrix. A learned gate mixes that readout with the feed-forward features. Each environment clears its matrices and queue when an episode ends.

### Training

![Forty-eight workers run two environments each. Actors collect 128-step rollouts and the learner trains with asynchronous PPO and V-trace in batches of 2,048 transitions.](docs/training.svg)

Each policy had a budget of 30 million environment steps. The [training configuration](TRAINING.md) uses 128-step recurrent sequences and disables auxiliary prediction for this comparison. See [train.py](train.py) for the model and environment settings.

### Results on 9 × 9 mazes

![Training curves for seed 0. Delayed writes reached 14.55 at 26.94 million steps, while the LSTM reached 14.53 at 29.98 million steps.](docs/returns.svg)

| Agent | Mean return over the last 100 training episodes | Step at last reward reading |
| --- | ---: | ---: |
| LSTM | 14.53 | 29,976,576 |
| Delayed writes | 14.55 | 26,937,344 |

The two policies finished with similar logged returns. The delayed run continued logging frames through step 29,992,960, but its last reward reading came earlier. With one seed and different measurement times, the 0.02 gap does not establish a winner.

Each dot represents one [recorded training summary](returns.csv). The logs have different sampling intervals. Lines join successive readings within each run. Regenerate the chart with `python docs/plot_returns.py` using the Python standard library.

## Run the checks

Use Python 3.12. The [setup and training guide](TRAINING.md) covers MuJoCo rendering, training commands and the optional CUDA implementation.

```sh
python -m pip install -r requirements.txt
python test_cores.py && python test_memory.py && python test_aux.py
```
