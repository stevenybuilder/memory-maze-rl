# Fast-weight memory for long-horizon navigation

Can an agent remember what it saw **after** passing a landmark? In [Memory Maze](https://pypi.org/project/memory-maze/), an agent has 1,000 steps to find colored targets from a first-person view. This project compares a delayed-write memory with an LSTM on 9 × 9 mazes.

![Illustrative maze route from A to B. A key from the earlier view is paired with the value observed 16 steps later.](docs/delayed-write.svg)

## How the policy works

![The policy encodes RGB pixels and the target color separately, combines 288 features, and passes them through a recurrent core to the policy and value heads.](docs/policy.svg)

The [environment](mm_env.py) derives the target color from the two-pixel border of the 64 × 64 image. The [encoder](model.py) combines 256 image features from an IMPALA-style residual CNN with 32 color features. Both agents use the same encoder architecture and choose among six actions.

The [delayed-write core](cores.py) keeps a queue of keys and gates alongside four fast-weight matrices. At step *t*, it updates each matrix using the key and gates from *t* − 16 and the value from *t*. The current query reads the updated matrix. A learned gate mixes that readout with the feed-forward features. Each environment clears its matrices and queue when an episode ends.

## Training

![Forty-eight workers run two environments each. Actors collect 128-step rollouts and the learner trains with asynchronous PPO and V-trace in batches of 2,048 transitions.](docs/training.svg)

Each policy had a budget of 30 million environment steps. The [training configuration](TRAINING.md) uses 128-step recurrent sequences and disables auxiliary prediction for this comparison. See [train.py](train.py) for the model and environment settings.

## Results on 9 × 9 mazes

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
