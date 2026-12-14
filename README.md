# Fast-weight memory for long-horizon navigation

Can a navigation agent remember what it saw **after** passing a landmark? In [Memory Maze](https://pypi.org/project/memory-maze/), an agent searches for colored targets from a first-person view over 1,000 steps.

The agent pairs a key from 16 steps ago with a value from the current observation. When a similar view appears later, the policy can retrieve what followed it. The memory matrix and pending writes reset at each episode boundary.

## Results on 9×9 mazes

Both agents trained with asynchronous PPO and V-trace across 96 environments for a budget of 30 million steps each.

| Agent | Mean return over 100 episodes | Step at last reward reading |
| --- | ---: | ---: |
| LSTM | 14.53 | 29,976,576 |
| Delayed writes | 14.55 | 26,937,344 |

The [recorded returns](returns.csv) come from one seed. The delayed run logged frames through step 29,992,960, after its last reward reading. The two runs ended with similar reported returns at different checkpoints.

## Run the checks

```sh
python -m pip install -r requirements.txt
python test_cores.py && python test_memory.py && python test_aux.py
```

[Training commands and controls](TRAINING.md) · [Memory update](cores.py) · [Policy encoder](model.py) · [Environment](mm_env.py)
