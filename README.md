# Fast-weight memory for long-horizon navigation

Can an agent learn what it will see after moving through a maze? In [Memory Maze](https://pypi.org/project/memory-maze/), an agent sees a first-person view and searches for a sequence of colored targets. A 9×9 episode lasts 1,000 steps. The policy sees the 64×64 image and a goal-color estimate computed from its border pixels.

The delayed-write agent (`hmem`) stores a key from 16 steps ago with a value from the current observation. A later visit to a similar view can retrieve what came next. The update uses a gated delta rule. The state includes both the memory matrix and the queue of pending writes, which reset at episode boundaries.

## Experiment

I trained the delayed-write agent and an LSTM baseline with asynchronous PPO and V-trace using [Sample Factory](https://github.com/alex-petrenko/sample-factory). Each run used 96 parallel environments and a 30 million step budget.

| Policy | Latest logged 100-episode mean return | Steps at that reading |
| --- | ---: | ---: |
| LSTM | 14.53 | 29,976,576 |
| Delayed writes | 14.55 | 26,937,344 |

The delayed run logged frame counts through 29,992,960 steps. Its last reward entry came earlier. These single-seed observations at different checkpoints do not establish an advantage for delayed writes.

## Run

Use a Python 3.12 environment. Training defaults to Linux with OSMesa for MuJoCo rendering. Install the OSMesa runtime or set `MUJOCO_GL=egl` on a compatible GPU host. For a local macOS rendering check, set `MUJOCO_GL=glfw`.

```sh
python -m pip install -r requirements.txt
python test_cores.py
python test_memory.py
python test_aux.py
python verify_patch.py 9x9 8
```

The first three scripts test recurrent state, packed sequences, episode resets and auxiliary prediction. The last compares the optimized MuJoCo contact check with the original on identical random actions. Set `MM_NO_PATCH=1` to use the original in training.

The full training runs need substantial compute. The reference memory implementation works without the optional CUDA kernel. The accelerated version uses `flash-linear-attention==0.5.2` and `fla-core==0.5.2` on a compatible GPU.

```sh
for core in lstm hmem; do
  python train.py --env=MemoryMaze-9x9-v0 --core="$core" \
    --experiment="${core}_9x9_s0" --seed=0 --mem_delay=16 \
    --num_workers=48 --num_envs_per_worker=2 --batch_size=2048 \
    --rollout=128 --recurrence=128 --aux_weight=0 --train_for_env_steps=30000000
done
```

In `cores.py`, `gdn` writes immediately and spends the saved queue space on a larger associative matrix. Use `--mem_equal_params=True` for a parameter-matched control. The `ff` policy has no memory. The shared encoder and Sample Factory interface are in `model.py`.
