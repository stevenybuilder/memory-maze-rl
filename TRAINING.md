# Training and verification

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

## Reading the results

[returns.csv](returns.csv) contains the retained training summaries for seed 0. Each row records a trailing mean over 100 completed episodes. The two logs have different sampling intervals. These values describe the training policies and should not be treated as independent evaluation episodes. Use `python curve.py path/to/training.log 12` to sample a fresh Sample Factory log.
