"""Thin gymnasium wrapper around the memory_maze dm_env tasks (no gym registry involved).

Observation: {"obs": uint8[64,64,3] standard egocentric image (target colour drawn as a 2-px border, exactly
what IMPALA / Dreamer / R2I see), "target_color": float32[3]}. 6 discrete actions.
"target_color" is computed HERE from the border pixels of the image (mean of the 2-px frame / (255*0.7)); it is
a deterministic function of the standard observation. The package's privileged `target_color` field is never
passed on (color_input="none" zeroes the vector for a pure-pixel arm).
Episode length comes from the package: 9x9 = 250 s * 4 Hz = 1000 steps, 15x15 = 1000 s * 4 Hz = 4000
steps; every episode ends by time limit => truncated=True, terminated=False.
"""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")  # 'egl' on a box with a free GPU + NVIDIA_DRIVER_CAPABILITIES=all
os.environ.setdefault("LP_NUM_THREADS", "1")   # llvmpipe: 1 thread per env process (spike: no gain from more)

import gymnasium as gym
import numpy as np

import mm_patch

mm_patch.apply()  # no-op when MM_NO_PATCH=1

ENV_SIZES = {"MemoryMaze-9x9-v0": "9x9", "MemoryMaze-11x11-v0": "11x11",
             "MemoryMaze-13x13-v0": "13x13", "MemoryMaze-15x15-v0": "15x15"}
EPISODE_STEPS = {"9x9": 1000, "11x11": 2000, "13x13": 3000, "15x15": 4000}


def border_color(img, b=2):
    """Mean of the b-px frame of the image, rescaled to [0, 1] (the package paints the border with colour*255*0.7)."""
    frame = np.concatenate((img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3), img[b:-b, :b].reshape(-1, 3), img[b:-b, -b:].reshape(-1, 3)))
    return (frame.mean(0) / (255 * 0.7)).astype(np.float32)


class MemoryMazeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, size="9x9", seed=None, render_mode=None, color_input="border"):
        self.size, self._seed, self.render_mode, self.color_input = size, seed, render_mode, color_input
        self._env = None
        self._last_image = None
        self.observation_space = gym.spaces.Dict({
            "obs": gym.spaces.Box(0, 255, (64, 64, 3), np.uint8),
            "target_color": gym.spaces.Box(0.0, 1.5, (3,), np.float32),
        })
        self.action_space = gym.spaces.Discrete(6)

    def _build(self, seed):
        from memory_maze import tasks
        if self._env is not None:
            self._env.close()
        self._env = getattr(tasks, f"memory_maze_{self.size}")(seed=seed)  # dict obs: image + target_color

    def _obs(self, ts):
        img = self._last_image = ts.observation["image"]
        return {"obs": img, "target_color": border_color(img) if self.color_input == "border" else np.zeros(3, np.float32)}

    def reset(self, *, seed=None, options=None):
        if self._env is None or seed is not None:
            self._build(seed if seed is not None else self._seed)
        return self._obs(self._env.reset()), {}

    def step(self, action):
        ts = self._env.step(int(action))
        done = ts.last()
        terminated = bool(done and ts.discount == 0.0)
        return self._obs(ts), float(ts.reward or 0.0), terminated, bool(done and not terminated), {}

    def render(self):
        return self._last_image

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None


def make_memory_maze_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    """Sample Factory env factory. Distinct deterministic seed per (run seed, worker, env-in-worker)."""
    base = getattr(cfg, "seed", None) if cfg is not None else None
    seed = None
    if env_config is not None:
        seed = (0 if base is None else int(base)) * 100003 + int(env_config.get("worker_index", 0)) * 1009 \
            + int(env_config.get("vector_index", 0)) + 1
    return MemoryMazeEnv(ENV_SIZES[full_env_name], seed=seed, render_mode=render_mode,
                         color_input=getattr(cfg, "color_input", "border"))
