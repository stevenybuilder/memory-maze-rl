"""Equivalence check: patched vs unpatched env, same seed, same random actions.
Compares reward, target_color (target switches), and image at every step."""
import os, sys, json, time
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np
import mm_patch
from memory_maze import tasks


def make(size, seed):
    """memory-maze 1.0.3 takes seed=; 1.0.2 (the R2I image) takes random_state=. Same task either way."""
    f = getattr(tasks, f"memory_maze_{size}")
    try:
        return f(seed=seed)
    except TypeError:
        return f(random_state=np.random.RandomState(seed))


def rollout(size, seed, n, patched):
    (mm_patch.apply if patched else mm_patch.remove)()
    env = make(size, seed)
    rng = np.random.default_rng(seed)
    ts = env.reset()
    rew, col, img = [], [ts.observation["target_color"].copy()], [ts.observation["image"].copy()]
    t0 = time.time()
    for _ in range(n):
        ts = env.step(int(rng.integers(6)))
        rew.append(float(ts.reward)); col.append(ts.observation["target_color"].copy()); img.append(ts.observation["image"].copy())
        if ts.last():
            ts = env.reset()
    dt = time.time() - t0
    env.close()
    return np.array(rew), np.array(col), np.array(img), n / dt


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "9x9"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    for seed in (1, 2, 3):
        r0, c0, i0, s0 = rollout(size, seed, n, False)
        r1, c1, i1, s1 = rollout(size, seed, n, True)
        sw = int((np.abs(np.diff(c0, axis=0)).sum(1) > 0).sum())
        print(json.dumps(dict(size=size, seed=seed, steps=n, return_unpatched=float(r0.sum()), return_patched=float(r1.sum()),
              target_switches=sw, rewards_identical=bool((r0 == r1).all()), target_color_identical=bool((c0 == c1).all()),
              images_identical=bool((i0 == i1).all()), n_image_frames_differ=int((i0 != i1).reshape(len(i0), -1).any(1).sum()),
              sps_unpatched=round(s0, 1), sps_patched=round(s1, 1))), flush=True)

    # Shadow check: on EVERY substep call, evaluate the fast predicate and the original loop on the
    # same physics state and count disagreements. Forward-biased actions => many more target touches.
    from dm_control.locomotion.props import target_sphere as _ts
    mm_patch.remove()
    orig = _ts.TargetSphere._update_activation
    stats = dict(calls=0, activations=0, disagreements=0)

    def shadow(self, physics):
        was = self._activated
        mm_patch._fast_update_activation(self, physics)
        fast = self._activated
        self._activated = was
        orig(self, physics)
        stats["calls"] += 1
        stats["activations"] += int(self._activated and not was)
        stats["disagreements"] += int(fast != self._activated)

    _ts.TargetSphere._update_activation = shadow
    for seed in (1, 2, 3):
        env = make(size, seed)
        rng = np.random.default_rng(seed); env.reset(); ret = 0.0
        for _ in range(n):
            ts = env.step(int(rng.choice(6, p=[0.05, 0.45, 0.1, 0.1, 0.15, 0.15]))); ret += ts.reward
            if ts.last(): env.reset()
        env.close()
        print(json.dumps(dict(shadow_seed=seed, ret=ret, **stats)), flush=True)
    _ts.TargetSphere._update_activation = orig
