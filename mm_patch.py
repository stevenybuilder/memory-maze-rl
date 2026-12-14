"""Speed patch for Memory Maze: vectorised TargetSphere contact check.

dm_control's TargetSphere._update_activation iterates `for contact in physics.data.contact`
in Python, for every target, on every physics substep (6 targets x 50 substeps per env step on
15x15) -- ~58% of env.step time. The replacement evaluates the SAME predicate
("some active contact involves this target's geom [and one of the specific geoms]") on the
contact arrays with numpy. It reads the same MuJoCo contact list at the same point in the
substep, so reward / target-switch semantics are unchanged (verified by verify_patch.py).

Call apply() before building the env (mm_env.py does this at import time unless MM_NO_PATCH=1).
"""
import os
import numpy as np

_applied = False


def _fast_update_activation(self, physics):
    if self._activated:
        return
    data = physics.data
    if data.ncon == 0:
        return
    c = data.contact
    # mujoco >= 3 exposes contact.geom [ncon, 2]; mujoco 2.x only geom1 / geom2 [ncon] (same data).
    geom = c.geom if hasattr(c, "geom") else np.stack((c.geom1, c.geom2), axis=1)
    hit = (geom == self._geom_id).any(axis=1)
    if self._specific_collision_geom_ids:
        hit &= np.isin(geom, list(self._specific_collision_geom_ids)).any(axis=1)
    if hit.any():
        self._activated = True
        physics.bind(self._material).rgba[-1] = 0


def apply():
    global _applied
    if _applied or os.environ.get("MM_NO_PATCH") == "1":
        return False
    from dm_control.locomotion.props import target_sphere
    target_sphere.TargetSphere._orig_update_activation = target_sphere.TargetSphere._update_activation
    target_sphere.TargetSphere._update_activation = _fast_update_activation
    _applied = True
    return True


def remove():
    global _applied
    from dm_control.locomotion.props import target_sphere
    if _applied:
        target_sphere.TargetSphere._update_activation = target_sphere.TargetSphere._orig_update_activation
        _applied = False
