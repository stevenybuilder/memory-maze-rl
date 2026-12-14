"""Import-time fixes for sample-factory 2.1.1 (module top level so that spawned SF processes get them too)."""
from sample_factory.algo.learning.learner import Learner

_orig_record_summaries = Learner._record_summaries


def _record_summaries(self, train_loop_vars):
    # SF 2.1.1 bug: with_vtrace=True never creates mb.advantages, but the summary code reads it and the
    # learner dies with "'AttrDict' object has no attribute 'advantages'". Stats only; no effect on training.
    mb = train_loop_vars.mb
    if "advantages" not in mb:
        mb["advantages"] = train_loop_vars.adv
    stats = _orig_record_summaries(self, train_loop_vars)
    stats.update(getattr(self, "_aux_stats", {}))  # aux_loss / aux_fwd / aux_rev (see aux_loss.py)
    return stats


Learner._record_summaries = _record_summaries
