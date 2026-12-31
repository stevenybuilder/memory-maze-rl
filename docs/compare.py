"""Recompute comparisons from reported measurements. Run with Python 3.9+."""
import csv
from pathlib import Path
from statistics import mean

def measurements(name):
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return {key: [float(x) for x in values] for key, *values in rows}

errors = measurements("prediction.csv")
baseline = errors["Full attention"]
for arm, values in errors.items():
    assert len(values) == len(baseline) == 3
    gains = [100 * (1 - x / y) for x, y in zip(values, baseline)]
    print(f"{arm:26} mean error {mean(values):.4f}    vs full attention",
          " ".join(f"{x:+.1f}%" for x in gains))
times = measurements("timing.csv")
for kernel, (ms,) in times.items():
    print(f"{kernel:26} {ms:5.1f} ms   {times['Sequential scan'][0] / ms:.2f}x")
