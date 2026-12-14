"""Training curve from a Sample Factory log: python curve.py <log> [n_points]
Prints (env steps, mean return over SF's running window of the last --stats_avg=100 finished episodes)."""
import re, sys, json
frames, pts, fps = 0, [], []
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"Fps is \(10 sec: ([\d.]+|nan).*Total num frames: (\d+)", line)
    if m:
        frames = int(m.group(2))
        if m.group(1) != "nan":
            fps.append(float(m.group(1)))
    m = re.search(r"Avg episode reward: \[\(0, '([-\d.]+)'\)\]", line)
    if m:
        pts.append((frames, float(m.group(1))))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
idx = [round((i + 1) * (len(pts) - 1) / n) for i in range(n)] if pts else []
steady = fps[len(fps) // 5:]
print(json.dumps(dict(total_frames=frames, steady_fps_mean=round(sum(steady) / max(1, len(steady)), 1),
                      curve=[pts[i] for i in idx], first=pts[:1], n_reports=len(pts))))
