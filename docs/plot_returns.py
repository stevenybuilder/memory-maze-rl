"""Draw each recorded seed-0 training summary at its actual environment step."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
colors = {"hmem": "#02796b", "lstm": "#435ac5"}
series = {key: [] for key in colors}
with (HERE.parent / "returns.csv").open(newline="") as source:
    for row in csv.DictReader(source):
        if row["seed"] == "0":
            series[row["agent"]].append((int(row["environment_steps"]) / 1e6,
                                         float(row["mean_return_last_100_episodes"])))

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="422" '
       'viewBox="0 0 1000 422" font-family="Arial, Helvetica, sans-serif">',
       '<title>Trailing mean training return by environment steps, seed 0</title>',
       '<rect width="1000" height="422" fill="#f5f8fb" rx="14"/>']


def label(x, y, value, size=16, color="#435d72", bold=False, anchor="start"):
    weight = 700 if bold else 400
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
               f'font-size="{size}" font-weight="{weight}">{value}</text>')


def px(steps):
    return 63 + 22 * steps


def py(reward):
    return 344 - 16 * reward


label(30, 39, "Training return on 9 × 9 mazes", 26, "#102945", True)
label(30, 68, "Mean over the last 100 episodes at each recorded step", 17)
for y in range(0, 17, 4):
    label(45, py(y) + 5, y, anchor="end")
    svg.append(f'<path d="M63 {py(y)}H723" stroke="#cbd8e4"/>')
for x in range(0, 31, 5):
    label(px(x), 370, x, anchor="middle")
label(393, 402, "Environment steps (millions)", 17, anchor="middle")
for key, points in series.items():
    points.sort()
    color = colors[key]
    coords = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in points)
    dash = ' stroke-dasharray="7 5"' if key == "lstm" else ""
    svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
               f'stroke-width="3" stroke-linejoin="round"{dash}/>')
    for x, y in points:
        svg.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="3.4" '
                   f'fill="{color}" stroke="white" stroke-width="0.85"/>')
    x, y = points[-1]
    svg.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="6" '
               f'fill="{color}" stroke="white" stroke-width="2"/>')
    top = 137 if key == "hmem" else 251
    name = "Delayed writes" if key == "hmem" else "LSTM"
    svg.append(f'<path d="M760 {top-6}h30" stroke="{color}" stroke-width="3"{dash}/>')
    label(800, top, name, 18, color, True)
    label(760, top + 38, f"{y:.2f}", 30, "#102945", True)
    label(760, top + 64, f"at {x:.2f}M steps")
label(760, 98, "LAST READING  /  SEED 0", 14, "#435d72", True)
(HERE / "returns.svg").write_text("\n".join(svg + ["</svg>", ""]), encoding="utf-8")
