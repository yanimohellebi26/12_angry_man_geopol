"""Render the A/B/C comparison figure from the committed sweep (no plotting deps).

Reads ``analysis/sweep_12agent/runs.csv`` (one row per debate) and writes small
multiples — one panel per metric, one column per configuration (mean of its
runs) plus one dot per individual debate — as light and dark SVGs:

    uv run python scripts/plot_results.py      # -> docs/img/abc-results-{light,dark}.svg
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

RUNS = Path("analysis/sweep_12agent/runs.csv")
OUT = Path("docs/img")

CONFIGS = [("A", "Same model"), ("B", "Mixed models"), ("C", "Mixed + RAG")]
# (csv column, title, note, y-min, y-max, ticks, value format)
PANELS = [
    ("final_convergence_index", "Convergence index", "1 = consensus · below 0 = views spread out",
     -0.6, 0.6, (-0.5, 0.0, 0.5), "{:+.2f}"),
    ("final_polarization", "Polarization", "bimodality coefficient · above 0.555 = two camps",
     0.0, 1.0, (0.0, 0.5, 1.0), "{:.2f}"),
    ("final_entropy", "Entropy of convictions", "Shannon, bits · higher = more spread",
     0.0, 2.5, (0.0, 1.0, 2.0), "{:.2f}"),
    ("n_communities", "Opinion communities", "Louvain on the influence graph",
     0.0, 6.0, (0, 2, 4, 6), "{:.1f}"),
]
THEMES = {
    # Reference palette (dataviz skill): categorical slots 1-3, validated both modes.
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e7e7e7",
              "axis": "#bdbdbd", "series": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#303030",
             "axis": "#5a5a5a", "series": ["#338ced", "#e76624", "#00a888"]},
}
W, H = 960, 760
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _column(x: float, y0: float, y1: float, width: float = 24, r: float = 4) -> str:
    """Column from baseline y0 to data-end y1: 4px rounded data end, square baseline."""
    h = abs(y1 - y0)
    r = min(r, h / 2, width / 2)
    left, right = x - width / 2, x + width / 2
    if h == 0:
        return ""
    if y1 < y0:  # grows up
        return (f"M{left},{y0} V{y1 + r} Q{left},{y1} {left + r},{y1} H{right - r} "
                f"Q{right},{y1} {right},{y1 + r} V{y0} Z")
    return (f"M{left},{y0} V{y1 - r} Q{left},{y1} {left + r},{y1} H{right - r} "
            f"Q{right},{y1} {right},{y1 - r} V{y0} Z")


def render(rows: list[dict], theme: dict) -> str:
    t = theme
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}" role="img" '
        'aria-label="Comparison of configurations A, B and C on four opinion metrics">',
        f'<rect width="{W}" height="{H}" fill="{t["surface"]}"/>',
        f'<text x="40" y="46" font-size="22" font-weight="600" fill="{t["text"]}">'
        "First sweep: with mixed models, then RAG, the 12 agents agree less</text>",
        f'<text x="40" y="72" font-size="14" fill="{t["muted"]}">'
        "Final round of each debate · column = mean of 2 debates (topics S1, S2) · "
        "dot = one debate · indicative only (n = 2)</text>",
    ]
    # Legend (identity is also carried by the x-axis labels under each column).
    lx = 40
    for i, (cfg, label) in enumerate(CONFIGS):
        out.append(f'<rect x="{lx}" y="94" width="12" height="12" rx="3" fill="{t["series"][i]}"/>')
        text = f"{cfg} · {label}"
        out.append(f'<text x="{lx + 18}" y="105" font-size="13" fill="{t["text"]}">{escape(text)}</text>')
        lx += 18 + 8 * len(text) + 28
    out.append(f'<circle cx="{lx + 6}" cy="100" r="5" fill="{t["text"]}" '
               f'stroke="{t["surface"]}" stroke-width="2"/>')
    out.append(f'<text x="{lx + 18}" y="105" font-size="13" fill="{t["text"]}">one debate</text>')

    pw, ph = 420, 268
    origins = [(40, 140), (500, 140), (40, 450), (500, 450)]
    for (col, title, note, lo, hi, ticks, fmt), (ox, oy) in zip(PANELS, origins, strict=True):
        out.append(f'<text x="{ox}" y="{oy}" font-size="15" font-weight="600" '
                   f'fill="{t["text"]}">{escape(title)}</text>')
        out.append(f'<text x="{ox}" y="{oy + 19}" font-size="12" fill="{t["muted"]}">'
                   f"{escape(note)}</text>")
        top, bottom = oy + 40, oy + ph - 50
        left, right = ox + 40, ox + pw

        def y(v: float, top=top, bottom=bottom, lo=lo, hi=hi) -> float:
            return bottom - (v - lo) / (hi - lo) * (bottom - top)

        for tick in ticks:
            ty = y(tick)
            stroke = t["axis"] if tick == 0 else t["grid"]
            out.append(f'<line x1="{left}" x2="{right}" y1="{ty:.1f}" y2="{ty:.1f}" '
                       f'stroke="{stroke}" stroke-width="1"/>')
            label = f"{tick:g}" if tick != 0 else "0"
            out.append(f'<text x="{left - 8}" y="{ty + 4:.1f}" font-size="12" text-anchor="end" '
                       f'fill="{t["muted"]}" font-variant-numeric="tabular-nums">{label}</text>')

        step = (right - left) / len(CONFIGS)
        for i, (cfg, label) in enumerate(CONFIGS):
            values = [float(r[col]) for r in rows if r["configuration"] == cfg]
            cx = left + step * (i + 0.5)
            m = mean(values)
            out.append(f'<path d="{_column(cx, y(max(lo, 0.0)), y(m))}" fill="{t["series"][i]}"/>')
            for j, v in enumerate(sorted(values)):
                dx = (j - (len(values) - 1) / 2) * 12
                out.append(f'<circle cx="{cx + dx:.1f}" cy="{y(v):.1f}" r="5" fill="{t["text"]}" '
                           f'stroke="{t["surface"]}" stroke-width="2"/>')
            out.append(f'<text x="{cx:.1f}" y="{bottom + 22}" font-size="13" text-anchor="middle" '
                       f'fill="{t["text"]}">{escape(cfg)} · {fmt.format(m)}</text>')
            out.append(f'<text x="{cx:.1f}" y="{bottom + 39}" font-size="11" text-anchor="middle" '
                       f'fill="{t["muted"]}">{escape(label)}</text>')

    out.append(f'<text x="40" y="{H - 18}" font-size="11" fill="{t["muted"]}">'
               "Source: analysis/sweep_12agent/runs.csv · 12 agents, max 3 rounds, "
               "temperature 0.7 · one run per topic and configuration</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the A/B/C comparison figure.")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with args.runs.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        path = args.out / f"abc-results-{name}.svg"
        path.write_text(render(rows, theme), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
