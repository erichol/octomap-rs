#!/usr/bin/env python3
"""Regenerates docs/assets/{speedup,memory}.svg from the numbers in docs/BENCHMARKS.md.

No dependencies. Edit the tables below after re-running the benchmarks, then:
    python3 benchmarks/python/make_charts.py
"""

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent.parent / "docs" / "assets"

SURFACE, TEXT, MUTED = "#191919", "#efefef", "#9c9c9c"
GRAY, BLUE, ORANGE = "#6e6e6e", "#338ced", "#e76624"
FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SERIES = [("C++ OctoMap", GRAY), ("octomap-rs · 1 core", BLUE), ("octomap-rs · 8 cores", ORANGE)]

# (label, C++ 1-core ms, octomap-rs 1-core ms, octomap-rs 8-core ms)
SPEEDUP = [
    ("GrandTour LiDAR 5 cm", 287.7, 51.3, 10.4),
    ("GrandTour LiDAR 10 cm", 67.1, 18.2, 3.9),
    ("Freiburg scan 2 cm", 14944.6, 1358.9, 292.3),
    ("Temporal decay", 1752.5, 192.1, 42.5),
    ("3D ESDF", 837.1, 95.7, 47.7),
    ("Ray casting", 139.9, 65.8, 11.5),
]

# (label, C++ peak RSS MiB, octomap-rs 1-core MiB, octomap-rs 8-core MiB), isolated processes,
# /usr/bin/time; from bench_mcap.py (GrandTour) and bench_memory.py (the rest)
MEMORY = [
    ("GrandTour LiDAR 5 cm", 2303.8, 675.7, 671.6),
    ("GrandTour LiDAR 10 cm", 201.9, 156.6, 146.2),
    ("Freiburg scan 2 cm", 1773.2, 1098.3, 1256.2),
    ("Temporal decay", 180.8, 93.9, 110.8),
    ("3D ESDF", 322.7, 116.9, 136.1),
    ("Ray casting", 18.4, 18.6, 19.2),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def bar(x0: float, y: float, w: float, h: float, color: str) -> str:
    """Horizontal bar anchored at x0 with a rounded data end."""
    r = min(3.0, w / 2, h / 2)
    return (
        f'<path d="M{x0:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
        f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{color}"/>'
    )


def chart(title: str, subtitle: str, rows) -> str:
    """rows: [(label, [(length 0..1, value text) for each of SERIES])]"""
    W, left, plot_w, top, bh, gap, group = 900, 200, 560, 92, 10, 3, 22
    gh = len(SERIES) * (bh + gap) - gap
    H = top + len(rows) * (gh + group) + 4
    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" font-size="12">',
        f'<rect width="{W}" height="{H}" rx="8" fill="{SURFACE}"/>',
        f'<text x="24" y="36" fill="{TEXT}" font-size="16">{esc(title)}</text>',
        f'<text x="24" y="58" fill="{MUTED}">{esc(subtitle)}</text>',
    ]
    lx = left
    for name, color in SERIES:
        o.append(f'<rect x="{lx}" y="68" width="10" height="10" rx="2" fill="{color}"/>')
        o.append(f'<text x="{lx + 16}" y="77" fill="{MUTED}">{esc(name)}</text>')
        lx += 190
    y = top
    for label, values in rows:
        o.append(f'<text x="24" y="{y + gh / 2 + 4:.1f}" fill="{TEXT}" font-size="13">{esc(label)}</text>')
        for (_, color), (frac, txt) in zip(SERIES, values):
            w = max(plot_w * frac, 4)
            o.append(bar(left, y, w, bh, color))
            ink = MUTED if color == GRAY else TEXT
            o.append(f'<text x="{left + w + 8:.1f}" y="{y + bh - 1}" fill="{ink}">{esc(txt)}</text>')
            y += bh + gap
        y += group - gap
    o.append("</svg>")
    return "\n".join(o) + "\n"


def main() -> None:
    vmax = max(cpp / r8 for _, cpp, _, r8 in SPEEDUP)
    rows = []
    for label, cpp, r1, r8 in SPEEDUP:
        s1, s8 = cpp / r1, cpp / r8
        rows.append((label, [(1 / vmax, "1×"), (s1 / vmax, f"{s1:.1f}×"), (s8 / vmax, f"{s8:.1f}×")]))
    OUT.joinpath("speedup.svg").write_text(
        chart("Speedup over C++ OctoMap 1.10", "higher is better · C++ is single-threaded, -O3", rows)
    )

    rows = []
    for label, cpp, r1, r8 in MEMORY:
        top = max(cpp, r1, r8)
        rows.append(
            (label, [(v / top, f"{v:,.0f} MiB" + ("" if v is cpp else f"  ({(v / cpp - 1) * 100:+.0f}%)")) for v in (cpp, r1, r8)])
        )
    OUT.joinpath("memory.svg").write_text(
        chart("Peak memory", "lower is better · OS peak RSS, each workload in its own process", rows)
    )


if __name__ == "__main__":
    main()
