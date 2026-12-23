#!/usr/bin/env python3
"""Regenerates docs/assets/{speedup,memory}.svg from the numbers in docs/BENCHMARKS.md.

No dependencies. Edit the tables below after re-running the benchmarks, then:
    python3 benchmarks/python/make_charts.py
"""

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent.parent / "docs" / "assets"

SURFACE, TEXT, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
BLUE, ORANGE = "#338ced", "#e76624"
FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# (label, C++ 1-core ms, octomap-rs 1-core ms, octomap-rs 8-core ms)
SPEEDUP = [
    ("GrandTour LiDAR 5 cm", 287.7, 51.3, 10.4),
    ("GrandTour LiDAR 10 cm", 67.1, 18.2, 3.9),
    ("Freiburg scan 2 cm", 14944.6, 1358.9, 292.3),
    ("Temporal decay", 1752.5, 192.1, 42.5),
    ("3D ESDF 4.7M voxels", 837.1, 95.7, 47.7),
    ("Ray casting 100k", 139.9, 65.8, 11.5),
]

# (label, C++ peak RSS MiB, octomap-rs 1-core MiB, octomap-rs 8-core MiB), isolated processes,
# /usr/bin/time; from bench_mcap.py (GrandTour) and bench_memory.py (the rest)
MEMORY = [
    ("GrandTour LiDAR 5 cm", 2303.8, 675.7, 671.6),
    ("GrandTour LiDAR 10 cm", 201.9, 156.6, 146.2),
    ("Freiburg scan 2 cm", 1773.2, 1098.3, 1256.2),
    ("Temporal decay", 180.8, 93.9, 110.8),
    ("3D ESDF 4.7M voxels", 322.7, 116.9, 136.1),
    ("Ray casting 100k", 18.4, 18.6, 19.2),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def bar(x0: float, y: float, w: float, h: float, color: str) -> str:
    """Horizontal bar anchored at x0 with a 4px rounded data end."""
    r = min(4.0, w / 2, h / 2)
    return (
        f'<path d="M{x0:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
        f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{color}"/>'
    )


def chart(title, rows, series, vmax, ticks, fmt, baseline=None, baseline_label="C++ = 1×") -> str:
    W, left, right, top, bh, gap, group = 900, 210, 120, 70, 14, 2, 18
    plot_w = W - left - right
    H = top + len(rows) * (len(series) * (bh + gap) + group) + 30
    sx = lambda v: left + plot_w * v / vmax  # noqa: E731
    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" font-size="13">',
        f'<rect width="{W}" height="{H}" rx="8" fill="{SURFACE}"/>',
        f'<text x="24" y="34" fill="{TEXT}" font-size="16">{esc(title)}</text>',
    ]
    lx = W - 24
    for name, color in reversed(series):
        tw = 8 * len(name)
        lx -= tw
        o.append(f'<text x="{lx}" y="34" fill="{MUTED}">{esc(name)}</text>')
        lx -= 18
        o.append(f'<rect x="{lx}" y="24" width="12" height="12" rx="2" fill="{color}"/>')
        lx -= 18
    y_end = H - 30
    for t in ticks:
        x = sx(t)
        o.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{y_end}" stroke="{GRID}"/>')
        o.append(f'<text x="{x:.1f}" y="{y_end + 18}" fill="{MUTED}" text-anchor="middle">{fmt(t)}</text>')
    y = top
    for label, values in rows:
        gh = len(series) * (bh + gap) - gap
        name, _, sub = label.partition("\n")
        if sub:
            o.append(f'<text x="24" y="{y + gh / 2 - 3:.1f}" fill="{TEXT}">{esc(name)}</text>')
            o.append(f'<text x="24" y="{y + gh / 2 + 12:.1f}" fill="{MUTED}" font-size="11">{esc(sub)}</text>')
        else:
            o.append(f'<text x="24" y="{y + gh / 2 + 4:.1f}" fill="{TEXT}">{esc(name)}</text>')
        for (name, color), (v, txt) in zip(series, values):
            o.append(bar(left, y, max(sx(v) - left, 2), bh, color))
            o.append(f'<text x="{sx(v) + 6:.1f}" y="{y + bh - 3}" fill="{TEXT}">{esc(txt)}</text>')
            y += bh + gap
        y += group - gap
    if baseline is not None:
        x = sx(baseline)
        o.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{y_end}" stroke="{MUTED}" stroke-dasharray="3 3"/>')
        o.append(f'<text x="{x + 4:.1f}" y="{top - 12}" fill="{MUTED}" font-size="11">{baseline_label}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def main() -> None:
    rows = []
    for label, cpp, r1, r8 in SPEEDUP:
        s1, s8 = cpp / r1, cpp / r8
        rows.append((label, [(s1, f"{s1:.1f}×"), (s8, f"{s8:.1f}×")]))
    vmax = max(v for _, vals in rows for v, _ in vals) * 1.05
    step = 10 if vmax < 60 else 20
    OUT.joinpath("speedup.svg").write_text(
        chart(
            "Speedup vs C++ OctoMap 1.10 (1 core, -O3)",
            rows,
            [("octomap-rs 1 core", BLUE), ("octomap-rs 8 cores", ORANGE)],
            vmax,
            list(range(0, int(vmax) + 1, step)),
            lambda t: f"{t}×",
            baseline=1,
        )
    )

    rows = []
    for label, cpp, r1, r8 in MEMORY:
        p1, p8 = 100 * r1 / cpp, 100 * r8 / cpp
        rows.append((f"{label}\nC++: {cpp:,.0f} MiB", [(p1, f"{p1:.0f}%  {r1:,.0f} MiB"), (p8, f"{p8:.0f}%  {r8:,.0f} MiB")]))
    OUT.joinpath("memory.svg").write_text(
        chart(
            "Peak memory vs C++ OctoMap 1.10 (lower is better)",
            rows,
            [("octomap-rs 1 core", BLUE), ("octomap-rs 8 cores", ORANGE)],
            130,
            [0, 25, 50, 75, 100, 125],
            lambda t: f"{t}%",
            baseline=100,
            baseline_label="C++ = 100%",
        )
    )

if __name__ == "__main__":
    main()
