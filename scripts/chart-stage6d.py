"""Draw the stage 6d results chart (retrained Gemma vs counters, both splits) as a dark-theme SVG.

Reads the 6d table from results-stage6d.md, so the chart always matches the
generated results. Style matches chart-stage6-coverage.py: transparent
background, orange for the random split, grey for twins kept together, and a
dashed line at the paper's reported 63.7%.

    python scripts/chart-stage6d.py [results-stage6d.md] [out.svg]
"""

import re
import sys

ORANGE, GREY = "#F76E25", "#9A9A9A"
PAPER = 63.7
TITLE = "Keep the twins together and the retrained model falls to counting level"
SUBTITLE = "Top-1 accuracy on held-out steps of the LANCE lifecycle file, seed 0"
GROUPS = [
    ("Retrained Gemma", "exact technique ID"),
    ("Longest matching", "history counter"),
    ("Follower", "counter"),
]
BASE, PX = 360, 3.2  # y of the 0% line; 240 px = 75%


def read_6d(md):
    """{split: [Gemma exact %, longest match %, follower %]} from the 6d table."""
    pattern = r"^\| (random|grouped) \| ([\d.]+)% \| [\d.]+% \| ([\d.]+)% \| ([\d.]+)% \|$"
    return {
        m[0]: [float(x) for x in m[1:]] for m in re.findall(pattern, md, re.MULTILINE)
    }


def y(pct):
    return BASE - pct * PX


def bar(x, value, fill):
    if value == 0:
        return ""
    top = y(value)
    return f'  <path d="M{x} {BASE} V{top + 4:.2f} a4 4 0 0 1 4 -4 h48 a4 4 0 0 1 4 4 V{BASE} Z" fill="{fill}"/>\n'


def svg(random, grouped):
    desc = (
        "Top-1 accuracy on held-out steps of the 694-lifecycle LANCE file, seed 0. "
        + " ".join(
            f"{' '.join(g)}: random split {r:.1f}%, twins kept together {t:.1f}%."
            for g, r, t in zip(GROUPS, random, grouped, strict=True)
        )
        + f" The paper reports {PAPER:g}%."
    )
    out = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 420" width="680" height="420" '
            'font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-labelledby="t d">\n'
        ),
        f'  <title id="t">{TITLE}</title>\n',
        f'  <desc id="d">{desc}</desc>\n',
        f'  <text x="24" y="36" font-size="18" font-weight="650" fill="#E8E0D5">{TITLE}</text>\n',
        f'  <text x="24" y="57" font-size="13" fill="#9A9A9A">{SUBTITLE}</text>\n',
        '  <g font-size="12" fill="#C9C2B8">\n',
        f'    <rect x="24" y="75" width="12" height="12" rx="3" fill="{ORANGE}"/>\n',
        '    <text x="42" y="85">Random split</text>\n',
        f'    <rect x="150" y="75" width="12" height="12" rx="3" fill="{GREY}"/>\n',
        '    <text x="168" y="85">Twins kept together</text>\n',
        "  </g>\n\n",
        "  <!-- 240 px = 75%, y = 360 - 3.2 * pct. Group centre = 156 + 200i, bars 56 wide, 2 px gap. -->\n",
        '  <g stroke="#2A2A2A" stroke-width="1">\n',
    ]
    for pct in (75, 50, 25):
        out.append(f'    <line x1="56" y1="{y(pct):g}" x2="656" y2="{y(pct):g}"/>\n')
    out.append(
        f'    <line x1="56" y1="{BASE}" x2="656" y2="{BASE}" stroke="#3A3A3A"/>\n  </g>\n'
    )
    out.append('  <g font-size="11" fill="#6E6E6E" text-anchor="end">\n')
    for pct in (75, 50, 25, 0):
        out.append(f'    <text x="46" y="{y(pct) + 4:g}">{pct}%</text>\n')
    out.append("  </g>\n")
    out.append(
        f'  <line x1="56" y1="{y(PAPER):.2f}" x2="656" y2="{y(PAPER):.2f}" '
        'stroke="#C9C2B8" stroke-width="1.5" stroke-dasharray="6 4"/>\n'
        f'  <text x="656" y="{y(PAPER) - 7:.2f}" font-size="12" fill="#C9C2B8" '
        f'text-anchor="end">Paper\'s reported score, {PAPER:g}%</text>\n'
    )
    labels = []
    for i, (r, t) in enumerate(zip(random, grouped, strict=True)):
        c = 156 + 200 * i
        out += [bar(c - 57, r, ORANGE), bar(c + 1, t, GREY)]
        labels.append(f'    <text x="{c - 29}" y="{y(r) - 8:.2f}">{r:.1f}%</text>\n')
        labels.append(f'    <text x="{c + 29}" y="{y(t) - 8:.2f}">{t:.1f}%</text>\n')
    out.append(
        '  <g font-size="13" font-weight="650" text-anchor="middle" fill="#E8E0D5">\n'
    )
    out += labels
    out.append("  </g>\n")
    out.append('  <g font-size="12.5" text-anchor="middle" fill="#C9C2B8">\n')
    for i, (a, b) in enumerate(GROUPS):
        c = 156 + 200 * i
        out.append(
            f'    <text x="{c}" y="382">{a}</text>\n    <text x="{c}" y="398">{b}</text>\n'
        )
    out.append("  </g>\n</svg>\n")
    return "".join(out)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results-stage6d.md"
    dst = sys.argv[2] if len(sys.argv) > 2 else "retrain-twins.svg"
    with open(src, encoding="utf-8") as f:
        rows = read_6d(f.read())
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg(rows["random"], rows["grouped"]))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
