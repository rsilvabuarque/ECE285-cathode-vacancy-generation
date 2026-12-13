"""Draw the expanded manuscript schematic and embed the original workflow."""

from io import BytesIO
from itertools import combinations
from math import cos, pi, sin, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle
from pypdf import PdfReader, PdfWriter, Transformation

FIGURES = Path(__file__).resolve().parent / "figures"
WIDTH, HEIGHT = 5.5, 4.63
INK, MUTED, TEAL = "#1e3144", "#506679", "#057a78"
RING, RULE = "#a4bbc1", "#d2dde1"
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.3, "text.color": INK,
    "pdf.fonttype": 42, "axes.unicode_minus": False,
})

fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, HEIGHT))
ax.set_axis_off()


def text(x, y, value, *, size=8.1, align="left", color=INK, weight="normal"):
    return ax.text(x, y, value, fontsize=size, va="center", ha=align,
                   color=color, weight=weight)


def line(x0, x1, y, *, color=RULE, width=.7):
    ax.plot([x0, x1], [y, y], color=color, lw=width, solid_capstyle="round")


def site(x, y, state, *, radius=.042, ghost=False):
    edge = TEAL if state in ("occupied", "vacant") else MUTED
    ax.add_patch(Circle(
        (x, y), radius,
        facecolor=edge if state == "occupied" else "white",
        edgecolor=edge, linewidth=.85,
        linestyle=(0, (1.3, 1.15)) if state == "unassigned" else "solid",
        alpha=.30 if ghost else 1.0, zorder=5
    ))


def center(x, y):
    line(x-.035, x+.035, y, color=INK, width=.95)
    ax.plot([x, x], [y-.035, y+.035], c=INK, lw=.95)


def ring(x, y, r, color=RING):
    ax.add_patch(Circle((x, y), r, fill=False, lw=.75, ec=color))


def polar(x, y, radius, angle_deg):
    angle = angle_deg*pi/180
    return x+radius*cos(angle), y+radius*sin(angle)


# (a) Periodic neighbor summaries and density-based local information.
text(.045, 4.52, "(a)  Local environment features", size=10.3, weight="bold")
text(.045, 4.31, "Radial shells", size=8.9, weight="bold")
text(.99, 4.31, "Decoder", size=8.1, color=MUTED)
text(2.86, 4.31, "SOAP", size=8.9, weight="bold")
text(3.38, 4.31, "CVAE encoder", size=8.1, color=MUTED)
ax.plot([2.70, 2.70], [3.19, 4.25], lw=.65, c=RULE)

x, y, a = .73, 3.79, .222
ring(x, y, a, color="#6c9a9f")
ring(x, y, sqrt(3)*a)
center(x, y)
inner = ("occupied", "occupied", "vacant", "vacant", "unassigned", "unassigned")
outer = ("vacant", "unassigned", "occupied", "vacant", "occupied", "unassigned")
for radius, offset, states in ((a, 0, inner), (sqrt(3)*a, 30, outer)):
    for i, state in enumerate(states):
        site(*polar(x, y, radius, i*60+offset), state)
text(1.31, 4.10, "First shell fractions", weight="bold")
for row, state in enumerate(("occupied", "vacant", "unassigned")):
    row_y = 3.93 - .176*row
    site(1.355, row_y, state)
    text(1.46, row_y, f"1/3 {state}")
text(.045, 3.265, "Group periodic sites by distance.", color=MUTED)


def soap_example(x, y, theta):
    a = .285
    ring(x, y, a, "#c1d0d3")
    for angle in range(0, 360, 60):
        px, py = polar(x, y, a, angle)
        if angle in (0, theta):
            # Smoothed atom density rendered as nested vector contours.
            for level in range(22, 0, -1):
                radius = .104*level/22
                ax.add_patch(Circle((px, py), radius, facecolor=TEAL,
                                    edgecolor="none", alpha=.070, zorder=2))
            ax.plot([x, px], [y, py], lw=.76, c=MUTED, zorder=4)
            site(px, py, "occupied", radius=.039)
        else:
            site(px, py, "vacant", radius=.024)
    center(x, y)
    ax.add_patch(Arc((x, y), .214, .214, theta1=0, theta2=theta,
                     edgecolor=INK, lw=.9, zorder=5))
    text(x, y-.376, f"{theta}°", size=8.1, align="center", weight="semibold")


soap_example(3.43, 3.876, 60)
soap_example(4.83, 3.876, 120)
text(4.153, 4.015, "Smoothed\nLi density", size=7.35, align="center", color=MUTED)
ax.annotate("", xy=(3.806, 3.912), xytext=(3.92, 3.969),
            arrowprops={"arrowstyle": "-", "lw": .64, "color": MUTED})
text(2.86, 3.265, "Same shell counts, different pair angles.", color=MUTED)
line(.045, 5.455, 3.142)

# (b) Three drawings from the two symmetry orbits of a toy periodic chain.
text(.045, 3.011, "(b)  Symmetry orbits", size=10.3, weight="bold")
text(.045, 2.833, "Four periodic Li sites with two occupied", color=MUTED)


def orbit(mask):
    result = set()
    for orientation in (mask, mask[::-1]):
        for shift in range(len(mask)):
            result.add(orientation[shift:] + orientation[:shift])
    return result


base, shifted, alternating = "1100", "1001", "1010"
assert base[1:] + base[:1] == shifted
assert orbit(base) == orbit(shifted)
assert orbit(base).isdisjoint(orbit(alternating))
assert orbit(base) | orbit(alternating) == {
    "".join("1" if i in pair else "0" for i in range(4))
    for pair in combinations(range(4), 2)
}

for xc, mask, label in ((.86, base, "Original"), (2.75, shifted, "One-site shift"),
                         (4.64, alternating, "Alternating")):
    text(xc, 2.615, label, align="center", weight="semibold")
    pitch = .242
    y = 2.419
    a, b = xc-2*pitch, xc+2*pitch
    ax.add_patch(Rectangle((a, y-.087), b-a, .174, linewidth=.65,
                           facecolor="#f4f8f8", edgecolor=RING, zorder=1))
    line(a-pitch/2, b+pitch/2, y)
    for i in range(-1, 5):
        state = "occupied" if mask[i%4] == "1" else "vacant"
        site(xc + (i-1.5)*pitch, y, state, ghost=i not in range(4))
    text(xc, 2.212, " ".join(mask), align="center", color=MUTED)

ax.add_patch(FancyArrowPatch((1.59, 2.418), (2.01, 2.418), arrowstyle="-|>",
                            color=MUTED, mutation_scale=7.5, lw=.75))
line(.36, 3.25, 2.079, color="#82adae", width=.9)
line(4.14, 5.14, 2.079, color=RING, width=.9)
text(1.805, 1.954, "Same orbit", color=TEAL, align="center", weight="semibold")
text(4.64, 1.954, "Different orbit", color=MUTED, align="center", weight="semibold")
line(.045, 5.455, 1.839)

# (c) Preserve the original vector workflow at the same text-column width.
text(.045, 1.699, "(c)  Generation and scoring", size=10.3, weight="bold")
base_figure = BytesIO()
fig.savefig(base_figure, format="pdf")
plt.close(fig)
base_figure.seek(0)
top = PdfReader(base_figure).pages[0]
workflow = PdfReader(FIGURES / "workflow.pdf").pages[0]
scale = float(top.mediabox.width)/float(workflow.mediabox.width)
assert scale*float(workflow.mediabox.height) < 1.63*72
top.merge_transformed_page(workflow, Transformation().scale(scale), over=True)
writer = PdfWriter()
writer.add_page(top)
writer.add_metadata({"/Title": "Figure 1. Local features, symmetry orbits, and conditional generation"})
with (FIGURES / "figure1_expanded.pdf").open("wb") as handle:
    writer.write(handle)
