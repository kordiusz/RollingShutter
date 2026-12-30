"""Rysunek do pracy (sekcja 3.2): schemat autoenkodera "ae" (src/raft_unet.py: ConvAutoencoder).

Prostokąt = mapa cech po danym stopniu sieci: wysokość ~ rozdzielczość, szerokość ~ log liczby kanałów.
Wyróżnione wąskie gardło 16 x 16 x 512 = 131072 liczb, mniej niż jeden obraz RGB 256 x 256 (196608).
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_autoenkoder.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).parent / "autoenkoder"
ENC, DEC, BOT, IO = "#4C78A8", "#59A14F", "#E15759", "#BAB0AC"

# (rozdzielczość, kanały, kolor)
stages = [(256, 10, IO), (256, 32, ENC), (128, 64, ENC), (64, 128, ENC), (32, 256, ENC), (16, 512, BOT),
          (32, 256, DEC), (64, 128, DEC), (128, 64, DEC), (256, 32, DEC), (256, 3, IO)]
H = lambda s: 2.2 * (s / 256) ** 0.5              # wysokość prostokąta
W = lambda c: 0.09 + 0.05 * max(c.bit_length() - 2, 0)   # szerokość ~ log2(kanały)

plt.rcParams.update({"font.family": "Calibri", "font.size": 10})
fig, ax = plt.subplots(figsize=(7.8, 3.3))
x, gap, cy = 0.0, 0.32, 0.0
centers = []
for i, (s, c, col) in enumerate(stages):
    w, h = W(c), H(s)
    ax.add_patch(Rectangle((x, cy - h / 2), w, h, fc=col, ec="black", lw=0.6, alpha=0.9))
    ax.text(x + w / 2, cy + h / 2 + 0.07, str(c), ha="center", va="bottom", fontsize=9)
    ax.text(x + w / 2, cy - h / 2 - 0.07, f"{s}", ha="center", va="top", fontsize=9, color="#555555")
    centers.append((x, x + w))
    x += w + gap
for (_, r), (l, _) in zip(centers, centers[1:]):
    ax.add_patch(FancyArrowPatch((r + 0.03, cy), (l - 0.03, cy), arrowstyle="-|>", mutation_scale=8, lw=0.8))

# opisy wejścia i wyjścia
x0, x1 = centers[0][0], centers[-1][1]
ax.text(x0, -1.55, "wejście: obraz A (3), obraz B (3),\nwspółrzędne (2), chwile odczytu (2)",
        ha="left", va="top", fontsize=9)
ax.text(x1, -1.55, "wyjście: obraz\nwynikowy (3)", ha="right", va="top", fontsize=9)
# koder / dekoder
mid = centers[5]
ax.annotate("", xy=(centers[1][0], 1.62), xytext=(mid[0] - 0.05, 1.62),
            arrowprops=dict(arrowstyle="<->", lw=0.6, color=ENC))
ax.text((centers[1][0] + mid[0]) / 2, 1.68, "koder", ha="center", va="bottom", color=ENC, fontsize=10)
ax.annotate("", xy=(mid[1] + 0.05, 1.62), xytext=(centers[9][1], 1.62),
            arrowprops=dict(arrowstyle="<->", lw=0.6, color=DEC))
ax.text((mid[1] + centers[9][1]) / 2, 1.68, "dekoder", ha="center", va="bottom", color=DEC, fontsize=10)
# wąskie gardło
bx = (mid[0] + mid[1]) / 2
ax.annotate("wąskie gardło: 16 × 16 × 512 = 131072 liczb\n"
            "jeden obraz RGB: 256 × 256 × 3 = 196608 liczb\n"
            "brak połączeń pomijających: cała informacja przechodzi tędy",
            xy=(bx, -H(16) / 2 - 0.25), xytext=(bx, -1.0), ha="center", va="top", fontsize=9, color=BOT,
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color=BOT))

ax.set_xlim(-0.1, x1 + 0.1)
ax.set_ylim(-2.25, 1.95)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
print(f"zapisano {OUT}.pdf/.png")
