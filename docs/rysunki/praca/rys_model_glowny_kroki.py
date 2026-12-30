"""Rysunek do pracy (sekcja 3.2): model główny w trzech krokach, bez obrazków (uwaga promotora: za małe literki).

Każdy rząd: dane -> blok -> wynik, wynik kroku jest wejściem następnego. Szerokość 5.5 cala = szerokość tekstu,
więc przy width=\\linewidth litery mają w druku 11 pt. Niebieski = uczone sieci, szary = bez uczonych parametrów.
Zastępuje model_glowny.pdf. Uruchom z katalogu repo:  python docs/rysunki/praca/rys_model_glowny_kroki.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "model_glowny_kroki"
NET, FIX, FS = "#3B6EA5", "#DEDEDE", 11
plt.rcParams.update({"font.family": "Calibri", "font.size": FS, "mathtext.fontset": "custom", "mathtext.it": "Calibri:italic",
                     "mathtext.rm": "Calibri", "pdf.fonttype": 42})
STEPS = [("obrazy A i B", "RAFT", NET, "przepływ optyczny"),
         ("obrazy A i B,\nprzepływ optyczny", "geometria\nkorekcji", FIX, "A i B przesunięte\ndo chwili $t$ = 0"),
         ("A i B przesunięte\ndo chwili $t$ = 0", "U-Net", NET, "obraz wynikowy")]
W, RH, BH = 5.5, 0.8, 0.56                         # cale: szerokość, wysokość rzędu, wysokość bloku
H = RH * len(STEPS) - (RH - BH) + 0.04
X = [(0.42, 1.55), (2.4, 1.15), (3.93, 1.55)]      # (lewy brzeg, szerokość) kolumn
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])


def box(x, y, w, text, fc, tc="black", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, BH, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, lw=0.8, zorder=3,
                                ec="black" if bold else "#999999"))
    ax.text(x + w / 2, y + BH / 2, text, ha="center", va="center", color=tc, fontweight="bold" if bold else "normal", linespacing=1.1, zorder=4)


for i, (src, op, col, dst) in enumerate(STEPS):
    y = H - 0.02 - BH - i * RH; m = y + BH / 2
    ax.text(0.03, m, f"{i + 1}.", ha="left", va="center", fontsize=FS + 2, fontweight="bold")
    box(*(X[0][0], y, X[0][1]), src, "white")
    box(*(X[1][0], y, X[1][1]), op, col, "white" if col == NET else "black", True)
    box(*(X[2][0], y, X[2][1]), dst, "white")
    for a, b in ((0, 1), (1, 2)):
        ax.add_patch(FancyArrowPatch((X[a][0] + X[a][1], m), (X[b][0], m), arrowstyle="-|>", mutation_scale=11, lw=1.2,
                                     color="black", shrinkA=0, shrinkB=0, zorder=2))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
print(f"zapisano {OUT}.pdf/.png")
