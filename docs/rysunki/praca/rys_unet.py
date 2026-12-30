"""Rysunek do pracy (sekcja 3.2): schemat naszego U-Netu (src/model.py: UNet, kanały 32/64/128/256).

Zwykły U-Net (PlainUNet): wejście 10 kanałów, wyjście 5. W modelu głównym ta sama sieć ma 13 / 8.
Prostokąt = mapa cech: wysokość ~ rozdzielczość, szerokość ~ log liczby kanałów (jak na rysunku
autoenkodera). Biały prostokąt = kopia mapy z kodera dołączona przez połączenie pomijające.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_unet.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).parent / "unet"
ENC, DEC, IO, SKIP = "#4C78A8", "#59A14F", "#BAB0AC", "#9D9D9D"
C_CONV, C_DOWN, C_UP, C_HEAD = "black", "#B0413E", "#2E7D32", "#17808A"

RES = [256, 128, 64, 32]
CH = [32, 64, 128, 256]
H = lambda s: 2.0 * (s / 256) ** 0.5
W = lambda c: 0.09 + 0.05 * max(c.bit_length() - 2, 0)
Y = [0.0, -2.2, -3.9, -5.25]                      # środki poziomów
XE = [1.35, 2.15, 2.95, 3.75]                     # środki bloków kodera
XD = [6.55, 5.75, 4.95]                           # środki bloków dekodera (poziomy 0..2)

plt.rcParams.update({"font.family": "Calibri", "font.size": 10})
fig, ax = plt.subplots(figsize=(7.8, 4.6))


def box(xc, yc, w, h, col, label, fc_alpha=0.9):
    ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fc=col, ec="black", lw=0.6, alpha=fc_alpha))
    ax.text(xc, yc + h / 2 + 0.06, label, ha="center", va="bottom", fontsize=9)
    return xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2


def arrow(p, q, col, style="arc3", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, color=col,
                                 connectionstyle=style, shrinkA=1, shrinkB=1))


# koder
inp = box(0.55, Y[0], W(10), H(256), IO, "10")
enc = []
for l in range(4):
    enc.append(box(XE[l], Y[l], W(CH[l]), H(RES[l]), ENC, str(CH[l])))
arrow((inp[1], Y[0]), (enc[0][0], Y[0]), C_CONV)
for l in range(1, 4):
    arrow((XE[l - 1], enc[l - 1][2]), (enc[l][0], Y[l]), C_DOWN, "angle,angleA=90,angleB=0,rad=0")

# dekoder: [kopia z kodera | wynik bloku]
dec = {}
low = enc[3]
for l in (2, 1, 0):
    w_s, w_d, h = W(CH[l]), W(CH[l]), H(RES[l])
    d = box(XD[l], Y[l], w_d, h, DEC, str(CH[l]))
    s = box(d[0] - w_s / 2, Y[l], w_s, h, "white", "", fc_alpha=1.0)
    arrow((enc[l][1], Y[l]), (s[0], Y[l]), SKIP, lw=2.2)                       # połączenie pomijające
    arrow((low[1], (low[2] + low[3]) / 2), (XD[l], d[2]), C_UP, "angle,angleA=0,angleB=90,rad=0")
    dec[l], low = d, d
out = box(7.45, Y[0], W(5), H(256), IO, "5")
arrow((dec[0][1], Y[0]), (out[0], Y[0]), C_HEAD)

# rozdzielczości poziomów
for l in range(4):
    ax.text(-0.15, Y[l], f"{RES[l]} × {RES[l]}", ha="right", va="center", fontsize=9, color="#555555")

# legenda (pod schematem, dwie kolumny)
items = [(C_CONV, 1.0, "2 sploty 3×3 + LeakyReLU"),
         (C_DOWN, 1.0, "splot 3×3 z krokiem 2 + 2 sploty 3×3"),
         (C_UP, 1.0, "interpolacja dwuliniowa ×2 + 2 sploty 3×3"),
         (SKIP, 2.2, "połączenie pomijające"),
         (C_HEAD, 1.0, "splot 3×3 (wyjście)")]
for i, (col, lw, txt) in enumerate(items):
    lx, yy = (-1.0, -6.2 - 0.36 * i) if i < 3 else (4.75, -6.2 - 0.36 * (i - 3))
    arrow((lx, yy), (lx + 0.35, yy), col, lw=lw)
    ax.text(lx + 0.45, yy, txt, ha="left", va="center", fontsize=9)
ax.add_patch(Rectangle((4.75 + 0.1, -6.2 - 0.72 - 0.12), 0.15, 0.24, fc="white", ec="black", lw=0.6))
ax.text(4.75 + 0.45, -6.2 - 0.72, "kopia mapy cech z kodera", ha="left", va="center", fontsize=9)

ax.set_xlim(-1.25, 7.95)
ax.set_ylim(-7.15, 1.35)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
print(f"zapisano {OUT}.pdf/.png")
