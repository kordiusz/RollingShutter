"""Rysunek do pracy (sekcja 3.2): schemat sieci "corr" (src/raft_unet.py: CorrSynthNet).

Wspólny koder (jeden zestaw wag) narysowany raz, bo dwie kolumny wyglądały jak dwa zestawy wag
(uwaga promotora z 24.12). Obrazy A i B przechodzą przez niego osobno. Warstwy korelacji na poziomach 64 x 64 (+-3 pola,
+-12 px) i 32 x 32 (+-4 pola, +-32 px), dekoder z połączeniami pomijającymi i poziomem 16 x 16
(kontekst). Wyjście: poprawka koloru (3 kanały) dodawana do obrazu A, bez przesuwania pikseli.
Styl jak na rysunkach autoenkodera i U-Netu: wysokość ~ rozdzielczość, szerokość ~ log kanałów.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_corr.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path(__file__).parent / "corr"
ENC, DEC, IO, CORR = "#4C78A8", "#59A14F", "#BAB0AC", "#F28E2B"
C_DOWN, C_UP, C_SKIP, C_HEAD = "#B0413E", "#2E7D32", "#9D9D9D", "#17808A"

LY = {256: 0.0, 128: -2.0, 64: -3.5, 32: -4.7, 16: -5.7}      # środki poziomów
H = lambda s: 1.6 * (s / 256) ** 0.5
W = lambda c: 0.09 + 0.05 * max(c.bit_length() - 2, 0)
XE, XC = 1.35, 2.85                                             # wspólny koder, korelacja

plt.rcParams.update({"font.family": "Calibri", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.8, 5.4))


def box(xc, s, c, col, label=None, y=None):
    y = LY[s] if y is None else y
    w, h = W(c), H(s)
    ax.add_patch(Rectangle((xc - w / 2, y - h / 2), w, h, fc=col, ec="black", lw=0.6, alpha=0.9, zorder=3))
    if label is not None:
        ax.text(xc, y + h / 2 + 0.05, label, ha="center", va="bottom", fontsize=9.5, zorder=4)
    return dict(l=xc - w / 2, r=xc + w / 2, b=y - h / 2, t=y + h / 2, x=xc, y=y)


def arrow(p, q, col, style="arc3", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=col,
                                 connectionstyle=style, shrinkA=0, shrinkB=1, zorder=2))


def poly(pts, col, lw=1.0, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] if head else xs, ys[:-1] if head else ys, color=col, lw=lw, zorder=2,
            solid_capstyle="butt")
    if head:
        arrow(pts[-2], pts[-1], col, lw=lw)


# --- wejścia i wspólny koder ------------------------------------------------
enc_ch = {256: 32, 128: 32, 64: 64, 32: 128}
E = {s: box(XE, s, c, ENC, str(c)) for s, c in enc_ch.items()}
for dx, name in ((-0.4, "A"), (0.4, "B")):
    ax.add_patch(Rectangle((XE + dx - 0.17, 1.35), 0.34, 0.34, fc=IO, ec="black", lw=0.6, zorder=3))
    ax.text(XE + dx, 1.52, name, ha="center", va="center", fontsize=10, zorder=5)
    arrow((XE + dx, 1.35), (XE + 0.25 * dx, E[256]["t"] + 0.24), "black")
levels = list(enc_ch)
for s0, s1 in zip(levels, levels[1:]):
    arrow((XE, E[s0]["b"]), (XE, E[s1]["t"] + 0.22), C_DOWN)
ax.text(XE, 2.05, "wspólny koder (jeden zestaw wag)", ha="center", va="bottom", fontsize=10.5, color=ENC)

# --- korelacja ---------------------------------------------------------------
K = {}
for s, rng in ((64, "±12 px"), (32, "±32 px")):
    K[s] = box(XC, s, 81 if s == 32 else 49, CORR)
    ax.text(XC, K[s]["t"] + 0.05, f"korelacja {rng}", ha="center", va="bottom", fontsize=9.5, color="#B5601A")
    for dy, name, va in ((0.13, "A", "bottom"), (-0.13, "B", "top")):            # cechy A i cechy B osobno
        arrow((E[s]["r"], LY[s] + dy), (K[s]["l"], LY[s] + dy), CORR)
        ax.text(E[s]["r"] + 0.2, LY[s] + dy + (0.03 if dy > 0 else -0.05), name,
                ha="center", va=va, fontsize=9.5)

# --- dekoder -----------------------------------------------------------------
b8 = box(4.25, 32, 256, DEC, "256")
b16 = box(4.7, 16, 256, DEC, "256")
u8 = box(5.15, 32, 256, DEC, "256")
u4 = box(5.7, 64, 128, DEC, "128")
u2 = box(6.25, 128, 64, DEC, "64")
u1 = box(6.8, 256, 32, DEC, "32")
ax.text(5.55, 2.05, "dekoder", ha="center", va="bottom", fontsize=10.5, color=DEC)

arrow((K[32]["r"], LY[32]), (b8["l"], LY[32]), C_SKIP, lw=2.0)
arrow((K[64]["r"], LY[64]), (u4["l"], LY[64]), C_SKIP, lw=2.0)
ax.text((K[64]["r"] + u4["l"]) / 2, LY[64] + 0.06, "korelacja + cechy A i B", ha="center", va="bottom", fontsize=9.5)
ax.text((K[32]["r"] + b8["l"]) / 2, LY[32] - 0.08, "korelacja\n+ cechy A i B", ha="center", va="top", fontsize=9.5)
# poziom 128: cechy A i B wprost do dekodera
arrow((E[128]["r"], LY[128]), (u2["l"], LY[128]), C_SKIP, lw=2.0)
ax.text((E[128]["r"] + u2["l"]) / 2, LY[128] + 0.06, "cechy A i B", ha="center", va="bottom", fontsize=9.5)
# poziom 256: pełne wejście
inp = box(5.95, 256, 10, IO, None)
ax.text(inp["l"] - 0.08, 0.0, "wejście:\nA, B, współrzędne,\nchwile odczytu (10)", ha="right", va="center", fontsize=9.5)
arrow((inp["r"], 0.0), (u1["l"], 0.0), C_SKIP, lw=2.0)

arrow((b8["x"], b8["b"]), (b16["l"], LY[16]), C_DOWN, "angle,angleA=90,angleB=0,rad=0")
arrow((b16["r"], LY[16]), (u8["x"], u8["b"]), C_UP, "angle,angleA=0,angleB=90,rad=0")
arrow((b8["r"], LY[32]), (u8["l"], LY[32]), C_SKIP, lw=2.0)
for lo, hi in ((u8, u4), (u4, u2), (u2, u1)):
    arrow((lo["r"], lo["y"]), (hi["x"], hi["b"]), C_UP, "angle,angleA=0,angleB=90,rad=0")

# --- wyjście: obraz A + poprawka --------------------------------------------
out = box(7.35, 256, 3, IO, "3")
arrow((u1["r"], 0.0), (out["l"], 0.0), C_HEAD)
cx = 7.85
ax.add_patch(Circle((cx, 0.0), 0.13, fc="white", ec="black", lw=0.8, zorder=3))
ax.text(cx, 0.0, "+", ha="center", va="center", fontsize=11, zorder=4)
arrow((out["r"], 0.0), (cx - 0.13, 0.0), "black")
ax.text(cx, 1.0, "obraz A", ha="center", va="bottom", fontsize=9.5)
arrow((cx, 1.0), (cx, 0.13), "black")
res = box(8.35, 256, 3, IO, None)
arrow((cx + 0.13, 0.0), (res["l"], 0.0), "black")
ax.text(res["r"] + 0.07, 0.0, "obraz\nwynikowy", ha="left", va="center", fontsize=9.5)
ax.text(out["x"] + 0.12, out["b"] - 0.05, "poprawka\nkoloru", ha="center", va="top", fontsize=9.5)

# --- rozdzielczości i legenda --------------------------------------------
for s, y in LY.items():
    ax.text(0.45, y, f"{s} × {s}", ha="right", va="center", fontsize=9.5, color="#555555")
items = [(C_DOWN, 1.0, "splot 3×3 z krokiem 2 + 2 sploty 3×3"),
         (C_UP, 1.0, "interpolacja dwuliniowa ×2 + 2 sploty 3×3"),
         (CORR, 1.0, "cechy A i cechy B do warstwy korelacji"),
         (C_SKIP, 2.0, "przekazanie map cech do dekodera"),
         (C_HEAD, 1.0, "splot 3×3 (wyjście)")]
for i, (col, lw, txt) in enumerate(items):
    lx, yy = (-0.2, -6.45 - 0.33 * i) if i < 3 else (4.9, -6.45 - 0.33 * (i - 3))
    arrow((lx, yy), (lx + 0.35, yy), col, lw=lw)
    ax.text(lx + 0.45, yy, txt, ha="left", va="center", fontsize=9.5)

ax.set_xlim(-0.35, 9.1)
ax.set_ylim(-7.3, 2.4)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
print(f"zapisano {OUT}.pdf/.png")
