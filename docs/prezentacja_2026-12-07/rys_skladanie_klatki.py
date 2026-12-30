"""Rysunek na prezentację: jak generator składa klatkę RS z nagrania 1000 kl./s.

Używa tych samych funkcji co generator zbioru (src/synth_video.py: assemble,
src/synth_rs.py: readout_times). Klatki z lokalnego klipu treningowego X4K.
Uruchom z katalogu repo:  python docs/prezentacja_2026-12-07/rys_skladanie_klatki.py
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from synth_rs import readout_times          # noqa: E402
from synth_video import assemble, read_clip  # noqa: E402

CLIP = ROOT / "data/x4k/encoded_train/016/occ009.337_f2609.mp4"
OUT = Path(__file__).parent / "obrazy" / "skladanie_klatki.png"
S, FPS, READOUT, K_C, ROT_K = 512, 1000.0, 24.0, 32, 1   # odczyt 24 ms, wzorzec = klatka 32

clip = read_clip(CLIP)[..., ::-1]                         # BGR -> RGB
stack = np.stack([cv2.resize(f, (S, S), interpolation=cv2.INTER_AREA) for f in clip]).astype(np.float32) / 255
t_c = K_C * 1000.0 / FPS
tA = t_c + 1000 * readout_times(S, READOUT / 1000, 0.0, ROT_K, is_b=False)
tB = t_c + 1000 * readout_times(S, READOUT / 1000, 0.0, ROT_K, is_b=True)
rs_a, rs_b, gs = assemble(stack, tA, FPS), assemble(stack, tB, FPS), stack[K_C]

# cztery pasy po 6 ms; pokazujemy klatkę ze środka każdego pasa
edges = np.linspace(-READOUT / 2, READOUT / 2, 5)
mids = (edges[:-1] + edges[1:]) / 2                       # -9, -3, +3, +9 ms
cmap = LinearSegmentedColormap.from_list("t", ["#1B365D", "#2E75B6", "#E8A33C", "#E07B24"])
cols = [cmap(i / 3) for i in range(4)]

plt.rcParams.update({"font.family": "Calibri", "font.size": 11})
W, H = 9.0, 3.25
fig = plt.figure(figsize=(W, H), dpi=250)
s, g, x0, ytop = 1.25, 0.06, 0.32, 0.36                   # rozmiar kafelka, odstęp, lewy margines, nagłówek [in]
ax_ = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def faded(img, mask):
    """Poza pasem: obraz wyblakły (60% bieli), w pasie: oryginał."""
    out = img * 0.4 + 0.6
    out[mask] = img[mask]
    return out


def band_box(ax, mask, color):
    ys, xs = np.where(mask)
    ax.add_patch(Rectangle((xs.min() - 0.5, ys.min() - 0.5), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1,
                           fill=False, lw=2.2, ec=color))


rows = [("Kamera A\n(wiersze)", tA - t_c, rs_a), ("Kamera B\n(kolumny)", tB - t_c, rs_b)]
for r, (label, trel, rs) in enumerate(rows):
    y = ytop + r * (s + 0.14)
    fig.text(0.02 / W + 0.0, 1 - (y + s / 2) / H, label, rotation=90, ha="left", va="center",
             fontsize=11, fontweight="bold", color="#1B365D")
    for k in range(4):
        mask = (trel >= edges[k]) & (trel < edges[k + 1]) if k < 3 else (trel >= edges[k])
        frame = stack[int(round(K_C + mids[k]))]
        ax = ax_(x0 + k * (s + g), y, s, s)
        ax.imshow(np.clip(faded(frame, mask), 0, 1))
        band_box(ax, mask, cols[k])
        ax.axis("off")
        if r == 0:
            ax.set_title(f"klatka t = {mids[k]:+.0f} ms".replace("-", "−"), fontsize=11, color=cols[k], fontweight="bold", pad=3)
    # strzałka
    xa = x0 + 4 * (s + g) - g
    fig.patches.append(FancyArrowPatch(((xa + 0.05) / W, 1 - (y + s / 2) / H), ((xa + 0.42) / W, 1 - (y + s / 2) / H),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14, lw=1.6, color="#8C96A3"))
    # obraz RS z paskiem czasu (A: pionowy z lewej, B: poziomy u góry)
    xr = xa + 0.5
    bar = 0.09
    if r == 0:
        axb = ax_(xr, y, bar, s)
        axb.imshow(trel[:, :1], cmap=cmap, aspect="auto", vmin=-READOUT / 2, vmax=READOUT / 2)
        axr = ax_(xr + bar + 0.03, y, s, s)
    else:
        axb = ax_(xr + bar + 0.03, y - bar - 0.03 + 0.0, s, bar)
        axb.imshow(trel[:1, :], cmap=cmap, aspect="auto", vmin=-READOUT / 2, vmax=READOUT / 2)
        axr = ax_(xr + bar + 0.03, y, s, s)
    axb.axis("off")
    axr.imshow(np.clip(rs, 0, 1))
    axr.axis("off")
    if r == 0:
        axr.set_title("obraz RS (wynik)", fontsize=11, color="#1B365D", fontweight="bold", pad=3)

# wzorzec GS między rzędami
xg = x0 + 4 * (s + g) - g + 0.5 + 0.09 + 0.03 + s + 0.22
yg = ytop + (s + 0.14) / 2
axg = ax_(xg, yg, s, s)
axg.imshow(gs)
axg.axis("off")
axg.set_title("wzorzec GS: t = 0", fontsize=11, color="#1B365D", fontweight="bold", pad=3)

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=250, facecolor="white")
OUT_PDF = ROOT / "docs/rysunki/praca/skladanie_klatki.pdf"   # wersja do pracy (wektorowe napisy i ramki)
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PDF, dpi=250, facecolor="white")
print("zapisano", OUT, OUT_PDF, "szerokość potrzebna [in]:", round(xg + s, 2))
