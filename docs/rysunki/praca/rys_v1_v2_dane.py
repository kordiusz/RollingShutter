"""Rysunek do pracy (podrozdział 3.4): geometria v1 i v2 na krawędziach obiektów, przykłady ze zbioru
walidacyjnego X4K. Wycinki 80 x 80 px z obrazów 256 x 256.

Wyniki policzone skryptem dane_v1_v2/licz_v1_v2.py: RAFT z modelu głównego (data/analiza_agent/ckpt/
raft_unet_ft_best.pt), przepływ w obie strony, geometria v1 = correct_from_flow, v2 = correct_ab
(src/raft_geom.py). Zapisane obrazy: dane_v1_v2/<próbka>.npz (a, v1, v2, gs; CHW, [0, 1]).
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_v1_v2_dane.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
from matplotlib.patches import Ellipse

HERE = Path(__file__).parent
OUT = HERE / "v1_v2_dane"
# (próbka, lewy górny róg wycinka x, y)
CROPS = [("00851_01", 172, 176), ("00866_00", 52, 15), ("00841_02", 0, 16)]
SIDE = 80
COLS = [("a", "obraz RS kamery A"), ("v1", "geometria v1"), ("v2", "geometria v2"), ("gs", "wzorzec GS")]

plt.rcParams.update({"font.family": "Calibri", "font.size": 8})
fig, axes = plt.subplots(len(CROPS), len(COLS), figsize=(5.2, 3.95))
def ghost_ellipse(z, x0, y0):
    """Elipsa wokół miejsc, gdzie v1 myli się mocno, a v2 nie (obszary od 20 px w wycinku)."""
    crop = lambda k: z[k][:, y0:y0 + SIDE, x0:x0 + SIDE]
    e1 = np.abs(crop("v1") - crop("gs")).mean(0)
    e2 = np.abs(crop("v2") - crop("gs")).mean(0)
    m = cv2.GaussianBlur(e1 - e2, (5, 5), 0) > 0.06
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    big = 1 + np.nonzero(st[1:, cv2.CC_STAT_AREA] >= 20)[0]          # wszystkie większe obszary
    ys, xs = np.nonzero(np.isin(lab, big))
    (cx, cy), (w, h), ang = cv2.fitEllipse(np.stack([xs, ys], 1).astype(np.float32))
    return Ellipse((cx, cy), w + 8, h + 8, angle=ang, fill=False, ec="red", lw=1.0, ls="--")


for r, (name, x0, y0) in enumerate(CROPS):
    z = np.load(HERE / "dane_v1_v2" / f"{name}.npz")
    for c, (key, title) in enumerate(COLS):
        ax = axes[r, c]
        im = z[key].transpose(1, 2, 0)[y0:y0 + SIDE, x0:x0 + SIDE]
        ax.imshow(np.clip(im, 0, 1), interpolation="bicubic")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        if r == 0:
            ax.set_title(title, fontsize=8, pad=3)
        if key in ("v1", "v2"):                       # to samo miejsce w v1 i v2
            ax.add_patch(ghost_ellipse(z, x0, y0))
            ax.set_xlim(-0.5, SIDE - 0.5); ax.set_ylim(SIDE - 0.5, -0.5)
    axes[r, 0].set_ylabel(f"({'abc'[r]})", fontsize=8, labelpad=3)
fig.tight_layout(pad=0.3, w_pad=0.25, h_pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
print(f"zapisano {OUT}.pdf/.png")
