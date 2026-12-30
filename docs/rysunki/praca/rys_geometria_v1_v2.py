"""Rysunek do pracy (podrozdział 3.4): geometria v1 i v2 na krawędzi poruszającego się obiektu.

Prosta scena: kwadrat w paski jedzie w prawo (U px/ms) na nieruchomym tle w kratkę. Kamera A czyta wiersze,
kamera B kolumny (obraz B w orientacji A, baza 0), wzorzec GS to scena w chwili t = 0.
Prędkość w obu kamerach jest znana dokładnie (bez przepływu optycznego), więc widać samą geometrię.
Korekcja liczona tym samym kodem co w modelach (src/raft_geom.py):
  v1 = backward_flow (start iteracji p = q),
  v2 = backward_flow_fg w A i B + wybór źródła jak w correct_ab.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_geometria_v1_v2.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from raft_geom import backward_flow, backward_flow_fg, readout_time, warp  # noqa: E402

OUT = Path(__file__).parent / "geometria_v1_v2"
S, T, U = 128, 20.0, 1.2                     # bok obrazu [px], czas odczytu [ms], prędkość obiektu [px/ms]
X0, X1, Y0, Y1 = 40, 82, 24, 104             # obiekt w chwili t = 0

yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
bg = np.where(((xx // 8 + yy // 8) % 2) == 0, 0.80, 0.62)[..., None] * np.ones(3, np.float32)
obj_col = np.array([0.90, 0.45, 0.10], np.float32)


def scene(t):
    """Obraz sceny w chwilach t (mapa S x S) i maska obiektu."""
    xs = xx - U * t
    m = (xs >= X0) & (xs < X1) & (yy >= Y0) & (yy < Y1)
    stripe = 0.75 + 0.25 * ((np.floor(xs / 6) % 2) == 0)
    img = np.where(m[..., None], obj_col * stripe[..., None], bg)
    return img.astype(np.float32), m


tS = torch.tensor([T]); sync = torch.tensor([0.0]); base = torch.tensor([0.0])
gx, gy = torch.meshgrid(torch.arange(S, dtype=torch.float32), torch.arange(S, dtype=torch.float32), indexing="xy")
tA = readout_time(gx[None], gy[None], S, tS, sync, 1, "a")[0].numpy()
tB = readout_time(gx[None], gy[None], S, tS, sync, 1, "b")[0].numpy()
rs_a, m_a = scene(tA)
rs_b, m_b = scene(tB)
gs, _ = scene(np.zeros_like(tA))

to_t = lambda im: torch.from_numpy(im.transpose(2, 0, 1).copy())[None]
vel = lambda m: torch.from_numpy(np.stack([m * U, m * 0.0]).astype(np.float32))[None]
A, B = to_t(rs_a), to_t(rs_b)
u_a, u_b = vel(m_a), vel(m_b)

with torch.no_grad():
    f1, _ = backward_flow(u_a, tS, sync)
    v1 = warp(A, f1)
    fa, va, ra = backward_flow_fg(u_a, tS, sync, cam="a")
    fb, vb, rb = backward_flow_fg(u_b, tS, sync, cam="b", base=base)
    from_b = (((ra > 0.5) | (va < 0.5)) & (rb <= 0.5) & (vb > 0.5)).float()
    v2 = from_b * warp(B, fb) + (1 - from_b) * warp(A, fa)

img = lambda x: x[0].clamp(0, 1).numpy().transpose(1, 2, 0)
v1, v2 = img(v1), img(v2)
psnr = lambda x: 10 * np.log10(1 / ((x - gs) ** 2).mean())

# źródło koloru w v2: 0 tło w A, 1 obiekt w A, 2 kamera B
src = np.zeros((S, S), int)
px = np.clip(np.rint(xx + fa[0, 0].numpy()), 0, S - 1).astype(int)
py = np.clip(np.rint(yy + fa[0, 1].numpy()), 0, S - 1).astype(int)
src[m_a[py, px]] = 1
src[from_b[0, 0].numpy() > 0.5] = 2
cmap = ListedColormap(["#d9d9d9", "#f4a261", "#4c78a8"])

plt.rcParams.update({"font.family": "Calibri", "font.size": 8})
fig, ax = plt.subplots(1, 5, figsize=(6.6, 1.75))
panels = [(rs_a, "obraz RS kamery A", None), (v1, "geometria v1", None),
          (v2, "geometria v2", None), (gs, "wzorzec GS", None)]
for a, (im, title, sub) in zip(ax, panels):
    a.imshow(im, interpolation="nearest")
    a.set_title(title, fontsize=8, pad=3)
    if sub:
        a.set_xlabel(sub, fontsize=8, labelpad=2)
ax[4].imshow(src, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
ax[4].set_title("źródło koloru w v2", fontsize=8, pad=3)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_linewidth(0.4)
# zaznaczenie błędów v1 (górna połowa: obiekt w A jest przesunięty w lewo)
kw = dict(fill=False, lw=0.9, ls="--", ec="red")
ax[1].add_patch(plt.Rectangle((X1 - 13, Y0 - 1), 14, 26, **kw))
ax[1].add_patch(plt.Rectangle((X0 - 13, Y0 - 1), 14, 26, **kw))
ax[1].text(X0 - 6, Y0 - 4, "1", fontsize=8, color="red", ha="center", va="bottom", fontweight="bold")
ax[1].text(X1 - 6, Y0 - 4, "2", fontsize=8, color="red", ha="center", va="bottom", fontweight="bold")
fig.legend(handles=[Patch(color="#d9d9d9", label="A, tło"),
                    Patch(color="#f4a261", label="A, obiekt"),
                    Patch(color="#4c78a8", label="kamera B (A nie widziała punktu)")],
           loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0.08, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
print(f"v1 {psnr(v1):.2f} dB, v2 {psnr(v2):.2f} dB, z kamery B {from_b.mean().item() * 100:.1f}% pikseli")
print(f"zapisano {OUT}.pdf/.png")
