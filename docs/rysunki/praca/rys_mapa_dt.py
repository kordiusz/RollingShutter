"""Rysunek do pracy (sekcja 3.1): chwile odczytu t_A, t_B i ich różnica t_B - t_A na kadrze 256 x 256.

Te same wzory co generator zbioru (src/synth_rs.py: readout_times) i geometria (src/raft_geom.py):
  t_A = (y/(S-1) - 0.5) T                 kamera A czyta wiersze od góry,
  t_B = sync + ((S-1-x)/(S-1) - 0.5) T     kamera B (obrót o 90 st.) czyta kolumny od prawej.
Na antyprzekątnej x + y = S - 1 (przy sync = 0) obie kamery czytają piksel w tej samej chwili,
więc prędkości nie da się tam wyznaczyć. Zakreskowany pas: |t_B - t_A| < 0.05 T, gdzie geometria
uzupełnia prędkość z sąsiedztwa (eps_frac w raft_geom.velocity_from_flow).
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_mapa_dt.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from synth_rs import readout_times  # noqa: E402

S, T, SYNC, ROT_K, EPS_FRAC = 256, 20.0, 0.0, 1, 0.05     # T i sync w ms
OUT = Path(__file__).parent / "mapa_dt"

tA = 1000 * readout_times(S, T / 1000, 0.0, ROT_K, is_b=False)
tB = 1000 * readout_times(S, T / 1000, SYNC / 1000, ROT_K, is_b=True)
dt = tB - tA

plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "mathtext.fontset": "stix"})
fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.55), constrained_layout=True)
ext = (-0.5, S - 0.5, S - 0.5, -0.5)                      # oś y w dół, jak w obrazie
panels = [(tA, "(a) kamera A (wiersze)", "viridis", (-T / 2, T / 2), "$t_A$ [ms]"),
          (tB, "(b) kamera B (kolumny)", "viridis", (-T / 2, T / 2), "$t_B$ [ms]"),
          (dt, "(c) różnica chwil odczytu", "RdBu_r", (-T, T), "$t_B - t_A$ [ms]")]
for ax, (img, title, cmap, (lo, hi), clabel) in zip(axes, panels):
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("$x$ [px]")
    ax.set_xticks([0, 128, 255])
    ax.set_yticks([0, 128, 255])
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03, aspect=15)
    cb.ax.tick_params(labelsize=9)
    cb.set_label(clabel)
axes[0].set_ylabel("$y$ [px]")

# antyprzekątna i pas, w którym prędkości nie da się wyznaczyć
ax = axes[2]
band = np.where(np.abs(dt) < EPS_FRAC * T, 1.0, np.nan)
ax.imshow(band, cmap="Greys", vmin=0, vmax=2.5, alpha=0.55, extent=ext, interpolation="nearest")
ax.plot([0, S - 1], [S - 1, 0], color="black", lw=1.0, ls="--")
ax.text(105, 122, "$t_B = t_A$", fontsize=10, rotation=45, ha="center", va="center")

for ext_ in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext_}"), dpi=300, facecolor="white")
print(f"zapisano {OUT}.pdf/.png | T = {T} ms, sync = {SYNC} ms, |dt| max = {np.abs(dt).max():.1f} ms")
