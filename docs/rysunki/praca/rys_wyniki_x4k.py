"""Wykresy do pracy (sekcja 4.2), przerysowane z prezentacji 7.12 (build_deck_v2.js, slajdy 7 i 9).

wyniki_zysk.pdf : zysk PSNR całego obrazu względem obrazu A bez korekcji (26.35 dB), tabela główna z 14.11
                  (experiments/README.md, notatnik 11, src/main_table.py), 321 próbek walidacyjnych z 13 scen.
wyniki_dt.pdf   : zysk w funkcji |t_B - t_A| (podsumowanie_badan.md, sekcja 5). Inna miara: PSNR z MSE
                  zsumowanego po pikselach z |t_A| >= 5 ms, nieporównywalny wprost z wyniki_zysk.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_wyniki_x4k.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
GRAY, LIGHT, BLUE, ORANGE = "#A0A0A0", "#9DBBDB", "#4C78A8", "#E8833A"
plt.rcParams.update({"font.family": "Calibri", "font.size": 10})
INPUT = 26.35

# ---------- 1. zysk względem wejścia ----------
rows = [  # (nazwa, psnr_full, kolor)
    ("średnia A i B", 23.47, GRAY),
    ("autoenkoder", 23.27, LIGHT),
    ("U-Net, 200 epok", 30.94, LIGHT),
    ("sieć z korelacją", 31.06, LIGHT),
    ("RAFT gotowy + geometria v1", 32.34, BLUE),
    ("DIS + geometria v1", 33.44, BLUE),
    ("RAFT dostrojony + geometria v2", 33.89, BLUE),
    ("model główny", 35.37, ORANGE),
]
fig, ax = plt.subplots(figsize=(6.3, 3.3))
names = [r[0] for r in rows][::-1]
gains = [r[1] - INPUT for r in rows][::-1]
cols = [r[2] for r in rows][::-1]
bars = ax.barh(names, gains, color=cols, height=0.65, zorder=2)
for b, g, (_, p, _) in zip(bars, gains, rows[::-1]):
    ax.text(max(g, 0) + 0.15, b.get_y() + b.get_height() / 2, f"{g:+.2f} dB ({p:.2f} dB)".replace("-", "\u2212"), va="center",
            ha="left", fontsize=9)
ax.axvline(0, color="black", lw=0.8, zorder=3)
ax.set_xlim(-4, 13)
ax.set_xlabel("zysk PSNR względem obrazu A bez korekcji (26.35 dB) [dB]")
ax.xaxis.grid(True, color="#E0E0E0", lw=0.5, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, LIGHT, BLUE, ORANGE)]
ax.legend(handles, ["metoda trywialna", "sieci bez geometrii", "przepływ + geometria", "model główny"],
          loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4, fontsize=8.5, frameon=False,
          handlelength=1.2, columnspacing=1.2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"wyniki_zysk.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)

# ---------- 2. zysk od różnicy chwil odczytu ----------
dt = [1, 3, 5, 7.5, 10.5, 14, 18, 25.5]
series = [
    ("U-Net bez kamery B (B zastąpiony kopią A)", [0.31, 0.30, 0.31, 0.31, 0.31, 0.30, 0.33, 0.29], GRAY, "s"),
    ("U-Net z kamerami A i B", [5.15, 5.61, 5.66, 4.85, 4.59, 4.02, 3.93, 3.67], BLUE, "o"),
    ("model główny", [6.82, 8.22, 11.48, 13.56, 13.79, 11.69, 11.82, 11.53], ORANGE, "o"),
]
fig, ax = plt.subplots(figsize=(6.3, 2.9))
for name, v, c, m in series:
    ax.plot(dt, v, color=c, marker=m, ms=4.5, lw=1.8, label=name, zorder=3)
ax.set_xlabel(r"$|t_B - t_A|$ [ms]")
ax.set_ylabel("zysk PSNR względem wejścia [dB]")
ax.set_ylim(0, 15)
ax.set_xlim(0, 27)
ax.grid(True, color="#E0E0E0", lw=0.5, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="center right", fontsize=8.5, frameon=False, bbox_to_anchor=(1.0, 0.62))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"wyniki_dt.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("zapisano wyniki_zysk i wyniki_dt (.pdf/.png)")
