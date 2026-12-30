"""Rysunek do pracy (sekcja 4.2): wyniki metod i ich różnice względem wzorca GS (uwaga promotora z 24.12).

Zastępuje porownanie_metod.pdf i falsecolor.pdf. Dla każdej próbki dwa wiersze: wynik metody oraz różnica
0.5 + (wynik - wzorzec) / 2 w każdym kanale RGB: jednolity szary = brak różnicy, każdy inny kolor = błąd.
Obrazy: kafelki z arkusza demo_modeli (16.11), jak w rys_porownanie_metod.py; obraz A z plików zbioru
(w arkuszu ma żółtą ramkę). PSNR z porownanie_modeli.csv (cały obraz próbki).
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_porownanie_roznica.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "porownanie_roznica"
src = (HERE / "rys_porownanie_metod.py").read_text(encoding="utf-8")     # tylko funkcje i stałe, bez rysowania
ns = {"__file__": str(HERE / "rys_porownanie_metod.py")}
exec(src[:src.index("plt.rcParams.update")], ns)
tile, psnr, BLOCK, ROOT, TILE, CUT, cv2 = (ns[k] for k in ("tile", "psnr", "BLOCK", "ROOT", "TILE", "CUT", "cv2"))

SAMPLES = [("kolo", "(a)", "examples/kolo"), ("x4k_val_00276_02", "(b)", "data/rs_video_x4k/val/00276_02")]
COLS = [(0, "obraz A", "RS A - wejscie"), (2, "autoenkoder", "autoenkoder bez skrotow (ae)"),
        (3, "U-Net, 200 epok", "zwykly U-Net, 200 ep."), (4, "sieć z korelacją", "enkoder + korelacja (corr)"),
        (5, "RAFT + geometria", "RAFT + geometria (bez U-Netu)"),
        (6, "model główny", "model glowny: RAFT + geom. + U-Net"), (7, "wzorzec GS", None)]


def input_a(path):
    im = cv2.resize(cv2.imread(str(ROOT / path / "rs_a.png")), (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    return im[CUT:TILE - CUT, :, ::-1]


plt.rcParams.update({"font.family": "Calibri", "font.size": 8.5})
fig, axes = plt.subplots(4, 7, figsize=(6.6, 4.0))
for s, (name, tag, path) in enumerate(SAMPLES):
    gs = tile(BLOCK[name], 0, 7).astype(np.float32) / 255
    for c, (col, lab, key) in enumerate(COLS):
        im = (input_a(path) if col == 0 else tile(BLOCK[name], 0, col)).astype(np.float32) / 255
        top, bot = axes[2 * s, c], axes[2 * s + 1, c]
        top.imshow(im, interpolation="lanczos")
        bot.imshow(np.clip(0.5 + (im - gs) / 2, 0, 1), interpolation="lanczos")
        if key:
            bot.set_xlabel(f"{psnr[(name, key)]:.1f} dB", fontsize=8.5, labelpad=2)
        else:
            bot.text(0.5, 0.5, "brak\nróżnicy", transform=bot.transAxes, ha="center", va="center", fontsize=8.5, color="white")
        if s == 0:
            top.set_title(lab, fontsize=8.5, pad=3)
    axes[2 * s, 0].set_ylabel(f"{tag} obraz", fontsize=8.5, labelpad=3)
    axes[2 * s + 1, 0].set_ylabel("różnica", fontsize=8.5, labelpad=3)
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
fig.subplots_adjust(left=0.03, right=0.998, top=0.955, bottom=0.045, wspace=0.03, hspace=0.04)
# odstęp na PSNR między próbkami, wynik i różnica tuż pod sobą
for r, dy in enumerate((0.0, 0.0, -0.03, -0.03)):
    for ax in axes[r]:
        p = ax.get_position(); ax.set_position([p.x0, p.y0 + dy + 0.03 * (r < 4) * 0.5, p.width, p.height])
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
print(f"zapisano {OUT}.pdf/.png")
