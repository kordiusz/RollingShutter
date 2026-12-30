"""Rysunek do pracy (sekcja 4.2): wyniki metod na dwóch próbkach, pełny obraz + powiększenie.

Źródło: arkusz docs/podsumowanie_2026-11-16/demo_modeli/porownanie_modeli.jpg (src/demo_models.py, 16.11),
kafelki 384 x 384 (obraz 256 x 256 powiększony 1.5 raza), 8 kolumn: RS A, RS B, ae, U-Net 200 ep., corr,
RAFT + geometria (etap modelu głównego, bez U-Netu), model główny, wzorzec GS; 3 wiersze na próbkę:
pełny obraz, powiększenie obszaru o największym błędzie, błąd. Paski z opisami (14 px u góry i u dołu)
są odcinane. PSNR z porownanie_modeli.csv (cały obraz tej próbki).
Próbki: syntetyczne koło w kratkę (src/synth_shapes.py, ruch 2 px/ms w prawo, T = 20 ms)
oraz val/00276_02 (idąca osoba) i val/00839_01 (pień drzewa) z X4K, bez powiększenia.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_porownanie_metod.py
"""
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / "docs/podsumowanie_2026-11-16/demo_modeli"
OUT = Path(__file__).parent / "porownanie_metod"
TILE, CUT = 384, 14
BLOCK = {"x4k_val_00276_02": 0, "kolo": 2, "00839_01": 4}   # numer bloku (próbki) w arkuszu
# (próbka, wiersze arkusza: 0 = pełny obraz, 1 = powiększenie); zoom tylko dla planszy
ROWS = [("kolo", 0), ("kolo", 1), ("x4k_val_00276_02", 0), ("00839_01", 0)]
YLAB = ["(a)", "(a) powiększenie", "(b)", "(c)"]
COLS = [(0, "wejście A", "RS A - wejscie"), (2, "autoenkoder", "autoenkoder bez skrotow (ae)"),
        (3, "U-Net", "zwykly U-Net, 200 ep."), (4, "sieć z korelacją", "enkoder + korelacja (corr)"),
        (5, "RAFT + geometria", "RAFT + geometria (bez U-Netu)"),
        (6, "model główny", "model glowny: RAFT + geom. + U-Net"), (7, "wzorzec GS", None)]

sheet = cv2.imread(str(DEMO / "porownanie_modeli.jpg"))[..., ::-1]
psnr = {}
with open(DEMO / "porownanie_modeli.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        psnr[(r["sample"], r["method"])] = float(r["psnr_full"])


def tile(block, row, col):
    y = block * (3 * TILE + 8) + row * TILE
    x = col * TILE
    return sheet[y + CUT:y + TILE - CUT, x:x + TILE]


def input_a(name):
    d = ROOT / "data/rs_video_x4k/val" / name.replace("x4k_val_", "")
    im = cv2.resize(cv2.imread(str(d / "rs_a.png")), (TILE, TILE), interpolation=cv2.INTER_CUBIC)[..., ::-1]
    return im[CUT:TILE - CUT]


plt.rcParams.update({"font.family": "Calibri", "font.size": 8})
fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(6.6, 4.1))
for r, (name, row) in enumerate(ROWS):
    for c, (col, lab, key) in enumerate(COLS):
        ax = axes[r, c]
        im = tile(BLOCK[name], row, col)
        if name != "kolo" and col == 0:                   # obraz A bez żółtej ramki zoomu z arkusza:
            im = input_a(name)                            # oryginał ze zbioru, przeskalowany i przycięty jak kafelek
        ax.imshow(im, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        if r == 0:
            ax.set_title(lab, fontsize=8, pad=3)
        if (name, row) != ("kolo", 0):
            ax.set_xlabel(f"{psnr[(name, key)]:.1f} dB" if key else "–", fontsize=8, labelpad=2)
    axes[r, 0].set_ylabel(YLAB[r], fontsize=8, labelpad=3)
fig.tight_layout(pad=0.3, w_pad=0.25, h_pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
print(f"zapisano {OUT}.pdf/.png")
