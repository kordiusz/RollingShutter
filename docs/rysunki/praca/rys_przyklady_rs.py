"""Rysunek do pracy (podrozdział o zbiorze X4K): kilka próbek z wyraźnym efektem RS.

Na prośbę promotora (komentarz w Overleafie 15.12: "pokażcie więcej przykładów").
Próbki wybrane z całego zbioru rs_video_x4k (train + val): najniższy PSNR obrazu A względem wzorca GS
w danym nagraniu źródłowym, potem wybór ręczny najbardziej czytelnych (cztery różne nagrania).
Wiersze: obraz RS kamery A, obraz RS kamery B (obrócony do układu A), wzorzec GS.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_przyklady_rs.py
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/rs_video_x4k"
OUT = Path(__file__).parent / "przyklady_rs"
SAMPLES = [("train/00442_02", "(a)"), ("train/00263_02", "(b)"), ("train/00056_00", "(c)"), ("val/00276_02", "(d)")]
ROWS = ["obraz RS\nkamery A", "obraz RS\nkamery B", "wzorzec GS"]

plt.rcParams.update({"font.family": "Calibri", "font.size": 10})
fig, axes = plt.subplots(3, len(SAMPLES), figsize=(6.6, 5.2))
for j, (name, tag) in enumerate(SAMPLES):
    d = DATA / name
    meta = json.loads((d / "meta.json").read_text())
    rgb = lambda f: cv2.imread(str(d / f))[..., ::-1]
    imgs = [rgb("rs_a.png"), np.rot90(rgb("rs_b.png"), -meta["b_rot_k"]), rgb("gs_a.png")]
    for i, img in enumerate(imgs):
        ax = axes[i, j]
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
    axes[0, j].set_title(tag, fontsize=10, pad=4)
    print(name, meta["source"], f"T = {meta['readout_a_s'] * 1000:.1f} ms")
for i, lab in enumerate(ROWS):
    axes[i, 0].set_ylabel(lab, fontsize=10, rotation=90, labelpad=6)
fig.tight_layout(pad=0.3, w_pad=0.35, h_pad=0.35)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
print(f"zapisano {OUT}.pdf/.png")
