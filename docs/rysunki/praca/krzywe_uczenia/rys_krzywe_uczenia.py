"""Krzywe uczenia do podrozdzialu 3.3 (Proces trenowania), z log.csv zapisanych podczas treningu.

Logi: MyDrive/rs_project/runs/<run>/log.csv, kopie w logi/. MAE to srednia strata treningowa w epoce,
PSNR liczony po kazdej epoce na zbiorze walidacyjnym X4K (321 probek). Epoka 0 = przed uczeniem.
Kazdy model ma wlasny wykres. Szary = MAE (trening), niebieski = PSNR (walidacja), kropka = wybrana epoka.
krzywe_bez_geometrii.pdf : 4 sieci bez geometrii, PSNR calego obrazu (val_psnr_full).
krzywe_model_glowny.pdf  : model glowny, etapy 1 i 2, PSNR calego obrazu (val_psnr_full).
krzywe_raft.pdf          : dostrajanie RAFT, PSNR pikseli ze zrodlem w A (val_psnr), bo tylko on jest w logach.
Uruchom:  python docs/rysunki/praca/krzywe_uczenia/rys_krzywe_uczenia.py
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).parent
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "axes.axisbelow": True})
MAE_C, PSNR_C, BAD = "#666666", "#257de0", "#fbe3df"
INPUT = 26.35            # obraz A bez korekcji, caly obraz


def log(name, col):
    r = list(csv.DictReader(open(D / "logi" / f"{name}.csv")))
    return ([int(x["epoch"]) for x in r], [float(x["train_loss"] or "nan") for x in r], [float(x[col]) for x in r],
            max(range(1, len(r)), key=lambda i: float(r[i]["val_psnr"])))      # best.pt wybierany wg val_psnr


def dot(ax, x, y, txt, dx=0, dy=6, ha="center", va="bottom"):
    ax.plot(x, y, "o", color=PSNR_C, ms=6, mec="white", mew=1, zorder=5, clip_on=False)
    ax.annotate(txt, (x, y), (dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9, fontweight="bold")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(D / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------- 1. sieci bez geometrii: kolumna = siec ----------
nets = [("autoenkoder", "autoenkoder", [0, 30, 60]), ("unet_200", "U-Net, 200 epok", [0, 100, 200]),
        ("korelacja", "sieć z korelacją", [0, 40, 80]), ("unet_bez_b", "U-Net bez kamery B", [0, 100, 200])]
fig, ax = plt.subplots(2, 4, figsize=(6.3, 3.7), sharex="col", sharey="row")
for i, (n, lab, xt) in enumerate(nets):
    ep, mae, ps, best = log(n, "val_psnr_full"); a, b = ax[0, i], ax[1, i]
    a.plot(ep, mae, color=MAE_C, lw=1.6); b.plot(ep, ps, color=PSNR_C, lw=1.6)
    a.set_title(lab, fontsize=10, fontweight="bold", pad=8)
    b.axhspan(10, INPUT, color=BAD, lw=0, zorder=0); b.axhline(INPUT, color="#444444", lw=0.9, ls=(0, (4, 2)), zorder=1)
    low = n == "autoenkoder"
    dot(b, ep[best], ps[best], f"{ps[best]:.2f}", dy=-7 if low else 6, va="top" if low else "bottom",
        ha="left" if n == "unet_bez_b" else "center", dx=-4 if n == "unet_bez_b" else 0)
    if n == "unet_bez_b":
        b.annotate(f"{ps[-1]:.2f}", (ep[-1], ps[-1]), (-1, -5), textcoords="offset points", fontsize=9, ha="right", va="top")
    b.set_xticks(xt); b.set_xlim(0, xt[-1]); b.set_xlabel("epoka")
    for c in (a, b): c.grid(axis="y", color="#E3E3E3", lw=0.7)
ax[0, 0].set_ylim(0, 0.08); ax[0, 0].set_yticks([0, 0.02, 0.04, 0.06, 0.08])
# MAE autoenkodera w 1. epoce = 0.23, poza osia (opisane w podpisie rysunku)
ax[1, 0].set_ylim(10, 34); ax[1, 0].set_yticks([10, 15, 20, 25, 30])
ax[1, 1].text(196, INPUT - 0.7, "gorzej niż obraz A\nbez korekcji", ha="right", va="top", fontsize=8.5, color="#8c2f22", linespacing=1.05)
ax[0, 0].set_ylabel("MAE\n(trening)"); ax[1, 0].set_ylabel("PSNR [dB]\n(walidacja)")
fig.align_ylabels(ax[:, 0]); fig.tight_layout(w_pad=0.9, h_pad=1.0); save(fig, "krzywe_bez_geometrii")


# ---------- 2, 3. model glowny i RAFT: dwa etapy jeden po drugim ----------
def two_stage(name, stages, col, ylab, ylim_m, ylim_p, yt_m, yt_p, below=False):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5)); x0 = 0
    for i, (n, lab) in enumerate(stages):
        ep, mae, ps, best = log(n, col); x = [x0 + e for e in ep]
        a.plot(x, mae, color=MAE_C, lw=1.6, marker="o", ms=2.6); b.plot(x, ps, color=PSNR_C, lw=1.6, marker="o", ms=2.6)
        if i == 0: b.annotate(f"{ps[0]:.2f}", (0, ps[0]), (7, -1), textcoords="offset points", fontsize=9, va="center")
        dot(b, x[best], ps[best], f"{ps[best]:.2f}", ha="right" if i == 0 else "center", dx=-2 if i == 0 else 0,
            dy=-6 if below and i == 0 else 6, va="top" if below and i == 0 else "bottom")
        for c in (a, b): c.text(x0 + ep[-1] / 2, 1.03, lab, ha="center", va="bottom", fontsize=9, transform=c.get_xaxis_transform())
        x0 += ep[-1]
        if i == 0:
            for c in (a, b): c.axvline(x0, color="#888888", lw=0.9, ls=(0, (3, 2)), zorder=1)
    for c in (a, b): c.set_xlim(0, x0 + 0.02 * x0); c.set_xlabel("epoka"); c.grid(axis="y", color="#E3E3E3", lw=0.7)
    a.set_ylim(*ylim_m); a.set_yticks(yt_m); b.set_ylim(*ylim_p); b.set_yticks(yt_p)
    a.set_ylabel("MAE (trening)"); b.set_ylabel(ylab)
    fig.tight_layout(w_pad=2.0); save(fig, name)


two_stage("krzywe_model_glowny", [("glowny_etap1", "etap 1:\nuczony U-Net"), ("glowny_etap2", "etap 2:\nRAFT i U-Net")],
          "val_psnr_full", "PSNR [dB] (walidacja)", (0.009, 0.0132), (33.4, 35.8), [0.009, 0.010, 0.011, 0.012, 0.013], [33.5, 34, 34.5, 35, 35.5])
two_stage("krzywe_raft", [("raft_v1", "geometria v1"), ("raft_v2", "geometria v2")],
          "val_psnr", "PSNR [dB] (walidacja)", (0.011, 0.0125), (32.6, 34.8), [0.011, 0.0115, 0.012, 0.0125], [33, 33.5, 34, 34.5], below=True)
