"""Co znaczy dana wartosc PSNR/SSIM na naszych obrazach?

Wzorzec GS ze zbioru walidacyjnego X4K (321 probek) psujemy w znany sposob i liczymy te same metryki
co w tab. 4.1. Bez uczenia i bez modeli. Uzycie: python skala_metryk.py  (8 procesow, ok. 2 min na CPU).
Wynik: skala_metryk.csv obok skryptu (srednia po probkach oraz 10. i 90. percentyl)."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import correlate1d, gaussian_filter1d

VAL = Path(__file__).resolve().parents[3] / "data/rs_video_x4k/val"
M = 16                       # margines pomijany przy przesunieciach (za kadrem nie ma danych)
G = np.exp(-(np.arange(11) - 5.0) ** 2 / 4.5).astype(np.float32); G /= G.sum()
load = lambda p: (np.asarray(Image.open(p).convert("RGB"), np.float32) / 255).transpose(2, 0, 1)
filt = lambda x: correlate1d(correlate1d(x, G, axis=-1, mode="constant"), G, axis=-2, mode="constant")

def shift(x, dx, dy):
    """Przesuniecie w dziedzinie Fouriera: ulamek piksela bez rozmycia od interpolacji, odbicie na brzegach."""
    p = 32; y = np.pad(x, ((0, 0), (p, p), (p, p)), mode="reflect"); h, w = y.shape[-2:]
    ph = np.exp(-2j * np.pi * (np.fft.fftfreq(h)[:, None] * dy + np.fft.rfftfreq(w)[None] * dx))
    return np.fft.irfft2(np.fft.rfft2(y) * ph, s=(h, w))[:, p:-p, p:-p].clip(0, 1).astype(np.float32)

def patch(x, d, side=64):
    y = x.copy(); a = 128 - side // 2; y[:, a:a + side, a:a + side] = shift(x, d, 0)[:, a:a + side, a:a + side]; return y

def one(path):
    gs = load(path / "gs_a.png"); mb = filt(gs); sbb = filt(gs * gs) - mb ** 2; rng = np.random.default_rng(int(path.name.replace("_", "")))
    def met(a, crop=0):      # jak train_common.psnr / ssim
        ma = filt(a); saa = filt(a * a) - ma ** 2; sab = filt(a * gs) - ma * mb
        q = (2 * ma * mb + 1e-4) * (2 * sab + 9e-4) / ((ma ** 2 + mb ** 2 + 1e-4) * (saa + sbb + 9e-4))
        c = slice(crop, 256 - crop); e = ((a - gs) ** 2)[:, c, c].mean(dtype=np.float64)
        return -10 * np.log10(max(e, 1e-10)), q[:, c, c].mean(dtype=np.float64)
    r = {"obraz A bez korekcji": met(load(path / "rs_a.png"))}
    for s in (0.25, 0.5, 1, 2, 3, 4, 8):
        r[f"przesuniecie {s} px"] = np.mean([met(shift(gs, s, 0), M), met(shift(gs, 0, s), M)], 0)
    for s in (0.01, 0.02, 0.03): r[f"szum {s}"] = met((gs + rng.normal(0, s, gs.shape).astype(np.float32)).clip(0, 1))
    for s in (0.5, 1.0): r[f"rozmycie sigma {s} px"] = met(gaussian_filter1d(gaussian_filter1d(gs, s, axis=-1), s, axis=-2))
    for s in (2, 4, 8): r[f"tylko 6.25% obrazu o {s} px"] = met(patch(gs, s))
    return r

if __name__ == "__main__":
    P = sorted(p for p in VAL.iterdir() if p.is_dir())
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(one, P, chunksize=8))
    with open(Path(__file__).with_suffix(".csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(["zaklocenie", "psnr_sr", "psnr_p10", "psnr_p90", "ssim_sr", "ssim_p10", "ssim_p90"])
        for k in R[0]:
            v = np.array([r[k] for r in R]); x = [g(v[:, j]) for j in (0, 1) for g in (np.mean, lambda t: np.percentile(t, 10), lambda t: np.percentile(t, 90))]
            w.writerow([k] + [round(float(t), 4) for t in x])
            print(f"{k:30s} PSNR {x[0]:6.2f} [{x[1]:5.2f}; {x[2]:5.2f}]  SSIM {x[3]:.3f} [{x[4]:.3f}; {x[5]:.3f}]")
    print(len(R), "probek")
