"""Quiz v3: 25 scen (lista sceny_v3.txt) x 5 poziomow PSNR -> test_percepcyjny_v3.html.
Wzorzec to prawdziwa klatka X4K, obraz oceniany to ten sam kadr z efektem RS (kazdy wiersz z innej chwili nagrania).
Chwile miedzy klatkami liczy interpolacja.py (bez podwojnych krawedzi z v2). Bez szumu i zmian koloru.
Sile RS ustala czas odczytu, dobierany bisekcja do zadanego PSNR. Uzycie: python generuj_quiz.py [katalog na podglad]"""
import base64, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
P = Path(__file__).resolve().parent; R = P.parents[1]; sys.path[:0] = [str(P), str(R / "docs/rysunki/praca")]
from interpolacja import rs
from skala_metryk import filt
LV, S = (14, 17, 20, 24, 28), 256; cv2.setNumThreads(1)
def psnr(a, b): return float(10 * np.log10(255 ** 2 / max(((a.astype(np.float64) - b) ** 2).mean(), 1e-9)))
def ssim(a, b):
    a, b = [np.float32(x).transpose(2, 0, 1) / 255 for x in (a, b)]; ma, mb = filt(a), filt(b)
    return float(((2*ma*mb+1e-4)*(2*(filt(a*b)-ma*mb)+9e-4)/((ma**2+mb**2+1e-4)*(filt(a*a)-ma**2+filt(b*b)-mb**2+9e-4))).mean())
def kod(x):
    b = cv2.imencode(".webp", x, [cv2.IMWRITE_WEBP_QUALITY, 101])[1]      # 101 = bezstratnie
    assert (cv2.imdecode(b, 1) == x).all(); return "data:image/webp;base64," + base64.b64encode(b).decode()

def scena(src):
    cap, F = cv2.VideoCapture(str(R / "data/x4k/encoded_train" / src)), []
    while True:
        ok, f = cap.read()
        if not ok: break
        s = min(f.shape[:2]); F.append(cv2.resize(f[:s, :s], (S, S), interpolation=cv2.INTER_AREA))
    F = np.stack(F); c = len(F) // 2; gs = F[c]; Tm = 2.0 * (min(c, len(F) - 1 - c) - 1); v, pam = [], {}
    for L in LV:
        lo, hi = 0.0, Tm
        for _ in range(13):
            m = (lo + hi) / 2; lo, hi = (m, hi) if psnr(rs(F, m, pam), gs) > L else (lo, m)
        x = rs(F, lo, pam); v.append(dict(L=L, T=round(lo, 2), psnr=round(psnr(x, gs), 2), ssim=round(ssim(x, gs), 4), im=x))
    return src, gs, v

if __name__ == "__main__":
    src = [l.split("#")[0].strip() for l in (P / "sceny_v3.txt").read_text(encoding="utf8").splitlines() if l.split("#")[0].strip()]
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(scena, src))
    for s, _, v in res: print(s, [(x["psnr"], x["ssim"], x["T"]) for x in v], "" if all(abs(x["psnr"] - x["L"]) < .3 for x in v) else "<-- NIE OSIAGA")
    D = [dict(sc=s[:-4].replace("/", "_"), gs=kod(g), v=[dict(L=x["L"], T=x["T"], psnr=x["psnr"], ssim=x["ssim"], img=kod(x["im"])) for x in v]) for s, g, v in res]
    h = (P / "szablon_v3.html").read_text(encoding="utf8").replace("__DANE__", json.dumps(D)); (P / "test_percepcyjny_v3.html").write_text(h, encoding="utf8")
    print(len(D), "scen,", round(len(h) / 1e6, 1), "MB")
    if len(sys.argv) > 1:
        W = [np.hstack([g] + [x["im"] for x in v]) for _, g, v in res]
        for i in range(0, len(W), 7): cv2.imwrite(f"{sys.argv[1]}/v3_{i//7}.png", np.vstack(W[i:i+7]))
