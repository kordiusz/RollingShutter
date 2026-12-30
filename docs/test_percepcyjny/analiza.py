"""Wyniki quizu v3 z wyniki_v3/*.csv: kontrola plikow, udzial ocen 5 i srednia na poziom, progi wedlug regul z OPIS.md."""
import csv
from collections import Counter
from pathlib import Path
P = Path(__file__).resolve().parent; L = ["14", "17", "20", "24", "28"]
S = [l.split("#")[0].strip()[:-4].replace("/", "_") for l in (P / "stare/sceny_v3.txt").read_text(encoding="utf8").splitlines() if l[:1].isdigit()]
R = []; os_ = []
for f in sorted((P / "wyniki_v3").glob("*.csv")):
    r = list(csv.DictReader(f.open(encoding="utf8"))); n = int(r[0]["osoba"]); p = (n - 1) % 10; os_.append(n)
    ma = {s: "id" if a // 5 == p % 5 else L[(a + p + (p >= 5)) % 5] for a, s in enumerate(S)}
    print(f.name, "OK" if {x["scena"]: x["poziom"] for x in r} == ma and len(r) == 25 else "ZLY ZESTAW", "czas %.0f s" % sum(float(x["czas_s"]) for x in r)); R += r
print("osob:", len(os_), "powtorzone numery:", [n for n, k in Counter(os_).items() if k > 1])
T = {l: [int(x["ocena"]) for x in R if x["poziom"] == l] for l in L + ["id"]}
for l, v in T.items(): print(f"{l:>3} n={len(v):3d}  nie widze {100*sum(x == 5 for x in v)/len(v):3.0f}%  srednia {sum(v)/len(v):.2f}  {sorted(v)}")
prog = lambda f: next((l for i, l in enumerate(L) if all(f(T[k]) for k in L[i:])), "powyzej 28")
print("niezauwazalna od", prog(lambda v: sum(x == 5 for x in v) / len(v) >= .75), "dB; dobra od", prog(lambda v: sum(v) / len(v) >= 4), "dB")
# niepewnosc: bootstrap po osobach i po scenach naraz (oceny jednej osoby i jednej sceny nie sa niezalezne)
import numpy as np
g = np.random.default_rng(0); O = sorted({x["osoba"] for x in R}); K = L + ["id"]; B = 10000
A = np.full((len(O), len(S), len(K)), np.nan)
for x in R: A[O.index(x["osoba"]), S.index(x["scena"]), K.index(x["poziom"])] = int(x["ocena"])
m = ~np.isnan(A); five = np.where(m, A == 5, 0).astype(float); val = np.where(m, A, 0)
wo = g.multinomial(len(O), np.ones(len(O)) / len(O), B).astype(float); ws = g.multinomial(len(S), np.ones(len(S)) / len(S), B).astype(float)
su = lambda X: np.einsum("bo,bs,osk->bk", wo, ws, X.astype(float), optimize=True)
n = su(m); p5, sr = su(five) / n, su(val) / n
for i, k in enumerate(K):
    ss = [float(x["ssim"]) for x in R if x["poziom"] == k and x["ssim"]]
    print(f"{k:>3} nie widze CI95 [{100*np.percentile(p5[:, i], 2.5):.0f}, {100*np.percentile(p5[:, i], 97.5):.0f}]%  srednia CI95 [{np.percentile(sr[:, i], 2.5):.2f}, {np.percentile(sr[:, i], 97.5):.2f}]" + (f"  SSIM sr {np.mean(ss):.3f} ({min(ss):.2f}-{max(ss):.2f})" if ss else ""))
def progi(ok):
    ok = ok[:, :5]; t = np.logical_and.accumulate(ok[:, ::-1], 1)[:, ::-1]; f = np.where(t.any(1), t.argmax(1), 5); return {(L + ["powyzej 28"])[j]: round(float((f == j).mean()), 3) for j in range(6)}
print("prog niezauwazalna:", progi(p5 >= .75)); print("prog dobra:", progi(sr >= 4))
