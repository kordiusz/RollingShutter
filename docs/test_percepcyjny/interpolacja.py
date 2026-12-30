"""RS bez "duchow": klatka posrednia powstaje przez przesuniecie dwoch sasiednich klatek wzdluz przeplywu optycznego (DIS),
a nie przez ich zmieszanie. Przy szybkim ruchu zmieszanie dawalo podwojne krawedzie (wersja 2 testu)."""
import cv2, numpy as np
def _flow(a, b):
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setFinestScale(0)
    return d.calc(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
def przeplywy(a, b): return _flow(a, b), _flow(b, a)
def posrednia(a, b, w, f=None, rows=None):
    """Obraz w chwili w (0..1) miedzy klatkami a i b (uint8), opcjonalnie tylko wiersze rows; w: liczba albo wektor na wiersz."""
    fab, fba = f if f is not None else przeplywy(a, b); H, W = a.shape[:2]
    r = np.arange(H) if rows is None else np.asarray(rows); w = np.broadcast_to(np.float32(w), r.shape)[:, None]
    yy, xx = np.float32(np.repeat(r[:, None], W, 1)), np.float32(np.tile(np.arange(W), (len(r), 1)))
    g = lambda im, fl, k: cv2.remap(im.astype(np.float32), xx + k * fl[r][..., 0], yy + k * fl[r][..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return (1 - w[..., None]) * g(a, fba, w) + w[..., None] * g(b, fab, 1 - w)
def rs(F, T, pam=None):
    """F: klatki uint8 (n,S,S,3), 1 klatka = 1 jednostka czasu, T: czas odczytu w klatkach. Srodkowy wiersz w chwili srodkowej klatki.
    pam: slownik na policzone przeplywy, zeby nie liczyc ich od nowa przy szukaniu T."""
    pam = {} if pam is None else pam
    S, c = F.shape[1], len(F) // 2; fi = c + (np.arange(S) / (S - 1) - .5) * T; i0 = np.floor(fi).astype(int); out = np.zeros(F.shape[1:], np.float32)
    for i in np.unique(i0):
        if i not in pam: pam[i] = przeplywy(F[i], F[i + 1])
        r = np.where(i0 == i)[0]; out[r] = posrednia(F[i], F[i + 1], fi[r] - i, pam[i], r)
    return np.rint(out.clip(0, 255)).astype(np.uint8)
