# Test widoczności efektu RS (wersja 3)

**Pytanie:** od jakiego PSNR efektu RS nie widać, a od jakiego jakość jest dobra (uwaga promotora do 4.1).

**Plan badania (ustalony 28.12.2026, przed zebraniem odpowiedzi)**
- 25 scen (`stare/sceny_v3.txt`), 10 osób, każda osoba widzi każdą scenę raz. Quiz: `stare/test_percepcyjny_v3.html` (duży plik, nie ma go w repozytorium, tworzy go skrypt z punktu „Odtworzenie”).
- Poziomy: 14, 17, 20, 24, 28 dB. Każda osoba: 4 pary na poziom i 5 par identycznych (kontrola). Razem 40 ocen na poziom i 50 kontrolnych.
- Poziomy rotują między osobami według numeru 1–10, więc trudność sceny nie miesza się z PSNR.
- Skala pogorszenia ITU-R BT.500, oceny 5–1. Osoba badana nie zna PSNR.
- **Różnica niezauważalna:** najniższy poziom, od którego na nim i na wszystkich wyższych co najmniej 75% ocen to 5.
- **Jakość dobra:** najniższy poziom, od którego na nim i na wszystkich wyższych średnia ocena wynosi co najmniej 4.
- Autorzy znają obrazy i cel, więc ich odpowiedzi nie wchodzą do wyniku.

**Ograniczenia:** mniej niż 15 osób, czyli badanie nieformalne według ITU-R BT.500. Sceny wybrano ręcznie tak, żeby zniekształcenie było dobrze widać, więc próg jest ostrożny. Dotyczy tylko geometrii RS, nie rozmycia ani artefaktów modeli.

**Wersje próbne (katalog `stare/`), 1 osoba (IK)**
- v1: zniekształcenia za słabe, przy 16 dB średnia nadal 4.00.
- v2: 14 dB 0% „nie widzę” / 2.12; 17: 25% / 3.38; 20: 50% / 4.12; 23: 38% / 4.12; 26: 50% / 4.00; 29: 62% / 4.25; identyczne 88% / 4.88.
  **Nie używać do progów:** mieszanie dwóch klatek dawało podwójne krawędzie w szybkich scenach (np. rejestracja w 006), więc oceny mierzyły też ten błąd.
- v3: klatki pośrednie z przepływu optycznego (`interpolacja.py`), bez podwójnych krawędzi. Kontrola na prawdziwych klatkach z 7 scen: 38–42 dB zamiast 22–29 dB przy mieszaniu.
- v4: ten sam zestaw dla wszystkich, obrazy jak w v3. Nieużyta.

**Odtworzenie:** `stare/generuj_quiz_v3.py` (przed uruchomieniem przenieść go z `sceny_v3.txt` i `szablon_v3.html` do katalogu głównego). Wyniki osób wrzucać do `wyniki_v3/`, progi liczy `python analiza.py`.

## Wynik (28.12.2026, 10 osób, komplet numerów 1–10)
- **Jakość dobra od 20 dB, różnica niezauważalna od 24 dB** (przy 24 dB dokładnie 30 z 40 ocen to 5, czyli próg na styk).
- Niepewność (bootstrap po osobach i scenach, `analiza.py`): przy 24 dB 75% [52, 94]. Próg niezauważalności wypada na 24 dB w 48% losowań, na 28 dB w 39%, powyżej 28 dB w 13%. Próg jakości dobrej wypada na 20 dB w 70%, na 24 dB w 20%, na 17 dB w 10%.
- Zbiór walidacyjny (321): obraz A poniżej 24 dB 118, poniżej 20 dB 65. Model główny: 5 i 0 (`model_glowny_probki.csv`, kolumna `psnr_full`, z Dysku: `2026-11-08_raft_unet_ft__x4k.csv`).
- Osoba 6 miała obrazy 388 px, pozostałe 321 px. Pierwsze przejście numeru 1 nie jest wliczone (`wyniki_v3/niewliczane`).
