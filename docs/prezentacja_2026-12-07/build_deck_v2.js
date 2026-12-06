// Prezentacja na warsztaty dyplomowe 7.12.2026, wersja 2: dodana część F. Macha (zbiór warstwowy, stanowisko, pomiar odczytu, test na danych rzeczywistych).
// Uruchom: node docs/prezentacja_2026-12-07/build_deck_v2.js
// Wymaga pptxgenjs (npm install pptxgenjs, albo NODE_PATH wskazujący na node_modules z pptxgenjs)
// oraz apply_theme.js ze skilla pptx (ścieżka w PPTX_SKILL_DIR albo domyślna poniżej, zależna od instalacji).
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR
  ? path.join(process.env.PPTX_SKILL_DIR, "scripts/apply_theme.js")
  : "C:/Users/rafal/.claude/skills/synced/23e8d83d-0c1e-404c-be01-d2f6b130c850_0a748015-854e-43f0-86a9-a4992d72b8fd/pptx/scripts/apply_theme.js");

const DIR = __dirname;
const IMG = (n) => path.join(DIR, "obrazy", n);
const OUT = path.join(DIR, "prezentacja_warsztaty_2026-12-07_v2.pptx");

// ---------- motyw ----------
const HEX = {
  ink: "1E2A38",      // tekst
  navy: "1B365D",     // tytuły, metody z geometrią
  white: "FFFFFF",
  tint: "EEF2F7",     // tło kart
  blue: "2E75B6",     // geometria
  orange: "E07B24",   // model główny (jedyny mocny akcent)
  gray: "8C96A3",     // baseline'y, przypisy
  light: "9DC3E6",    // sieci bez geometrii
  grid: "E3E7EC",
};
const THEME = {
  name: "RS dwie kamery",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.navy, lt2: HEX.tint,
    accent1: HEX.blue, accent2: HEX.orange, accent3: HEX.gray,
    accent4: HEX.light, accent5: "C9D3DF", accent6: "3B8F5E",
    hlink: HEX.blue, folHlink: "6B4C9A",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Igor Kosakowski, Filip Mach";
pres.title = "Kompensacja rolling shutter z dwóch prostopadłych kamer";
const C = pres.SchemeColor; // text1=dk1, text2=dk2, background1=lt1, background2=lt2, accent1..6

const M = 0.5;           // margines
const W = 10 - 2 * M;    // szerokość treści
const FOOT = "Kompensacja RS z dwóch prostopadłych kamer · warsztaty dyplomowe 7.12.2026 · wersja robocza";

// ---------- układy (layouts) ----------
pres.defineSlideMaster({
  title: "TYTUL",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.2, w: 8.6, h: 1.5,
        fontSize: 34, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.9, w: 8.6, h: 0.9,
        fontSize: 18, color: "C9D3DF", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "TRESC",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.28, w: W, h: 0.9,
        fontSize: 24, bold: true, color: C.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: M, y: 5.25, w: 8.0, h: 0.25, fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "WNIOSKI",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W, h: 0.5,
        fontSize: 20, bold: false, color: "C9D3DF", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});

// ---------- pomocnicze ----------
const tb = (slide, text, opts) => slide.addText(text, Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top" }, opts));
const cite = (slide, text, y = 4.8) => tb(slide, text, { x: M, y, w: W, h: 0.4, fontSize: 12, color: C.accent3, valign: "bottom" });
const sub = (t) => ({ text: t, options: { subscript: true } });
const bullets = (items, extra = {}) => items.map((it, i) => {
  const runs = Array.isArray(it) ? it : [{ text: it }];
  return runs.map((r, j) => ({ text: r.text, options: Object.assign({}, r.options || {},
    j === 0 ? { bullet: { indent: 14 }, paraSpaceAfter: 8 } : {},
    j === runs.length - 1 && i < items.length - 1 ? { breakLine: true } : {}, extra) }));
}).flat();
const box = (slide, x, y, w, h, fill, line, name) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, fill: { color: fill }, line: line ? { color: line, width: 1.25 } : { type: "none" }, rectRadius: 0.08, objectName: name });
const arrow = (slide, x1, y1, x2, y2, color = HEX.gray) => slide.addShape(pres.shapes.LINE,
  { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
    flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 1.75, endArrowType: "triangle" } });
const img = (slide, file, x, y, w, h, name) => slide.addImage({ path: IMG(file), x, y, w, h, altText: name, objectName: name });

// ================= 1. Tytuł =================
pres.addSection({ title: "Wprowadzenie" });
let s = pres.addSlide({ masterName: "TYTUL", sectionTitle: "Wprowadzenie" });
s.addText("Kompensacja rolling shutter z dwóch prostopadłych kamer", { placeholder: "title" });
s.addText("Druga, obrócona kamera pozwala zmierzyć ruch i wyprostować obraz", { placeholder: "body" });
tb(s, [
  { text: "Igor Kosakowski, Filip Mach", options: { bold: true, breakLine: true } },
  { text: "Opiekun: dr inż. Jarosław Bułat · AGH, Instytut Telekomunikacji", options: { breakLine: true } },
  { text: "Warsztaty dyplomowe · 7 grudnia 2026 · wersja robocza" },
], { x: 0.7, y: 4.0, w: 8.6, h: 0.95, fontSize: 14, color: "C9D3DF" });
s.addNotes("[Igor] Dzień dobry. Opowiem o naszej pracy inżynierskiej: jak usunąć zniekształcenia rolling shutter, mając dwie kamery ustawione prostopadle. Pracę robimy we dwóch: ja odpowiadam za dane syntetyczne i modele, Filip za zbiór warstwowy, stanowisko z kamerami, pomiary i dane rzeczywiste; on opowie drugą część. To wersja robocza, więc bardzo chętnie przyjmiemy uwagi.");

// ================= 2. Problem =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Wprowadzenie" });
s.addText("Rolling shutter zapisuje klatkę wiersz po wierszu, więc ruchome obiekty wychodzą pochylone", { placeholder: "title" });
tb(s, "Kamera RS (wiersz po wierszu)", { x: M, y: 1.3, w: 2.6, h: 0.32, fontSize: 14, bold: true, color: C.text2 });
tb(s, "Wzorzec GS (jedna chwila)", { x: 3.25, y: 1.3, w: 2.6, h: 0.32, fontSize: 14, bold: true, color: C.text2 });
img(s, "torba_rsA.jpg", M, 1.7, 2.6, 2.35, "Obraz z kamery RS");
img(s, "torba_gs.jpg", 3.25, 1.7, 2.6, 2.35, "Obraz wzorcowy GS");
tb(s, bullets([
  "Odczyt całej klatki trwa 10–30 ms",
  "Ruch w tym czasie: pochylenia, rozciągnięcia, efekt „galaretki”",
  "Dotyczy większości tanich kamer CMOS",
  [{ text: "Cel: ", options: { bold: true } }, { text: "odtworzyć klatkę taką, jak z migawki globalnej (GS)" }],
]), { x: 6.1, y: 1.6, w: 3.4, h: 3.1, fontSize: 19 });
cite(s, "Próbka walidacyjna ze zbioru rs_video_x4k (scena plenerowa, 256×256 px, powiększenie).");
s.addNotes("Kamera z migawką szczelinową, czyli rolling shutter, nie robi zdjęcia naraz, tylko czyta matrycę wiersz po wierszu. Cały odczyt trwa kilkanaście, kilkadziesiąt milisekund. Jeśli w tym czasie coś się rusza, obraz się pochyla: po lewej widać to na torbie, po prawej ta sama scena, jakby była zrobiona w jednej chwili. Naszym celem jest dostać obraz z prawej, mając tylko obrazy RS.");

// ================= 3. Pomysł + pytanie badawcze =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Wprowadzenie" });
s.addText("Druga kamera, obrócona o 90°, widzi ten sam punkt w innej, znanej chwili", { placeholder: "title" });
tb(s, "A: czyta wiersze ↓", { x: M, y: 1.3, w: 2.0, h: 0.3, fontSize: 13, bold: true, color: C.text2 });
tb(s, "B (obrót 90°): kolumny →", { x: 2.7, y: 1.3, w: 2.0, h: 0.3, fontSize: 13, bold: true, color: C.text2 });
img(s, "kolo_rsA.jpg", M, 1.62, 2.0, 1.85, "Koło: obraz z kamery A");
img(s, "kolo_rsB.jpg", 2.7, 1.62, 2.0, 1.85, "Koło: obraz z kamery B");
box(s, M, 3.72, 4.2, 1.1, HEX.tint, HEX.blue, "Pytanie badawcze");
tb(s, [
  { text: "Pytanie: ", options: { bold: true, color: C.text2 } },
  { text: "czy z jednej pary obrazów (A, B) da się odtworzyć klatkę bez RS i czy sieć musi do tego znać geometrię odczytu?" },
], { x: M + 0.15, y: 3.77, w: 3.9, h: 1.0, fontSize: 16, valign: "middle" });
const steps3 = [
  [{ text: "Punkt (x, y): A zapisuje go w chwili t" }, sub("A"), { text: "(y), B w chwili t" }, sub("B"), { text: "(x)" }],
  [{ text: "Prędkość piksela =", options: { breakLine: true } }, { text: "przesunięcie A↔B ÷ (t" }, sub("B"), { text: " − t" }, sub("A"), { text: ")" }],
  [{ text: "Cofamy każdy piksel A do wspólnej chwili t = 0" }],
];
steps3.forEach((runs, i) => {
  const y = 1.3 + i * 1.2;
  box(s, 5.1, y, 4.4, 1.0, HEX.tint, null, `Krok ${i + 1}`);
  s.addShape(pres.shapes.OVAL, { x: 5.25, y: y + 0.27, w: 0.46, h: 0.46, fill: { color: HEX.blue }, line: { type: "none" } });
  tb(s, String(i + 1), { x: 5.25, y: y + 0.27, w: 0.46, h: 0.46, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
  tb(s, runs, { x: 5.9, y: y + 0.05, w: 3.5, h: 0.9, fontSize: 17, valign: "middle" });
});
s.addNotes("Nasz pomysł: obok kamery A stawiamy drugą, obróconą o 90 stopni. Ona czyta kolumny zamiast wierszy. Każdy punkt sceny jest więc zapisany przez obie kamery, ale w różnych, znanych chwilach: A zależnie od wiersza, B zależnie od kolumny. Jeśli zmierzę, o ile punkt przesunął się między obrazami, i podzielę przez różnicę czasów, dostaję prędkość. Wtedy mogę cofnąć każdy piksel do jednej wspólnej chwili. Pytanie badawcze: czy to działa i czy sieć neuronowa musi znać tę geometrię, czy nauczy się jej sama.");

// ================= 4. Zakres stosowalności =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Wprowadzenie" });
s.addText("Metoda wymaga specjalnego układu kamer i nie poprawia filmów z jednego telefonu", { placeholder: "title" });
const cards4 = [
  { x: M, head: "Kiedy działa", mark: "✓", color: HEX.blue, items: [
    "Dwie kamery RS obok siebie, B obrócona o 90°",
    "Znane czasy odczytu wierszy i kolumn",
    "Jedna para klatek wystarczy; w wideo klatka po klatce",
  ] },
  { x: 5.15, head: "Czego nie robi", mark: "✕", color: HEX.gray, items: [
    "Filmy z jednej kamery (telefon): brak drugiego pomiaru w czasie",
    "Korekcja „w ciemno” z samego wideo to osobny kierunek badań",
    "Szybki obrót w czasie odczytu: zakładamy ruch jednostajny",
  ] },
];
cards4.forEach((c) => {
  box(s, c.x, 1.35, 4.35, 3.25, HEX.tint, null, c.head);
  s.addShape(pres.shapes.OVAL, { x: c.x + 0.25, y: 1.55, w: 0.5, h: 0.5, fill: { color: c.color }, line: { type: "none" } });
  tb(s, c.mark, { x: c.x + 0.25, y: 1.55, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
  tb(s, c.head, { x: c.x + 0.9, y: 1.55, w: 3.2, h: 0.5, fontSize: 20, bold: true, color: C.text2, valign: "middle" });
  tb(s, bullets(c.items), { x: c.x + 0.25, y: 2.2, w: 3.9, h: 2.3, fontSize: 18 });
});
cite(s, "Korekcja z jednej kamery: Rengarajan i in. 2017; Zhuang i in. 2019; Liu i in. 2020. Dwie kamery RS o różnych kierunkach odczytu: Albl i in. 2020.");
s.addNotes("Ważne zastrzeżenie, o które prosił prowadzący: to jest metoda dla konkretnego układu, dwóch zsynchronizowanych kamer. Nie poprawimy nią filmu nagranego jednym telefonem, bo tam nie ma drugiego pomiaru. Korekcja w ciemno z samego wideo to osobny nurt badań, który opiszemy w przeglądzie literatury. Najbliższa nam praca to Albl i współautorzy z 2020 roku, którzy też używają dwóch kamer o różnych kierunkach odczytu, ale rozwiązują to analitycznie.");

// ================= 5. Dane =================
pres.addSection({ title: "Metoda" });
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Metoda" });
s.addText("Klatkę RS składamy z nagrania 1000 kl./s: każdy wiersz pochodzi z innej chwili, stąd pochylenie", { placeholder: "title" });
s.addImage({ path: IMG("skladanie_klatki.png"), x: M, y: 1.2, w: 9.0, h: 3.25, altText: "Składanie klatki RS z kolejnych klatek nagrania", objectName: "Rysunek składania klatki" });
tb(s, [
  { text: "Każdy wiersz A i każda kolumna B ma własną chwilę odczytu ", options: { bold: true, color: C.text2 } },
  { text: "(co 1 ms, między klatkami interpolacja liniowa). Wzorzec GS to jedna klatka ze środka odczytu A." },
], { x: M, y: 4.42, w: W, h: 0.5, fontSize: 15 });
cite(s, "Klip treningowy X4K1000FPS (Sim i in. 2021), odczyt 24 ms, ruch kamery. Rysunek z funkcji generatora zbioru (src/synth_video.py).", 4.85);
s.addNotes("To jest serce naszych danych i od razu tłumaczy sam efekt. Mamy nagranie tysiąc klatek na sekundę, czyli klatka co milisekundę. Kamera A czyta wiersze: górny pas obrazu bierzemy z klatki sprzed 9 ms, kolejny z klatki sprzed 3 ms, i tak dalej aż do dołu. W rzeczywistości każdy wiersz ma własną chwilę, tu dla czytelności pokazuję cztery pasy. Kamera się obraca, więc w obrazie wynikowym pionowe krawędzie budynku i tablic wychodzą pochylone: to właśnie rolling shutter. Kamera B robi to samo, tylko kolumnami, więc ta sama scena zniekształca się inaczej: tu zmienia się szerokość, a nie pochylenie. Wzorzec, czyli obraz bez RS, to po prostu jedna klatka ze środka odczytu. Dzięki temu wiemy dokładnie, jaki wynik jest poprawny.");

// ================= 5b. Zbiór danych =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Metoda" });
s.addText("Zbiór: 2397 próbek uczących i 321 walidacyjnych z 110 scen, z losowanymi parametrami kamer", { placeholder: "title" });
box(s, M, 1.35, 5.4, 3.1, HEX.tint, null, "Parametry losowane");
tb(s, "Losowane dla każdej próbki", { x: M + 0.25, y: 1.5, w: 5.0, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
tb(s, bullets([
  "Czas odczytu klatki: 10–30 ms",
  "Przesunięcie startu kamery B: ±2 ms",
  "Odległość kamer (baza): 0–8 px",
  "Wzmocnienie 0,9–1,1; szum σ ≤ 0,01",
  "Odbicie lustrzane i odwrócenie klipu w czasie",
]), { x: M + 0.25, y: 2.0, w: 5.0, h: 2.4, fontSize: 17 });
const stats5 = [["2397", "próbek uczących (97 scen)"], ["321", "próbek walidacyjnych (13 scen)"], ["256×256", "pikseli na obraz"]];
stats5.forEach(([n, l], i) => {
  const y = 1.3 + i * 1.05;
  tb(s, n, { x: 6.3, y, w: 3.2, h: 0.6, fontSize: 34, bold: true, color: C.text2, valign: "bottom" });
  tb(s, l, { x: 6.3, y: y + 0.6, w: 3.2, h: 0.35, fontSize: 15, color: C.accent3 });
});
tb(s, [
  { text: "Specyfika: ", options: { bold: true, color: C.text2 } },
  { text: "ruch kamery i obiektów; ok. 1/3 próbek ze słabym RS; brak paralaksy i rozmycia ruchu", options: { breakLine: true } },
  { text: "Dalej (F. Mach): ", options: { bold: true, color: C.text2 } },
  { text: "zbiór warstwowy, stanowisko z telefonami, test na nagraniach" },
], { x: M, y: 4.55, w: W, h: 0.6, fontSize: 15 });
s.addNotes("Z każdego nagrania losujemy parametry kamer: czas odczytu od 10 do 30 ms, przesunięcie startu kamery B, odległość między kamerami, jasność i szum, a klip możemy odbić lub puścić od tyłu. Zbiór dzielimy po scenach, więc walidacja to sceny, których model nigdy nie widział. Ograniczenia danych syntetycznych: nie ma paralaksy ani rozmycia ruchu. Dlatego Filip przygotował zbiór warstwowy z głębią i stanowisko z prawdziwymi kamerami; o tym opowie w drugiej części.");

// ================= 6. Dwa podejścia =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Metoda" });
s.addText("Porównujemy sieci, które uczą się korekcji same, z modelem znającym geometrię odczytu", { placeholder: "title" });
const BW = 1.5, GAP = 0.375, X0 = M;
const bx = (i) => X0 + i * (BW + GAP);
// tor A
tb(s, "A. Bez geometrii: sieć syntetyzuje obraz wprost", { x: M, y: 1.3, w: W, h: 0.3, fontSize: 14, bold: true, color: C.text2 });
const yA = 1.68, hA = 0.82;
box(s, bx(0), yA, BW, hA, HEX.tint, HEX.gray, "Wejście A");
tb(s, "Obrazy A, B + mapy czasów odczytu", { x: bx(0) + 0.08, y: yA, w: BW - 0.16, h: hA, fontSize: 13, align: "center", valign: "middle" });
box(s, bx(1), yA, bx(3) + BW - bx(1), hA, "DCEAF7", HEX.light, "Sieć bez geometrii");
tb(s, "Sieć: autoenkoder / zwykły U-Net / enkoder z korelacją A↔B", { x: bx(1) + 0.1, y: yA, w: bx(3) + BW - bx(1) - 0.2, h: hA, fontSize: 14, align: "center", valign: "middle" });
box(s, bx(4), yA, BW, hA, HEX.tint, HEX.gray, "Wyjście A");
tb(s, "Obraz bez RS", { x: bx(4) + 0.08, y: yA, w: BW - 0.16, h: hA, fontSize: 13, bold: true, align: "center", valign: "middle" });
arrow(s, bx(0) + BW + 0.05, yA + hA / 2, bx(1) - 0.05, yA + hA / 2);
arrow(s, bx(3) + BW + 0.05, yA + hA / 2, bx(4) - 0.05, yA + hA / 2);
// tor B
tb(s, "B. Z geometrią: model główny", { x: M, y: 2.78, w: W, h: 0.3, fontSize: 14, bold: true, color: C.text2 });
const yB = 3.16, hB = 1.05;
const lane = [
  ["Obrazy A, B", HEX.tint, HEX.gray],
  ["RAFT: przepływ optyczny A↔B", "DCEAF7", HEX.blue],
  ["Geometria: prędkość = przesunięcie ÷ Δt (bez wag)", "DCEAF7", HEX.blue],
  ["U-Net: poprawka szwów i krawędzi", "FBE5D3", HEX.orange],
  ["Obraz bez RS", HEX.tint, HEX.gray],
];
lane.forEach(([t, f, l], i) => {
  box(s, bx(i), yB, BW, hB, f, l, `Model główny ${i + 1}`);
  tb(s, t, { x: bx(i) + 0.08, y: yB, w: BW - 0.16, h: hB, fontSize: 13, bold: i === 4, align: "center", valign: "middle" });
  if (i < 4) arrow(s, bx(i) + BW + 0.05, yB + hB / 2, bx(i + 1) - 0.05, yB + hB / 2);
});
tb(s, "Wszystkie modele: ten sam zbiór, ta sama strata L1 i ta sama miara (PSNR / SSIM całego obrazu)", { x: M, y: 4.36, w: W, h: 0.34, fontSize: 16, color: C.text1 });
cite(s, "RAFT: Teed i Deng 2020 (wagi wstępnie wytrenowane, dostrajane przez geometrię). U-Net: Ronneberger i in. 2015.");
s.addNotes("Porównujemy dwa podejścia. Pierwsze: dajemy sieci oba obrazy i mapy czasów i niech sama nauczy się korekcji. Sprawdziliśmy trzy architektury: autoenkoder, zwykły U-Net i sieć z warstwą korelacji. Drugie podejście to nasz model główny: gotowa sieć przepływu optycznego RAFT dopasowuje punkty między A i B, potem stała geometria liczy prędkość i cofa piksele, a na końcu mały U-Net poprawia szwy i krawędzie. Wszystko oceniamy tym samym skryptem na tym samym zbiorze.");

// ================= 7. Wyniki: wykres =================
pres.addSection({ title: "Wyniki" });
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Wyniki" });
s.addText("Model z geometrią poprawia obraz o 9 dB; sieci bez geometrii kończą na +4,7 dB", { placeholder: "title" });
const labels7 = ["Średnia A i B", "Autoenkoder", "Zwykły U-Net (200 ep.)", "Enkoder + korelacja", "DIS + geometria (bez uczenia)", "RAFT + geometria (dostrojony)", "Model główny"];
const vals7 = [-2.88, -3.08, 4.59, 4.71, 7.09, 7.54, 9.02];
s.addChart(pres.charts.BAR, [{ name: "Zysk względem wejścia [dB]", labels: labels7, values: vals7 }], {
  x: M, y: 1.25, w: 5.9, h: 3.5, objectName: "Wykres zysku PSNR",
  barDir: "bar", catAxisOrientation: "maxMin", catAxisLabelPos: "low", barGapWidthPct: 45,
  chartColors: [HEX.gray, HEX.light, HEX.light, HEX.light, HEX.blue, HEX.blue, HEX.orange],
  valAxisHidden: true, valAxisMinVal: -5, valAxisMaxVal: 11,
  valGridLine: { style: "none" }, catGridLine: { style: "none" },
  catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt",
  catAxisLineShow: true, catAxisLineColor: HEX.gray,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;-0.0", dataLabelFontSize: 14,
  dataLabelColor: HEX.ink, dataLabelFontFace: "+mn-lt", dataLabelFontBold: true,
  showLegend: false, showTitle: true, title: "Zysk PSNR względem obrazu A bez korekcji (26,4 dB) [dB]",
  titleFontSize: 14, titleColor: HEX.ink, titleFontFace: "+mn-lt",
});
[["Szary", "prosty baseline", HEX.gray], ["Jasnoniebieski", "sieci bez geometrii", HEX.light],
 ["Niebieski", "przepływ + geometria", HEX.blue], ["Pomarańczowy", "model główny, 35,4 dB", HEX.orange]].forEach(([n, t, col], i) => {
  const y = 1.45 + i * 0.5;
  s.addShape(pres.shapes.RECTANGLE, { x: 6.65, y: y + 0.07, w: 0.26, h: 0.26, fill: { color: col }, line: { type: "none" } });
  tb(s, t, { x: 7.05, y, w: 2.45, h: 0.4, fontSize: 16, valign: "middle" });
});
box(s, 6.65, 3.7, 2.85, 1.1, "FBE5D3", null, "Wniosek wykresu");
tb(s, "Klasyczny przepływ DIS z naszą geometrią, bez żadnego uczenia, bije każdą sieć bez geometrii", { x: 6.8, y: 3.72, w: 2.6, h: 1.06, fontSize: 15, bold: true, color: C.text1, valign: "middle" });
cite(s, "PSNR całego obrazu, 321 próbek z 13 scen; CI95 różnic względem modelu głównego z dala od zera. DIS: Kroeger i in. 2016.");
s.addNotes("To najważniejszy slajd. Zero to obraz z kamery A bez żadnej korekcji. Proste uśrednienie A i B, czyli baseline, pogarsza wynik. Sieci bez geometrii dochodzą do około plus 4,7 dB i dalej nie idą, nawet po 200 epokach. Natomiast już klasyczny przepływ optyczny z OpenCV, bez żadnego uczenia, z naszą geometrią daje plus 7. Model główny daje plus 9 dB i jest lepszy od wejścia w 313 z 321 próbek. Wniosek: większość zysku daje jawna geometria, a nie sama sieć.");

// ================= 8. Porównanie wizualne (koło) =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Wyniki" });
s.addText("Sieci bez geometrii rozmywają lub dublują wzór; model z geometrią go prostuje", { placeholder: "title" });
const cols8 = [["rsA", "Wejście A", "22,8 dB"], ["ae", "Autoenkoder", "17,3 dB"], ["unet", "Zwykły U-Net", "28,5 dB"],
  ["corr", "Korelacja A↔B", "25,0 dB"], ["glowny", "Model główny", "30,9 dB"], ["gs", "Wzorzec GS", "—"]];
const TW = 1.42, TG = (W - 6 * TW) / 5;
cols8.forEach(([k, name, psnr], i) => {
  const x = M + i * (TW + TG);
  const main = k === "glowny";
  if (main) s.addShape(pres.shapes.RECTANGLE, { x: x - 0.05, y: 1.27, w: TW + 0.1, h: 3.48, fill: { type: "none" }, line: { color: HEX.orange, width: 2 }, objectName: "Ramka modelu głównego" });
  tb(s, name, { x, y: 1.3, w: TW, h: 0.3, fontSize: 13, bold: true, color: main ? C.accent2 : C.text2, align: "center" });
  img(s, `kolo_${k}.jpg`, x, 1.62, TW, 1.316, `${name}: cały obraz`);
  img(s, `kolo_zoom_${k}.jpg`, x, 3.0, TW, 1.338, `${name}: powiększenie`);
  tb(s, psnr, { x, y: 4.38, w: TW, h: 0.32, fontSize: 16, bold: main, color: main ? C.accent2 : C.text1, align: "center" });
});
cite(s, "Syntetyczne koło w kratkę, ruch 2 px/ms, odczyt 20 ms. Dolny rząd: powiększenie ×6 obszaru z najsilniejszym RS. Pod obrazami PSNR tej próbki.");
s.addNotes("Tu widać, dlaczego. Koło w kratkę jedzie w prawo. Na wejściu kratka jest pochylona. Autoenkoder wszystko rozmywa, bo przepuszcza obraz przez małe wąskie gardło. Zwykły U-Net daje ostry obraz, ale prostuje koło tylko częściowo i krzywi tło. Sieć z korelacją dubluje wzór. Model główny prostuje kratkę i jest najbliżej wzorca.");

// ================= 9. Ablacja: różnica chwil odczytu =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Wyniki" });
s.addText("Model z geometrią zyskuje najwięcej tam, gdzie kamery czytają piksel w różnych chwilach", { placeholder: "title" });
const cats9 = ["1", "3", "5", "7,5", "10,5", "14", "18", "25,5"];
s.addChart(pres.charts.LINE, [
  { name: "Zwykły U-Net, tylko kamera A", labels: cats9, values: [0.31, 0.30, 0.31, 0.31, 0.31, 0.30, 0.33, 0.29] },
  { name: "Zwykły U-Net, kamery A + B", labels: cats9, values: [5.15, 5.61, 5.66, 4.85, 4.59, 4.02, 3.93, 3.67] },
  { name: "Model główny", labels: cats9, values: [6.82, 8.22, 11.48, 13.56, 13.79, 11.69, 11.82, 11.53] },
], {
  x: M, y: 1.25, w: 5.9, h: 3.5, objectName: "Wykres zysku od różnicy chwil odczytu",
  chartColors: [HEX.gray, "5B9BD5", HEX.orange], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  valAxisMinVal: 0, valAxisMaxVal: 15, valAxisMajorUnit: 5,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.ink, catAxisLabelFontSize: 14, valAxisLabelFontSize: 14,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  showCatAxisTitle: true, catAxisTitle: "|tB − tA| [ms]", catAxisTitleFontSize: 14, catAxisTitleColor: HEX.ink, catAxisTitleFontFace: "+mn-lt",
  showValAxisTitle: true, valAxisTitle: "zysk względem wejścia [dB]", valAxisTitleFontSize: 14, valAxisTitleColor: HEX.ink, valAxisTitleFontFace: "+mn-lt",
  showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.ink, legendFontFace: "+mn-lt",
});
tb(s, bullets([
  [{ text: "Bez kamery B: ", options: { bold: true } }, { text: "+0,3 dB; z jednego obrazu ruchu nie da się zmierzyć" }],
  [{ text: "Zwykły U-Net z B: ", options: { bold: true } }, { text: "+4–5 dB, maleje z Δt; B to dla niego tylko drugi widok" }],
  [{ text: "Model główny: ", options: { bold: true, color: C.accent2 } }, { text: "od +6,8 dB przy Δt ≈ 1 ms do +13,8 dB przy 7–11 ms; mierzy prędkość" }],
]), { x: 6.6, y: 1.35, w: 2.9, h: 3.4, fontSize: 16 });
cite(s, "PSNR na pikselach z |tA| ≥ 5 ms (inna miara niż na poprzednim wykresie). tA, tB: chwile odczytu danego piksela w kamerach A i B.");
s.addNotes("Skąd wiemy, że model korzysta z geometrii, a nie po prostu z drugiego obrazu? Rozbiliśmy wynik według tego, jak bardzo różnią się chwile odczytu danego piksela w obu kamerach. Bez kamery B zysku praktycznie nie ma. Zwykły U-Net z kamerą B zyskuje 4 do 5 dB, a przy większej różnicy czasów nawet trochę mniej, czyli traktuje B jako drugi, inaczej zniekształcony widok, a nie pomiar ruchu. Model główny zyskuje najmniej tam, gdzie obie kamery czytają piksel prawie jednocześnie, bo wtedy prędkości nie da się zmierzyć, a najwięcej, prawie 14 dB, przy różnicy 7–11 ms. Tak właśnie przewiduje zasada prostopadłego odczytu.");

// ================= 11a. Zbiór warstwowy (F. Mach) =================
pres.addSection({ title: "Zbiór warstwowy i dane rzeczywiste" });
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Zbiór warstwowy i dane rzeczywiste" });
s.addText("Zbiór warstwowy dodaje głębię i paralaksę; pomaga na podobnych danych, ale nie na X4K", { placeholder: "title" });
img(s, "warstwowy_przyklad.jpg", M, 1.3, 5.4, 2.7, "Przykłady ze zbioru warstwowego");
tb(s, "Kolumny: RS A, RS B (tak jak zapisuje kamera), RS B obrócony, wzorzec GS", { x: M, y: 4.05, w: 5.4, h: 0.3, fontSize: 12, color: C.accent3 });
tb(s, bullets([
  "Tło: zdjęcie (DIV2K), na nim obiekty wycięte ze zdjęć (COCO)",
  "Każdy obiekt na innej głębokości, z własnym ruchem i obrotem",
  "Silny RS: wejście 16,1 dB (w X4K: 26,4 dB)",
]), { x: 6.15, y: 1.3, w: 3.35, h: 2.0, fontSize: 15 });
box(s, 6.15, 3.35, 3.35, 1.35, HEX.tint, null, "Wynik zbioru warstwowego");
tb(s, [
  { text: "Model główny uczony też na warstwowym", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "X4K: 35,37 → 35,14 dB", options: { breakLine: true } },
  { text: "warstwowy: 23,87 → 24,72 dB" },
], { x: 6.3, y: 3.4, w: 3.1, h: 1.25, fontSize: 14, valign: "middle" });
cite(s, "5387 próbek uczących, 613 walidacyjnych. PSNR całego obrazu; w obu wariantach ta sama liczba kroków uczenia. Generator: src/synth_layers.py.");
s.addNotes("[Filip] Teraz moja część. Wszystkie dotychczasowe wyniki są na zbiorze X4K, w którym brakuje głębi: scena przesuwa się jak jedna płaszczyzna. Dlatego zrobiłem drugi, w pełni syntetyczny zbiór: tło ze zdjęcia i wycięte obiekty, każdy na innej głębokości, z własnym ruchem i obrotem. To daje paralaksę i zasłanianie, a zniekształcenia są dużo silniejsze niż w X4K. Model główny uczony dodatkowo na tym zbiorze radzi sobie na nim lepiej, o 0,85 dB, ale na X4K wynik się nie poprawia. Zbiór nie dał więc tego, na co liczyliśmy, czyli lepszego uogólnienia na prawdziwe wideo.");

// ================= 11b. Stanowisko i synchronizacja (F. Mach) =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Zbiór warstwowy i dane rzeczywiste" });
s.addText("Stanowisko: dwa telefony 120 kl./s ułożone prostopadle, zsynchronizowane migającą diodą", { placeholder: "title" });
tb(s, "Kamera USB", { x: M, y: 1.3, w: 1.55, h: 0.3, fontSize: 13, bold: true, color: C.text2, align: "center" });
tb(s, "Telefon", { x: M + 1.7, y: 1.3, w: 1.43, h: 0.3, fontSize: 13, bold: true, color: C.text2, align: "center" });
img(s, "usb_rozmycie.jpg", M, 1.62, 1.55, 1.74, "Klatka z kamery USB w ruchu");
img(s, "telefon_ostrosc.jpg", M + 1.7, 1.62, 1.43, 1.74, "Klatka z telefonu w ruchu");
tb(s, bullets([
  "USB: ok. 7 kl./s powyżej 600×400, rozmycie, rozłączanie",
  "Telefony: 120 kl./s, ręczna migawka, ISO i WB, bez korekcji obiektywu",
]), { x: M, y: 3.5, w: 3.3, h: 1.25, fontSize: 14 });
tb(s, "Te same chwile w obu telefonach (stoper 00:10.34)", { x: 4.1, y: 1.3, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: C.text2 });
img(s, "sync_klatki.jpg", 4.1, 1.62, 5.4, 1.82, "Odpowiadające sobie klatki z dwóch telefonów");
tb(s, bullets([
  "Arduino z diodą migającą co 250 ms i stoper na telefonie",
  "Przesunięcie nagrań: 285 klatek, stałe przez ok. 10 s (brak dryfu)",
  "Dokładność: ±1 klatka (8,33 ms), bo telefony nie startują razem",
]), { x: 4.1, y: 3.6, w: 5.4, h: 1.15, fontSize: 14 });
s.addNotes("[Filip] Żeby sprawdzić metodę na prawdziwych danych, zbudowałem stanowisko. Najpierw próbowałem z kamerami USB, ale powyżej 600 na 400 pikseli spadały do około 7 klatek na sekundę, mocno rozmywały obraz i się rozłączały: po lewej ta sama scena w ruchu z kamery USB i z telefonu. Przeszedłem na dwa iPhone'y z tą samą kamerą, nagrywające 120 klatek na sekundę w aplikacji Blackmagic Camera, gdzie ręcznie ustawiam migawkę, ISO i balans bieli i wyłączam korekcję obiektywu. Telefony leżą prostopadle, kamerami jak najbliżej siebie. Do synchronizacji użyłem Arduino z migającą diodą i stopera; próba z monitorem odpadła, bo ekran odświeża się nierówno. Przesunięcie między nagraniami to 285 klatek i nie zmienia się w czasie. Dokładność to jedna klatka, czyli 8 ms, bo telefony nie zaczynają nagrywać w tym samym ułamku sekundy.");

// ================= 11c. Pomiar czasu odczytu (F. Mach) =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Zbiór warstwowy i dane rzeczywiste" });
s.addText("Zmierzony diodą 1000 Hz czas odczytu telefonu to ok. 5,5 ms; model uczono na 10–30 ms", { placeholder: "title" });
img(s, "pasy_dioda.jpg", M, 1.3, 4.4, 2.22, "Pasy na klatce z kamery skierowanej na migającą diodę");
tb(s, "Dioda miga co 1 ms, a każdy wiersz zapisuje jej stan w innej chwili. Para pasów to 1 ms, więc liczba par na wysokości klatki to czas odczytu.",
  { x: M, y: 3.62, w: 4.4, h: 1.0, fontSize: 14 });
[["5,49 ms", "obiektyw szerokokątny"], ["5,49 ms", "teleobiektyw"], ["5,41 ms", "obiektyw główny"]].forEach(([n, l], i) => {
  const y = 1.3 + i * 0.66;
  tb(s, n, { x: 5.3, y, w: 1.9, h: 0.6, fontSize: 30, bold: true, color: C.text2, valign: "middle" });
  tb(s, l, { x: 7.25, y, w: 2.25, h: 0.6, fontSize: 15, color: C.text1, valign: "middle" });
});
box(s, 5.3, 3.4, 4.2, 1.2, "FBE5D3", null, "Wniosek z pomiaru");
tb(s, "Odczyt telefonu jest 2–5× krótszy niż w danych uczących: takich wartości model nie widział", { x: 5.45, y: 3.4, w: 3.9, h: 1.2, fontSize: 15, bold: true, valign: "middle" });
cite(s, "ESP32 (PWM 1000 Hz), migawka 1/4000–1/8000 s, 1920×1080, 120 kl./s; analiza skryptem gyroflow/rollingshutter.");
s.addNotes("[Filip] Do modelu trzeba podać czas odczytu matrycy, więc go zmierzyłem. Dioda na płytce ESP32 miga tysiąc razy na sekundę, a telefon nagrywa ją z bardzo krótką migawką. Każdy wiersz zapisuje stan diody w innej chwili, więc na klatce powstają pasy; jedna para jasny i ciemny to jedna milisekunda. Liczba par na wysokości klatki to czas odczytu, a skrypt z projektu gyroflow liczy to dokładnie, dopasowując sinusoidę. Dla wszystkich trzech obiektywów wyszło około 5,5 ms. To ważne, bo model był uczony na odczytach od 10 do 30 ms, więc prawdziwy telefon jest poza zakresem, który widział.");

// ================= 11d. Test na danych rzeczywistych (F. Mach) =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Zbiór warstwowy i dane rzeczywiste" });
s.addText("Na nagraniach z telefonów model nie poprawił obrazu", { placeholder: "title" });
img(s, "wiatrak_rs.jpg", M, 1.3, 2.84, 3.0, "Wiatrak nagrany telefonem: wygięte śmigło");
tb(s, "Wejście: śmigło wygięte przez RS", { x: M, y: 4.35, w: 2.84, h: 0.3, fontSize: 12, color: C.accent3 });
tb(s, "Dlaczego nie zadziałało", { x: 3.65, y: 1.3, w: 5.85, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
const why = [
  "Odczyt 5,5 ms: poza zakresem uczenia (10–30 ms)",
  "Synchronizacja co do klatki (±4 ms), a uczono na ±2 ms",
  "Bardzo szybki ruch obrotowy; model zakłada ruch jednostajny",
  "Brak wzorca GS i kalibracji kamer: ocena tylko na oko",
];
why.forEach((t, i) => {
  const y = 1.8 + i * 0.62;
  s.addShape(pres.shapes.OVAL, { x: 3.65, y: y + 0.07, w: 0.4, h: 0.4, fill: { color: HEX.gray }, line: { type: "none" } });
  tb(s, String(i + 1), { x: 3.65, y: y + 0.07, w: 0.4, h: 0.4, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
  tb(s, t, { x: 4.2, y, w: 5.3, h: 0.54, fontSize: 15, valign: "middle" });
});
box(s, 3.65, 4.3, 5.85, 0.75, HEX.tint, HEX.blue, "Co dalej");
tb(s, [
  { text: "Co dalej: ", options: { bold: true, color: C.text2 } },
  { text: "uczenie z odczytem ok. 5 ms, wspólny wyzwalacz kamer, nagrania wolniejszego ruchu postępowego" },
], { x: 3.8, y: 4.3, w: 5.6, h: 0.75, fontSize: 14, valign: "middle" });
s.addNotes("[Filip] Na koniec test na prawdziwych nagraniach: wiatrak z kartonowym śmigłem, nagrany oboma telefonami. Po lewej widać, że efekt rolling shutter jest prawdziwy: śmigło jest wygięte. Model nie poprawił tego obrazu, a przy niektórych ustawieniach wprowadzał artefakty. Widzimy cztery powody. Czas odczytu telefonu jest dużo krótszy niż w danych uczących. Synchronizacja jest dokładna tylko do jednej klatki, czyli do około 4 ms w każdą stronę, a model uczono na przesunięciach do 2 ms. Śmigło kręci się bardzo szybko, a model zakłada ruch jednostajny i takiego obrotu nie widział. I nie mamy wzorca bez rolling shutter, więc oceniamy tylko na oko. Co dalej: douczyć model na krótkim odczycie, zsynchronizować kamery sprzętowo i nagrać wolniejszy ruch postępowy.");

// ================= 12. Wnioski =================
pres.addSection({ title: "Podsumowanie" });
s = pres.addSlide({ masterName: "WNIOSKI", sectionTitle: "Podsumowanie" });
s.addText("Wnioski", { placeholder: "title" });
const concl = [
  ["Druga, prostopadła kamera daje pomiar ruchu: ", "bez niej sieć zyskuje tylko +0,16 dB."],
  ["Jawna geometria daje większość zysku: ", "nawet klasyczny przepływ z geometrią, bez uczenia, bije każdą sieć bez geometrii."],
  ["Model główny (RAFT + geometria + U-Net): ", "26,4 → 35,4 dB (+9,0 dB), lepszy od wejścia w 313 z 321 próbek."],
  ["Dane rzeczywiste: ", "stanowisko, synchronizacja i pomiar odczytu działają; model trzeba douczyć na krótszym odczycie (ok. 5 ms) i dokładniej zsynchronizować kamery."],
];
tb(s, concl.map(([b, t], i) => [
  { text: `${i + 1}. ${b}`, options: { bold: true, color: C.background1, paraSpaceAfter: 14 } },
  { text: t, options: { color: "C9D3DF", breakLine: i < concl.length - 1 } },
]).flat(), { x: M, y: 1.0, w: W, h: 3.6, fontSize: 19 });
tb(s, "Pytania i uwagi mile widziane · Igor Kosakowski, Filip Mach · AGH", { x: M, y: 4.75, w: W, h: 0.35, fontSize: 14, color: "C9D3DF" });
s.addNotes("[Igor] Podsumowując cztery rzeczy. Po pierwsze, druga kamera obrócona o 90 stopni jest konieczna, bo daje pomiar ruchu. Po drugie, kluczowa jest jawna geometria odczytu, a nie wielkość sieci. Po trzecie, nasz model poprawia obraz o 9 dB. [Filip] Po czwarte, stanowisko z dwoma telefonami działa, ale żeby model działał na prawdziwych nagraniach, trzeba go douczyć na krótszym czasie odczytu i dokładniej zsynchronizować kamery. Dziękuję, chętnie odpowiem na pytania. [Ten slajd zostaje na ekranie w czasie pytań.]");

// ================= 13. Bibliografia =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Podsumowanie" });
s.addText("Bibliografia", { placeholder: "title" });
const refs = [
  "Albl C., Kukelova Z., Larsson V., Polic M., Pajdla T., Schindler K. From Two Rolling Shutters to One Global Shutter. CVPR 2020.",
  "Kroeger T., Timofte R., Dai D., Van Gool L. Fast Optical Flow using Dense Inverse Search. ECCV 2016.",
  "Liu P., Cui Z., Larsson V., Pollefeys M. Deep Shutter Unrolling Network. CVPR 2020.",
  "Rengarajan V., Balaji Y., Rajagopalan A. N. Unrolling the Shutter: CNN to Correct Motion Distortions. CVPR 2017.",
  "Ronneberger O., Fischer P., Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.",
  "Sim H., Oh J., Kim M. XVFI: eXtreme Video Frame Interpolation (zbiór X4K1000FPS). ICCV 2021.",
  "Teed Z., Deng J. RAFT: Recurrent All-Pairs Field Transforms for Optical Flow. ECCV 2020.",
  "Zhuang B., Tran Q.-H., Ji P., Cheong L.-F., Chandraker M. Learning Structure-And-Motion-Aware Rolling Shutter Correction. CVPR 2019.",
];
tb(s, refs.map((r, i) => ({ text: r, options: { breakLine: i < refs.length - 1, paraSpaceAfter: 6 } })),
  { x: M, y: 1.0, w: W, h: 3.9, fontSize: 13 });
s.addNotes("Slajd tylko do wglądu, nie omawiam go.");

// ================= Dodatek A: pełna tabela =================
pres.addSection({ title: "Dodatek" });
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Dodatek" });
s.addText("Dodatek A. Wszystkie metody oceniono tą samą miarą na tych samych 321 próbkach", { placeholder: "title" });
const hdr = ["Metoda", "PSNR [dB]", "SSIM", "Różnica vs model główny [dB]"];
const rows = [
  ["Bez korekcji (obraz A)", "26,35", "0,797", "−9,02"],
  ["Sam obraz B", "19,50", "0,575", "−15,87"],
  ["Średnia A i B", "23,47", "0,740", "−11,90"],
  ["Autoenkoder bez skrótów, 60 ep.", "23,27", "0,681", "−12,09"],
  ["Zwykły U-Net, 200 ep.", "30,94", "0,895", "−4,42"],
  ["Enkoder + korelacja, 80 ep.", "31,06", "0,887", "−4,31"],
  ["Farnebäck + geometria (bez uczenia)", "31,84", "0,910", "−3,53"],
  ["DIS + geometria (bez uczenia)", "33,44", "0,935", "−1,93"],
  ["RAFT gotowy + geometria v2", "32,81", "0,936", "−2,56"],
  ["RAFT dostrojony + geometria v2", "33,89", "0,940", "−1,48"],
  ["Model główny: RAFT + geometria + U-Net", "35,37", "0,954", "—"],
];
const hcell = (t, i) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, align: i === 0 ? "left" : "right" } });
const tableRows = [hdr.map(hcell)].concat(rows.map((r, ri) => r.map((t, i) => ({ text: t, options: {
  align: i === 0 ? "left" : "right", bold: ri === rows.length - 1,
  color: ri === rows.length - 1 ? HEX.orange : HEX.ink,
  fill: { color: ri % 2 ? "F6F8FB" : HEX.white } } }))));
s.addTable(tableRows, { x: M, y: 1.25, w: W, colW: [4.4, 1.4, 1.2, 2.0], fontSize: 12, rowH: 0.29,
  border: { type: "solid", pt: 0.5, color: "D5DCE4" }, margin: [0, 0.08, 0, 0.08], valign: "middle", objectName: "Tabela główna" });
cite(s, "PSNR / SSIM całego obrazu, średnia po próbkach. Różnice sparowane (te same próbki); wszystkie CI95 po scenach z dala od zera.");
s.addNotes("Slajd zapasowy na pytania o dokładne liczby i baseline'y.");

// ================= Dodatek B (dawny slajd 10). Scena plenerowa: rola U-Netu =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Dodatek" });
s.addText("Dodatek B. Na scenie plenerowej U-Net usuwa szew, który zostawia sama geometria", { placeholder: "title" });
const cols10 = [["torba2_rsA.jpg", "Wejście A", "14,9 dB"], ["torba2_geom.jpg", "RAFT + geometria", "26,2 dB"],
  ["torba2_glowny.jpg", "+ U-Net (model główny)", "30,7 dB"], ["torba2_gs.jpg", "Wzorzec GS", "—"]];
const PW = 2.1, PG = (W - 4 * PW) / 3;
cols10.forEach(([f, name, psnr], i) => {
  const x = M + i * (PW + PG);
  const main = i === 2;
  tb(s, name, { x, y: 1.28, w: PW, h: 0.32, fontSize: 15, bold: true, color: main ? C.accent2 : C.text2, align: "center" });
  img(s, f, x, 1.65, PW, 1.947, name);
  tb(s, psnr, { x, y: 3.64, w: PW, h: 0.32, fontSize: 16, bold: main, color: main ? C.accent2 : C.text1, align: "center" });
});
box(s, M, 4.05, W, 0.7, "FBE5D3", null, "Wynik U-Netu");
tb(s, [
  { text: "U-Net dodaje średnio +1,45 dB ", options: { bold: true } },
  { text: "[CI95: 1,28; 1,65] i poprawia 303 z 321 próbek walidacyjnych" },
], { x: M + 0.2, y: 4.05, w: W - 0.4, h: 0.7, fontSize: 16, valign: "middle" });
cite(s, "Próbka val/00273_02 (rs_video_x4k), PSNR całego obrazu. Żółta ramka: obszar powiększenia z planszy.");
s.addNotes("Po co U-Net na końcu? Sama geometria prostuje obraz, ale tam, gdzie łączy piksele z kamery A i B, zostaje szew, a krawędzie ruchomych obiektów bywają poszarpane. Mały U-Net to poprawia: średnio o 1,45 dB, i pomaga w 303 z 321 próbek. To niewielka sieć, 2,7 mln wag.");

// ================= Dodatek C (dawny slajd 11 bez planu). Ograniczenia =================
s = pres.addSlide({ masterName: "TRESC", sectionTitle: "Dodatek" });
s.addText("Dodatek C. Ograniczenia wyników na danych syntetycznych", { placeholder: "title" });
box(s, M, 1.35, W, 3.0, HEX.tint, null, "Ograniczenia");
tb(s, bullets([
  "Dane syntetyczne X4K: brak paralaksy i rozmycia ruchu",
  "Obrazy 256×256 px",
  "Zakładamy ruch jednostajny w czasie odczytu",
  "Walidacja: tylko 13 scen (różnice między metodami i tak wyraźne)",
]), { x: M + 0.3, y: 1.6, w: W - 0.6, h: 2.6, fontSize: 18 });
s.addNotes("Slajd zapasowy na pytania o ograniczenia.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("zapisano", OUT);
})();
