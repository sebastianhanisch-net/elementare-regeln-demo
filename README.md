# Alle 256 Regeln: wer breitet eine Störung aus? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-elementare-regeln-demo.streamlit.app/)**

Zweites Stück der Zellularautomaten-Reihe in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vehikel sind die **256 elementaren Zellularautomaten** (eine Dimension, zwei Zustände, Nachbarschaft links, Mitte, rechts) auf einem Ring; die Aufgabe ist eine **Messung**: eine Zelle kippen, den Unterschied zum ungestörten Lauf verfolgen (Schadenausbreitung, englisch *damage spreading*) und fragen, welche Regeln diesen Unterschied ausbreiten, wie weit und wie. Das Messprinzip „zwei Läufe, ein Anfangsunterschied“ ist das diskrete Gegenstück zum Zweibahn-Verfahren für stetige Abbildungen in der [lyapunov-chaos-demo](https://sebastianhanisch-lyapunov-chaos-demo.streamlit.app/); ein Lyapunov-Exponent wird hier **nicht** berechnet. Fluss und Fundamentaldiagramm von Regel 184 gehören in die Demo `nagel-schreckenberg-demo` derselben Reihe.

Das Repository gehört zu `github.com/sebastianhanisch-net/elementare-regeln-demo`, die App-Adresse ist `sebastianhanisch-elementare-regeln-demo`.

## Warum dieses Problem

Wolframs vier Klassen sind informell; „Klasse IV“ (wechselwirkende Strukturen) klingt wie eine Messgröße, ist aber keine. Die Demo prüft, was sich **messen** lässt: die Breite des Schadens trennt die 256 Regeln bei Anfangsdichte 0,5 zu den gemessenen Zeiten t = 60, 120 und 240 in zwei Gruppen (216 : 40; bei Anfangsdichte 0,2 oder kurzer Zeit ist die Teilung unschärfer oder eine andere), die Messregel für „Klasse IV“ liefert dagegen nur einen Restbehälter, und für 28 Regeln folgt die Kante des Schadens aus der Regeltabelle allein. Die Kernfrage: **breitet diese Regel die Störung aus, und wie?**

## Befunde und Korrekturen gegenüber dem Plan

Alle Zahlen des Plans sind mit SplitMix64 neu gemessen (die Vormessungen nutzten andere Zufallsgeneratoren). Sie decken sich bis auf einen Punkt; alles Weitere ist in der Tabelle unten mit seinem Test belegt.

* **Regel 184 bei Anfangsdichte 0,2:** der Plan nennt einen mittleren Hamming-Abstand von 1,8 ± 0,1. Das gilt für Messung B (L 500, t = 120: 1,78 ± 0,12). Messung D (L 1000, t = 240) gibt **1,54 ± 0,11**. Die App und diese README nennen beide Werte mit ihrer Messung (`test_regel_184_hamming_und_breite`).
* **Experiment 6 (Regel 184 auf dem Ring) entfällt:** Fluss und Ringzählung stehen in der Demo `nagel-schreckenberg-demo`; hier erscheint Regel 184 nur als Schaden (Presets, Tabelle der Grenzen).
* **Rechenzeit:** die im Plan angesetzte Grenze für die Live-Rechnung einer Regel (2·10⁷ Zellschritte) ist nicht nötig; die Regler laufen bis zum Maximum (L 600, T 299, 300 Läufe). Wanduhrzeiten sind Messungen des Entwicklungsrechners, kein Test hängt daran.

## Modell

Eine Regel ist eine Tabelle mit 8 Einträgen; die Wolfram-Nummer ist die Zahl, deren Bit `4·l + 2·c + r` der neue Zustand zur Nachbarschaft (l, c, r) ist. Die Zellen liegen auf einem **Ring** der Länge L und werden **synchron** aktualisiert. Beide Läufe starten mit derselben Zufallskonfiguration (jede Zelle ist mit Wahrscheinlichkeit p im Zustand 1), im zweiten ist die Mittelzelle gekippt. **Schaden** zum Schritt t: die Zellen, in denen die Läufe verschieden sind.

* **Maße** (Zähleinheit Schritt t, Zelle, Lauf): Überlebensrate (Anteil der Läufe mit mindestens einem Unterschied), mittlerer Hamming-Abstand, **Breite** (linker bis rechter Unterschied plus 1; **Median über alle Läufe**, Läufe ohne Unterschied zählen 0; Gegenstück „nur Läufe mit Schaden“ als Schalter), **Reichweite** (größter Abstand eines Unterschieds von der Mitte, Median über alle Läufe), mittlere Lage der Kanten (Läufe mit Unterschied).
* **Zweiteilung:** Breite ÷ t < 0,3 gegen ≥ 0,3, „nach Breite“, mit Anfangsdichte, Ringlänge und Zeit.
* **Messregel v1** (Klassen der Messregel, **nicht** Wolframs Klassen): I, wenn die ungestörte Konfiguration in mindestens der Hälfte der Läufe homogen ist; sonst II bei Breite ÷ t < 0,1; sonst III bei Überlebensrate ≥ s und Breite ÷ t ≥ b; sonst IV. Standardschwellen s = 0,9 und b = 0,5; das Raster der Schwellen hat 6 mal 4 Zellen.
* **Permutativ:** eine Regel ist linkspermutativ, wenn das Kippen des linken Nachbarn die Ausgabe immer kippt; dann liegt die rechte Kante des Schadens in jedem Lauf mit Unterschied bei genau t (Induktion). Rechtspermutativ entsprechend. Aufgezählt, nicht gemessen.
* **Ein-Schritt-Empfindlichkeit** s1: Summe über die drei Eingänge der Wahrscheinlichkeit, dass das Kippen des Eingangs die Ausgabe kippt (exakt als Bruch); **exakter mittlerer Schaden** für t = 1 bis 4 aus der Aufzählung aller 4t + 1 Startzellen.
* Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

* **Zufall:** SplitMix64 (Vorlage `ear_rng.py`, Kopie der Vorlage des Website-Repos, Kopier-Test), in Zählerform vektorisiert (`ear_core.uniform_stream`), bitgleich zur sequenziellen Klasse; dieselben Zufalls-Seeds geben auf jeder Plattform dieselben Konfigurationen. Je Regel dieselben Konfigurationen.
* **Eingefrorene Messreihen** (`data/`, Erzeuger `tools/ear_make_tables.py`, `--check` rechnet nach): A (L 500, T 120, 300 Läufe, p 0,5), B (wie A, p 0,2), C (L 1000, T 240, 200 Läufe, p 0,5), D (wie C, p 0,2), je alle 256 Regeln; Wiederholungen mit anderen Zufalls-Seeds (A2, A3, fünf in Live-Größe L1 bis L5); exakte Aufzählung für p = 0,5 und 0,2.
* **Live:** Experiment 1 und 4 rechnen eine Regel (bis 600 Zellen, 299 Schritte, 300 Läufe), Experiment 2 auf Knopfdruck alle 256 Regeln mit eigenen Werten (Voreinstellung = Wiederholung L1). Alles Größere ist eingefroren.
* **Vorab festgelegt** (Docstring von `tools/ear_make_tables.py`): Zählung, Schwellen und Zufalls-Seeds standen vor dem ersten Lauf fest; die Schwellen stammen aus den Vormessungen des Plans.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `data/messungen.json` und werden in `tests/test_claims.py` unabhängig nachgerechnet; jede Zeile nennt ihren Test. Messung A: L 500, T 120, 300 Läufe, p 0,5; B: p 0,2; C: L 1000, T 240, 200 Läufe; D: C mit p 0,2.

| Frage | Befund | Test |
|---|---|---|
| Wie viele Regeln haben schmalen Schaden (Breite ÷ t < 0,3)? | **216 : 40** (schmal : breit) bei p = 0,5 in A (t = 120 und 60), C (t = 240, 120, 60), den Wiederholungen A2 und A3 (t = 120 und 60) und den fünf Wiederholungen in Live-Größe (L 300, 60 Läufe, t = 60). Bei t = 30 (A) erst 210 : 46. | `test_zweiteilung_nach_breite_in_allen_messreihen` |
| Wie groß ist die Lücke? | A, t = 120: größter schmaler Wert 0,092 (11 Zellen, Regel 91), kleinster breiter 0,629 (Regel 193); t = 60: 0,183 und 0,750. C, t = 240: 0,046 (11 Zellen) und 0,5375. Bei p = 0,2: B 0,283 bis 0,633, D 0,100 bis 0,310. | `test_luecke_zwischen_den_gruppen` |
| Ist es immer dieselbe Menge? | Ja bei p = 0,5: A, A2, A3, C, L1 bis L5 haben dieselbe Menge der 40 breiten Regeln. Bei p = 0,2 **nein**: in B fehlen 106, 120 und 183 (219 : 37 bei t = 120), in D fehlt gegenüber C nur 183 (217 : 39 bei t = 240; 106 und 120 liegen dort mit 0,310 und 0,344 über der Schwelle, bei t = 120 mit 0,208 und 0,196 darunter). | `test_menge_der_40_ist_ueber_zufalls_seeds_und_zeiten_gleich`, `test_dichte_0_2_andere_zweiteilung` |
| Wie breit ist der schmale Schaden höchstens? | Größte Median-Breite der schmalen Regeln bei p = 0,5 und t = 60, 120 oder 240: 11 Zellen (A, A2, C), 12 (A3), 12 bis 15,5 (Live-Größe, t = 60). | `test_kante_der_schmalen_gruppe_in_zellen` |
| Ändert sich das, wenn nur Läufe mit Schaden zählen? | Bei t = 120 und 240 nicht (216 : 40, A und C); bei kurzer Zeit schon: t = 60 gibt 212 : 44 (A, A2, A3), 213 : 43 (C), 207 bis 212 : 44 bis 49 (Live-Größe), t = 30 in A 198 : 58; B bei t = 120: 218 : 38. | `test_nur_laeufe_mit_schaden_zaehlung` |
| Wie viele Regeln sind permutativ? | 16 linkspermutativ, 16 rechtspermutativ, 4 beides (90, 105, 150, 165), zusammen **28**; Reichweite = T in allen vier Messreihen für jede dieser Regeln, in der der Schaden überlebt. 20 der 28 sind breit (A), 8 schmal: 15, 85, 154, 166, 170, 180, 210, 240; bei B kommen 106 und 120 hinzu. | `test_permutative_regeln_bewiesen_und_gemessen` |
| Täuscht die Breite? | Reichweite ÷ t ≥ 0,5 bei t = T: A 131 Regeln (davon 95 mit Breite ÷ t < 0,3), B 137 (104), C 133 (97). Umgekehrt breit bei Reichweite ÷ t < 0,5: 110, 124, 137, 193 (A, B, C). | `test_breite_gegen_reichweite` |
| Regel 110, 30, 54, 90 | 110 (A, t = 120): Überlebensrate 0,98, Breite ÷ t 0,67 (bei t = 60: 0,80), Reichweite ÷ t 0,43, Kantengeschwindigkeit (Zellen je Schritt, von t/2 bis t) links 0,34, rechts 0,20; C (t = 240): 0,55, links 0,29, rechts 0,15; die Breite wächst etwa wie t hoch 0,76 (A, t = 30 bis 120) und 0,75 (C, t = 60 bis 240). 30: rechte Kante in jedem Lauf bei genau t, linke 0,24 · t links der gekippten Zelle (A, t = 120: mittlere Kantenlage ÷ t, nicht die Geschwindigkeit von t/2 bis t wie bei 110 und 54). 90: Hamming-Abstand 16 bei t = 120 in allen Läufen. 54 (A): Breite ÷ t 0,85, Kantengeschwindigkeit 0,41 und 0,40. | `test_einzelregeln_110_30_90_54`, `test_regel_110_wachstum` |
| Regel 184 | p = 0,5: Median-Breite 1 Zelle (A), 3 (C); Hamming-Abstand 5,0 ± 0,4 bei t = 16, 14,3 ± 2,3 bei t = 120 (A), 4,9 ± 0,5 und 18,2 ± 3,8 (C, t = 240): **beschränkt oder langsam wachsend, nicht entschieden**. p = 0,2: 1,78 ± 0,12 (B) und 1,54 ± 0,11 (D); der Hamming-Abstand hat in 241 von 300 Läufen (B, t = 120, 80,3 %) und in 166 von 200 (D, t = 240, 83 %) den Wert 1, in B sonst 3 bis 17 (Nachrechnung der unabhängigen Prüfung, kein Test der Demo); der Schaden wandert mit Geschwindigkeit 1 (Kantengeschwindigkeit links −1,00, rechts +1,00; positiv heißt nach außen). | `test_regel_184_hamming_und_breite` |
| Wie viele Regeln heißen „Klasse IV“? | Standardschwellen, A, t = 120: **5** (18, 126, 129, 161, 183), **keine** der vier Regeln der Standardzählung (41, 54, 106, 110). Im Raster aus Überlebens- und Breiteschwelle: 0 bis 22 Regeln (t = 60: 17 bis 37). Regel 110 ist in 10 der 24 Rasterzellen III und in 14 IV (t = 60: 15 und 9); Regel 54 ist in 9 Zellen IV, Regel 41 in 4, Regel 106 in 0. | `test_klasse_iv_ist_ein_restbehaelter` |
| Gilt eine Klasse für die Regel allein? | Nein, nur für (Regel, Anfangsdichte): bei Standardschwellen ist die IV-Menge in B (p = 0,2, t = 120) {62, 73, 106, 109, 120, 122, 151}, ohne Überschneidung mit der in A; Regel 106 ist dort in allen 24 Rasterzellen IV. | `test_klasse_gilt_fuer_regel_und_anfangsdichte` |
| Sagt s1 das Verhalten voraus? | Mittel von s1 über die 256 Regeln: **3/2** (p = 1/2). Regeln mit s1 ≤ 5/4: 96, **keine** davon breit (A, t = 120); mit s1 ≥ 3/2: 160, davon 40 breit; 168 der 216 schmalen Regeln haben s1 > 1. Regel 184 hat s1 = 3/2 und schmalen Schaden. s1 schließt Regeln aus, sagt die übrigen nicht voraus. | `test_s1_kreuztabelle` |
| Stimmt die Messung mit der exakten Aufzählung? | A: 948 Vergleiche (Regel × Schritt, t = 1 bis 4), 40 mit \|z\| > 3 (größter Wert 4,38, Standardabweichung der z 1,41); B: 946 Vergleiche, keiner. Mit je zehn weiteren Zufalls-Seeds: p = 0,5 0 bis 9 Vergleiche mit \|z\| > 3 und Standardabweichung 0,72 bis 1,21; p = 0,2 0 bis 6 und 0,64 bis 1,28. Alle Regeln sehen dieselben Startkonfigurationen, die Vergleiche sind nicht unabhängig. | `test_exakt_gegen_messung_und_andere_zufalls_seeds` |
| Voreinstellung der Live-Messung (Experiment 2) | L 300, T 60, 60 Läufe, p 0,5: 216 : 40 (alle Läufe) und 212 : 44 (nur Läufe mit Schaden); sie ist die Wiederholung L1. | `test_live_voreinstellung_ist_wiederholung_l1` |
| Aussagen der App-Texte | Die vier Regeln 154, 166, 180, 210 haben in A einen mittleren Hamming-Abstand von 1,02 bis 1,04; die Kantengeschwindigkeiten von 110 und 54 unterscheiden sich zwischen den Zeitfenstern 60 bis 120 (A) und 120 bis 240 (C). | `test_texte_der_app_nennen_nur_belegte_zahlen` |

## Ehrliche Grenzen

* **Maß, nicht Wesen:** 216 : 40 ist ein Befund über das Maß Breite (Median über alle Läufe) bei Zufallsstarts mit Anfangsdichte 0,5, Ringlänge 500 oder 1000 und den gemessenen Zeiten t = 60, 120 und 240. Bei Anfangsdichte 0,2 ist die Teilung eine andere (219 : 37, 217 : 39), bei t = 30 ebenfalls eine andere (210 : 46 in A). Von den 216 „schmalen“ Regeln haben 95 (A) eine Reichweite von mindestens t ÷ 2: schmal heißt nicht still.
* **„Klasse IV“ wird nicht gemessen:** die Messregel liefert einen Restbehälter, dessen Größe an Schwellen und Zeit hängt; das ist ein **Negativbefund** bei den Standardschwellen und Anfangsdichte 0,5 (bei p = 0,2 ist Regel 106 IV), kein Urteil über Wolframs Klassen (informell, nicht formal definiert).
* **Nur Radius 1 und zwei Zustände**, Ring, Anfangsdichte 0,5 und 0,2 (der Regler erlaubt 0 bis 1, eingefroren sind nur diese zwei), T höchstens L ÷ 2 − 1, T höchstens 299 (eingefroren bis 240). Die Kantengeschwindigkeiten von Regel 110 und 54 sind nicht konvergiert; ob die Breite von 110 unter 0,3 fällt, ist nicht gemessen. Hielte ihr Wachstum etwa wie t hoch 0,75 an, fiele Breite ÷ t irgendwann unter die Schwelle: die Zweiteilung ist ein Befund über endliche Zeiten.
* **Regel 184 bei Dichte 0,5:** ob der Schaden beschränkt bleibt oder langsam weiterwächst, ist nicht entschieden (Standardfehler 2,3 und 3,8).
* **Exakt gegen Messung:** dass die Startdichte um die Mitte die 40 Ausreißer in A **ganz** erklärt, ist nicht gezeigt; bei p = 0,2 liegt die Streuung der z unter 1 ohne Erklärung.
* **Regel 110** ist universell (Cook): auf dem unendlichen Gitter, mit periodischem Hintergrund und sorgfältig gewählter Anfangsbedingung. Über Zufallsstarts sagt das **nichts**.
* **Literatur:** gelesen sind Kari (Skript; Umkehrbarkeit), Martínez (arXiv 1306.5577; Klassentabelle), Cook (2004; Einleitung) und Bagnoli, Rechtman und Ruffo (arXiv-Fassung cond-mat/9811159 der Arbeit von 1992). **Nicht gelesen:** Culik und Yu (1988, hier nach Martínez zitiert) und Wolfram. Im Einzelnen: Culik und Yu (Zugehörigkeit zu den formalisierten Klassen unentscheidbar, gilt für die formalen Klassen über alle Zellularautomaten, für eine einzelne der 256 Regeln ist die Zuordnung eine endliche, nur nicht formal definierte Tatsache), Kari (Umkehrbarkeit: eine Dimension entscheidbar, ab zwei nicht), Bagnoli, Rechtman und Ruffo (1992; Boolesche Ableitung, ein anderes Maß, hier nicht gerechnet), Martínez (Zählung 8 / 65 / 11 / 4 der Klassen summiert sich zu 88, der Zahl der Äquivalenzklassen, nicht zu 256; keine Messung). Wolframs Klassentafel ist nicht am Original gelesen (Martínez gibt sie wieder): die Demo vergleicht nur die vier Regeln der Klasse IV, nicht jede Regel mit ihrer Klasse.
* **Streuung der Breite zwischen Läufen** ist nicht ausgewertet; die Breite ist der Median.
* **Nicht geprüft:** Rechenzeiten auf der Streamlit Cloud, Wheels für Python 3.14 in der Cloud, die Darstellung im Browser.
* Alle Daten sind Modell (Zufallskonfigurationen auf einem Ring): keine Aussage über reale Systeme, keine Beratung.

## Tests

225 Tests, alle grün (rund 2 Minuten, eine Messung am Entwicklungsrechner: 112,6 s; der größte Teil davon ist AppTest). Kein Test hängt an einer Laufzeit.

* **Kern und Orakel** (`tests/test_core.py`, `tests/test_oracle_regeln.py`): Regeltabellen und Handrechnung (Regel 110 auf 8 Zellen), 88 Äquivalenzklassen, 28 permutative Regeln und ihre Kante bei genau t, Schritt gegen reines Python für alle 256 Regeln und alle Zustände auf dem Ring der Länge 8, Regel 90 gegen Binomialparität (Lucas), Regel 150 gegen die Polynompotenz modulo 2, exakter Schaden gegen unabhängige Aufzählung mit Brüchen, Regel 184 (Teilchenzahl erhalten, Fluss nach N Schritten), Umkehrbarkeit auf Ringen, Stichprobenmittel gegen die exakten Werte als Band, Symmetrien aller 256 Regeln.
* **Daten und Behauptungen** (`tests/test_data.py`, `tests/test_claims.py`): Aufbau und Eigenschaften jeder Zeile der eingefrorenen Messreihen, Neu-Messung ausgewählter Regeln gegen die Dateien, `messungen.json` gegen `build_messungen()`, jede Zahl dieser README unabhängig nachgerechnet und als Text in der README gefunden, jede genannte Testfunktion vorhanden.
* **Verdikte, Presets, Oberfläche** (`tests/test_verdicts.py`, `tests/test_presets.py`, `tests/test_layout.py`, `tests/test_app.py`, `tests/test_footer.py`): Zweige und Schwellen der Verdikte an handgesetzten Werten, jede Aussage der Preset-Hilfe an den Preset-Werten gemessen, AppTest über Standardansicht, jedes Preset, jede Messung und Zeit von Experiment 2 und 3, beide Zählungen, Live-Knopf, Eckfälle der Seitenleiste, Permalink.
* **Sonstiges:** Zufallsgenerator (`tests/test_rng.py`: Referenzfolge, Zählerform gleich Klasse, Kopie gleich Vorlage), `modul_frisch` (`tests/test_modul_frisch.py`), Laufzeit-Importe (`tests/test_runtime_imports.py`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: fünf Experimente, Grenzen, Mathematik |
| `ear_constants.py` | Regler-Grenzen, Schwellen, Messreihen A bis D, Presets |
| `ear_core.py` | Kern: Regeltabelle, Schritt auf dem Ring, Schadenmaße, Messregel, Permutativität, Empfindlichkeit |
| `ear_exact.py` | exakte Aufzählung des mittleren Schadens (t ≤ 4) |
| `ear_evaluation.py` | Laden der Messreihen, Zweiteilung, Klassen, Verdikte als reine Funktionen, Zusammenfassung |
| `ear_layout.py` | Fester Kopf (Stylesheet) |
| `ear_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste), Zufalls-Seed-Button |
| `ear_rng.py` | SplitMix64 (Kopie der Vorlage des Website-Repos) |
| `ear_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `data/` | eingefrorene Messreihen (`schaden_tabellen.json`, `exakt.json`, `robust.json`) und Zusammenfassung `messungen.json` |
| `tools/ear_make_tables.py` | erzeugt und prüft (`--check`) die Dateien in `data/` |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Kern, Orakel, Daten, Behauptungen, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Regel 184 als Verkehrsmodell** (Fluss, Fundamentaldiagramm, Ringzählung): gehört in die Demo `nagel-schreckenberg-demo`.
* **Radius 2, mehr Zustände, andere Ränder, zwei Dimensionen:** nicht gemessen.
* **Ein Lyapunov-Exponent oder die Boolesche Ableitung:** andere Maße; hier nur der Hamming-Abstand zweier Läufe.
* **Wolframs Klassentafel** als Vergleich „welche Regel in welcher Klasse“: nicht umgesetzt; nur die vier Regeln der Klasse IV (nach Martínez) werden verglichen.
* **Dichteklassifikation** (Regeln 184 und 232 als Rechenaufgabe): eigenes Stück der Reihe.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
