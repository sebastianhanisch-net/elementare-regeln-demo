"""Konstanten: Regler-Grenzen, feste Messungen (A bis D), Schwellen, Farben und Presets.

Rechenaufwand am Regler-Maximum (Komplexität in Zellen-Aktualisierungen): E1 rechnet zwei Konfigurationen (Original und gestört) mit
`LÄUFE · L · T` Zellen je Schritt, am Maximum 300 · 600 · 299 = 5,4·10⁷ Zellen, grob 0,5 s auf einem Kern (Messung im Bericht, nicht im Test).
E2 live rechnet alle 256 Regeln und ist deshalb auf `LÄUFE · L · T <= E2_LIVE_MAX_WORK` begrenzt."""

RULE_MIN, RULE_MAX, DEFAULT_RULE = 0, 255, 110
P_MIN, P_MAX, DEFAULT_P = 0.0, 1.0, 0.5
L_MIN, L_MAX, DEFAULT_L = 100, 600, 500
T_MIN, T_MAX, DEFAULT_T = 10, 299, 120
RUNS_MIN, RUNS_MAX, DEFAULT_RUNS = 20, 300, 300
SEED_MAX, DEFAULT_SEED = 999999999, 20261208

# Schwellen der Messregel v1 (Klassen der Messregel, nicht Wolframs Klassen) und der Zweiteilung nach Breite
HOM_THR = 0.5          # Klasse I, wenn die ungestörte Konfiguration in mindestens diesem Anteil der Läufe homogen ist
NARROW_THR = 0.1       # Klasse II unter dieser Breite ÷ t
SURV_THR = 0.9         # Klasse III ab dieser Überlebensrate ...
BROAD_THR = 0.5        # ... und dieser Breite ÷ t, sonst IV
SPLIT_THR = 0.3        # Zweiteilung: Breite ÷ t unter / ab dieser Schwelle
SURV_GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
BROAD_GRID = (0.3, 0.5, 0.7, 0.9)
IV_NAMED = (41, 54, 106, 110)   # die vier Regeln der Standardzählung für Wolframs Klasse IV (Martínez, K)

# Eingefrorene Messungen (data/schaden_tabellen.json, Erzeuger tools/ear_make_tables.py): alle 256 Regeln, SplitMix64, Ring, ein Mittelzelle gekippt
CONFIGS = {
    "A": dict(L=500, T=120, runs=300, p=0.5, seed=20261208),
    "B": dict(L=500, T=120, runs=300, p=0.2, seed=20261209),
    "C": dict(L=1000, T=240, runs=200, p=0.5, seed=20261210),
    "D": dict(L=1000, T=240, runs=200, p=0.2, seed=20261413),
}
CONFIG_LABEL = {
    "A": "A: L 500, 300 Läufe, Anfangsdichte 0,5, bis t = 120",
    "B": "B: L 500, 300 Läufe, Anfangsdichte 0,2, bis t = 120",
    "C": "C: L 1000, 200 Läufe, Anfangsdichte 0,5, bis t = 240",
    "D": "D: L 1000, 200 Läufe, Anfangsdichte 0,2, bis t = 240",
}
EXTRA_TIME = 60  # zusätzlich zu 1, 2, 3, 4, 8, 16, T/4, T/2, T gemessen (Plan: t = 60 für A bis D)


def table_times(T):
    return sorted({1, 2, 3, 4, 8, 16, T // 4, T // 2, T, EXTRA_TIME})


# Live-Rechnung: L · T · Läufe der Standardmessung (E1) und Grenze für alle 256 Regeln (E2 live)
E2_LIVE_DEFAULT = dict(L=300, T=60, runs=60, p=0.5, seed=20261421)
E2_LIVE_MAX_WORK = 1_500_000   # 300 · 60 · 60 = 1,08·10⁶ braucht auf dem Entwicklungsrechner 2 bis 3 s, 1,5·10⁶ bis 4,5 s; die Cloud ist langsamer (nicht gemessen), darum nicht mehr
EXACT_TMAX = 4                 # exakte Aufzählung: 4 · 4 + 1 = 17 Zellen, eingefroren (data/exakt.json)

COLOR_STATE = "#1b1b1b"
COLOR_DAMAGE = "#d62728"
COLOR_LINE = "#4c78a8"
COLOR_LINE2 = "#e8832a"
COLOR_LINE3 = "#2F6B65"
COLOR_NARROW = "#4c78a8"
COLOR_BROAD = "#d62728"

PRESETS = {
    "Regel 110": dict(rule=110, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 30": dict(rule=30, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 90 (additiv)": dict(rule=90, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 184, Dichte 0,5": dict(rule=184, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 184, Dichte 0,2": dict(rule=184, p=0.2, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 54": dict(rule=54, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 18": dict(rule=18, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 170 (Verschiebung)": dict(rule=170, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
    "Regel 0 (löscht alles)": dict(rule=0, p=0.5, L=500, T=120, runs=300, seed=DEFAULT_SEED),
}
PRESET_HELP = {
    "Regel 110": "Eine der vier Regeln der Standardzählung für Klasse IV. Der Schaden ist breit (Breite ÷ t über 0,3), aber keine Kante läuft mit Lichtgeschwindigkeit. Anfangsdichte 0,5, Ring 500, 300 Läufe.",
    "Regel 30": "Linkspermutativ (bewiesen): die rechte Kante des Schadens liegt in jedem Lauf bei genau t, die linke wandert langsamer.",
    "Regel 90 (additiv)": "Additive Regel (XOR von links und rechts): der Schaden ist ein Sierpinski-Muster, seine Zellenzahl ist 2 hoch der Binärquersumme von t.",
    "Regel 184, Dichte 0,5": "Verkehrsregel auf dem Ring bei Anfangsdichte 0,5: der Median der Breite bleibt bei einer Zelle, die Kanten wandern langsam (unter 0,1 Zellen je Schritt).",
    "Regel 184, Dichte 0,2": "Dünner Verkehr: der Schaden bleibt in rund vier von fünf Läufen eine einzelne Zelle (mittlerer Hamming-Abstand 1,78 bei Messung B) und wandert mit der Geschwindigkeit 1. Die Reichweite zeigt es, die Breite nicht.",
    "Regel 54": "Eine der vier Regeln der Standardzählung für Klasse IV. Wie sie hier gemessen wird, steht im Verdikt und in Experiment 3.",
    "Regel 18": "Der Schaden erlischt in einem Teil der Läufe (Überlebensrate unter 0,9): Beispiel für den Restbehälter „Klasse IV“ der Messregel.",
    "Regel 170 (Verschiebung)": "Schiebt jede Konfiguration um eine Zelle: der Schaden bleibt eine einzelne Zelle (Breite 1), wandert aber mit Lichtgeschwindigkeit. Breite allein täuscht hier.",
    "Regel 0 (löscht alles)": "Alles wird 0: jede Störung verschwindet nach einem Schritt, der Schaden hat keine Wirkung (Überlebensrate 0).",
}
