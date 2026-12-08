"""Kern: elementare Zellularautomaten auf dem Ring, Schadenausbreitung (damage spreading), permutative Regeln, Ein-Schritt-Empfindlichkeit.

Konvention (Wolfram): die Regelnummer ist die Zahl, deren Bit `4·l + 2·c + r` der neue Zustand einer Zelle mit linkem Nachbarn l, Mitte c und rechtem
Nachbarn r ist. Rand: Ring der Länge L, alle Zellen werden gleichzeitig aktualisiert (synchron).

Schaden: zwei Läufe mit derselben Zufallskonfiguration, im zweiten ist **eine** Mittelzelle gekippt; je Schritt ist der Schaden die Menge der Zellen, in denen sich
beide Läufe unterscheiden. Zähleinheit: Schritt t, Zelle, Lauf. Jede Einheit ist eine Funktion ohne versteckten Zustand (DEMO-PLAYBOOK §1b)."""

from fractions import Fraction

import numpy as np

GAMMA = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB


# ---------------------------------------------------------------- Regeltabellen und Symmetrien
def rule_table(rule: int) -> np.ndarray:
    """Regeltabelle: Eintrag i (i = 4l + 2c + r) ist Bit i der Regelnummer."""
    if not 0 <= rule <= 255:
        raise ValueError(f"Regelnummer {rule} liegt nicht in 0..255")
    return np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)


def rule_number(table) -> int:
    return sum(int(b) << i for i, b in enumerate(table))


def reflect_rule(rule: int) -> int:
    """Spiegelregel: links und rechts vertauscht (Bits 1 und 4, 3 und 6 tauschen den Platz)."""
    t = rule_table(rule)
    return rule_number([t[((i & 1) << 2) | (i & 2) | ((i >> 2) & 1)] for i in range(8)])


def complement_rule(rule: int) -> int:
    """Komplementregel: alle Zustände vertauscht (0 und 1), also i -> 7 - i und negierte Ausgabe."""
    t = rule_table(rule)
    return rule_number([1 - t[i ^ 7] for i in range(8)])


def equivalence_class(rule: int) -> tuple:
    """Die Regel mit ihrer Spiegel-, Komplement- und gespiegelten Komplementregel (Größe 1, 2 oder 4), sortiert."""
    return tuple(sorted({rule, reflect_rule(rule), complement_rule(rule), reflect_rule(complement_rule(rule))}))


def permutative_kind(rule: int) -> str:
    """„links“, „rechts“, „beides“ oder „keins“: Kippt der linke (rechte) Nachbar immer die Ausgabe, wie auch Mitte und anderer Nachbar stehen?"""
    t = rule_table(rule)
    links = all(t[(1 << 2) | (c << 1) | r] != t[(c << 1) | r] for c in (0, 1) for r in (0, 1))
    rechts = all(t[(lk << 2) | (c << 1) | 1] != t[(lk << 2) | (c << 1)] for lk in (0, 1) for c in (0, 1))
    return "beides" if links and rechts else "links" if links else "rechts" if rechts else "keins"


def is_left_permutative(rule: int) -> bool:
    return permutative_kind(rule) in ("links", "beides")


def is_right_permutative(rule: int) -> bool:
    return permutative_kind(rule) in ("rechts", "beides")


def sensitivity(rule: int, p: Fraction = Fraction(1, 2)) -> Fraction:
    """Ein-Schritt-Empfindlichkeit s1: Summe über die drei Eingänge der Wahrscheinlichkeit, dass das Kippen des Eingangs die Ausgabe kippt.
    Die anderen beiden Eingänge sind unabhängig mit P(1) = p besetzt; exakt als Bruch."""
    t = rule_table(rule)
    pr = {0: 1 - p, 1: p}
    s = Fraction(0)
    for a in (0, 1):
        for b in (0, 1):
            w = pr[a] * pr[b]
            s += w * (t[(a << 2) | (b << 1) | 1] != t[(a << 2) | (b << 1)])   # Eingang r, (l, c) = (a, b)
            s += w * (t[(a << 2) | 2 | b] != t[(a << 2) | b])                  # Eingang c, (l, r) = (a, b)
            s += w * (t[4 | (a << 1) | b] != t[(a << 1) | b])                  # Eingang l, (c, r) = (a, b)
    return s


# ---------------------------------------------------------------- Zufall (SplitMix64, Zählerform: Zustand_k = Zufalls-Seed + k · GAMMA)
def uniform_stream(seed: int, n: int) -> np.ndarray:
    """Die ersten n Ausgaben von SplitMix64 als Gleichverteilung in [0, 1) mit 53 Bit; bitgleich zu `ear_rng.SplitMix64(seed).random()`."""
    k = np.arange(1, n + 1, dtype=np.uint64)
    z = np.uint64(seed & ((1 << 64) - 1)) + np.uint64(GAMMA) * k
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_C1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_C2)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def start_configs(seed: int, runs: int, L: int, p: float) -> np.ndarray:
    """Zufallskonfigurationen (Läufe x L), jede Zelle ist 1 mit Wahrscheinlichkeit p; je Regel dieselben Konfigurationen."""
    return (uniform_stream(seed, runs * L).reshape(runs, L) < p).astype(np.uint8)


# ---------------------------------------------------------------- Schritt und Schaden
def step_ring(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Ein synchroner Schritt auf dem Ring; x hat Form (Zeilen, L), jede Zeile ist eine Konfiguration."""
    left = np.roll(x, 1, axis=1)     # Wert des linken Nachbarn der Zelle i steht an Platz i - 1
    right = np.roll(x, -1, axis=1)
    return table[(left << 2) | (x << 1) | right]


def damage_measures(diff: np.ndarray, c0: int) -> dict:
    """Maße des Schadens aus der Unterschiedsmatrix (Läufe x L) bei einem Schritt t.

    Breite je Lauf: linker bis rechter Unterschied plus 1 (0 ohne Unterschied). Reichweite je Lauf: größter Abstand eines Unterschieds von der Mittelzelle c0.
    Läufe ohne Unterschied zählen mit 0 in die Mediane ein (`wmed`, `reach_med`); `wmed_surv` ist der Median nur über Läufe mit Unterschied (Gegenstück)."""
    runs, L = diff.shape
    has = diff.any(axis=1)
    ham = diff.sum(axis=1)
    lm = np.argmax(diff, axis=1)
    rm = L - 1 - np.argmax(diff[:, ::-1], axis=1)
    lext = c0 - lm            # Ausdehnung nach links (positiv: links von der Mitte)
    rext = rm - c0
    width = np.where(has, rm - lm + 1, 0)
    reach = np.where(has, np.maximum(np.abs(lext), np.abs(rext)), 0)
    any_surv = bool(has.any())
    return dict(
        surv=float(has.mean()),
        ham_min=int(ham.min()),
        ham_max=int(ham.max()),
        ham_mean=float(ham.mean()),
        ham_se=float(ham.std(ddof=1) / np.sqrt(runs)) if runs > 1 else 0.0,
        wmed=float(np.median(width)),
        wmed_surv=float(np.median(width[has])) if any_surv else 0.0,
        wmean=float(width.mean()),
        reach_med=float(np.median(reach)),
        left_mean=float(lext[has].mean()) if any_surv else 0.0,
        right_mean=float(rext[has].mean()) if any_surv else 0.0,
    )


def damage_curves(rule: int, x0: np.ndarray, T: int, c0: int | None = None, times=None) -> dict:
    """Schaden aller Läufe von x0 für t = 1..T (oder nur für `times`): {t: Maße}; ergänzt um `homog` (Anteil der Läufe, in denen die ungestörte Konfiguration homogen ist)
    und `right_edge_is_t`, `left_edge_is_t` (Anteil aller Läufe, in denen der äußerste Unterschied genau bei c0 + t bzw. c0 - t liegt)."""
    runs, L = x0.shape
    c0 = L // 2 if c0 is None else c0
    tbl = rule_table(rule)
    xy = np.concatenate([x0, x0], axis=0)
    xy[runs:, c0] ^= 1
    want = set(range(1, T + 1)) if times is None else set(times)
    out = {}
    for t in range(1, T + 1):
        xy = step_ring(xy, tbl)
        if t in want:
            a, b = xy[:runs], xy[runs:]
            diff = a ^ b
            m = damage_measures(diff, c0)
            m["homog"] = float((a == a[:, :1]).all(axis=1).mean())
            m["right_edge_is_t"] = float(((diff[:, c0 + t] == 1) & (diff[:, c0 + t + 1:].sum(axis=1) == 0)).mean()) if c0 + t < L else 0.0
            m["left_edge_is_t"] = float(((diff[:, c0 - t] == 1) & (diff[:, : c0 - t].sum(axis=1) == 0)).mean()) if c0 - t >= 0 else 0.0
            out[t] = m
    return out


def spacetime_pair(x_row: np.ndarray, rule: int, T: int, c0: int | None = None):
    """Raum-Zeit-Bilder eines Laufs: (ungestört, gestört), je Form (T + 1, L); Zeile t ist die Konfiguration nach t Schritten."""
    L = x_row.shape[0]
    c0 = L // 2 if c0 is None else c0
    tbl = rule_table(rule)
    a = np.zeros((T + 1, L), dtype=np.uint8)
    b = np.zeros((T + 1, L), dtype=np.uint8)
    a[0] = x_row
    b[0] = x_row
    b[0, c0] ^= 1
    for t in range(1, T + 1):
        a[t] = step_ring(a[t - 1][None, :], tbl)[0]
        b[t] = step_ring(b[t - 1][None, :], tbl)[0]
    return a, b


def additive_damage_cells(rule: int, t: int) -> int:
    """Zahl der Zellen mit Unterschied nach t Schritten für die additiven Regeln 90 (l XOR r) und 150 (l XOR c XOR r), unabhängig vom Hintergrund und
    ohne Umlauf (T <= L/2 - 1). Der Schaden ist das Polynom (x^-1 + x)^t bzw. (x^-1 + 1 + x)^t modulo 2: Zählung der ungeraden Koeffizienten."""
    if rule not in (90, 150):
        raise ValueError("nur für die additiven Regeln 90 und 150")
    base = np.array([1, 0, 1] if rule == 90 else [1, 1, 1], dtype=np.int64)
    poly = np.array([1], dtype=np.int64)
    for _ in range(t):
        poly = np.convolve(poly, base) % 2
    return int(poly.sum())


# ---------------------------------------------------------------- Messregel v1 (Klassen der Messregel, nicht Wolframs Klassen)
def classify_v1(hom: float, surv: float, width_over_t: float, *, hom_thr=0.5, narrow_thr=0.1, broad_thr=0.5, surv_thr=0.9) -> str:
    """I: ungestörte Konfiguration in mindestens `hom_thr` der Läufe homogen. Sonst II bei Breite ÷ t < `narrow_thr`, sonst III bei Überlebensrate >= `surv_thr`
    und Breite ÷ t >= `broad_thr`, sonst IV (Restbehälter)."""
    if hom >= hom_thr:
        return "I"
    if width_over_t < narrow_thr:
        return "II"
    if surv >= surv_thr and width_over_t >= broad_thr:
        return "III"
    return "IV"


def fits_ring(L: int, T: int) -> bool:
    """Der Lichtkegel (Radius T) wickelt sich nicht um den Ring, solange T <= L/2 - 1 gilt."""
    return T <= L // 2 - 1


# ---------------------------------------------------------------- Messreihe über alle Regeln
FIELDS = ("surv", "ham_mean", "ham_se", "wmed", "wmed_surv", "wmean", "reach_med", "left_mean", "right_mean", "homog", "right_edge_is_t", "left_edge_is_t")


def measure_rules(L: int, T: int, runs: int, p: float, seed: int, times, rules=range(256)) -> dict:
    """Schaden für die genannten Regeln auf denselben Zufallskonfigurationen: {Regel: {t: {Feld: Wert}}} mit den Feldern FIELDS bei den Schritten `times`."""
    if not fits_ring(L, T):
        raise ValueError(f"T = {T} ist für den Ring der Länge {L} zu groß (T <= L/2 - 1)")
    x0 = start_configs(seed, runs, L, p)
    return {
        r: {t: {f: m[f] for f in FIELDS} for t, m in damage_curves(r, x0, T, times=times).items()}
        for r in rules
    }
