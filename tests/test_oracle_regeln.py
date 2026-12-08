"""Orakel-Tests (DEMO-PLAYBOOK §12): der Kern der Demo gegen **andere Rechenwege** und gegen die Definition.

* Schritt: reines Python (Liste, Tabelle aus der Definition `Bit 4l + 2c + r`) gegen die numpy-Fassung, für alle 256 Regeln auf allen Zuständen eines Rings.
* Regel 90 gegen die Parität von Binomialkoeffizienten (Lucas), Regel 150 gegen Polynompotenz modulo 2 mit Ganzzahlen als Bitvektoren (kein numpy).
* Permutative Kante: ein Prüfer auf den Rohdaten (reines Python, Läufe auf dem Ring), die Definition aus der Tabelle auf andere Weise formuliert.
* Exakter mittlerer Schaden: unabhängige Aufzählung mit Brüchen in reinem Python gegen `ear_exact` (numpy) und die eingefrorene Tabelle.
* Regel 184 und Umkehrbarkeit: Aufzählung aller Zustände kleiner Ringe.
* Stichprobenmittel gegen exakte Werte als Band (mehrere Zufalls-Seeds)."""

# ruff: noqa: E741  (l, c, r sind die Namen der drei Eingänge der Regel; `l` ist hier der linke Nachbar)
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import ear_core as K
import ear_exact as X
from conftest import step_python

DATA = Path(__file__).resolve().parent.parent / "data"


# ---- Schritt gegen reines Python, alle 256 Regeln auf allen Zuständen eines Rings
def test_schritt_numpy_gegen_reines_python_alle_regeln_alle_zustaende_ring_8():
    n = 8
    states = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    for rule in range(256):
        out = K.step_ring(states, K.rule_table(rule))
        for i in range(0, 1 << n, 7):                 # jeder siebte Zustand, dazu Rand
            assert out[i].tolist() == step_python(states[i].tolist(), rule), (rule, i)
        assert out[-1].tolist() == step_python(states[-1].tolist(), rule)


@pytest.mark.parametrize("rule", [30, 90, 110, 184, 232])
def test_regel_als_boolesche_formel(rule):
    formel = {
        110: lambda l, c, r: (c | r) & (1 - (l & c & r)),
        30: lambda l, c, r: l ^ (c | r),
        90: lambda l, c, r: l ^ r,
        184: lambda l, c, r: r if c else l,       # besetzt bleibt, wenn der rechte Nachbar besetzt ist; leer wird besetzt, wenn der linke besetzt ist
        232: lambda l, c, r: 1 if l + c + r >= 2 else 0,
    }[rule]
    for l, c, r in itertools.product((0, 1), repeat=3):
        assert K.rule_table(rule)[(l << 2) | (c << 1) | r] == formel(l, c, r)


# ---- Regel 90 (Lucas) und 150 (Polynompotenz mit Ganzzahlen)
def _damage_cells(rule, t, L=401):
    a, b = K.spacetime_pair(np.zeros(L, dtype=np.uint8), rule, t, L // 2)    # additive Regeln: der Schaden hängt nicht vom Hintergrund ab
    return set((np.nonzero(a[t] ^ b[t])[0] - L // 2).tolist())


def test_regel_90_gegen_binomialparitaet():
    for t in range(0, 65):
        erwartet = {2 * m - t for m in range(t + 1) if m & (t - m) == 0}        # C(t, m) ungerade genau dann, wenn m & (t - m) == 0
        assert _damage_cells(90, t) == erwartet, t
        assert len(erwartet) == 2 ** bin(t).count("1")


def _gf2_mul(a: int, b: int) -> int:
    """Multiplikation von Polynomen über GF(2), Koeffizienten als Bits einer Ganzzahl."""
    out = 0
    while b:
        if b & 1:
            out ^= a
        a <<= 1
        b >>= 1
    return out


def test_regel_150_gegen_polynompotenz_modulo_2():
    for t in range(0, 41):
        poly = 1
        for _ in range(t):
            poly = _gf2_mul(poly, 0b111)                                         # 1 + x + x^2
        erwartet = {i - t for i in range(poly.bit_length()) if (poly >> i) & 1}
        assert _damage_cells(150, t) == erwartet, t
        assert K.additive_damage_cells(150, t) == len(erwartet)


# ---- Permutative Regeln: Definition, Kante auf den Rohdaten
def _perm_nach_definition(rule):
    """Kippt die Ausgabe immer, wenn der linke (rechte) Nachbar kippt? Aus der Funktion f(l, c, r), nicht aus der Tabellenliste."""
    f = lambda l, c, r: (rule >> (4 * l + 2 * c + r)) & 1  # noqa: E731
    links = all(f(0, c, r) != f(1, c, r) for c in (0, 1) for r in (0, 1))
    rechts = all(f(l, c, 0) != f(l, c, 1) for l in (0, 1) for c in (0, 1))
    return links, rechts


def test_permutative_art_stimmt_mit_der_definition_ueberein():
    for rule in range(256):
        links, rechts = _perm_nach_definition(rule)
        assert K.is_left_permutative(rule) == links and K.is_right_permutative(rule) == rechts, rule
    assert sum(1 for r in range(256) if any(_perm_nach_definition(r))) == 28


def _aeusserste_kanten(rule, t, L=61, laeufe=8, seed=3):
    """Prüfer auf den Rohdaten: reines Python, zwei Läufe je Konfiguration; liefert je Schritt (linke, rechte) Kantenlage der Unterschiede relativ zur Mitte."""
    rng = np.random.default_rng(seed)
    c0 = L // 2
    out = []
    for _ in range(laeufe):
        x = rng.integers(0, 2, L).tolist()
        y = list(x)
        y[c0] ^= 1
        kanten = []
        for _ in range(t):
            x, y = step_python(x, rule), step_python(y, rule)
            idx = [i for i in range(L) if x[i] != y[i]]
            kanten.append((min(idx) - c0, max(idx) - c0) if idx else None)
        out.append(kanten)
    return out


@pytest.mark.parametrize("rule", [r for r in range(256) if any(_perm_nach_definition(r))])
def test_permutative_kante_liegt_bei_genau_t_in_jedem_lauf(rule):
    links, rechts = _perm_nach_definition(rule)
    for lauf in _aeusserste_kanten(rule, 20):
        for t, kante in enumerate(lauf, start=1):
            assert kante is not None
            if links:
                assert kante[1] == t, (rule, t, kante)
            if rechts:
                assert kante[0] == -t, (rule, t, kante)


def test_gegenprobe_regel_110_ist_nicht_permutativ_die_kante_bleibt_zurueck():
    zurueck = any(k is not None and k[1] < t for lauf in _aeusserste_kanten(110, 30, laeufe=20) for t, k in enumerate(lauf, start=1))
    assert zurueck


def test_verschiebungsregeln_schieben_einen_einzelnen_unterschied_mit_lichtgeschwindigkeit():
    for rule, richtung in ((240, +1), (15, +1), (170, -1), (85, -1)):
        for lauf in _aeusserste_kanten(rule, 20, laeufe=3):
            assert lauf[-1] == (richtung * 20, richtung * 20)


# ---- Exakter mittlerer Schaden: unabhängige Aufzählung mit Brüchen in reinem Python
def _exakt_bruch(rule, tmax, p):
    """Erwartungswert des Hamming-Abstands und Wahrscheinlichkeit eines Unterschieds, t = 1..tmax: alle 4·tmax + 1 Startzellen, Gewicht p^k (1-p)^(n-k) als Bruch."""
    n = 4 * tmax + 1
    mid = n // 2
    summe = [Fraction(0)] * tmax
    ueber = [Fraction(0)] * tmax
    for bits in itertools.product((0, 1), repeat=n):
        k = sum(bits)
        w = p ** k * (1 - p) ** (n - k)
        x = list(bits)
        y = list(bits)
        y[mid] ^= 1
        for t in range(tmax):
            # Randzellen haben nur einen Nachbarn: das Fenster schrumpft je Schritt um eine Zelle auf jeder Seite
            x = [(rule >> (4 * x[i - 1] + 2 * x[i] + x[i + 1])) & 1 for i in range(1, len(x) - 1)]
            y = [(rule >> (4 * y[i - 1] + 2 * y[i] + y[i + 1])) & 1 for i in range(1, len(y) - 1)]
            h = sum(a != b for a, b in zip(x, y))
            summe[t] += w * h
            ueber[t] += w * (h > 0)
    return summe, ueber


@pytest.mark.parametrize("rule", [90, 110, 184, 30])
def test_exakter_schaden_gegen_unabhaengige_aufzaehlung_mit_bruechen(rule):
    for p, tmax in ((Fraction(1, 2), 2), (Fraction(1, 5), 2)):
        summe, ueber = _exakt_bruch(rule, tmax, p)
        ex = X.exact_damage(rule, tmax, float(p))
        for t in range(1, tmax + 1):
            assert ex[t][0] == pytest.approx(float(summe[t - 1]), rel=1e-12, abs=1e-15), (rule, p, t)
            assert ex[t][1] == pytest.approx(float(ueber[t - 1]), rel=1e-12, abs=1e-15), (rule, p, t)


def test_exakte_handwerte_regel_90_und_184_bei_t_1_bis_3():
    """Regel 90 hat bei jeder Konfiguration genau 2, 2, 4 Unterschiede; Regel 184: 3/2, 15/8, 35/16 (Handrechnung aus den Aufzählungen des Plans)."""
    ex90 = X.exact_damage(90, 3, 0.5)
    assert [ex90[t][0] for t in (1, 2, 3)] == [2, 2, 4]
    ex184 = X.exact_damage(184, 3, 0.5)
    assert [ex184[t][0] for t in (1, 2, 3)] == [1.5, 1.875, 2.1875]
    assert X.exact_damage(0, 3, 0.5)[3] == (0.0, 0.0) and X.exact_damage(204, 3, 0.5)[3] == (1.0, 1.0)


def test_exakter_schaden_bei_t_1_ist_die_empfindlichkeit_s1_fuer_alle_256_regeln():
    for p in (Fraction(1, 2), Fraction(1, 5)):
        tab = X.exact_table(float(p), 1)
        for r in range(256):
            assert tab[r][1][0] == pytest.approx(float(K.sensitivity(r, p)), rel=1e-12, abs=1e-15), (r, p)


def test_eingefrorene_exakte_tabelle_stimmt_mit_der_neuen_aufzaehlung_fuer_einige_regeln():
    d = json.loads((DATA / "exakt.json").read_text(encoding="utf-8"))
    for p in (0.5, 0.2):
        neu = X.exact_table(p, 4, rules=(30, 110, 184, 170))
        for r, per in neu.items():
            for t, (h, s) in per.items():
                f = d[f"{p:.1f}"][str(r)][str(t)]
                assert f == pytest.approx([h, s], abs=1e-9), (p, r, t)


# ---- Regel 184 und Umkehrbarkeit: Aufzählung kleiner Ringe
@pytest.mark.parametrize("n", [7, 8, 9, 10])
def test_regel_184_erhaelt_die_teilchenzahl_und_der_fluss_ist_nach_n_schritten_min_k_n_minus_k(n):
    states = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    k = states.sum(axis=1)
    x = states.copy()
    tb = K.rule_table(184)
    for _ in range(n):
        x = K.step_ring(x, tb)
        assert (x.sum(axis=1) == k).all()
    fluss = ((x == 1) & (np.roll(x, -1, axis=1) == 0)).sum(axis=1)              # Teilchen mit freiem rechten Nachbarn
    assert (fluss == np.minimum(k, n - k)).all()


def test_umkehrbar_auf_jedem_ring_sind_nur_sechs_regeln():
    bij = {r: [] for r in range(256)}
    for n in range(3, 11):
        st = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
        for rule in range(256):
            im = K.step_ring(st, K.rule_table(rule))
            code = (im.astype(np.int64) << np.arange(n)).sum(axis=1)
            if len(np.unique(code)) == (1 << n):
                bij[rule].append(n)
    immer = [r for r in range(256) if len(bij[r]) == 8]
    assert immer == [15, 51, 85, 170, 204, 240]
    assert bij[150] == [n for n in range(3, 11) if n % 3 != 0]          # 150 = x^-1 (1 + x + x^2): genau dann, wenn 3 kein Teiler von n ist
    assert bij[90] == [] and bij[30] == [] and bij[110] == []


# ---- Stichprobenmittel gegen exakte Werte als Band, mehrere Zufalls-Seeds
@pytest.mark.parametrize("p", [0.5, 0.2])
def test_stichprobe_gegen_exakte_aufzaehlung_im_band(p):
    ex = X.exact_table(p, 3)
    for seed in (20262001, 20262002, 20262003):
        zs = []
        x0 = K.start_configs(seed, 300, 200, p)
        for r in range(256):
            m = K.damage_curves(r, x0, 3)
            for t in (1, 2, 3):
                if m[t]["ham_se"] > 0:
                    zs.append((m[t]["ham_mean"] - ex[r][t][0]) / m[t]["ham_se"])
        zs = np.array(zs)
        assert 0.5 <= zs.std() <= 1.6, (p, seed, zs.std())          # SD z = 1 bei unabhängigen z; alle Regeln sehen dieselben Starts, daher Band statt Gleichheit
        assert abs(zs).max() <= 5.5, (p, seed, abs(zs).max())
