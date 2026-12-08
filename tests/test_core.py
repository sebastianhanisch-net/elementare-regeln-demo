"""Kern-Einheiten an Handrechnungen (Mini-Instanz): Regeltabelle, Schritt, Symmetrien, Äquivalenzklassen, Permutativität, Empfindlichkeit, Schaden, Randfälle."""

from fractions import Fraction

import numpy as np
import pytest

import ear_core as K
from conftest import step_python


# ---- Regeltabelle und Schritt
def test_regeltabellen_von_hand():
    # 110 = 01101110: 111 -> 0, 110 -> 1, 101 -> 1, 100 -> 0, 011 -> 1, 010 -> 1, 001 -> 1, 000 -> 0 (Index 7 bis 0)
    assert K.rule_table(110).tolist() == [0, 1, 1, 1, 0, 1, 1, 0]
    assert K.rule_table(30).tolist() == [0, 1, 1, 1, 1, 0, 0, 0]
    assert K.rule_table(90).tolist() == [0, 1, 0, 1, 1, 0, 1, 0]
    assert K.rule_table(184).tolist() == [0, 0, 0, 1, 1, 1, 0, 1]
    assert K.rule_number(K.rule_table(173)) == 173


@pytest.mark.parametrize("rule", [-1, 256, 1000])
def test_regelnummer_ausserhalb_ist_ein_fehler(rule):
    with pytest.raises(ValueError):
        K.rule_table(rule)


def test_handrechnung_regel_110_auf_acht_zellen(ring8):
    erwartet = [[0, 0, 1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0]]
    x = np.array([ring8], dtype=np.uint8)
    tbl = K.rule_table(110)
    for e in erwartet:
        x = K.step_ring(x, tbl)
        assert x[0].tolist() == e


def test_ring_schliesst_sich_um():
    """Zelle 0 hat den linken Nachbarn in Zelle n-1: Regel 170 (= rechter Nachbar) schiebt eine 1 in Zelle 0 nach Zelle n-1."""
    x = np.array([[1, 0, 0, 0]], dtype=np.uint8)
    assert K.step_ring(x, K.rule_table(170))[0].tolist() == [0, 0, 0, 1]
    assert K.step_ring(x, K.rule_table(240))[0].tolist() == [0, 1, 0, 0]   # 240 = linker Nachbar


def test_schritt_mehrere_zeilen_unabhaengig():
    x = np.array([[0, 0, 0, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.uint8)
    y = K.step_ring(x, K.rule_table(110))
    assert y[0].tolist() == [0, 0, 1, 1, 0, 0, 0, 0] and y[1].tolist() == [0] * 8


# ---- Symmetrien und Zählungen
def test_spiegel_und_komplementregel_von_hand():
    assert K.reflect_rule(110) == 124 and K.complement_rule(110) == 137 and K.reflect_rule(K.complement_rule(110)) == 193
    assert K.equivalence_class(110) == (110, 124, 137, 193)
    assert 147 in K.equivalence_class(54)
    assert K.reflect_rule(K.reflect_rule(37)) == 37 and K.complement_rule(K.complement_rule(37)) == 37
    assert K.reflect_rule(30) == 86 and K.complement_rule(0) == 255


def test_88_aequivalenzklassen_mit_groessen_8_36_44():
    classes = {K.equivalence_class(r) for r in range(256)}
    sizes = sorted(len(c) for c in classes)
    assert len(classes) == 88
    assert (sizes.count(1), sizes.count(2), sizes.count(4)) == (8, 36, 44) and 8 + 36 * 2 + 44 * 4 == 256
    assert 8 + 65 + 11 + 4 == 88 != 256   # die Standardzählung der Klassen summiert sich zu den Äquivalenzklassen, nicht zu den Regeln


def test_burnside_zaehlung_der_klassen():
    mir = sum(1 for r in range(256) if K.reflect_rule(r) == r)
    com = sum(1 for r in range(256) if K.complement_rule(r) == r)
    both = sum(1 for r in range(256) if K.reflect_rule(K.complement_rule(r)) == r)
    assert (mir, com, both) == (64, 16, 16) and (256 + mir + com + both) // 4 == 88


def test_permutative_regeln_aufgezaehlt():
    kinds = {r: K.permutative_kind(r) for r in range(256)}
    links = [r for r, k in kinds.items() if k in ("links", "beides")]
    rechts = [r for r, k in kinds.items() if k in ("rechts", "beides")]
    beides = [r for r, k in kinds.items() if k == "beides"]
    assert (len(links), len(rechts), len(beides), len(set(links) | set(rechts))) == (16, 16, 4, 28)
    assert beides == [90, 105, 150, 165]
    assert kinds[30] == "links" and kinds[60] == "links" and kinds[106] == "rechts" and kinds[110] == "keins" and kinds[184] == "keins"
    assert K.is_left_permutative(30) and not K.is_right_permutative(30) and K.is_right_permutative(170)


def test_empfindlichkeit_s1_von_hand_und_mittel_ueber_alle_regeln():
    half = Fraction(1, 2)
    # Regel 90 (l XOR r): Kippen von l oder r kippt immer, Kippen von c nie: 1 + 1 + 0 = 2. Regel 110: von Hand 7/4. Regel 184: 3/2.
    assert K.sensitivity(90, half) == 2 and K.sensitivity(110, half) == Fraction(7, 4) and K.sensitivity(184, half) == Fraction(3, 2)
    assert K.sensitivity(0, half) == 0 and K.sensitivity(204, half) == 1      # 204 = Identität: nur die Mitte zählt
    assert K.sensitivity(184, Fraction(1, 5)) == 1 + 2 * Fraction(1, 5) * Fraction(4, 5)
    assert sum(K.sensitivity(r, half) for r in range(256)) / 256 == Fraction(3, 2)


# ---- Zufall
def test_zufallsstrom_zaehlerform_gleich_sequenzieller_form():
    import ear_rng

    for seed in (0, 1, 20261208):
        g = ear_rng.SplitMix64(seed)
        seq = np.array([g.random() for _ in range(500)])
        assert np.array_equal(seq, K.uniform_stream(seed, 500))
    x = K.start_configs(5, 4, 10, 0.5)
    assert x.shape == (4, 10) and set(np.unique(x)) <= {0, 1}
    assert np.array_equal(K.start_configs(5, 4, 10, 0.5), x)               # dieselben Zufalls-Seeds geben dieselben Konfigurationen
    assert not np.array_equal(K.start_configs(6, 4, 10, 0.5), x)


# ---- Schaden
def test_schaden_regel_90_handwerte():
    """Regel 90 von Hand (additiv): t = 1 zwei Unterschiede (c-1, c+1), t = 2 zwei (c-2, c+2), t = 3 vier (c-3, c-1, c+1, c+3)."""
    x0 = np.zeros((1, 41), dtype=np.uint8)
    cur = K.damage_curves(90, x0, 3)
    assert [cur[t]["ham_mean"] for t in (1, 2, 3)] == [2.0, 2.0, 4.0]
    a, b = K.spacetime_pair(x0[0], 90, 3, 20)
    assert sorted(np.nonzero(a[3] ^ b[3])[0] - 20) == [-3, -1, 1, 3]
    assert sorted(np.nonzero(a[2] ^ b[2])[0] - 20) == [-2, 2]


def test_regel_0_und_255_loeschen_den_schaden_regel_204_haelt_ihn():
    x0 = K.start_configs(3, 20, 41, 0.5)
    for rule, surv in ((0, 0.0), (255, 0.0), (204, 1.0)):
        m = K.damage_curves(rule, x0, 5)[5]
        assert m["surv"] == surv, rule
    assert K.damage_curves(204, x0, 5)[5]["ham_mean"] == 1.0 and K.damage_curves(204, x0, 5)[5]["wmed"] == 1.0


def test_schaden_bleibt_im_lichtkegel():
    x0 = K.start_configs(11, 30, 61, 0.5)
    for rule in range(256):
        m = K.damage_curves(rule, x0, 12, times=(12,))[12]
        assert m["wmed"] <= 2 * 12 + 1 and m["reach_med"] <= 12 and m["wmean"] <= 2 * 12 + 1


def test_symmetrien_spiegelung_und_komplement_aller_256_regeln():
    rng = np.random.default_rng(11)
    base = rng.integers(0, 2, size=(6, 61), dtype=np.uint8)

    def damage(rule, x0):
        tb = K.rule_table(rule)
        xy = np.concatenate([x0, x0.copy()], axis=0)
        xy[6:, 30] ^= 1
        for _ in range(12):
            xy = K.step_ring(xy, tb)
        return xy[:6] ^ xy[6:]

    for rule in range(256):
        d = damage(rule, base)
        assert np.array_equal(damage(K.reflect_rule(rule), base[:, ::-1].copy())[:, ::-1], d), rule
        assert np.array_equal(damage(K.complement_rule(rule), 1 - base), d), rule


def test_gegenprobe_komplementregel_auf_duennem_anfang_gibt_anderen_schaden():
    """Die Komplementsymmetrie gilt nur mit komplementierter Anfangsdichte: auf demselben dünnen Anfang (p = 0,2) ist der Schaden von 110 und 137 verschieden."""
    x0 = K.start_configs(8, 100, 61, 0.2)
    a = K.damage_curves(110, x0, 12, times=(12,))[12]
    b = K.damage_curves(137, x0, 12, times=(12,))[12]
    assert (a["surv"], a["ham_mean"]) != (b["surv"], b["ham_mean"])


# ---- Randfälle
def test_ein_lauf_hat_keine_streuung_und_keine_division_durch_null():
    x0 = K.start_configs(1, 1, 41, 0.5)
    m = K.damage_curves(110, x0, 5)[5]
    assert m["ham_se"] == 0.0 and m["surv"] in (0.0, 1.0)


def test_homogene_anfaenge_p_null_und_eins():
    for p, homog in ((0.0, 1.0), (1.0, 1.0)):
        x0 = K.start_configs(2, 10, 41, p)
        m = K.damage_curves(110, x0, 6)[6]
        assert m["homog"] == homog
        assert 0.0 <= m["surv"] <= 1.0
    assert K.damage_curves(0, K.start_configs(2, 10, 41, 1.0), 3)[3]["surv"] == 0.0


def test_laeufe_ohne_schaden_zaehlen_null_in_der_breite_und_fehlen_in_der_zweiten_zaehlung():
    """Handbeispiel: Unterschiedsmatrix von drei Läufen (Mitte = Zelle 2); wo der Schaden erlischt, zählt die Breite 0 (alle Läufe) oder fehlt (nur Läufe mit Schaden)."""
    diff = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], dtype=np.uint8)
    m = K.damage_measures(diff, 2)
    assert m["surv"] == pytest.approx(2 / 3)
    assert m["wmed"] == 1.0           # Breiten 0, 3, 1: Median 1
    assert m["wmed_surv"] == 2.0      # Breiten 3, 1: Median 2
    assert m["reach_med"] == 0.0      # Reichweiten 0, 1, 0: Median 0
    assert m["ham_min"] == 0 and m["ham_max"] == 3 and m["left_mean"] == 0.5 and m["right_mean"] == 0.5   # Kanten der zwei Läufe mit Schaden: (1, 1) und (0, 0)


def test_ring_und_zeit_passen_zusammen():
    assert K.fits_ring(500, 249) and not K.fits_ring(500, 250)
    assert K.fits_ring(100, 49) and not K.fits_ring(100, 50)
    with pytest.raises(ValueError):
        K.measure_rules(100, 60, 5, 0.5, 1, (60,), rules=(110,))


def test_additive_regeln_formel_gegen_messung():
    x0 = K.start_configs(4, 5, 201, 0.5)
    for rule in (90, 150):
        cur = K.damage_curves(rule, x0, 40)
        for t in range(1, 41):
            assert cur[t]["ham_min"] == cur[t]["ham_max"] == K.additive_damage_cells(rule, t), (rule, t)
    assert K.additive_damage_cells(90, 120) == 2 ** bin(120).count("1") == 16
    with pytest.raises(ValueError):
        K.additive_damage_cells(110, 3)


def test_zweig_breite_gegen_reichweite_an_regel_170():
    """Regel 170 (Verschiebung): Breite 1, aber Reichweite t. Wer nur Breite ansieht, hält sie für harmlos."""
    x0 = K.start_configs(9, 30, 101, 0.5)
    m = K.damage_curves(170, x0, 20)[20]
    assert m["wmed"] == 1.0 and m["reach_med"] == 20.0 and m["surv"] == 1.0


def test_raum_zeit_bild_stimmt_mit_dem_python_schritt_ueberein(ring8):
    a, b = K.spacetime_pair(np.array(ring8, dtype=np.uint8), 110, 3, 4)
    x = list(ring8)
    y = list(ring8)
    y[4] ^= 1
    for t in range(1, 4):
        x, y = step_python(x, 110), step_python(y, 110)
        assert a[t].tolist() == x and b[t].tolist() == y
