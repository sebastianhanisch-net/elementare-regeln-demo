"""Behauptungen der README und der App-Texte: jede Zahl wird hier aus den eingefrorenen Messreihen neu gerechnet (eigener, kurzer Rechenweg ohne die
Auswertungsfunktionen der App) und steht als Text in der README. Kein Test hängt an einer Laufzeit."""

# ruff: noqa: E741  (l, c, r sind die Namen der drei Eingänge der Regel; `l` ist hier der linke Nachbar)
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import pytest

import ear_constants as C
import ear_core as K
import ear_evaluation as ev

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def tab(name):
    return ev.load_table(name) if name in "ABCD" else ev.load_robust(name)


def split(name, t, key="wmed", thr=0.3):
    """(schmal, breit) als Mengen, Breite ÷ t < thr gegen >= thr, direkt aus den Tabellenwerten."""
    rules = tab(name).rules
    breit = {r for r in range(256) if rules[r][t][key] / t >= thr}
    return set(range(256)) - breit, breit


def zaehl(name, t, key="wmed"):
    s, b = split(name, t, key)
    return len(s), len(b)


def readme_hat(*teile):
    for teil in teile:
        assert teil in README, f"README nennt nicht: {teil!r}"


# ---------------------------------------------------------------- Zweiteilung
def test_zweiteilung_nach_breite_in_allen_messreihen():
    for name, t in (("A", 120), ("A", 60), ("C", 240), ("C", 120), ("C", 60), ("A2", 120), ("A2", 60), ("A3", 120), ("A3", 60), *[(f"L{i}", 60) for i in range(1, 6)]):
        assert zaehl(name, t) == (216, 40), (name, t)
    assert zaehl("A", 30) == (210, 46)
    assert zaehl("B", 120) == (219, 37) and zaehl("D", 240) == (217, 39)
    readme_hat("**216 : 40**", "210 : 46", "219 : 37", "217 : 39")


def test_luecke_zwischen_den_gruppen():
    def luecke(name, t):
        s, b = split(name, t)
        w = {r: tab(name).rules[r][t]["wmed"] / t for r in range(256)}
        return max(w[r] for r in s), min(w[r] for r in b), max(s, key=lambda r: (w[r], -r)), min(b, key=lambda r: (w[r], r))

    lo, hi, rl, rh = luecke("A", 120)
    assert (round(lo, 3), round(lo * 120), rl, round(hi, 3), rh) == (0.092, 11, 91, 0.629, 193)
    lo, hi, _, _ = luecke("A", 60)
    assert (round(lo, 3), round(hi, 3)) == (0.183, 0.75)
    lo, hi, _, _ = luecke("C", 240)
    assert (round(lo, 3), round(lo * 240), hi) == (0.046, 11, pytest.approx(0.5375))
    lo, hi, _, _ = luecke("B", 120)
    assert (round(lo, 3), round(hi, 3)) == (0.283, 0.633)
    lo, hi, _, _ = luecke("D", 240)
    assert (round(lo, 3), round(hi, 3)) == (0.1, 0.31)
    readme_hat("0,092 (11 Zellen, Regel 91)", "0,629 (Regel 193)", "0,183 und 0,750", "0,046 (11 Zellen) und 0,5375", "B 0,283 bis 0,633", "D 0,100 bis 0,310")


def test_menge_der_40_ist_ueber_zufalls_seeds_und_zeiten_gleich():
    ref = split("A", 120)[1]
    assert len(ref) == 40
    for name, t in (("A", 60), ("A2", 120), ("A2", 60), ("A3", 120), ("A3", 60), ("C", 240), ("C", 120), ("C", 60), *[(f"L{i}", 60) for i in range(1, 6)]):
        assert split(name, t)[1] == ref, (name, t)
    readme_hat("dieselbe Menge der 40 breiten Regeln")


def test_dichte_0_2_andere_zweiteilung():
    a, b = split("A", 120)[1], split("B", 120)[1]
    assert a - b == {106, 120, 183} and not b - a
    c, d = split("C", 240)[1], split("D", 240)[1]
    assert c - d == {183} and not d - c
    rd = tab("D").rules
    assert (round(rd[106][240]["wmed"] / 240, 3), round(rd[120][240]["wmed"] / 240, 3)) == (0.31, 0.344)
    assert (round(rd[106][120]["wmed"] / 120, 3), round(rd[120][120]["wmed"] / 120, 3)) == (0.208, 0.196)
    assert tab("B").rules[183][120]["surv"] < 0.5 and tab("B").rules[183][120]["wmed"] == 0     # 183 fällt nur wegen der Überlebensrate heraus
    readme_hat("in B fehlen 106, 120 und 183", "in D fehlt gegenüber C nur 183", "0,310 und 0,344", "0,208 und 0,196")


def test_kante_der_schmalen_gruppe_in_zellen():
    def kante(name, t):
        return max(tab(name).rules[r][t]["wmed"] for r in split(name, t)[0])

    assert [kante("A", 120), kante("A", 60), kante("A2", 120), kante("A2", 60), kante("C", 240), kante("C", 60)] == [11, 11, 11, 11, 11, 11]
    assert kante("A3", 120) == 12 and kante("A3", 60) == 12
    live = [kante(f"L{i}", 60) for i in range(1, 6)]
    assert min(live) == 12 and max(live) == 15.5
    readme_hat("11 Zellen (A, A2, C), 12 (A3), 12 bis 15,5 (Live-Größe, t = 60)")


def test_nur_laeufe_mit_schaden_zaehlung():
    z = lambda n, t: zaehl(n, t, "wmed_surv")  # noqa: E731
    assert z("A", 120) == (216, 40) and z("C", 240) == (216, 40)
    assert z("A", 60) == z("A2", 60) == z("A3", 60) == (212, 44) and z("C", 60) == (213, 43) and z("A", 30) == (198, 58) and z("B", 120) == (218, 38)
    live = [z(f"L{i}", 60) for i in range(1, 6)]
    assert (min(s for s, _ in live), max(s for s, _ in live), min(b for _, b in live), max(b for _, b in live)) == (207, 212, 44, 49)
    readme_hat("216 : 40, A und C", "212 : 44 (A, A2, A3)", "213 : 43 (C)", "207 bis 212 : 44 bis 49 (Live-Größe)", "198 : 58", "218 : 38")


# ---------------------------------------------------------------- Permutative Regeln, Breite gegen Reichweite
def _perm_definition(rule):
    """Aus der Definition: linkspermutativ, wenn das Kippen des linken Nachbarn die Ausgabe immer kippt (ohne die Funktionen des Kerns)."""
    f = lambda l, c, r: (rule >> (4 * l + 2 * c + r)) & 1  # noqa: E731
    links = all(f(0, c, r) != f(1, c, r) for c in (0, 1) for r in (0, 1))
    rechts = all(f(l, c, 0) != f(l, c, 1) for l in (0, 1) for c in (0, 1))
    return links, rechts


def test_permutative_regeln_bewiesen_und_gemessen():
    d = {r: _perm_definition(r) for r in range(256)}
    links = [r for r in d if d[r][0]]
    rechts = [r for r in d if d[r][1]]
    beides = [r for r in d if all(d[r])]
    union = sorted(set(links) | set(rechts))
    assert (len(links), len(rechts), beides, len(union)) == (16, 16, [90, 105, 150, 165], 28)
    for name in "ABCD":
        T = C.CONFIGS[name]["T"]
        assert all(tab(name).rules[r][T]["reach_med"] == T and tab(name).rules[r][T]["surv"] == 1.0 for r in union), name
    breit = split("A", 120)[1]
    assert len([r for r in union if r in breit]) == 20 and [r for r in union if r not in breit] == [15, 85, 154, 166, 170, 180, 210, 240]
    assert [r for r in union if r not in split("B", 120)[1]] == [15, 85, 106, 120, 154, 166, 170, 180, 210, 240]
    readme_hat("16 linkspermutativ, 16 rechtspermutativ, 4 beides (90, 105, 150, 165), zusammen **28**", "20 der 28 sind breit (A), 8 schmal: 15, 85, 154, 166, 170, 180, 210, 240", "bei B kommen 106 und 120 hinzu")


def test_breite_gegen_reichweite():
    erwartet = {"A": (131, 95), "B": (137, 104), "C": (133, 97)}
    for name, (weit, weit_schmal) in erwartet.items():
        T = C.CONFIGS[name]["T"]
        rules = tab(name).rules
        w = [r for r in range(256) if rules[r][T]["reach_med"] / T >= 0.5]
        assert len(w) == weit and len([r for r in w if rules[r][T]["wmed"] / T < 0.3]) == weit_schmal, name
        assert sorted(r for r in range(256) if rules[r][T]["wmed"] / T >= 0.3 and rules[r][T]["reach_med"] / T < 0.5) == [110, 124, 137, 193], name
    readme_hat("A 131 Regeln (davon 95 mit Breite ÷ t < 0,3), B 137 (104), C 133 (97)", "110, 124, 137, 193 (A, B, C)", "Von den 216 „schmalen“ Regeln haben 95 (A)")


# ---------------------------------------------------------------- Einzelregeln
def _v(name, rule, T, kante):
    rules = tab(name).rules
    return (rules[rule][T][kante] - rules[rule][T // 2][kante]) / (T - T // 2)


def test_einzelregeln_110_30_90_54():
    a, c = tab("A").rules, tab("C").rules
    s = a[110][120]
    assert (round(s["surv"], 2), round(s["wmed"] / 120, 2), round(a[110][60]["wmed"] / 60, 2), round(s["reach_med"] / 120, 2), round(_v("A", 110, 120, "left_mean"), 2), round(_v("A", 110, 120, "right_mean"), 2)) == (0.98, 0.67, 0.80, 0.43, 0.34, 0.20)
    assert (round(c[110][240]["wmed"] / 240, 2), round(_v("C", 110, 240, "left_mean"), 2), round(_v("C", 110, 240, "right_mean"), 2)) == (0.55, 0.29, 0.15)
    assert (a[30][120]["right_edge_is_t"], a[30][120]["right_mean"] / 120, round(a[30][120]["left_mean"] / 120, 2)) == (1.0, 1.0, 0.24)
    assert a[90][120]["ham_mean"] == 16.0 and a[90][120]["ham_se"] == 0.0 and 2 ** bin(120).count("1") == 16
    assert (round(a[54][120]["wmed"] / 120, 2), round(_v("A", 54, 120, "left_mean"), 2), round(_v("A", 54, 120, "right_mean"), 2)) == (0.85, 0.41, 0.40)
    readme_hat("Überlebensrate 0,98, Breite ÷ t 0,67 (bei t = 60: 0,80), Reichweite ÷ t 0,43, Kantengeschwindigkeit (Zellen je Schritt, von t/2 bis t) links 0,34, rechts 0,20", "C (t = 240): 0,55, links 0,29, rechts 0,15",
               "rechte Kante in jedem Lauf bei genau t, linke 0,24", "Hamming-Abstand 16 bei t = 120 in allen Läufen", "54 (A): Breite ÷ t 0,85, Kantengeschwindigkeit 0,41 und 0,40")


def test_regel_110_wachstum():
    a, c = tab("A").rules, tab("C").rules
    sa = math.log(a[110][120]["wmed"] / a[110][30]["wmed"]) / math.log(120 / 30)
    sc = math.log(c[110][240]["wmed"] / c[110][60]["wmed"]) / math.log(240 / 60)
    assert (round(sa, 2), round(sc, 2)) == (0.76, 0.75)
    assert (a[110][30]["wmed"], a[110][120]["wmed"], c[110][60]["wmed"], c[110][240]["wmed"]) == (28.0, 80.5, 46.0, 131.0)
    readme_hat("t hoch 0,76 (A, t = 30 bis 120) und 0,75 (C, t = 60 bis 240)")


def test_regel_184_hamming_und_breite():
    a, b, c, d = (tab(n).rules[184] for n in "ABCD")
    assert (a[120]["wmed"], c[240]["wmed"]) == (1.0, 3.0)
    assert [(round(x[t]["ham_mean"], 1), round(x[t]["ham_se"], 1)) for x, t in ((a, 16), (a, 120), (c, 16), (c, 240))] == [(5.0, 0.4), (14.3, 2.3), (4.9, 0.5), (18.2, 3.8)]
    assert (round(b[120]["ham_mean"], 2), round(b[120]["ham_se"], 2), round(d[240]["ham_mean"], 2), round(d[240]["ham_se"], 2)) == (1.78, 0.12, 1.54, 0.11)
    for x, T in ((b, 120), (d, 240)):
        assert round(_v("B" if x is b else "D", 184, T, "left_mean"), 2) == -1.0 and round(_v("B" if x is b else "D", 184, T, "right_mean"), 2) == 1.0
    readme_hat("Median-Breite 1 Zelle (A), 3 (C)", "5,0 ± 0,4 bei t = 16, 14,3 ± 2,3 bei t = 120 (A), 4,9 ± 0,5 und 18,2 ± 3,8 (C, t = 240)", "1,78 ± 0,12 (B) und 1,54 ± 0,11 (D)", "**1,54 ± 0,11**", "(L 500, t = 120: 1,78 ± 0,12)")


# ---------------------------------------------------------------- Klasse IV
def _klasse(rules, t, s, b):
    """Messregel v1 aus der Beschreibung der README (eigene Fassung)."""
    out = {}
    for r in range(256):
        x = rules[r][t]
        w = x["wmed"] / t
        out[r] = "I" if x["homog"] >= 0.5 else "II" if w < 0.1 else "III" if (x["surv"] >= s and w >= b) else "IV"
    return out


def test_klasse_iv_ist_ein_restbehaelter():
    a = tab("A").rules
    iv = lambda t, s=0.9, b=0.5: sorted(r for r, k in _klasse(a, t, s, b).items() if k == "IV")  # noqa: E731
    assert iv(120) == [18, 126, 129, 161, 183] and not set(iv(120)) & set(C.IV_NAMED)
    raster = lambda t: [len(iv(t, s, b)) for s in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99) for b in (0.3, 0.5, 0.7, 0.9)]  # noqa: E731
    assert (min(raster(120)), max(raster(120)), min(raster(60)), max(raster(60))) == (0, 22, 17, 37)
    for t, (n3, n4) in ((120, (10, 14)), (60, (15, 9))):
        zellen = [_klasse(a, t, s, b)[110] for s in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99) for b in (0.3, 0.5, 0.7, 0.9)]
        assert (zellen.count("III"), zellen.count("IV")) == (n3, n4)
    zeller = lambda r: sum(1 for s in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99) for b in (0.3, 0.5, 0.7, 0.9) if _klasse(a, 120, s, b)[r] == "IV")  # noqa: E731
    assert (zeller(54), zeller(41), zeller(106)) == (9, 4, 0)
    readme_hat("**5** (18, 126, 129, 161, 183)", "(41, 54, 106, 110)", "0 bis 22 Regeln (t = 60: 17 bis 37)", "Regel 110 ist in 10 der 24 Rasterzellen III und in 14 IV (t = 60: 15 und 9)", "Regel 54 ist in 9 Zellen IV, Regel 41 in 4, Regel 106 in 0")


def test_klasse_gilt_fuer_regel_und_anfangsdichte():
    iv_b = sorted(r for r, k in _klasse(tab("B").rules, 120, 0.9, 0.5).items() if k == "IV")
    iv_a = sorted(r for r, k in _klasse(tab("A").rules, 120, 0.9, 0.5).items() if k == "IV")
    assert iv_b == [62, 73, 106, 109, 120, 122, 151] and not set(iv_a) & set(iv_b)
    assert all(_klasse(tab("B").rules, 120, s, b)[106] == "IV" for s in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99) for b in (0.3, 0.5, 0.7, 0.9))
    readme_hat("{62, 73, 106, 109, 120, 122, 151}", "Regel 106 ist dort in allen 24 Rasterzellen IV")


# ---------------------------------------------------------------- s1, exakt gegen Messung
def _s1(rule, p=Fraction(1, 2)):
    """Summe über die drei Eingänge: Wahrscheinlichkeit, dass das Kippen des Eingangs die Ausgabe kippt (die beiden anderen unabhängig, P(1) = p)."""
    f = lambda l, c, r: (rule >> (4 * l + 2 * c + r)) & 1  # noqa: E731
    pr = lambda bit: p if bit else 1 - p  # noqa: E731
    total = Fraction(0)
    for a in (0, 1):
        for b in (0, 1):
            total += pr(a) * pr(b) * ((f(0, a, b) != f(1, a, b)) + (f(a, 0, b) != f(a, 1, b)) + (f(a, b, 0) != f(a, b, 1)))
    return total


def test_s1_kreuztabelle():
    s1 = {r: _s1(r) for r in range(256)}
    assert sum(s1.values()) / 256 == Fraction(3, 2) and s1[184] == Fraction(3, 2) and s1[110] == Fraction(7, 4)
    breit = split("A", 120)[1]
    niedrig = [r for r in range(256) if s1[r] <= Fraction(5, 4)]
    hoch = [r for r in range(256) if s1[r] >= Fraction(3, 2)]
    assert (len(niedrig), len([r for r in niedrig if r in breit]), len(hoch), len([r for r in hoch if r in breit])) == (96, 0, 160, 40)
    assert len([r for r in range(256) if r not in breit and s1[r] > 1]) == 168 and 184 not in breit
    readme_hat("**3/2**", "s1 ≤ 5/4: 96, **keine** davon breit", "s1 ≥ 3/2: 160, davon 40 breit", "168 der 216 schmalen Regeln haben s1 > 1", "Regel 184 hat s1 = 3/2 und schmalen Schaden")


def _z_statistik(name, ex):
    rules = tab(name).rules
    zs = []
    for r in range(256):
        for t in (1, 2, 3, 4):
            if rules[r][t]["ham_se"] > 0:
                zs.append((rules[r][t]["ham_mean"] - ex[r][t][0]) / rules[r][t]["ham_se"])
    mean = sum(zs) / len(zs)
    return len(zs), sum(1 for z in zs if abs(z) > 3), max(abs(z) for z in zs), math.sqrt(sum((z - mean) ** 2 for z in zs) / len(zs))


def test_exakt_gegen_messung_und_andere_zufalls_seeds():
    n, gross, mx, sd = _z_statistik("A", ev.load_exact(0.5))
    assert (n, gross, round(mx, 2), round(sd, 2)) == (948, 40, 4.38, 1.41)
    n, gross, mx, sd = _z_statistik("B", ev.load_exact(0.2))
    assert (n, gross) == (946, 0)
    rob = ev._load_json("robust.json")["exact_check"]
    for p, (g_lo, g_hi, sd_lo, sd_hi) in (("0.5", (0, 9, 0.72, 1.21)), ("0.2", (0, 6, 0.64, 1.28))):
        rows = rob[p][1:]
        assert len(rows) == 10
        assert (min(r["n_big"] for r in rows), max(r["n_big"] for r in rows)) == (g_lo, g_hi)
        assert (round(min(r["sd"] for r in rows), 2), round(max(r["sd"] for r in rows), 2)) == (sd_lo, sd_hi)
    readme_hat("A: 948 Vergleiche", "40 mit \\|z\\| > 3 (größter Wert 4,38, Standardabweichung der z 1,41)", "B: 946 Vergleiche, keiner", "p = 0,5 0 bis 9", "0,72 bis 1,21", "p = 0,2 0 bis 6 und 0,64 bis 1,28")


@pytest.mark.parametrize("p,seed", [(0.5, 20261431), (0.2, 20261441)])
def test_neu_gemessener_zufalls_seed_der_exakten_pruefung_stimmt_mit_der_datei(p, seed):
    rows = {r["seed"]: r for r in ev._load_json("robust.json")["exact_check"][f"{p:.1f}"]}
    res = K.measure_rules(500, 4, 300, p, seed, (1, 2, 3, 4))
    ex = ev.load_exact(p)
    zs = [(res[r][t]["ham_mean"] - ex[r][t][0]) / res[r][t]["ham_se"] for r in range(256) for t in (1, 2, 3, 4) if res[r][t]["ham_se"] > 0]
    assert len(zs) == rows[seed]["n"] and sum(1 for z in zs if abs(z) > 3) == rows[seed]["n_big"]


# ---------------------------------------------------------------- Live-Voreinstellung, App-Texte
def test_live_voreinstellung_ist_wiederholung_l1():
    d = C.E2_LIVE_DEFAULT
    res = K.measure_rules(d["L"], d["T"], d["runs"], d["p"], d["seed"], (d["T"],))
    for key, erwartet in (("wmed", (216, 40)), ("wmed_surv", (212, 44))):
        breit = sum(1 for r in range(256) if res[r][d["T"]][key] / d["T"] >= 0.3)
        assert (256 - breit, breit) == erwartet
    readme_hat("L 300, T 60, 60 Läufe, p 0,5: 216 : 40 (alle Läufe) und 212 : 44 (nur Läufe mit Schaden); sie ist die Wiederholung L1")


def test_texte_der_app_nennen_nur_belegte_zahlen():
    a = tab("A").rules
    assert [round(a[r][120]["ham_mean"], 2) for r in (154, 166, 180, 210)] == [1.04, 1.02, 1.02, 1.04] and all(a[r][120]["wmed"] == 1 for r in (154, 166, 180, 210))
    assert all(a[r][120]["ham_mean"] == 1.0 and a[r][120]["wmed"] == 1 for r in (15, 85, 170, 240))
    for r in (110, 54):                                              # die Zeitfenster 60 bis 120 (A) und 120 bis 240 (C) geben verschiedene Geschwindigkeiten
        for kante in ("left_mean", "right_mean"):
            assert abs(_v("A", r, 120, kante) - _v("C", r, 240, kante)) > 0.02
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "154, 166, 180, 210" in app and "1,02 bis 1,04" in app and "15, 85, 170 und 240" in app and "Zeit bis 299 Schritte" in app
    assert C.T_MAX == 299 and max(C.CONFIGS[n]["T"] for n in "ABCD") == 240


def test_die_standardansicht_nennt_die_zahlen_aus_dem_plan_beispiel():
    s = ev.Settings()
    v = ev.rule_view(s)
    assert (round(float(v.surv[120]), 2), round(v.width[120] / 120, 2), round(v.reach[120] / 120, 2)) == (0.98, 0.67, 0.43)
    assert (round(ev.edge_speed(v.left_mean, 120), 2), round(ev.edge_speed(v.right_mean, 120), 2)) == (0.34, 0.20)


# ---------------------------------------------------------------- README
def test_readme_verweist_nur_auf_vorhandene_tests():
    vorhanden = set()
    for p in (ROOT / "tests").glob("test_*.py"):
        vorhanden |= set(re.findall(r"^def (test_\w+)", p.read_text(encoding="utf-8"), re.M))
    genannt = set(re.findall(r"`(test_\w+)`", README))
    assert genannt and not genannt - vorhanden, sorted(genannt - vorhanden)


def test_readme_hat_keine_platzhalter_und_verbotene_woerter():
    assert "TODO" not in README and "TESTZAHL" not in README
    for wort in ("trägt", "tragen", "Tail", "Saatwert", "ballistisch"):
        assert wort not in README, wort
    assert README.count("Zufalls-Seed") >= 3


def test_messungen_json_nennt_dieselben_zahlen_wie_die_readme():
    m = json.loads((ev.DATA_DIR / "messungen.json").read_text(encoding="utf-8"))
    assert (m["split/A/t120/alle"]["schmal"], m["split/A/t120/alle"]["breit"]) == (216, 40)
    assert m["perm"]["zusammen"] == 28 and m["klassen"]["klassen"] == 88 and m["s1"]["mittel"] == "3/2"
    assert m["iv/A"]["120"]["standard_iv"] == [18, 126, 129, 161, 183] and (m["iv/A"]["120"]["raster_min"], m["iv/A"]["120"]["raster_max"]) == (0, 22)
