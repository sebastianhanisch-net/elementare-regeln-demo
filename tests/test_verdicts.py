"""Verdikte als reine Funktionen an handgesetzten Werten: Art, Zahlen im Text, Zweige, Schwellen."""

from fractions import Fraction

import ear_constants as C
import ear_evaluation as ev


def _rule(**kw):
    a = dict(rule=110, p=0.5, L=500, T=120, runs=300, surv=0.98, w=0.67, w_half=0.80, reach=0.43, v_left=0.34, v_right=0.20, kind="keins", right_t=0.0, left_t=0.0)
    a.update(kw)
    return ev.verdict_rule(a["rule"], a["p"], a["L"], a["T"], a["runs"], a["surv"], a["w"], a["w_half"], a["reach"], a["v_left"], a["v_right"], a["kind"], a["right_t"], a["left_t"])


# ---------------------------------------------------------------- Experiment 1
def test_regel_ohne_ueberleben_sagt_erloschen_und_nennt_die_laeufe():
    art, text = _rule(rule=0, surv=0.0, runs=300)
    assert art == "info" and "keinem** der 300 Läufe" in text and "erloschen" in text and "Breite" not in text


def test_regel_breit_und_langsam_nennt_zahlen_und_die_halbe_lichtkegelweite():
    art, text = _rule()
    assert art == "info"
    for s in ("**Regel 110**", "Anfangsdichte 0,50", "Ring der Länge 500", "bis t = 120", "300 Läufe", "**98 %**", "**0,67**", "bei t = 60: 0,80", "**breit nach Breite** (Schwelle 0,3)",
              "Reichweite ÷ t = 0,43", "weniger als die halbe Lichtkegelweite", "links 0,34, rechts 0,20", "keine Kante läuft mit Lichtgeschwindigkeit", "Aussage nur für diese Anfangsdichte"):
        assert s in text, s
    assert "wandert" not in text and "bewiesen" not in text


def test_schmal_und_weit_gelaufen_ist_eine_warnung_breite_allein_taeuscht():
    art, text = _rule(rule=170, w=0.0083, w_half=0.0167, reach=1.0, v_left=1.0, v_right=-1.0, kind="rechts", surv=1.0, left_t=1.0)
    assert art == "warning" and "**schmal nach Breite**" in text and "**wandert**" in text and "die Kante links läuft mit Lichtgeschwindigkeit" in text
    assert "positiv nach außen" in text and "rechts -1,00" in text
    assert "linkspermutativ" not in text and "rechtspermutativ): die linke Kante" in text and "gemessen in 100 % aller Läufe" in text


def test_schwelle_der_breite_liegt_bei_null_komma_drei_genau_darauf_ist_breit():
    assert "**breit nach Breite**" in _rule(w=C.SPLIT_THR, reach=1.0)[1]
    assert "**schmal nach Breite**" in _rule(w=C.SPLIT_THR - 1e-9, reach=0.2)[1]


def test_reichweite_schwelle_halb_genau_darauf_wandert():
    assert _rule(w=0.1, reach=0.5)[0] == "warning"
    assert _rule(w=0.1, reach=0.49)[0] == "info"


def test_lichtgeschwindigkeit_ab_0_995_beide_kanten_werden_genannt():
    text = _rule(v_left=0.995, v_right=1.0, w=1.0, reach=1.0)[1]
    assert "die Kante links und rechts läuft mit Lichtgeschwindigkeit (1,00)" in text
    assert "keine Kante" in _rule(v_left=0.994, v_right=0.5)[1]


def test_permutative_arten_nennen_die_richtige_kante():
    assert "linkspermutativ): die rechte Kante" in _rule(kind="links", right_t=0.97)[1] and "gemessen in 97 %" in _rule(kind="links", right_t=0.97)[1]
    t = _rule(kind="beides", right_t=1.0, left_t=1.0)[1]
    assert "linkspermutativ): die rechte Kante" in t and "rechtspermutativ): die linke Kante" in t
    assert "permutativ" not in _rule(kind="keins")[1]


# ---------------------------------------------------------------- Experiment 2
def _split(ratios_wmed, t=120, thr=C.SPLIT_THR, od=False):
    rules_t = {r: dict(wmed=v * t, wmed_surv=v * t) for r, v in ratios_wmed.items()}
    return ev.split_by_width(rules_t, t, thr, od)


def test_zweiteilung_zaehlt_schmal_und_breit_und_nennt_die_luecke():
    sp = _split({0: 0.0, 1: 0.1, 2: 0.6, 3: 1.2})
    assert sp.counts == (2, 2) and sp.narrow == (0, 1) and sp.broad == (2, 3) and sp.narrow_max_rule == 1 and sp.broad_min_rule == 2
    art, text = ev.verdict_split("Messung A", sp, False, 0.3)
    assert art == "success" and "**2 : 2**" in text and "Regel 1, 12,0 Zellen" in text and "0,100" in text and "0,600" in text and "Läufe ohne Unterschied zählen 0" in text


def test_zweiteilung_schwelle_genau_ist_breit_und_zaehlung_wird_genannt():
    sp = _split({0: 0.3, 1: 0.2999})
    assert sp.broad == (0,) and sp.narrow == (1,)
    assert "nur Läufe mit Schaden" in ev.verdict_split("X", _split({0: 0.1}, od=True), True, 0.3)[1]


def test_zweiteilung_alle_auf_einer_seite_sagt_es_statt_einer_luecke():
    sp = _split({0: 0.0, 1: 0.1})
    assert sp.counts == (2, 0) and "Alle Regeln liegen auf derselben Seite" in ev.verdict_split("X", sp, False, 0.3)[1]


def test_zweiteilung_zweite_zaehlung_nimmt_den_median_ueber_laeufe_mit_schaden():
    rules_t = {0: dict(wmed=0.0, wmed_surv=60.0), 1: dict(wmed=60.0, wmed_surv=60.0)}
    assert ev.split_by_width(rules_t, 120, 0.3, False).broad == (1,)
    assert ev.split_by_width(rules_t, 120, 0.3, True).broad == (0, 1)


# ---------------------------------------------------------------- Experiment 3
def _iv_args(named_class, s=C.SURV_THR, b=C.BROAD_THR):
    classes = {r: "II" for r in range(256)}
    classes.update({r: c for r, c in zip(C.IV_NAMED, named_class)})
    grid = {(0.9, 0.5): 5, (0.5, 0.3): 22}
    cells = {r: dict(I=0, II=0, III=10, IV=14) for r in C.IV_NAMED}
    return ("Messung A", 120, s, b, classes, grid, cells, (216, 40))


def test_negativbefund_nur_bei_den_standardschwellen_und_ohne_genannte_iv():
    art, text = ev.verdict_iv(*_iv_args(("III", "III", "III", "III")))
    assert art == "warning" and "**Negativbefund:**" in text and "sind hier IV: keine" in text and "Restbehälter" in text
    art, text = ev.verdict_iv(*_iv_args(("III", "III", "III", "III"), s=0.8))
    assert art == "info" and "Negativbefund" not in text
    art, text = ev.verdict_iv(*_iv_args(("III", "III", "III", "IV")))
    assert art == "info" and "sind hier IV: 110" in text and "Negativbefund" not in text


def test_iv_verdikt_nennt_raster_spanne_und_zellen_der_regel_110():
    text = ev.verdict_iv(*_iv_args(("III", "III", "III", "III")))[1]
    assert "von 5 bis 22" in text and "Regel 110 ist in 10 Zellen III und in 14 Zellen IV" in text and "216 : 40" in text
    assert "Klassen: 41: III, 54: III, 106: III, 110: III" in text


def test_iv_liste_wird_nach_zwoelf_regeln_gekuerzt():
    classes = {r: ("IV" if r < 15 else "II") for r in range(256)}
    grid, cells = {(0.9, 0.5): 15}, {r: dict(I=0, II=0, III=0, IV=0) for r in C.IV_NAMED}
    text = ev.verdict_iv("X", 60, 0.9, 0.5, classes, grid, cells, (1, 2))[1]
    assert "**15** Regeln heißen IV (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, …)" in text


def test_messregel_grenzfaelle_homogenitaet_schmal_und_schwellen_sind_unten_geschlossen():
    f = lambda homog, surv, w: ev.K.classify_v1(homog, surv, w, hom_thr=C.HOM_THR, narrow_thr=C.NARROW_THR, broad_thr=C.BROAD_THR, surv_thr=C.SURV_THR)  # noqa: E731
    assert f(0.5, 1.0, 1.0) == "I" and f(0.4999, 1.0, 1.0) == "III"
    assert f(0.0, 1.0, 0.0999) == "II" and f(0.0, 1.0, 0.1) == "IV" and f(0.0, 1.0, 0.4999) == "IV" and f(0.0, 1.0, 0.5) == "III"
    assert f(0.0, 0.9, 0.5) == "III" and f(0.0, 0.8999, 0.5) == "IV"


# ---------------------------------------------------------------- Experiment 4
def test_permutativ_gemessen_gegen_bewiesen_und_die_ausnahme_breite_allein_taeuscht():
    art, text = ev.verdict_permutative(30, "links", 1.25, 1.0, 1.0, 0.0, 300, 120)
    assert art == "success" and "linkspermutativ (aus der Tabelle bewiesen): die rechte Kante" in text and "gemessen in 100 % aller Läufe" in text and "Breite ÷ t = 1,250" in text
    art, text = ev.verdict_permutative(170, "rechts", 0.0083, 1.0, 0.0, 1.0, 300, 120)
    assert art == "warning" and "die linke Kante" in text and "**Breite allein täuscht.**" in text
    art, text = ev.verdict_permutative(90, "beides", 2.0, 1.0, 1.0, 0.97, 300, 120)
    assert "rechte und die linke Kante" in text and "gemessen in 97 %" in text
    art, text = ev.verdict_permutative(110, "keins", 0.67, 0.43, 0.0, 0.0, 300, 120)
    assert art == "info" and "Weder links- noch rechtspermutativ" in text and "0,670" in text and "0,430" in text


# ---------------------------------------------------------------- Experiment 5
def test_s1_verdikt_zaehlt_die_regeln_unter_und_ueber_den_stufen():
    rows = [(Fraction(0), 2, 0), (Fraction(5, 4), 48, 0), (Fraction(3, 2), 64, 4), (Fraction(3), 2, 2)]
    art, text = ev.verdict_s1(rows, 110, Fraction(3, 2), True)
    assert art == "info" and "s1 ≤ 1,25: 50 Regeln, davon 0 breit" in text and "s1 ≥ 1,5: 66 Regeln, davon 6 breit" in text and "s1 = 3/2 und ist breit" in text
    assert "ist schmal" in ev.verdict_s1(rows, 0, Fraction(0), False)[1]


def test_fmt_setzt_das_dezimalkomma():
    assert ev.fmt(0.5) == "0,50" and ev.fmt(1.26, 1) == "1,3"
    assert ev.fmt(3.14159, 3) == "3,142" and "." not in ev.fmt(12.5)
