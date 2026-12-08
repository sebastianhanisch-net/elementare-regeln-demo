"""Eingefrorene Messreihen: Aufbau, Eigenschaften jeder Zeile, Neu-Messung einiger Regeln und Abgleich der Zusammenfassung.

Die vollständige Neuerzeugung (`python tools/ear_make_tables.py tables --check`, rund 3,5 Minuten) liegt nicht in der Suite; hier wird je Messreihe
eine Auswahl von Regeln mit denselben Zufalls-Seeds neu gemessen und gegen die Datei verglichen (Rundung der Datei: 10 Stellen)."""

import json

import pytest

import ear_constants as C
import ear_core as K
import ear_evaluation as ev

NACHMESSEN = (110, 30, 184, 18, 54, 90, 170, 0, 106)


@pytest.mark.parametrize("name", list(C.CONFIGS))
def test_konfiguration_und_zeiten_der_messreihe_stimmen_mit_den_konstanten(name):
    tab = ev.load_table(name)
    cfg = C.CONFIGS[name]
    assert {k: tab.cfg[k] for k in ("L", "T", "runs", "p", "seed")} == {k: cfg[k] for k in ("L", "T", "runs", "p", "seed")}
    assert tab.times == tuple(C.table_times(cfg["T"])) and tab.fields == K.FIELDS
    assert sorted(tab.rules) == list(range(256))
    assert all(sorted(per) == list(tab.times) for per in tab.rules.values())
    assert C.EXTRA_TIME in tab.times and cfg["T"] in tab.times and cfg["T"] // 2 in tab.times


@pytest.mark.parametrize("name", list(C.CONFIGS))
def test_jede_zeile_der_messreihe_erfuellt_die_eigenschaften_des_schadens(name):
    tab = ev.load_table(name)
    for r, per in tab.rules.items():
        last_surv = 1.0
        for t in tab.times:
            s = per[t]
            assert 0.0 <= s["surv"] <= last_surv + 1e-12, (name, r, t)    # ohne Unterschied bleibt es dabei: die Läufe sind deterministisch
            last_surv = s["surv"]
            assert s["wmed"] <= 2 * t + 1 and s["wmed_surv"] <= 2 * t + 1 and s["reach_med"] <= t, (name, r, t)    # Lichtkegel
            assert s["wmed"] <= s["wmed_surv"] + 1e-12                                                            # Läufe ohne Unterschied zählen 0
            if s["surv"] == 0:
                assert s["ham_mean"] == 0 and s["wmed"] == 0 and s["wmed_surv"] == 0, (name, r, t)
            else:
                assert s["ham_mean"] >= s["surv"] - 1e-9, (name, r, t)    # jeder Lauf mit Unterschied hat mindestens einen
            assert 0.0 <= s["homog"] <= 1.0 and 0.0 <= s["right_edge_is_t"] <= 1.0 and 0.0 <= s["left_edge_is_t"] <= 1.0


def test_die_regeln_0_und_255_loeschen_den_schaden_in_jeder_messreihe_sofort():
    for name in C.CONFIGS:
        tab = ev.load_table(name)
        for r in (0, 255):
            assert all(tab.rules[r][t]["surv"] == 0 for t in tab.times)
        assert all(tab.rules[204][t]["surv"] == 1 and tab.rules[204][t]["ham_mean"] == 1 for t in tab.times)   # Regel 204 (Identität) hält den Schaden bei einer Zelle


@pytest.mark.parametrize("name", list(C.CONFIGS))
def test_neu_gemessene_regeln_stimmen_mit_der_eingefrorenen_messreihe_ueberein(name):
    tab = ev.load_table(name)
    cfg = C.CONFIGS[name]
    res = K.measure_rules(cfg["L"], cfg["T"], cfg["runs"], cfg["p"], cfg["seed"], tab.times, rules=NACHMESSEN)
    for r in NACHMESSEN:
        for t in tab.times:
            for f in K.FIELDS:
                assert res[r][t][f] == pytest.approx(tab.rules[r][t][f], abs=2e-10), (name, r, t, f)


@pytest.mark.parametrize("name", ["A2", "L1", "L4"])
def test_neu_gemessene_wiederholung_stimmt_mit_robust_json_ueberein(name):
    tab = ev.load_robust(name)
    cfg = tab.cfg
    res = K.measure_rules(cfg["L"], cfg["T"], cfg["runs"], cfg["p"], cfg["seed"], tab.times, rules=(110, 30, 18, 184))
    for r in (110, 30, 18, 184):
        for t in tab.times:
            for f in tab.fields:
                assert res[r][t][f] == pytest.approx(tab.rules[r][t][f], abs=2e-10), (name, r, t, f)


def test_wiederholungen_haben_andere_zufalls_seeds_als_die_messreihen():
    seeds = {C.CONFIGS[n]["seed"] for n in C.CONFIGS}
    for n in ("A2", "A3", "L1", "L2", "L3", "L4", "L5"):
        assert ev.load_robust(n).cfg["seed"] not in seeds
    assert ev.load_robust("L1").cfg["seed"] == C.E2_LIVE_DEFAULT["seed"]
    assert {k: ev.load_robust("L1").cfg[k] for k in ("L", "T", "runs", "p")} == {k: C.E2_LIVE_DEFAULT[k] for k in ("L", "T", "runs", "p")}


def test_exakte_tabelle_hat_alle_regeln_und_schritte_und_passt_zu_s1():
    for p in (0.5, 0.2):
        ex = ev.load_exact(p)
        assert sorted(ex) == list(range(256)) and all(sorted(per) == [1, 2, 3, 4] for per in ex.values())
        assert all(0.0 <= v[1] <= 1.0 and v[0] >= v[1] - 1e-9 for per in ex.values() for v in per.values())
    s1 = ev.s1_all()
    ex = ev.load_exact(0.5)
    assert all(ex[r][1][0] == pytest.approx(float(s1[r]), abs=1e-9) for r in range(256))     # t = 1: mittlerer Schaden = s1


def test_zusammenfassung_messungen_json_ist_aktuell():
    frisch = ev.build_messungen()
    gespeichert = json.loads((ev.DATA_DIR / "messungen.json").read_text(encoding="utf-8"))
    assert frisch == gespeichert


def test_robust_json_hat_je_zufalls_seed_eine_zeile_und_die_erste_ist_die_messreihe():
    rob = ev._load_json("robust.json")["exact_check"]
    for p, ersterseed in (("0.5", C.CONFIGS["A"]["seed"]), ("0.2", C.CONFIGS["B"]["seed"])):
        rows = rob[p]
        assert len(rows) == 11 and rows[0]["seed"] == ersterseed and len({r["seed"] for r in rows}) == 11
        assert all(r["n"] > 900 for r in rows)


def test_datendateien_bleiben_klein():
    assert sum(p.stat().st_size for p in ev.DATA_DIR.glob("*.json")) < 1_500_000
