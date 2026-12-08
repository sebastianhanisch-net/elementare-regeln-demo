"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ---------------------------------------------------------------- Inhalt der Experimente (ab hier eigene Tests; oben steht unverändert die Vorlage)
import pytest  # noqa: E402

import ear_constants as C  # noqa: E402


def _alle_texte(at) -> str:
    teile = [w.value for art in (at.info, at.warning, at.success, at.error) for w in art] + [m.value for m in at.markdown] + [c.value for c in at.caption]
    return "\n".join(teile)


def _meldungen(at) -> str:
    return "\n".join(w.value for art in (at.info, at.warning, at.success, at.error) for w in art)


def _setze(at, art, key, wert):
    getattr(at, art)(key=key).set_value(wert)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_standardansicht_zeigt_das_verdikt_der_regel_110_und_den_negativbefund_der_klasse_iv():
    at = _fresh_app()
    m = _meldungen(at)
    assert "**Regel 110**, Anfangsdichte 0,50, Ring der Länge 500, bis t = 120, 300 Läufe" in m and "**98 %**" in m and "**0,67**" in m
    assert "**Negativbefund:**" in m and "**216 : 40**" in m
    assert [x.value for x in at.title] == ["🧩 Alle 256 Regeln: wer breitet eine Störung aus?"]
    assert len(at.metric) == 6 and not at.error


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_rechnet_und_das_verdikt_nennt_die_regel(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    pr = C.PRESETS[name]
    assert at.sidebar.slider(key="rule_slider").value == pr["rule"] and at.sidebar.slider(key="p_slider").value == pytest.approx(pr["p"])
    assert f"**Regel {pr['rule']}**, Anfangsdichte" in _meldungen(at)
    assert f"Experiment 1: Der Schaden der Regel {pr['rule']}" in "\n".join(m.value for m in at.markdown)


def test_regel_184_bei_duennem_verkehr_wird_als_wandernder_schmaler_schaden_gemeldet():
    at = _fresh_app()
    at.sidebar.button(key="preset_Regel 184, Dichte 0,2").click().run(timeout=TIMEOUT)
    assert "**wandert**" in _meldungen(at) and "**schmal nach Breite**" in _meldungen(at)
    assert at.warning


def test_regel_ohne_ueberleben_wird_als_erloschen_gemeldet():
    at = _fresh_app()
    at.sidebar.button(key="preset_Regel 0 (löscht alles)").click().run(timeout=TIMEOUT)
    assert "erloschen" in _meldungen(at)


def test_zu_grosses_T_wird_gemeldet_und_auf_den_ring_begrenzt():
    at = _fresh_app()
    _setze(at, "slider", "L_slider", 100)
    assert any("T höchstens L/2 - 1 = 49" in w.value for w in at.sidebar.warning)
    assert "bis t = 49" in _meldungen(at)


def test_eckfaelle_der_seitenleiste_rechnen_ohne_fehler():
    for L, T, runs, p, rule in ((100, 10, 20, 0.0, 110), (100, 299, 20, 1.0, 30), (600, 10, 300, 1.0, 0), (600, 299, 300, 0.0, 255), (600, 299, 300, 0.5, 90), (100, 49, 20, 0.5, 184)):
        at = _fresh_app()
        for key, wert in (("L_slider", L), ("T_slider", T), ("runs_slider", runs), ("p_slider", p), ("rule_slider", rule)):
            at.sidebar.slider(key=key).set_value(wert)
        at.run(timeout=TIMEOUT)
        assert not at.exception, ((L, T, runs, p, rule), [str(e) for e in at.exception])


def test_lauf_im_bild_wird_auf_die_zahl_der_laeufe_begrenzt():
    at = _fresh_app()
    _setze(at, "number_input", "ear_run_shown", 300)
    _setze(at, "slider", "runs_slider", 20)
    assert at.number_input(key="ear_run_shown").value == 20


def test_zufalls_seed_knopf_aendert_den_seed_und_die_zahlen_bleiben_gueltig():
    at = _fresh_app()
    alt = at.sidebar.number_input(key="seed_input").value
    [b for b in at.sidebar.button if b.label.startswith("🎲")][0].click().run(timeout=TIMEOUT)
    assert not at.exception and at.sidebar.number_input(key="seed_input").value != alt


def test_adresszeile_setzt_die_regler_auf_die_grenzen():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["rule"] = "300"
    at.query_params["p"] = "0.23"
    at.query_params["L"] = "10"
    at.query_params["T"] = "x"
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert at.sidebar.slider(key="rule_slider").value == 255 and at.sidebar.slider(key="p_slider").value == pytest.approx(0.25)
    assert at.sidebar.slider(key="L_slider").value == C.L_MIN and at.sidebar.slider(key="T_slider").value == C.DEFAULT_T


def test_experiment_2_jede_messung_jede_zeit_und_beide_zaehlungen():
    for src, cfg in C.CONFIGS.items():
        at = _fresh_app()
        _setze(at, "selectbox", "ear_e2_source", src)
        for t in sorted({C.EXTRA_TIME, cfg["T"] // 2, cfg["T"]}):
            _setze(at, "selectbox", f"ear_e2_time_{src}", t)
            _setze(at, "toggle", "ear_e2_all", False)
            assert "nur Läufe mit Schaden" in _meldungen(at)
            _setze(at, "toggle", "ear_e2_all", True)
            assert "Läufe ohne Unterschied zählen 0" in _meldungen(at)
    at = _fresh_app()
    assert "**216 : 40**" in _meldungen(at) and "größte Wert unter der Schwelle ist 0,092 (Regel 91, 11,0 Zellen)" in _meldungen(at)
    _setze(at, "selectbox", "ear_e2_source", "B")
    assert "**219 : 37**" in _meldungen(at) and "Breit nur bei Anfangsdichte 0,20: keine; breit nur bei 0,5: [106, 120, 183]" in _meldungen(at)
    _setze(at, "selectbox", "ear_e2_source", "D")
    assert "**217 : 39**" in _meldungen(at) and "breit nur bei 0,5: [183]" in _meldungen(at)


def test_experiment_2_schwelle_an_den_grenzen_und_auf_dem_wert_dazwischen():
    at = _fresh_app()
    for thr in (0.05, 0.3, 0.95):
        _setze(at, "slider", "ear_e2_thr", thr)
    assert "Schwelle 0,95" in _meldungen(at)


def test_experiment_2_live_messung_auf_knopfdruck_und_zu_grosse_werte_sperren_den_knopf():
    at = _fresh_app()
    knopf = at.button(key="ear_e2_go")
    assert not knopf.disabled
    knopf.click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.selectbox(key="ear_e2_source").value == "Live" and "Live (L 300, 60 Läufe, Anfangsdichte 0,50)" in _meldungen(at)
    assert "**216 : 40**" in _meldungen(at)                                   # die Voreinstellung ist die Wiederholung L1
    assert any("Letzte Live-Messung: L 300, T 60, 60 Läufe" in c.value for c in at.caption)
    _setze(at, "selectbox", "ear_e2_source", "C")                              # zurück zu einer eingefrorenen Messung
    assert "Messung C" in _meldungen(at)
    gross = _fresh_app()
    for key, wert in (("ear_e2_L", 600), ("ear_e2_T", 299), ("ear_e2_runs", 300)):
        gross.slider(key=key).set_value(wert)
    gross.run(timeout=TIMEOUT)
    assert gross.button(key="ear_e2_go").disabled and any("liegt über der Grenze" in w.value for w in gross.warning)


def test_experiment_2_live_mit_zu_grossem_T_rechnet_mit_dem_Ring():
    at = _fresh_app()
    _setze(at, "slider", "ear_e2_L", 100)
    _setze(at, "slider", "ear_e2_T", 120)
    assert any("gerechnet wird mit T = 49" in w.value for w in at.warning)
    at.button(key="ear_e2_go").click().run(timeout=TIMEOUT)
    assert not at.exception


def test_experiment_3_jede_messung_jede_zeit_und_die_grenzen_der_schwellen():
    for src, cfg in C.CONFIGS.items():
        at = _fresh_app()
        _setze(at, "selectbox", "ear_e3_source", src)
        for t in sorted({C.EXTRA_TIME, cfg["T"] // 2, cfg["T"]}):
            _setze(at, "selectbox", f"ear_e3_time_{src}", t)
            assert "Regeln heißen IV" in _meldungen(at)
    at = _fresh_app()
    for s, b in ((0.5, 0.3), (0.99, 0.9), (0.5, 0.9), (0.99, 0.3)):
        at.slider(key="ear_e3_s").set_value(s)
        at.slider(key="ear_e3_b").set_value(b)
        at.run(timeout=TIMEOUT)
        assert not at.exception and "Negativbefund" not in _meldungen(at)     # andere Schwellen als die Standardwerte: kein fester Negativbefund
    at.slider(key="ear_e3_s").set_value(0.9)
    at.slider(key="ear_e3_b").set_value(0.5)
    at.run(timeout=TIMEOUT)
    assert "**Negativbefund:**" in _meldungen(at)                              # genau die Standardschwellen bei Messung A
    _setze(at, "selectbox", "ear_e3_source", "B")
    assert "Negativbefund" not in _meldungen(at)                               # bei p = 0,2 ist Regel 106 IV


def test_experiment_4_additive_regeln_stimmen_mit_der_formel_ueberein():
    for rule, formel in ((90, "Regel 90 ist additiv"), (150, "Regel 150 ist additiv")):
        at = _fresh_app()
        _setze(at, "number_input", "ear_e4_rule", rule)
        text = _meldungen(at)
        assert formel in text and "**allen** 300 Läufen und allen 120 Schritten genau gleich der Formel" in text and "Fehler der Demo" not in text
    at = _fresh_app()
    assert "Regel 30**, t = 120, 300 Läufe: linkspermutativ (aus der Tabelle bewiesen)" in _meldungen(at)


def test_experiment_4_jede_art_von_regel_und_die_randregeln():
    for rule, erwartet in ((110, "Weder links- noch rechtspermutativ"), (154, "rechtspermutativ"), (170, "**Breite allein täuscht.**"), (0, "Weder links- noch rechtspermutativ"), (255, "Weder links- noch rechtspermutativ"), (15, "linkspermutativ")):
        at = _fresh_app()
        _setze(at, "number_input", "ear_e4_rule", rule)
        assert erwartet in _meldungen(at), rule


def test_experiment_5_beide_anfangsdichten_und_die_randregeln():
    at = _fresh_app()
    assert "s1 ≤ 1,25: 96 Regeln, davon 0 breit; s1 ≥ 1,5: 160 Regeln, davon 40 breit" in _meldungen(at) and "Regel 184 hat s1 = 3/2 und ist schmal" in _meldungen(at)
    _setze(at, "radio", "ear_e5_p", 0.2)
    assert any("Messung B (0,2): bei 0 von 946 Vergleichen" in c.value for c in at.caption)
    for rule in (0, 255, 110, 90):
        _setze(at, "number_input", "ear_e5_rule", rule)
    assert any("Messung B (0,2)" in c.value for c in at.caption)
    _setze(at, "radio", "ear_e5_p", 0.5)
    assert any("bei 40 von 948 Vergleichen" in c.value for c in at.caption)


def test_grenzen_und_mathematik_stehen_in_der_app():
    at = _fresh_app()
    text = "\n".join(m.value for m in at.markdown)
    assert "Wo die Annahmen enden" in "\n".join(s.value for s in at.subheader) and "Zeit bis 299 Schritte" in text and "unentscheidbar" in text
    assert len([e for e in at.expander if "Mathematische Formulierung" in e.label]) == 1
    assert "Lyapunov-Exponent wird hier **nicht** berechnet" in text
