"""Presets: Vollständigkeit, gültige Werte, das erste Preset = Standardeinstellungen, jede Hilfe-Aussage an den Preset-Werten gemessen."""

import pytest

import ear_constants as C
import ear_core as K
import ear_evaluation as ev
import ear_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, pr in C.PRESETS.items():
        assert C.RULE_MIN <= pr["rule"] <= C.RULE_MAX and C.P_MIN <= pr["p"] <= C.P_MAX and C.L_MIN <= pr["L"] <= C.L_MAX, name
        assert C.T_MIN <= pr["T"] <= C.T_MAX and C.RUNS_MIN <= pr["runs"] <= C.RUNS_MAX and 0 <= pr["seed"] <= C.SEED_MAX, name
        assert pr["T"] <= pr["L"] // 2 - 1, name  # der Lichtkegel wickelt sich bei keinem Preset um den Ring
        assert round(pr["p"] / 0.05) * 0.05 == pytest.approx(pr["p"]) and pr["L"] % 50 == 0 and pr["runs"] % 10 == 0, name  # liegt auf dem Raster des Reglers


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS.values()))
    assert ev.Settings(**first) == ev.Settings()
    assert (C.DEFAULT_RULE, C.DEFAULT_P, C.DEFAULT_L, C.DEFAULT_T, C.DEFAULT_RUNS, C.DEFAULT_SEED) == (110, 0.5, 500, 120, 300, 20261208)


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_die_standardmessung_a_hat_die_werte_des_standard_presets():
    a = C.CONFIGS["A"]
    assert (a["L"], a["T"], a["runs"], a["p"], a["seed"]) == (C.DEFAULT_L, C.DEFAULT_T, C.DEFAULT_RUNS, C.DEFAULT_P, C.DEFAULT_SEED)


def _facts(name):
    pr = C.PRESETS[name]
    s = ev.Settings(**pr)
    v = ev.rule_view(s)
    T = v.T
    return v, T, dict(w=v.width[T] / T, reach=v.reach[T] / T, vl=ev.edge_speed(v.left_mean, T), vr=ev.edge_speed(v.right_mean, T), ham=float(v.ham[T]), surv=float(v.surv[T]))


def test_hilfe_regel_110_breit_und_keine_kante_mit_lichtgeschwindigkeit():
    _, _, f = _facts("Regel 110")
    assert f["w"] > C.SPLIT_THR and f["vl"] < 0.995 and f["vr"] < 0.995


def test_hilfe_regel_30_rechte_kante_bei_t_die_linke_langsamer():
    v, T, f = _facts("Regel 30")
    assert K.permutative_kind(30) == "links" and f["vr"] == pytest.approx(1.0) and f["vl"] < 0.5 and float(v.right_edge_is_t[T]) == 1.0


def test_hilfe_regel_90_zellenzahl_ist_zwei_hoch_binaerquersumme():
    v, T, _ = _facts("Regel 90 (additiv)")
    assert all(v.ham_min[t] == v.ham_max[t] == 2 ** bin(t).count("1") for t in range(1, T + 1))


def test_hilfe_regel_184_dichte_0_5_breite_eine_zelle_und_langsame_kanten():
    _, T, f = _facts("Regel 184, Dichte 0,5")
    assert f["w"] * T == 1.0 and abs(f["vl"]) < 0.1 and abs(f["vr"]) < 0.1


def test_hilfe_regel_184_dichte_0_2_eine_zelle_geschwindigkeit_eins():
    _, T, f = _facts("Regel 184, Dichte 0,2")
    assert f["ham"] < 2 and f["w"] * T == 1.0 and f["reach"] == pytest.approx(1.0) and f["vr"] == pytest.approx(1.0) and f["vl"] == pytest.approx(-1.0)


def test_hilfe_regel_18_ueberleben_unter_0_9_und_regel_54_ist_eine_der_vier():
    _, _, f = _facts("Regel 18")
    assert f["surv"] < C.SURV_THR
    assert 54 in C.IV_NAMED


def test_hilfe_regel_170_breite_eins_aber_lichtgeschwindigkeit():
    _, T, f = _facts("Regel 170 (Verschiebung)")
    assert f["w"] * T == 1.0 and f["reach"] == pytest.approx(1.0) and f["ham"] == 1.0


def test_hilfe_regel_0_ueberlebensrate_null():
    _, _, f = _facts("Regel 0 (löscht alles)")
    assert f["surv"] == 0.0 and f["ham"] == 0.0
