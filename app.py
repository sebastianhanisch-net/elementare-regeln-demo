"""Alle 256 Regeln: wer breitet eine Störung aus? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Elementare Zellularautomaten auf dem Ring: eine Zelle kippen, den Unterschied zum ungestörten Lauf verfolgen (Schadenausbreitung), alle 256 Regeln messen.
Aufbau nach DEMO-PLAYBOOK §2; alle Verdikte sind reine Funktionen in ear_evaluation.py.

Lauffähig mit: streamlit run app.py
"""

import time

import numpy as np
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import ear_constants as C
import ear_core as K
import ear_evaluation as E
import ear_visualization as V
from ear_layout import dunkles_design, kopf_css
from ear_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Alle 256 Regeln – Sebastian Hanisch", layout="wide")

fmt = E.fmt
SEED_A = C.CONFIGS["A"]["seed"]


@st.cache_data(show_spinner=False)
def _view(settings):
    return E.rule_view(settings)


@st.cache_data(show_spinner=False)
def _live_all_rules(L, T, runs, p, seed):
    """Alle 256 Regeln live: {Regel: Felder bei Schritt T}; ein Kern, Größenordnung 2 bis 3 Sekunden bei der Voreinstellung."""
    t0 = time.perf_counter()
    res = K.measure_rules(L, T, runs, p, seed, (T,))
    return {r: per[T] for r, per in res.items()}, time.perf_counter() - t0


def _time_options(cfg):
    return sorted({C.EXTRA_TIME, cfg["T"] // 2, cfg["T"]})


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ear_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Alle 256 Regeln: wer breitet eine Störung aus?")
st.markdown(
    """
Ein **elementarer Zellularautomat** ändert jede Zelle einer Reihe aus zwei Zuständen gleichzeitig nach einer festen Regel, die nur die Zelle und ihre beiden Nachbarn ansieht; es gibt genau **256** solche Regeln (Wolfram-Nummern 0 bis 255).
Diese Demo **kippt eine einzige Zelle** in einer Zufallskonfiguration und misst, wie weit sich der **Unterschied** zum ungestörten Lauf ausbreitet (Schadenausbreitung, englisch *damage spreading*): für eine Regel, für alle 256 Regeln und für die Frage, ob sich damit Wolframs „Klasse IV“ messen lässt.
Das Messprinzip „zwei Läufe, ein Anfangsunterschied“ ist das diskrete Gegenstück zum Zweibahn-Verfahren für stetige Abbildungen in der [lyapunov-chaos-demo](https://sebastianhanisch-lyapunov-chaos-demo.streamlit.app/); ein Lyapunov-Exponent wird hier **nicht** berechnet.

Weiter unten: fünf Experimente (**🔬**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Alle Daten sind erfunden bzw. Modell: Zufallskonfigurationen auf einem Ring, keine Messung an etwas Realem, keine Beratung.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wie-weit-reicht-eine-stoerung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich eine Reihe von Lämpchen vor, die an oder aus sind. Alle schalten im selben Takt, und jedes richtet sich nur nach sich selbst und seinen beiden Nachbarn. Nun lassen wir dieselbe Reihe zweimal laufen, wobei in der zweiten **ein einziges Lämpchen umgekippt** ist. Die Demo zeigt, wie sich der Unterschied zwischen beiden entwickelt: Er kann verschwinden, klein bleiben, wandern oder immer breiter werden. Weil jedes Lämpchen nur seine Nachbarn sieht, kommt er je Takt höchstens einen Platz weiter. Die Demo probiert alle möglichen Regeln durch und vergleicht sie. Es ist ein Modell mit zufällig gewählten Anfängen, keine Messung an etwas Echtem.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/wie-weit-reicht-eine-stoerung-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Schadenmessung", expanded=True):
    n_cls = len({K.equivalence_class(r) for r in range(256)})
    n_perm = len(E.permutative_groups()["union"])
    st.markdown(
        f"""
1. **Regel und Ring.** Eine Regel ist eine Tabelle mit 8 Einträgen: Zustand links, Mitte, rechts (3 Bits) → neuer Zustand der Mitte. Die Wolfram-Nummer ist die Zahl, deren Bit `4·l + 2·c + r` dieser Eintrag ist (Regel 110 = `01101110` binär). Die Zellen liegen auf einem **Ring** der Länge L und werden **synchron** aktualisiert.
2. **Zwei Läufe, eine gekippte Zelle.** Beide Läufe starten mit derselben Zufallskonfiguration (jede Zelle ist mit Wahrscheinlichkeit p im Zustand 1); im zweiten ist die Mittelzelle gekippt. Der **Schaden** zum Schritt t ist die Menge der Zellen, in denen beide Läufe verschieden sind.
3. **Vier Maße** (Zähleinheit: Schritt t, Zelle, Lauf): die **Überlebensrate** (Anteil der Läufe mit mindestens einem Unterschied), der mittlere **Hamming-Abstand** (Zahl der Unterschiede), die **Breite** (linker bis rechter Unterschied plus 1; Median über **alle** Läufe, Läufe ohne Unterschied zählen 0) und die **Reichweite** (größter Abstand eines Unterschieds von der Mitte). Nach t Schritten liegt jeder Unterschied höchstens t Zellen von der Mitte entfernt (**Lichtkegel**).
4. **Warum das mehr als eine Spielerei ist:** Die Breite ÷ t trennt die 256 Regeln bei Anfangsdichte 0,5 zu den gemessenen Zeiten t = 60, 120 und 240 in zwei Gruppen (Experiment 2), die Messregel für „Klasse IV“ liefert dagegen nur einen Restbehälter (Experiment 3), und für {n_perm} Regeln folgt die Kante des Schadens aus der Regeltabelle allein (Experiment 4). Unter Spiegelung und Vertauschen von 0 und 1 bleiben {n_cls} Regeln inäquivalent; das ist die Zahl der Äquivalenzklassen, nicht die der Verhaltensklassen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Regel**")
    rule = st.slider("Regel (Wolfram-Nummer)", *bounds("rule_slider"), key="rule_slider", help="Bit 4l + 2c + r der Nummer ist der neue Zustand; 0 bis 255.")
    st.markdown("**Anfangskonfiguration und Ring**")
    p = st.slider("Anfangsdichte p (Anteil der Zellen im Zustand 1)", *bounds("p_slider"), step=0.05, key="p_slider", format="%.2f",
                  help="Bei Regel 184 ist das die Teilchendichte ρ. Die Klasse einer Regel gilt für (Regel, Anfangsdichte).")
    L = st.slider("Ringlänge L (Zellen)", *bounds("L_slider"), step=50, key="L_slider", help="Der Lichtkegel darf sich nicht um den Ring wickeln: T höchstens L/2 - 1.")
    st.markdown("**Messung**")
    T = st.slider("Zeit T (Schritte)", *bounds("T_slider"), key="T_slider", help="Bis zu diesem Schritt wird der Schaden verfolgt.")
    runs = st.slider("Läufe", *bounds("runs_slider"), step=10, key="runs_slider", help="Zufallskonfigurationen, je Lauf ein Paar (ungestört, gestört).")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="SplitMix64; dieselbe Zahl gibt dieselben Konfigurationen.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

T_eff = E.effective_T(int(L), int(T))
if T_eff < int(T):
    st.sidebar.warning(f"T = {int(T)} passt nicht auf den Ring der Länge {int(L)}: der Lichtkegel würde sich um den Ring wickeln (T höchstens L/2 - 1 = {T_eff}). Gerechnet wird mit T = {T_eff}.")

sync_query_params({"rule_slider": int(rule), "p_slider": round(float(p), 2), "L_slider": int(L), "T_slider": int(T), "runs_slider": int(runs), "seed_input": int(seed)})

settings = E.Settings(int(rule), round(float(p), 2), int(L), int(T), int(runs), int(seed))
work = settings.runs * settings.L * T_eff
with st.spinner(f"Rechne {settings.runs} Läufe × {settings.L} Zellen × {T_eff} Schritte (Größenordnung eine Sekunde, auf der Cloud mehr) …"):
    view = _view(settings)

# --- Experiment 1: der Schaden einer Regel -----------------------------------------------------------------------------------------------------

st.markdown(f"## 🎯 Experiment 1: Der Schaden der Regel {settings.rule}")
Tv = view.T
half = Tv // 2
w = view.width[Tv] / Tv
w_half = view.width[half] / half
reach = view.reach[Tv] / Tv
v_left = E.edge_speed(view.left_mean, Tv)
v_right = E.edge_speed(view.right_mean, Tv)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Überlebensrate bei T", f"{100 * view.surv[Tv]:.0f} %".replace(".", ","), help="Anteil der Läufe, in denen sich beide Läufe bei t = T noch unterscheiden.")
m2.metric("Breite ÷ t bei T", fmt(w), help="Median über alle Läufe der Breite, geteilt durch t. Schwelle der Zweiteilung: 0,30.")
m3.metric("Reichweite ÷ t bei T", fmt(reach), help="Median über alle Läufe des größten Abstands von der Mitte, geteilt durch t. 1,00 heißt Lichtgeschwindigkeit.")
m4.metric("Mittlerer Hamming-Abstand bei T", fmt(float(view.ham[Tv]), 1), help="Mittlere Zahl der Zellen mit Unterschied.")
st.markdown("**Raum-Zeit-Bild eines Laufs** (die Zeit läuft nach unten)")
run_max = settings.runs
st.session_state["ear_run_shown"] = int(min(max(st.session_state.get("ear_run_shown", 1), 1), run_max))
run_shown = st.number_input("Lauf im Bild (Nummer)", 1, run_max, key="ear_run_shown", step=1, help="Nur das Bild zeigt einen einzelnen Lauf; Kennzahlen und Kurven gelten für alle Läufe.")
st.plotly_chart(V.build_spacetime(settings.rule, view.x0[int(run_shown) - 1], Tv), width="stretch", key="spacetime_chart")
st.caption(
    "Links der ungestörte Lauf (schwarz = Zustand 1, weiß = 0), rechts die Zellen, in denen der gestörte Lauf abweicht (rot). Gestrichelt: der Lichtkegel, außerhalb von ±t kann es keinen Unterschied geben. "
    "Der Ausschnitt zeigt nur die Umgebung der Mitte; gerechnet wird der ganze Ring."
)
st.plotly_chart(V.build_curves(view), width="stretch", key="curves_chart")
st.caption("Breite: durchgezogen Median über alle Läufe (Läufe ohne Unterschied zählen 0), gestrichelt Median nur über Läufe mit Unterschied. Reichweite: gepunktet die Lichtgeschwindigkeit.")

st.markdown("## ❓ Kernfrage: Breitet diese Regel die Störung aus, und wie?")
kind_perm = K.permutative_kind(settings.rule)
kind, text = E.verdict_rule(
    settings.rule, settings.p, settings.L, Tv, settings.runs, float(view.surv[Tv]), w, w_half, reach, v_left, v_right, kind_perm,
    float(view.right_edge_is_t[Tv]), float(view.left_edge_is_t[Tv]),
)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2: alle 256 Regeln ---------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Alle 256 Regeln, zwei Gruppen nach Breite")
st.markdown(
    "Für jede der 256 Regeln dieselben Zufallskonfigurationen, Breite ÷ t bei einer festen Zeit. **Zwei Zählungen** zur Wahl: Läufe ohne Unterschied mitzählen (Median über alle Läufe) oder nur Läufe mit Unterschied. "
    "Die Zahl vor dem Doppelpunkt sind die **schmalen** Regeln, die dahinter die **breiten**."
)
with st.expander("Live messen: alle 256 Regeln mit eigenen Werten (rund 3 Sekunden bei der Voreinstellung)"):
    d = C.E2_LIVE_DEFAULT
    c1, c2, c3 = st.columns(3)
    lv_L = c1.slider("Ringlänge L", 100, 600, d["L"], step=50, key="ear_e2_L")
    lv_T = c2.slider("Zeit T", 10, 299, d["T"], key="ear_e2_T")
    lv_runs = c3.slider("Läufe", 20, 300, d["runs"], step=10, key="ear_e2_runs")
    c4, c5 = st.columns(2)
    lv_p = c4.slider("Anfangsdichte p", 0.0, 1.0, d["p"], step=0.05, key="ear_e2_p", format="%.2f")
    lv_seed = c5.number_input("Zufalls-Seed", 0, C.SEED_MAX, d["seed"], step=1, key="ear_e2_seed")
    lv_Teff = E.effective_T(int(lv_L), int(lv_T))
    lv_work = int(lv_L) * lv_Teff * int(lv_runs)
    if lv_Teff < int(lv_T):
        st.warning(f"T = {int(lv_T)} passt nicht auf den Ring der Länge {int(lv_L)}; gerechnet wird mit T = {lv_Teff}.")
    too_big = lv_work > C.E2_LIVE_MAX_WORK
    if too_big:
        st.warning(f"Läufe × L × T = {lv_work:,} liegt über der Grenze {C.E2_LIVE_MAX_WORK:,} für die Live-Rechnung (alle 256 Regeln, ein Kern); bitte eine der eingefrorenen Messungen A bis D nutzen.".replace(",", "."))
    if st.button("▶ Alle 256 Regeln jetzt messen", disabled=too_big, key="ear_e2_go"):
        with st.spinner(f"Messe 256 Regeln × {int(lv_runs)} Läufe × {int(lv_L)} Zellen × {lv_Teff} Schritte (rund 3 Sekunden bei der Voreinstellung, bei größeren Werten mehr) …"):
            res, secs = _live_all_rules(int(lv_L), lv_Teff, int(lv_runs), round(float(lv_p), 2), int(lv_seed))
        st.session_state["ear_e2_live"] = dict(L=int(lv_L), T=lv_Teff, runs=int(lv_runs), p=round(float(lv_p), 2), seed=int(lv_seed), rules=res, seconds=secs)
        st.session_state["ear_e2_source"] = "Live"
    if "ear_e2_live" in st.session_state:
        lv = st.session_state["ear_e2_live"]
        st.caption(f"Letzte Live-Messung: L {lv['L']}, T {lv['T']}, {lv['runs']} Läufe, Anfangsdichte {fmt(lv['p'])}, Zufalls-Seed {lv['seed']}; Wanduhr {fmt(lv['seconds'], 1)} s (ein Kern, dieser Rechner).")

sources = list(C.CONFIGS) + (["Live"] if "ear_e2_live" in st.session_state else [])
if st.session_state.get("ear_e2_source") not in sources:
    st.session_state["ear_e2_source"] = "A"
src = st.selectbox("Messung", sources, key="ear_e2_source", format_func=lambda k: "Live-Messung (eigene Werte, oben)" if k == "Live" else C.CONFIG_LABEL[k])
if src == "Live":
    lv = st.session_state["ear_e2_live"]
    t2 = lv["T"]
    rules2 = lv["rules"]
    label2 = f"Live (L {lv['L']}, {lv['runs']} Läufe, Anfangsdichte {fmt(lv['p'])})"
else:
    tab2 = E.load_table(src)
    opts = _time_options(tab2.cfg)
    t2 = st.selectbox("Messzeit t", opts, index=len(opts) - 1, key=f"ear_e2_time_{src}")
    rules2 = tab2.at(t2)
    label2 = f"Messung {src} (L {tab2.cfg['L']}, {tab2.cfg['runs']} Läufe, Anfangsdichte {fmt(tab2.cfg['p'])})"
c_thr, c_sw = st.columns(2)
thr2 = c_thr.slider("Schwelle für Breite ÷ t", 0.05, 0.95, C.SPLIT_THR, step=0.05, key="ear_e2_thr", format="%.2f")
all_runs = c_sw.toggle("Läufe ohne Schaden mitzählen (Median über alle Läufe)", value=True, key="ear_e2_all", help="Aus: der Median der Breite nur über Läufe mit mindestens einem Unterschied.")
sp_all = E.split_by_width(rules2, t2, thr2, False)
sp_dam = E.split_by_width(rules2, t2, thr2, True)
sp = sp_all if all_runs else sp_dam
k1, k2 = st.columns(2)
k1.metric("Alle Läufe (Läufe ohne Unterschied zählen 0)", f"{sp_all.counts[0]} : {sp_all.counts[1]}", help="schmal : breit")
k2.metric("Nur Läufe mit Unterschied", f"{sp_dam.counts[0]} : {sp_dam.counts[1]}", help="schmal : breit")
sc_col, hi_col = st.columns(2)
sc_col.plotly_chart(V.build_split_scatter(rules2, t2, sp.ratios, thr2, set(sp.broad)), width="stretch", key="split_scatter")
hi_col.plotly_chart(V.build_split_hist(sp.ratios, thr2, t2), width="stretch", key="split_hist")
st.caption("Links: jede Regel ein Punkt (Kreis = schmal, Raute = breit). Rechts: Zahl der Regeln je Klasse der Breite ÷ t (logarithmische Achse); bei Anfangsdichte 0,5 und t = 60, 120 oder 240 ist die Lücke zwischen den Gruppen leer (Messungen A, C), bei anderen Einstellungen siehe die Zahlen unter dem Diagramm (größter schmaler, kleinster breiter Wert).")
kind, text = E.verdict_split(label2, sp, not all_runs, thr2)
getattr(st, kind)(text)
if src in ("B", "D"):
    ref = {"B": "A", "D": "C"}[src]
    tref = E.load_table(ref)
    if t2 in tref.times:
        spr = E.split_by_width(tref.at(t2), t2, thr2, not all_runs)
        only_here = sorted(set(sp.broad) - set(spr.broad))
        only_there = sorted(set(spr.broad) - set(sp.broad))
        st.info(
            f"Gegenüber Messung {ref} (gleiche Ringlänge und Zeit, Anfangsdichte 0,5): {spr.counts[0]} : {spr.counts[1]}. Breit nur bei Anfangsdichte {fmt(tab2.cfg['p'])}: {only_here if only_here else 'keine'}; "
            f"breit nur bei 0,5: {only_there if only_there else 'keine'}. Die Zweiteilung ist ein Befund über das Maß Breite bei **dieser** Anfangsdichte."
        )

st.markdown("---")

# --- Experiment 3: die Falle „Klasse IV“ ---------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Die Falle, wie viele Regeln sind „Klasse IV“?")
st.markdown(
    "Wolframs vier Klassen sind **informell** (I homogen, II einfach oder periodisch, III pseudozufällig, IV wechselwirkende Strukturen). Die **Messregel v1** macht daraus eine Zählung: "
    "**I**, wenn die ungestörte Konfiguration in mindestens der Hälfte der Läufe homogen ist; sonst **II** bei Breite ÷ t < 0,1; sonst **III** bei Überlebensrate ≥ s und Breite ÷ t ≥ b; sonst **IV**. "
    "Das sind **Klassen der Messregel, nicht Wolframs Klassen**; s und b sind frei wählbar, und die IV-Menge ist der Rest."
)
src3 = st.selectbox("Messung", list(C.CONFIGS), key="ear_e3_source", format_func=lambda k: C.CONFIG_LABEL[k])
tab3 = E.load_table(src3)
opts3 = _time_options(tab3.cfg)
t3 = st.selectbox("Messzeit t", opts3, index=len(opts3) - 1, key=f"ear_e3_time_{src3}")
s3, b3 = st.columns(2)
s_thr = s3.slider("Überlebensschwelle s", 0.5, 0.99, C.SURV_THR, step=0.01, key="ear_e3_s", format="%.2f")
b_thr = b3.slider("Breiteschwelle b (Breite ÷ t ab …)", 0.3, 0.9, C.BROAD_THR, step=0.05, key="ear_e3_b", format="%.2f")
rules3 = tab3.at(t3)
cl3 = E.classify_all(rules3, t3, round(float(s_thr), 2), round(float(b_thr), 2))
grid3 = E.iv_grid(rules3, t3)
cells3 = {r: E.class_cells(rules3, t3, r) for r in C.IV_NAMED}
cnt3 = {c: sum(1 for v in cl3.values() if v == c) for c in ("I", "II", "III", "IV")}
st.plotly_chart(V.build_iv_grid(grid3, (round(float(s_thr), 2), round(float(b_thr), 1))), width="stretch", key="iv_grid")
st.caption("Zahl der Regeln in Klasse IV je Zelle des Rasters aus Überlebens- und Breiteschwelle (die Zahl steht in der Zelle; rot umrandet: die gewählten Schwellen, falls sie auf dem Raster liegen).")
rows3 = [
    {"Regel": r, "Klasse bei diesen Schwellen": cl3[r], "Überlebensrate": rules3[r]["surv"], "Breite ÷ t": rules3[r]["wmed"] / t3, "Rasterzellen III": cells3[r]["III"], "Rasterzellen IV": cells3[r]["IV"]}
    for r in C.IV_NAMED
]
st.dataframe(rows3, hide_index=True, column_config={"Überlebensrate": st.column_config.NumberColumn(format="%.2f"), "Breite ÷ t": st.column_config.NumberColumn(format="%.3f")})
st.caption("Die vier Regeln der Standardzählung für Wolframs Klasse IV (nach Martínez 2013). Zahl der Regeln je Klasse bei den gewählten Schwellen: " + ", ".join(f"{c}: {n}" for c, n in cnt3.items()) + ".")
sp3 = E.split_by_width(rules3, t3)
kind, text = E.verdict_iv(f"Messung {src3}", t3, round(float(s_thr), 2), round(float(b_thr), 2), cl3, grid3, cells3, sp3.counts)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4: bewiesen statt gemessen -------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Bewiesen statt gemessen, permutative Regeln")
st.markdown(
    "Eine Regel ist **linkspermutativ**, wenn das Kippen des linken Nachbarn die Ausgabe **immer** kippt, wie auch Mitte und rechter Nachbar stehen (rechtspermutativ entsprechend). "
    "Dann liegt die äußere Kante des Schadens in **jedem** Lauf bei genau t (Induktion über die Schritte). Das folgt aus der Tabelle, es ist keine Messung; die Messung prüft nur, ob die Demo es einhält."
)
groups = E.permutative_groups()
tabA = E.load_table("A")
spA = E.split_by_width(tabA.at(120), 120)
perm_broad = [r for r in groups["union"] if r in spA.broad]
perm_narrow = [r for r in groups["union"] if r not in spA.broad]
st.markdown(
    f"Aufgezählt: **{len(groups['left'])}** linkspermutative, **{len(groups['right'])}** rechtspermutative, **{len(groups['both'])}** beides ({', '.join(map(str, groups['both']))}), zusammen **{len(groups['union'])}** Regeln. "
    f"In Messung A (t = 120) haben davon **{len(perm_broad)}** Breite ÷ t ≥ 0,3 und **{len(perm_narrow)}** darunter ({', '.join(map(str, perm_narrow))}): "
    "die vier Verschiebungsregeln 15, 85, 170 und 240 schieben einen einzelnen Unterschied mit Lichtgeschwindigkeit weiter (Breite 1); "
    "bei den vier übrigen (154, 166, 180, 210) ist in dieser Messung der mittlere Hamming-Abstand nur 1,02 bis 1,04, der Median der Breite also ebenfalls 1."
)
e4_rule = int(st.number_input("Regel", 0, 255, 30, key="ear_e4_rule", step=1, help="Eine beliebige Regel; Vorschläge: 30, 154, 170 (permutativ), 110 (nicht)."))
kind4 = K.permutative_kind(e4_rule)
tbl4 = K.rule_table(e4_rule)
st.dataframe(
    [{"links": (i >> 2) & 1, "Mitte": (i >> 1) & 1, "rechts": i & 1, "neu": int(tbl4[i])} for i in range(7, -1, -1)],
    hide_index=True,
)
st.caption(f"Wahrheitstabelle der Regel {e4_rule} (Zeile `lcr` → neuer Zustand). Art: **{kind4}permutativ**." if kind4 != "keins" else f"Wahrheitstabelle der Regel {e4_rule}. Weder links- noch rechtspermutativ.")
with st.spinner("Messe die Regel an Messung A (L 500, 300 Läufe, Anfangsdichte 0,5, bis t = 120) …"):
    v4 = _view(E.Settings(e4_rule, 0.5, 500, 120, 300, SEED_A))
st.plotly_chart(V.build_edges(v4), width="stretch", key="edges_chart")
st.caption("Mittlere Lage der äußersten Unterschiede (nur Läufe mit Unterschied) gegen t; gestrichelt der Lichtkegel ±t.")
w4 = v4.width[120] / 120
r4 = v4.reach[120] / 120
kind, text = E.verdict_permutative(e4_rule, kind4, w4, r4, float(v4.right_edge_is_t[120]), float(v4.left_edge_is_t[120]), 300, 120)
getattr(st, kind)(text)
if e4_rule in (90, 150):
    form = [K.additive_damage_cells(e4_rule, t) for t in range(1, 121)]
    ok = bool(np.all(v4.ham_min[1:] == form) and np.all(v4.ham_max[1:] == form))
    st.info(
        f"Regel {e4_rule} ist additiv (XOR): der Schaden hängt nicht vom Hintergrund ab. Nach der Formel hat er bei t = 120 genau **{form[119]}** Zellen"
        + (" (Regel 90: 2 hoch der Binärquersumme von t)" if e4_rule == 90 else " (ungerade Koeffizienten von (x⁻¹ + 1 + x)^t modulo 2)")
        + f"; gemessen ist der Hamming-Abstand in {'**allen** 300 Läufen und allen 120 Schritten genau gleich der Formel' if ok else 'mindestens einem Lauf oder Schritt ungleich der Formel (Fehler der Demo)'}."
    )

st.markdown("---")

# --- Experiment 5: was sagt s1 voraus? -----------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Was sagt die Ein-Schritt-Empfindlichkeit voraus?")
st.markdown(
    "Die **Ein-Schritt-Empfindlichkeit s1** ist die Summe über die drei Eingänge der Wahrscheinlichkeit, dass das Kippen des Eingangs die Ausgabe kippt (bei Anfangsdichte 1/2, exakt als Bruch). "
    "Sie ist der erste Schritt der Schadenausbreitung; ob sie **vorhersagt**, welche Regeln breit werden, ist die Frage. Daneben: die **exakte Aufzählung** des mittleren Schadens für t = 1 bis 4 gegen die Messung."
)
s1 = E.s1_all()
mean_s1 = sum(s1.values()) / 256
rows5 = E.s1_cross_table(tabA.at(120), 120)
e5_rule = int(st.number_input("Regel", 0, 255, 184, key="ear_e5_rule", step=1))
e5_p = st.radio("Anfangsdichte für Aufzählung und Messung", [0.5, 0.2], horizontal=True, key="ear_e5_p", format_func=lambda x: fmt(x, 1))
tab5 = E.load_table("A" if e5_p == 0.5 else "B")
ex5 = E.load_exact(e5_p)
pts = [(ex5[r][t][0], tab5.rules[r][t]["ham_mean"], f"Regel {r}, t = {t}") for r in range(256) for t in range(1, C.EXACT_TMAX + 1)]
zs = E.z_exact_vs_measured(tab5, ex5)
n_big = sum(1 for _, _, z in zs if abs(z) > 3)
c5a, c5b = st.columns(2)
c5a.plotly_chart(V.build_s1_bars(rows5), width="stretch", key="s1_bars")
c5b.plotly_chart(V.build_exact_vs_measured(pts), width="stretch", key="exact_scatter")
st.caption("Links: je Wert von s1 die Zahl der Regeln, getrennt nach breit und schmal (Messung A, t = 120, Schwelle 0,3). Rechts: exakter gegen gemessener mittlerer Hamming-Abstand, 256 Regeln × 4 Schritte.")
st.dataframe(
    [
        {"t": t, "exakt": ex5[e5_rule][t][0], "gemessen": tab5.rules[e5_rule][t]["ham_mean"], "Standardfehler": tab5.rules[e5_rule][t]["ham_se"],
         "z": (tab5.rules[e5_rule][t]["ham_mean"] - ex5[e5_rule][t][0]) / tab5.rules[e5_rule][t]["ham_se"] if tab5.rules[e5_rule][t]["ham_se"] > 0 else None}
        for t in range(1, C.EXACT_TMAX + 1)
    ],
    hide_index=True,
    column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("exakt", "gemessen", "Standardfehler", "z")},
)
st.caption(
    f"Regel {e5_rule}: s1 = {s1[e5_rule]}. Mittel von s1 über alle 256 Regeln: {mean_s1}. Messung {'A' if e5_p == 0.5 else 'B'} ({fmt(e5_p, 1)}): bei {n_big} von {len(zs)} Vergleichen (Regel × Schritt, nur Regeln mit Streuung) ist |z| > 3. "
    "Alle Regeln sehen dieselben Startkonfigurationen, die Vergleiche sind nicht unabhängig."
)
kind, text = E.verdict_s1(rows5, e5_rule, s1[e5_rule], e5_rule in spA.broad)
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wo es steht |
|---|---|---|
| **Ring, T höchstens L/2 - 1** | Darüber wickelt sich der Lichtkegel um den Ring; die Demo rechnet dann nur bis L/2 - 1 und sagt es. | Seitenleiste |
| **Nur Radius 1, zwei Zustände** | Regeln mit größerer Nachbarschaft oder mehr Zuständen sind nicht gemessen. | Experiment 1 bis 5 |
| **Anfangsdichte 0,5 und 0,2** | Die Zweiteilung nach Breite ist bei 0,2 eine andere (Experiment 2, Messung B und D); „die Klasse einer Regel“ gibt es nur für (Regel, Anfangsdichte). | Experiment 2 und 3 |
| **Breite als Median über alle Läufe** | Zählt man nur Läufe mit Schaden, ändern sich die Zahlen bei kurzer Zeit (Schalter in Experiment 2). | Experiment 2 |
| **Messregel v1 = Klassen der Messregel** | Wolframs Klassen sind informell; die Messregel liefert für Klasse IV nur einen Restbehälter, dessen Größe an Schwellen und Zeit hängt. | Experiment 3 |
| **Zeit bis 299 Schritte** (eingefroren bis 240) | Die Kantengeschwindigkeiten von Regel 110 und 54 sind in den Zeitfenstern 60 bis 120 und 120 bis 240 verschieden (Messung A gegen C); ob die Breite von 110 unter 0,3 fällt, ist nicht gemessen. | Experiment 1 |
| **Regel 184** | Ob der Schaden bei Dichte 0,5 beschränkt bleibt oder langsam weiterwächst, ist nicht entschieden. Fluss und Fundamentaldiagramm gehören in die Demo nagel-schreckenberg-demo derselben Reihe, nicht hierher. | Experiment 1 |
| **Hamming-Abstand zweier Läufe** | Bagnoli, Rechtman und Ruffo (1992) nutzen die Boolesche Ableitung, ein anderes Maß; es wird **nicht** gerechnet, ein Lyapunov-Exponent steht hier nirgends. | Einleitung |
| **Zufallsstarts** | Regel 110 ist universell (Cook): auf dem unendlichen Gitter, mit periodischem Hintergrund und sorgfältig gewählter Anfangsbedingung. **Nichts** darüber, was Zufallsstarts leisten. | Experiment 3 |
"""
)
st.markdown(
    """
**Literatur** (Culik und Yu nach Martínez, das Original ist nicht gelesen): Die **Zugehörigkeit zu den formalisierten Klassen von Culik und Yu (1988) ist unentscheidbar**; das gilt für die formalen Klassen über alle Zellularautomaten.
Für eine **einzelne** der 256 Regeln ist die Zuordnung eine endliche, nur nicht formal definierte Tatsache. Umkehrbarkeit ist bei einer Dimension entscheidbar, ab zwei Dimensionen nicht (Kari). Die Standardzählung 8 / 65 / 11 / 4 der Klassen (Martínez) summiert sich zu 88, der Zahl der Äquivalenzklassen, **nicht** zu 256, und ist keine Messung.
Eine Aussage über **reale** Systeme folgt aus keinem dieser Befunde: es ist ein Modell auf einem Ring mit Zufallsstarts.
    """
)

st.markdown("---")

# --- Mathematik ----------------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wie-weit-reicht-eine-stoerung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind eine Regelnummer $R$, ein Ring mit $L$ Zellen, eine Anfangsdichte $p$, $N$ Läufe und eine Zeit $T$. Gesucht ist, wie sich der Schaden $D_t$ (die Zellen, in denen der gestörte vom ungestörten Lauf abweicht) mit der Zeit entwickelt: ob er überlebt, wie breit er wird und wie weit er reicht.

| Symbol | Bedeutung |
|---|---|
| $x_i^t$, $y_i^t$ | Zustand der Zelle $i$ nach $t$ Schritten im ungestörten und im gestörten Lauf |
| $f_R$ | Regelfunktion mit 8 Einträgen |
| $D_t$ | Menge der Zellen, in denen die beiden Läufe verschieden sind |
| $H_t$ | Zahl der Zellen in $D_t$ (Hamming-Abstand) |
| $B_t$, $\tilde B_t$ | Breite eines Laufs und Median der Breite über alle Läufe |
| $A_t$ | Reichweite: größter Abstand eines Unterschieds von der gekippten Zelle |
| $S_t$ | Anteil der Läufe, in denen nach $t$ Schritten noch ein Unterschied besteht |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/wie-weit-reicht-eine-stoerung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben:** eine Regelnummer $R \in \{0, \dots, 255\}$, eine Ringlänge $L$, eine Anfangsdichte $p$, eine Zahl $N$ von Läufen und eine Zeit $T \le L/2 - 1$. **Gesucht:** der Schaden $D_t$ und die Kennzahlen der Experimente.

| Symbol | Bedeutung |
|---|---|
| $x_i^t \in \{0,1\}$ | Zustand der Zelle $i$ (modulo $L$) nach $t$ Schritten |
| $f_R$ | Regelfunktion, Tabelle mit 8 Einträgen |
| $y^t$ | gestörter Lauf, $y^0$ = $x^0$ mit gekippter Mittelzelle $m$ |
| $D_t$ | Menge der Zellen mit $x_i^t \ne y_i^t$ |
| $\ell_t, r_t$ | kleinster und größter Index in $D_t$ (Abstand zur Mittelzelle $m$) |

**Regel und Schritt.**

$$f_R(l, c, r) = \left\lfloor R / 2^{4l + 2c + r} \right\rfloor \bmod 2, \qquad x_i^{t+1} = f_R\left(x_{i-1}^t,\, x_i^t,\, x_{i+1}^t\right)$$

**Schaden, Breite, Reichweite** (je Lauf; bei $D_t = \emptyset$ sind beide 0, und dieser Lauf zählt in den Medianen mit 0):

$$H_t = |D_t|, \qquad B_t = r_t - \ell_t + 1, \qquad A_t = \max\left(|\ell_t - m|,\; |r_t - m|\right)$$

**Überlebensrate** $S_t$ und Breite $\tilde B_t$ als Median über alle $N$ Läufe:

$$S_t = \frac{\#\{\text{Läufe mit } D_t \ne \emptyset\}}{N}, \qquad \tilde B_t = \operatorname{median}_{\text{Läufe}}\, B_t$$

**Zweiteilung:** schmal, wenn $\tilde B_t / t < 0{,}3$, sonst breit. **Lichtkegel:** $D_t \subseteq \{m - t, \dots, m + t\}$.

**Messregel v1.** $h$ sei der Anteil der Läufe mit homogener ungestörter Konfiguration bei $t$:

$$\text{Klasse} = \begin{cases} \mathrm{I} & h \ge 0{,}5 \\ \mathrm{II} & \text{sonst, } \tilde B_t / t < 0{,}1 \\ \mathrm{III} & \text{sonst, } S_t \ge s \text{ und } \tilde B_t / t \ge b \\ \mathrm{IV} & \text{sonst} \end{cases}$$

**Permutativ.** $R$ ist linkspermutativ, wenn $f_R(1, c, r) \ne f_R(0, c, r)$ für alle $c, r$ gilt; dann liegt $r_t = m + t$ in jedem Lauf mit $D_t \ne \emptyset$. Rechtspermutativ entsprechend mit $\ell_t = m - t$.

**Ein-Schritt-Empfindlichkeit** (die anderen beiden Eingänge unabhängig mit Wahrscheinlichkeit $p$ im Zustand 1):

$$s_1(R, p) = \sum_{j \in \{l, c, r\}} \Pr\left[\, f_R(\dots, \bar{a}_j, \dots) \ne f_R(\dots, a_j, \dots) \,\right]$$

**Exakter mittlerer Schaden** auf der unendlichen Geraden: $D_t$ hängt nur von den $4t + 1$ Startzellen um die Mitte ab; mit $k(a)$ = Zahl der Einsen von $a \in \{0,1\}^{4t+1}$:

$$\mathbb{E}\, H_t = \sum_{a \in \{0,1\}^{4t+1}} p^{k(a)} (1-p)^{4t+1-k(a)}\; H_t(a)$$

**Regel 90** (additiv): $D_t$ ist das Polynom $(x^{-1} + x)^t$ modulo 2, seine Zellenzahl ist $2^{s_2(t)}$ mit der Binärquersumme $s_2(t)$ (Lucas); Regel 150 entsprechend mit $(x^{-1} + 1 + x)^t$.

**Literatur.** Bagnoli, Rechtman, Ruffo (1992), Phys. Lett. A 172, 34 (Schadenausbreitung, Boolesche Ableitung; gelesen ist die arXiv-Fassung cond-mat/9811159). Culik, Yu (1988), Complex Systems 2, 177–190 (formale Klassen, unentscheidbar; nicht gelesen, nach Martínez). Cook (2004), Complex Systems 15, 1–40 (Regel 110 universell; Einleitung gelesen). Martínez (arXiv 1306.5577; Zählung 8/65/11/4; Klassentabelle gelesen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
