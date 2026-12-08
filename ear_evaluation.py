"""Auswertung: eingefrorene Messreihen laden, Zweiteilung nach Breite, Klassen der Messregel, Permutativität, Empfindlichkeit, Verdikte.

Alle Verdikte sind reine Funktionen `verdict_*(...) -> (Art, Text)` (Art = Name einer `st`-Funktion); jede Zahl im Text kommt aus den übergebenen Werten.
Zähleinheiten: Schritt t, Zelle, Lauf; die Breite ist der Median über **alle** Läufe (Läufe ohne Unterschied zählen 0), sofern nicht „nur Läufe mit Schaden“ dasteht."""

import json
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

import ear_constants as C
import ear_core as K

DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------- Eingefrorene Messreihen
@dataclass(frozen=True)
class Table:
    """Eine eingefrorene Messreihe: Konfiguration, Messzeiten und je Regel und Schritt die Felder `K.FIELDS` (bzw. die in `fields` genannten)."""

    name: str
    cfg: dict
    times: tuple
    fields: tuple
    rules: dict  # {Regel: {t: {Feld: Wert}}}

    def at(self, t: int) -> dict:
        """{Regel: Felder} bei Schritt t."""
        return {r: v[t] for r, v in self.rules.items()}


@lru_cache(maxsize=None)
def _load_json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _to_table(name: str, d: dict) -> Table:
    fields = tuple(d["fields"])
    rules = {int(r): {int(t): dict(zip(fields, vals)) for t, vals in per.items()} for r, per in d["rules"].items()}
    return Table(name, d["cfg"], tuple(d["times"]), fields, rules)


@lru_cache(maxsize=None)
def load_table(name: str) -> Table:
    """Eingefrorene Messreihe A, B, C oder D (alle 256 Regeln, `data/schaden_tabellen.json`)."""
    return _to_table(name, _load_json("schaden_tabellen.json")[name])


@lru_cache(maxsize=None)
def load_robust(name: str) -> Table:
    """Wiederholungen mit anderen Zufalls-Seeds (`data/robust.json`): A2, A3, L1 bis L5 (Live-Größe von E2)."""
    return _to_table(name, _load_json("robust.json")["tables"][name])


@lru_cache(maxsize=None)
def load_exact(p: float) -> dict:
    """Exakte Aufzählung ({Regel: {t: (mittlerer Hamming-Abstand, Überlebenswahrscheinlichkeit)}}) für p = 0,5 oder 0,2 (`data/exakt.json`)."""
    d = _load_json("exakt.json")[f"{p:.1f}"]
    return {int(r): {int(t): tuple(v) for t, v in per.items()} for r, per in d.items()}


# ---------------------------------------------------------------- Zweiteilung nach Breite
@dataclass(frozen=True)
class Split:
    t: int
    thr: float
    only_damaged: bool
    narrow: tuple          # Regeln mit Breite ÷ t < thr
    broad: tuple           # Regeln mit Breite ÷ t >= thr
    ratios: dict           # {Regel: Breite ÷ t}
    narrow_max: float      # größter Wert unter der Schwelle (0, wenn keiner)
    broad_min: float       # kleinster Wert ab der Schwelle (nan, wenn keiner)
    narrow_max_rule: int
    broad_min_rule: int

    @property
    def counts(self) -> tuple:
        return len(self.narrow), len(self.broad)

    @property
    def narrow_max_cells(self) -> float:
        return self.narrow_max * self.t


def width_ratio(stats: dict, t: int, only_damaged: bool = False) -> float:
    """Breite ÷ t: Median über alle Läufe (Standard) oder nur über Läufe mit Unterschied."""
    return stats["wmed_surv" if only_damaged else "wmed"] / t


def split_by_width(rules_t: dict, t: int, thr: float = C.SPLIT_THR, only_damaged: bool = False) -> Split:
    """Die 256 Regeln nach Breite ÷ t < thr (schmal) gegen >= thr (breit); `rules_t` = {Regel: Felder} bei Schritt t."""
    ratios = {r: width_ratio(s, t, only_damaged) for r, s in rules_t.items()}
    narrow = tuple(sorted(r for r, v in ratios.items() if v < thr))
    broad = tuple(sorted(r for r, v in ratios.items() if v >= thr))
    nm = max(narrow, key=lambda r: (ratios[r], -r)) if narrow else -1
    bm = min(broad, key=lambda r: (ratios[r], r)) if broad else -1
    return Split(t, thr, only_damaged, narrow, broad, ratios, ratios[nm] if narrow else 0.0, ratios[bm] if broad else float("nan"), nm, bm)


# ---------------------------------------------------------------- Klassen der Messregel und Schwellenraster
def classify_all(rules_t: dict, t: int, surv_thr: float = C.SURV_THR, broad_thr: float = C.BROAD_THR) -> dict:
    """Messregel v1 für alle Regeln bei Schritt t: {Regel: "I" | "II" | "III" | "IV"}; die Homogenität der ungestörten Konfiguration gilt bei demselben t."""
    return {
        r: K.classify_v1(s["homog"], s["surv"], s["wmed"] / t, hom_thr=C.HOM_THR, narrow_thr=C.NARROW_THR, broad_thr=broad_thr, surv_thr=surv_thr)
        for r, s in rules_t.items()
    }


def iv_grid(rules_t: dict, t: int) -> dict:
    """Zahl der Regeln in Klasse IV je Zelle des Schwellenrasters: {(Überlebensschwelle, Breiteschwelle): n}; 6 mal 4 = 24 Zellen."""
    return {(s, b): sum(1 for v in classify_all(rules_t, t, s, b).values() if v == "IV") for s in C.SURV_GRID for b in C.BROAD_GRID}


def class_cells(rules_t: dict, t: int, rule: int) -> dict:
    """In wie vielen der 24 Rasterzellen hat die Regel welche Klasse: {"I": n, "II": n, "III": n, "IV": n}."""
    out = {"I": 0, "II": 0, "III": 0, "IV": 0}
    for s in C.SURV_GRID:
        for b in C.BROAD_GRID:
            out[classify_all({rule: rules_t[rule]}, t, s, b)[rule]] += 1
    return out


# ---------------------------------------------------------------- Permutative Regeln
def permutative_groups() -> dict:
    """Aufgezählt: linkspermutative, rechtspermutative, beides, zusammen (28 Regeln)."""
    kinds = {r: K.permutative_kind(r) for r in range(256)}
    lp = tuple(r for r, k in kinds.items() if k in ("links", "beides"))
    rp = tuple(r for r, k in kinds.items() if k in ("rechts", "beides"))
    both = tuple(r for r, k in kinds.items() if k == "beides")
    union = tuple(sorted(set(lp) | set(rp)))
    return dict(left=lp, right=rp, both=both, union=union)


# ---------------------------------------------------------------- Empfindlichkeit s1 und exakte Aufzählung gegen Messung
def s1_all(p: Fraction = Fraction(1, 2)) -> dict:
    return {r: K.sensitivity(r, p) for r in range(256)}


def s1_cross_table(rules_t: dict, t: int, thr: float = C.SPLIT_THR) -> list:
    """Kreuztabelle s1 gegen breit: [(s1, Zahl der Regeln, davon breit nach Breite)] aufsteigend nach s1 (Messung `rules_t` bei Schritt t)."""
    s1 = s1_all()
    sp = split_by_width(rules_t, t, thr)
    rows = []
    for v in sorted(set(s1.values())):
        rs = [r for r in range(256) if s1[r] == v]
        rows.append((v, len(rs), sum(1 for r in rs if r in sp.broad)))
    return rows


def z_exact_vs_measured(table: Table, exact: dict, tmax: int = C.EXACT_TMAX) -> list:
    """z = (Messung - exakt) ÷ Standardfehler des mittleren Hamming-Abstands für Regel x t = 1..tmax; Regeln ohne Streuung (Standardfehler 0) bleiben aus."""
    zs = []
    for r in range(256):
        for t in range(1, tmax + 1):
            s = table.rules[r][t]
            if s["ham_se"] > 0:
                zs.append((r, t, (s["ham_mean"] - exact[r][t][0]) / s["ham_se"]))
    return zs


# ---------------------------------------------------------------- Live-Messung einer Regel (Experimente 1 und 4)
@dataclass(frozen=True)
class Settings:
    rule: int = C.DEFAULT_RULE
    p: float = C.DEFAULT_P
    L: int = C.DEFAULT_L
    T: int = C.DEFAULT_T
    runs: int = C.DEFAULT_RUNS
    seed: int = C.DEFAULT_SEED


def effective_T(L: int, T: int) -> int:
    """Größtes T, das auf dem Ring der Länge L ohne Umlauf des Lichtkegels gerechnet wird: min(T, L/2 - 1)."""
    return min(T, L // 2 - 1)


@dataclass(frozen=True)
class RuleView:
    """Ergebnis von `rule_view`: Kurven über t = 0..T (Länge T + 1) und Kennzahlen bei T."""

    settings: Settings
    T: int
    t: np.ndarray
    surv: np.ndarray
    ham: np.ndarray
    width: np.ndarray           # Median über alle Läufe
    width_surv: np.ndarray      # Median nur über Läufe mit Schaden
    reach: np.ndarray
    left_mean: np.ndarray
    right_mean: np.ndarray
    right_edge_is_t: np.ndarray
    left_edge_is_t: np.ndarray
    ham_min: np.ndarray         # kleinster / größter Hamming-Abstand über die Läufe
    ham_max: np.ndarray
    homog: float
    x0: np.ndarray              # Startkonfigurationen (Läufe x L)


def rule_view(s: Settings) -> RuleView:
    """Rechnet den Schaden der Regel für alle Schritte t = 1..T (T höchstens L/2 - 1); t = 0: ein Unterschied, Breite 1, Reichweite 0."""
    T = effective_T(s.L, s.T)
    x0 = K.start_configs(s.seed, s.runs, s.L, s.p)
    m = K.damage_curves(s.rule, x0, T)

    def col(key, first):
        return np.array([first] + [m[t][key] for t in range(1, T + 1)], dtype=float)

    return RuleView(
        s, T, np.arange(T + 1), col("surv", 1.0), col("ham_mean", 1.0), col("wmed", 1.0), col("wmed_surv", 1.0), col("reach_med", 0.0),
        col("left_mean", 0.0), col("right_mean", 0.0), col("right_edge_is_t", 0.0), col("left_edge_is_t", 0.0), col("ham_min", 1.0), col("ham_max", 1.0),
        float(m[T]["homog"]), x0,
    )


def edge_speed(mean_edge: np.ndarray, T: int) -> float:
    """Mittlere Geschwindigkeit einer Kante (Zellen je Schritt) von t = T/2 bis T aus der mittleren Kantenlage der Läufe mit Unterschied."""
    h = T // 2
    return float((mean_edge[T] - mean_edge[h]) / (T - h))


# ---------------------------------------------------------------- Alle Zahlen der README in einer Datei (data/messungen.json)
def class_sizes() -> dict:
    """Äquivalenzklassen unter Spiegelung und Komplement: Zahl der Klassen und ihre Größen (aufgezählt)."""
    classes = {K.equivalence_class(r) for r in range(256)}
    sizes = sorted(len(c) for c in classes)
    return dict(klassen=len(classes), groesse1=sizes.count(1), groesse2=sizes.count(2), groesse4=sizes.count(4))


def rule_facts(tab: Table, rule: int, t: int) -> dict:
    """Kennzahlen einer Regel bei t und t/2 (Kantengeschwindigkeit von t/2 bis t)."""
    s, h = tab.rules[rule][t], tab.rules[rule][t // 2]
    half = t // 2
    return dict(
        surv=s["surv"], w_over_t=s["wmed"] / t, w_over_t_half=h["wmed"] / half, reach_over_t=s["reach_med"] / t, ham=s["ham_mean"], ham_se=s["ham_se"],
        v_left=(s["left_mean"] - h["left_mean"]) / (t - half), v_right=(s["right_mean"] - h["right_mean"]) / (t - half),
        left_over_t=s["left_mean"] / t, right_over_t=s["right_mean"] / t,
    )


def build_messungen() -> dict:
    """Alle Zahlen, die die README und die Texte der App nennen, aus den eingefrorenen Messreihen (Erzeuger: tools/ear_make_tables.py summary).
    tests/test_claims.py rechnet jede dieser Zahlen unabhängig nach und vergleicht mit der Datei."""
    m: dict = {}
    tabs = {n: load_table(n) for n in "ABCD"}
    for n, tab in tabs.items():
        T = tab.cfg["T"]
        for t in sorted(set(tab.times) & {30, 60, T}):
            for od in (False, True):
                sp = split_by_width(tab.at(t), t, C.SPLIT_THR, od)
                m[f"split/{n}/t{t}/{'schaden' if od else 'alle'}"] = dict(
                    schmal=len(sp.narrow), breit=len(sp.broad), narrow_max=round(sp.narrow_max, 6), narrow_max_zellen=sp.narrow_max_cells, narrow_max_regel=sp.narrow_max_rule,
                    broad_min=round(sp.broad_min, 6), broad_min_regel=sp.broad_min_rule,
                )
        m[f"iv/{n}"] = {}
        for t in sorted(set(tab.times) & {60, T // 2, T}):
            cl = classify_all(tab.at(t), t)
            g = iv_grid(tab.at(t), t)
            m[f"iv/{n}"][str(t)] = dict(
                raster_min=min(g.values()), raster_max=max(g.values()), standard_iv=sorted(r for r, c in cl.items() if c == "IV"),
                klassen={c: sum(1 for v in cl.values() if v == c) for c in ("I", "II", "III", "IV")},
                zellen={str(r): class_cells(tab.at(t), t, r) for r in C.IV_NAMED}, genannte={str(r): cl[r] for r in C.IV_NAMED},
            )
    for ref, other in (("A", "B"), ("C", "D")):
        T = tabs[ref].cfg["T"]
        a, b = split_by_width(tabs[ref].at(T), T), split_by_width(tabs[other].at(T), T)
        m[f"wechsel/{other}_gegen_{ref}"] = dict(nur_dort=sorted(set(a.broad) - set(b.broad)), nur_hier=sorted(set(b.broad) - set(a.broad)))
    for name in ("B", "D"):
        tab = tabs[name]
        m[f"p02/{name}"] = {str(r): {str(t): dict(w_over_t=tab.rules[r][t]["wmed"] / t, surv=tab.rules[r][t]["surv"]) for t in (16, 30, 60, 120) if t in tab.times} for r in (106, 120, 183)}
        if 240 in tab.times:
            for r in (106, 120, 183):
                m[f"p02/{name}"][str(r)]["240"] = dict(w_over_t=tab.rules[r][240]["wmed"] / 240, surv=tab.rules[r][240]["surv"])
    g = permutative_groups()
    spA = split_by_width(tabs["A"].at(120), 120)
    spB = split_by_width(tabs["B"].at(120), 120)
    m["perm"] = dict(
        links=len(g["left"]), rechts=len(g["right"]), beides=list(g["both"]), zusammen=len(g["union"]),
        breit_A=sum(1 for r in g["union"] if r in spA.broad), schmal_A=[r for r in g["union"] if r not in spA.broad], schmal_B=[r for r in g["union"] if r not in spB.broad],
        breit_nicht_perm_A=len([r for r in spA.broad if r not in g["union"]]),
        reichweite_gleich_t=all(tabs[n].rules[r][tabs[n].cfg["T"]]["reach_med"] == tabs[n].cfg["T"] for n in "ABCD" for r in g["union"] if tabs[n].rules[r][tabs[n].cfg["T"]]["surv"] > 0),
    )
    m["reichweite"] = {}
    for n in "ABC":
        T = tabs[n].cfg["T"]
        rt = tabs[n].at(T)
        sp = split_by_width(rt, T)
        weit = [r for r in range(256) if rt[r]["reach_med"] / T >= 0.5]
        m["reichweite"][n] = dict(
            weit=len(weit), weit_und_schmal=len([r for r in weit if r in sp.narrow]),
            breit_aber_nah=sorted(r for r in sp.broad if rt[r]["reach_med"] / T < 0.5),
        )
    m["regel184_hamming"] = {n: {str(t): [tabs[n].rules[184][t]["ham_mean"], tabs[n].rules[184][t]["ham_se"]] for t in (16, tabs[n].cfg["T"])} for n in "ACBD"}
    m["klassen"] = class_sizes()
    m["regeln"] = {f"{n}/{r}": rule_facts(tabs[n], r, tabs[n].cfg["T"]) for n in "ABCD" for r in (110, 30, 54, 184, 90, 18, 170, 0, 193)}
    m["regel110_verlauf"] = {n: {str(t): tabs[n].rules[110][t]["wmed"] for t in tabs[n].times if t >= 16} for n in "AC"}
    m["s1"] = dict(mittel=str(sum(s1_all().values()) / 256), tabelle=[[str(v), n, b] for v, n, b in s1_cross_table(tabs["A"].at(120), 120)])
    m["exakt_gegen_messung"] = {}
    for p, name in ((0.5, "A"), (0.2, "B")):
        zs = [z for _, _, z in z_exact_vs_measured(tabs[name], load_exact(p))]
        m["exakt_gegen_messung"][name] = dict(vergleiche=len(zs), n_gross=sum(1 for z in zs if abs(z) > 3), max_abs=max(abs(z) for z in zs), sd=float(np.std(zs)))
    rob = _load_json("robust.json")
    m["robust_exakt"] = {}
    for p, rows in rob["exact_check"].items():
        new = rows[1:]
        m["robust_exakt"][p] = dict(
            seeds=len(new), n_gross=[r["n_big"] for r in new], sd=[r["sd"] for r in new], vergleiche=[r["n"] for r in new],
        )
    for name in ("A2", "A3", "L1", "L2", "L3", "L4", "L5"):
        tab = load_robust(name)
        T = tab.cfg["T"]
        for t in (60, T):
            for od in (False, True):
                sp = split_by_width(tab.at(t), t, C.SPLIT_THR, od)
                m[f"robust/{name}/t{t}/{'schaden' if od else 'alle'}"] = dict(
                    schmal=len(sp.narrow), breit=len(sp.broad), narrow_max_zellen=sp.narrow_max_cells, narrow_max=round(sp.narrow_max, 6), broad_min=round(sp.broad_min, 6),
                    gleiche_breite_menge_wie_A=sorted(sp.broad) == sorted(spA.broad),
                )
    return json.loads(json.dumps(m))


# ---------------------------------------------------------------- Verdikte (reine Funktionen)
def _pct(x: float) -> str:
    return f"{100 * x:.0f} %".replace(".", ",")


def fmt(x: float, nd: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{nd}f}".replace(".", ",")


_z = fmt


def verdict_rule(rule: int, p: float, L: int, T: int, runs: int, surv: float, w: float, w_half: float, reach: float, v_left: float, v_right: float,
                 kind: str, right_t: float, left_t: float) -> tuple:
    """Verdikt zu Experiment 1. w = Breite ÷ t bei T, w_half = Breite ÷ t bei T/2 (Median über alle Läufe), reach = Reichweite ÷ t bei T (Median über alle Läufe),
    v_left und v_right = Kantengeschwindigkeit von T/2 bis T (Läufe mit Unterschied), kind = permutative Art der Regel, right_t und left_t = Anteil aller Läufe,
    in denen die äußerste Kante bei genau +t bzw. -t liegt."""
    head = f"**Regel {rule}**, Anfangsdichte {_z(p)}, Ring der Länge {L}, bis t = {T}, {runs} Läufe: "
    if surv == 0:
        return "info", head + f"Bei t = {T} unterscheiden sich die beiden Läufe in **keinem** der {runs} Läufe mehr: die Störung ist erloschen, die Regel breitet sie in dieser Messung nicht aus."
    parts = [f"Bei t = {T} unterscheiden sich die beiden Läufe in **{_pct(surv)}** der Läufe."]
    narrow = w < C.SPLIT_THR
    parts.append(
        f"Breite ÷ t = **{_z(w)}** (Median über alle Läufe, Läufe ohne Unterschied zählen 0; bei t = {T // 2}: {_z(w_half)}): "
        f"**{'schmal' if narrow else 'breit'} nach Breite** (Schwelle {_z(C.SPLIT_THR, 1)})."
    )
    parts.append(f"Reichweite ÷ t = {_z(reach)} (Median über alle Läufe).")
    if narrow and reach >= 0.5:
        parts.append("Der Schaden bleibt schmal, **wandert** aber: Breite allein täuscht.")
    elif not narrow and reach < 0.5:
        parts.append("Der Schaden ist breit, erreicht aber im Median weniger als die halbe Lichtkegelweite.")
    fast = [name for name, v in (("links", v_left), ("rechts", v_right)) if v >= 0.995]
    parts.append(
        f"Kantengeschwindigkeit von t = {T // 2} bis {T} (Zellen je Schritt, positiv nach außen, nur Läufe mit Unterschied): links {_z(v_left)}, rechts {_z(v_right)}"
        + (f"; die Kante {' und '.join(fast)} läuft mit Lichtgeschwindigkeit (1,00)." if fast else "; keine Kante läuft mit Lichtgeschwindigkeit.")
    )
    if kind in ("links", "beides"):
        parts.append(f"Aus der Regeltabelle bewiesen (linkspermutativ): die rechte Kante liegt in jedem Lauf mit Unterschied bei genau t; gemessen in {_pct(right_t)} aller Läufe.")
    if kind in ("rechts", "beides"):
        parts.append(f"Aus der Regeltabelle bewiesen (rechtspermutativ): die linke Kante liegt in jedem Lauf mit Unterschied bei genau t; gemessen in {_pct(left_t)} aller Läufe.")
    parts.append("Aussage nur für diese Anfangsdichte, Ringlänge und Zeit.")
    return ("warning" if (narrow and reach >= 0.5) else "info"), head + " ".join(parts)


def verdict_split(name: str, sp: Split, only_damaged: bool, thr: float) -> tuple:
    """Verdikt zu Experiment 2: Zählung schmal : breit und die Lücke zwischen dem größten schmalen und dem kleinsten breiten Wert."""
    zaehl = "nur Läufe mit Schaden" if only_damaged else "alle Läufe, Läufe ohne Unterschied zählen 0"
    n, b = sp.counts
    gap = (
        f"Der größte Wert unter der Schwelle ist {_z(sp.narrow_max, 3)} (Regel {sp.narrow_max_rule}, {_z(sp.narrow_max_cells, 1)} Zellen), der kleinste darüber {_z(sp.broad_min, 3)} (Regel {sp.broad_min_rule})."
        if n and b
        else "Alle Regeln liegen auf derselben Seite der Schwelle."
    )
    text = f"**{name}**, Breite ÷ t bei t = {sp.t} (Median über {zaehl}): **{n} : {b}** (schmal : breit, Schwelle {_z(thr, 2)}). {gap}"
    return "success", text


def verdict_iv(name: str, t: int, s_thr: float, b_thr: float, classes: dict, grid: dict, named_cells: dict, split_counts: tuple) -> tuple:
    """Verdikt zu Experiment 3: wie viele Regeln heißen bei den gewählten Schwellen IV, wo stehen die vier Regeln der Standardzählung, wie breit streut die Zahl über das Raster."""
    iv = sorted(r for r, c in classes.items() if c == "IV")
    named = {r: classes[r] for r in C.IV_NAMED}
    named_iv = sorted(r for r, c in named.items() if c == "IV")
    lo, hi = min(grid.values()), max(grid.values())
    r110 = named_cells[110]
    text = (
        f"**{name}**, t = {t}, Überlebensschwelle {_z(s_thr)}, Breiteschwelle {_z(b_thr, 1)}: **{len(iv)}** Regeln heißen IV"
        + (f" ({', '.join(map(str, iv[:12]))}{', …' if len(iv) > 12 else ''})." if iv else ".")
        + f" Von den vier Regeln der Standardzählung ({', '.join(map(str, C.IV_NAMED))}) sind hier IV: {', '.join(map(str, named_iv)) if named_iv else 'keine'}; "
        + "Klassen: " + ", ".join(f"{r}: {c}" for r, c in named.items()) + "."
        + f" Im ganzen Raster (24 Zellen) schwankt die Zahl der IV-Regeln von {lo} bis {hi}; Regel 110 ist in {r110['III']} Zellen III und in {r110['IV']} Zellen IV."
        + f" Die Zweiteilung nach Breite ({split_counts[0]} : {split_counts[1]}) ändert sich mit diesen Reglern nicht."
    )
    if (s_thr, b_thr) == (C.SURV_THR, C.BROAD_THR) and not named_iv:
        text += " **Negativbefund:** bei den Standardschwellen findet die Messregel keine der vier Regeln als IV; die IV-Menge ist ein Restbehälter der Messregel."
        return "warning", text
    return "info", text


def verdict_permutative(rule: int, kind: str, ratio: float, reach_ratio: float, right_t: float, left_t: float, runs: int, t: int) -> tuple:
    """Verdikt zu Experiment 4: bewiesen (aus der Regeltabelle) gegen gemessen."""
    head = f"**Regel {rule}**, t = {t}, {runs} Läufe: "
    if kind == "keins":
        return "info", head + (
            f"Weder links- noch rechtspermutativ: aus der Tabelle folgt keine Kante bei genau t. Gemessen: Breite ÷ t = {_z(ratio, 3)}, Reichweite ÷ t = {_z(reach_ratio, 3)}; "
            f"rechte Kante bei genau +t in {_pct(right_t)}, linke bei genau -t in {_pct(left_t)} der Läufe."
        )
    seite = {"links": "rechte", "rechts": "linke", "beides": "rechte und die linke"}[kind]
    frac = {"links": right_t, "rechts": left_t, "beides": min(right_t, left_t)}[kind]
    text = (
        head + f"{kind}permutativ (aus der Tabelle bewiesen): die {seite} Kante liegt in jedem Lauf mit Unterschied bei genau t; gemessen in {_pct(frac)} aller Läufe. "
        f"Breite ÷ t = {_z(ratio, 3)}, Reichweite ÷ t = {_z(reach_ratio, 3)}."
    )
    if ratio < C.SPLIT_THR:
        text += " Breite ÷ t liegt unter 0,3 und die Kante läuft trotzdem mit Lichtgeschwindigkeit: **Breite allein täuscht.**"
        return "warning", text
    return "success", text


def verdict_s1(rows: list, rule: int, s1_rule: Fraction, broad: bool) -> tuple:
    """Verdikt zu Experiment 5: Kreuztabelle s1 gegen breit (Mittel von s1 über alle Regeln und die gewählte Regel)."""
    low = [(v, n, b) for v, n, b in rows if v <= Fraction(5, 4)]
    high = [(v, n, b) for v, n, b in rows if v >= Fraction(3, 2)]
    n_low, b_low = sum(n for _, n, _ in low), sum(b for _, _, b in low)
    n_high, b_high = sum(n for _, n, _ in high), sum(b for _, _, b in high)
    text = (
        f"s1 ≤ 1,25: {n_low} Regeln, davon {b_low} breit; s1 ≥ 1,5: {n_high} Regeln, davon {b_high} breit (Breite ÷ t ≥ 0,3, Messung A bei t = 120). "
        f"Regel {rule} hat s1 = {s1_rule} und ist {'breit' if broad else 'schmal'}: s1 schließt Regeln aus, sagt das Verhalten der übrigen aber nicht voraus."
    )
    return "info", text
