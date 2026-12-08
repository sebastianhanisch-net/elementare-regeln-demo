"""Erzeugt die eingefrorenen Messreihen der Demo (Ordner data/) und prüft sie mit `--check`.

    python tools/ear_make_tables.py tables [--check]   schaden_tabellen.json: A, B, C, D (alle 256 Regeln, Läufe mit SplitMix64, Ring, eine gekippte Mittelzelle)
    python tools/ear_make_tables.py exact  [--check]   exakt.json: exakter mittlerer Schaden t = 1 bis 4 für p = 0,5 und 0,2 (17 Zellen aufgezählt)
    python tools/ear_make_tables.py robust [--check]   robust.json: Wiederholungen mit anderen Zufalls-Seeds (A2, A3, L1 bis L5) und der Vergleich exakt gegen Messung
    python tools/ear_make_tables.py summary [--check]  messungen.json: alle Zahlen der README aus den drei Dateien oben (ear_evaluation.build_messungen)

VORAB FESTGELEGT (vor dem ersten Lauf, Plan PLAN-02, Messregel v1 und Zweiteilung nach Breite ÷ t < 0,3 unverändert aus der Vormessung):
  Konfigurationen A bis D stehen in ear_constants.CONFIGS; je Regel dieselben Zufallskonfigurationen, Paar = Konfiguration mit gekippter Mittelzelle.
  Breite = Median über alle Läufe (Läufe ohne Unterschied zählen 0); Gegenstück „nur Läufe mit Schaden“ wird mitgespeichert.
  Zufall: SplitMix64 in Zählerform (ear_core.uniform_stream), im Test gegen ear_rng.SplitMix64 geprüft. Abstimmaufgabe (Schwellen) und Messaufgabe (Zählung)
  sind getrennt: die Schwellen kommen aus der Vormessung (Plan), die Zufalls-Seeds der Wiederholungen (A2, A3, L1 bis L5, Seeds des Vergleichs exakt gegen Messung) sind andere als die von A bis D.
  Erwartung (aus den Vormessungen des Plans, keine README-Zahlen): 216 : 40 bei p = 0,5, 219 : 37 (B) und 217 : 39 (D) bei p = 0,2; wird neu gemessen.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ear_constants as C  # noqa: E402
import ear_core as K  # noqa: E402
import ear_evaluation as E  # noqa: E402
import ear_exact as X  # noqa: E402

DATA = ROOT / "data"
ROUND = 10

# Wiederholungen mit anderen Zufalls-Seeds (nicht die von A bis D)
ROBUST = {
    "A2": dict(L=500, T=120, runs=300, p=0.5, seed=20261411, times=(60, 120)),
    "A3": dict(L=500, T=120, runs=300, p=0.5, seed=20261412, times=(60, 120)),
    **{f"L{i + 1}": dict(L=300, T=60, runs=60, p=0.5, seed=20261421 + i, times=(30, 60)) for i in range(5)},
}
ROBUST_FIELDS = ("surv", "wmed", "wmed_surv", "reach_med", "homog")
EXACT_SEEDS = {0.5: [C.CONFIGS["A"]["seed"]] + list(range(20261431, 20261441)), 0.2: [C.CONFIGS["B"]["seed"]] + list(range(20261441, 20261451))}


def _round(v):
    return round(float(v), ROUND)


def _table_json(cfg: dict, times, rules: dict, fields) -> dict:
    return dict(
        cfg={k: cfg[k] for k in ("L", "T", "runs", "p", "seed")},
        times=list(times),
        fields=list(fields),
        rules={str(r): {str(t): [_round(per[t][f]) for f in fields] for t in times} for r, per in rules.items()},
    )


def build_tables() -> dict:
    out = {}
    for name, cfg in C.CONFIGS.items():
        t0 = time.time()
        times = C.table_times(cfg["T"])
        rules = K.measure_rules(cfg["L"], cfg["T"], cfg["runs"], cfg["p"], cfg["seed"], times)
        out[name] = _table_json(cfg, times, rules, K.FIELDS)
        print(f"Messreihe {name}: {time.time() - t0:.1f} s (Wanduhr, ein Kern)", flush=True)
    return out


def build_exact() -> dict:
    out = {}
    for p in (0.5, 0.2):
        t0 = time.time()
        tab = X.exact_table(p, C.EXACT_TMAX)
        out[f"{p:.1f}"] = {str(r): {str(t): [_round(v[0]), _round(v[1])] for t, v in per.items()} for r, per in tab.items()}
        print(f"exakte Tabelle p = {p}: {time.time() - t0:.1f} s", flush=True)
    return out


def build_robust() -> dict:
    tables = {}
    for name, cfg in ROBUST.items():
        t0 = time.time()
        rules = K.measure_rules(cfg["L"], cfg["T"], cfg["runs"], cfg["p"], cfg["seed"], cfg["times"])
        tables[name] = _table_json(cfg, cfg["times"], rules, ROBUST_FIELDS)
        print(f"Wiederholung {name}: {time.time() - t0:.1f} s", flush=True)
    # exakt gegen Messung: t = 1..4, L = 500, 300 Läufe, je Zufalls-Seed alle 256 Regeln
    check = {}
    for p, seeds in EXACT_SEEDS.items():
        ex = E.load_exact(p) if (DATA / "exakt.json").exists() else {int(r): {int(t): tuple(v) for t, v in per.items()} for r, per in build_exact()[f"{p:.1f}"].items()}
        rows = []
        for seed in seeds:
            rules = K.measure_rules(500, 4, 300, p, seed, (1, 2, 3, 4))
            tab = E.Table("x", dict(L=500, T=4, runs=300, p=p, seed=seed), (1, 2, 3, 4), K.FIELDS, rules)
            zs = [z for _, _, z in E.z_exact_vs_measured(tab, ex)]
            import numpy as np

            zs = np.array(zs)
            rows.append(dict(seed=seed, n=int(zs.size), n_big=int((abs(zs) > 3).sum()), max_abs=_round(abs(zs).max()), mean=_round(zs.mean()), sd=_round(zs.std())))
        check[f"{p:.1f}"] = rows
        print(f"exakt gegen Messung p = {p}: fertig", flush=True)
    return dict(tables=tables, exact_check=check)


def build_summary() -> dict:
    return E.build_messungen()


BUILDERS = {"tables": ("schaden_tabellen.json", build_tables), "exact": ("exakt.json", build_exact), "robust": ("robust.json", build_robust), "summary": ("messungen.json", build_summary)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=list(BUILDERS))
    ap.add_argument("--check", action="store_true", help="neu rechnen und mit der Datei vergleichen, nichts schreiben")
    args = ap.parse_args()
    fname, build = BUILDERS[args.what]
    new = build()
    path = DATA / fname
    if args.check:
        old = json.loads(path.read_text(encoding="utf-8"))
        same = json.loads(json.dumps(new)) == old
        print(f"GESAMT: 1 Prüfungen, {0 if same else 1} Fehler ({fname} {'stimmt' if same else 'WEICHT AB'})")
        sys.exit(0 if same else 1)
    DATA.mkdir(exist_ok=True)
    path.write_text(json.dumps(new, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{path} geschrieben ({path.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
