"""Plotly-Abbildungen (alle Achsen fest, `fixedrange`; Farben nie allein: Beschriftung, Markenform und Legende zeigen die Information mit)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import ear_constants as C
import ear_core as K


def _fix(fig, height):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=50, b=45), legend=dict(orientation="h", y=-0.2))
    return fig


def window(L: int, T: int) -> int:
    """Halbbreite des gezeigten Ausschnitts um die Mittelzelle: T plus Rand, höchstens (L - 1) // 2."""
    return min(T + 8, (L - 1) // 2)


def build_spacetime(rule: int, x_row: np.ndarray, T: int) -> go.Figure:
    """Raum-Zeit-Bild eines Laufs: links die ungestörte Konfiguration (schwarz = 1), rechts der Unterschied zum gestörten Lauf (rot = Unterschied)."""
    L = x_row.shape[0]
    c0 = L // 2
    a, b = K.spacetime_pair(x_row, rule, T, c0)
    hw = window(L, T)
    cols = np.arange(c0 - hw, c0 + hw + 1)
    xs = cols - c0
    diff = (a ^ b)[:, cols]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Ungestörter Lauf (schwarz = Zustand 1, weiß = 0)", "Unterschied zum gestörten Lauf (rot = Unterschied)"), horizontal_spacing=0.08)
    fig.add_trace(go.Heatmap(z=a[:, cols], x=xs, y=np.arange(T + 1), colorscale=[[0, "#ffffff"], [1, C.COLOR_STATE]], showscale=False, zmin=0, zmax=1,
                             hovertemplate="Schritt %{y}, Zelle %{x}: Zustand %{z}<extra></extra>", name="Zustand"), row=1, col=1)
    fig.add_trace(go.Heatmap(z=diff, x=xs, y=np.arange(T + 1), colorscale=[[0, "#ffffff"], [1, C.COLOR_DAMAGE]], showscale=False, zmin=0, zmax=1,
                             hovertemplate="Schritt %{y}, Zelle %{x}: Unterschied %{z}<extra></extra>", name="Unterschied"), row=1, col=2)
    for col in (1, 2):
        fig.add_trace(go.Scatter(x=[0, -T], y=[0, T], mode="lines", line=dict(color="#7f7f7f", dash="dash", width=1), name="Lichtkegel (Zelle = ±t)", showlegend=(col == 1)), row=1, col=col)
        fig.add_trace(go.Scatter(x=[0, T], y=[0, T], mode="lines", line=dict(color="#7f7f7f", dash="dash", width=1), showlegend=False), row=1, col=col)
        fig.update_xaxes(title_text="Zelle relativ zur gekippten Mitte", range=[-hw - 0.5, hw + 0.5], row=1, col=col)
        fig.update_yaxes(title_text="Schritt t" if col == 1 else None, range=[T + 0.5, -0.5], row=1, col=col)
    return _fix(fig, 430)


def build_curves(view) -> go.Figure:
    """Vier Kurven gegen t: Überlebensrate, mittlerer Hamming-Abstand, Breite und Reichweite (mit Lichtgeschwindigkeit als Bezugslinie)."""
    t = view.t
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Überlebensrate (Anteil der Läufe mit Unterschied)", "Mittlerer Hamming-Abstand (Zellen)",
                                                         "Breite (Zellen)", "Reichweite (größter Abstand von der Mitte)"), vertical_spacing=0.2, horizontal_spacing=0.1)
    fig.add_trace(go.Scatter(x=t, y=view.surv, mode="lines", line=dict(color=C.COLOR_LINE), name="Überlebensrate", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=view.ham, mode="lines", line=dict(color=C.COLOR_LINE), name="Hamming-Abstand", showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=t, y=view.width, mode="lines", line=dict(color=C.COLOR_LINE), name="Median über alle Läufe"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=view.width_surv, mode="lines", line=dict(color=C.COLOR_LINE2, dash="dash"), name="Median nur über Läufe mit Schaden"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=0.3 * t, mode="lines", line=dict(color="#7f7f7f", dash="dot"), name="Schwelle 0,3 · t"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t, y=view.reach, mode="lines", line=dict(color=C.COLOR_LINE), name="Reichweite (Median über alle Läufe)", showlegend=False), row=2, col=2)
    fig.add_trace(go.Scatter(x=t, y=t, mode="lines", line=dict(color="#7f7f7f", dash="dot"), name="Lichtgeschwindigkeit (Reichweite = t)", showlegend=False), row=2, col=2)
    fig.update_xaxes(title_text="Schritt t", row=2)
    fig.update_yaxes(range=[0, 1.05], row=1, col=1)
    return _fix(fig, 560)


def build_edges(view) -> go.Figure:
    """Mittlere Kantenlage (nur Läufe mit Unterschied) links und rechts gegen t, mit den Lichtkegelkanten ±t als Bezug."""
    t = view.t
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=view.right_mean, mode="lines", line=dict(color=C.COLOR_LINE), name="rechte Kante (mittlere Lage)"))
    fig.add_trace(go.Scatter(x=t, y=-view.left_mean, mode="lines", line=dict(color=C.COLOR_LINE2), name="linke Kante (mittlere Lage)"))
    fig.add_trace(go.Scatter(x=t, y=t, mode="lines", line=dict(color="#7f7f7f", dash="dot"), name="Lichtkegel +t"))
    fig.add_trace(go.Scatter(x=t, y=-t, mode="lines", line=dict(color="#7f7f7f", dash="dash"), name="Lichtkegel -t"))
    fig.update_xaxes(title_text="Schritt t")
    fig.update_yaxes(title_text="Zelle relativ zur Mitte")
    return _fix(fig, 340)


def build_split_scatter(rules_t: dict, t: int, ratios: dict, thr: float, broad: set) -> go.Figure:
    """Streudiagramm: Überlebensrate (x) gegen Breite ÷ t (y) für alle 256 Regeln; schmal = Kreis, breit = Raute (Form und Farbe), Schwelle als Linie."""
    fig = go.Figure()
    for name, sel, color, sym in (("schmal (unter der Schwelle)", [r for r in rules_t if r not in broad], C.COLOR_NARROW, "circle"),
                                  ("breit (ab der Schwelle)", [r for r in rules_t if r in broad], C.COLOR_BROAD, "diamond")):
        fig.add_trace(go.Scatter(
            x=[rules_t[r]["surv"] for r in sel], y=[ratios[r] for r in sel], mode="markers", marker=dict(color=color, symbol=sym, size=7, opacity=0.75), name=f"{name}: {len(sel)} Regeln",
            text=[f"Regel {r}" for r in sel], hovertemplate="%{text}<br>Überlebensrate %{x:.2f}<br>Breite ÷ t %{y:.3f}<extra></extra>",
        ))
    fig.add_hline(y=thr, line=dict(color="#7f7f7f", dash="dash"), annotation_text=f"Schwelle {thr:.2f}".replace(".", ","), annotation_position="top left")
    fig.update_xaxes(title_text="Überlebensrate bei t", range=[-0.03, 1.03])
    fig.update_yaxes(title_text=f"Breite ÷ t bei t = {t}")
    return _fix(fig, 400)


def build_split_hist(ratios: dict, thr: float, t: int) -> go.Figure:
    """Histogramm der Breite ÷ t über die 256 Regeln (Klassenbreite 0,05); eine leere Stelle zwischen den Gruppen ist die Lücke."""
    vals = np.array(list(ratios.values()))
    top = max(2.0, float(np.ceil(vals.max() / 0.05) * 0.05))
    edges = np.arange(0.0, top + 0.05, 0.05)
    cnt, _ = np.histogram(vals, bins=edges)
    mids = edges[:-1] + 0.025
    fig = go.Figure(go.Bar(x=mids, y=cnt, width=0.045, marker_color=[C.COLOR_BROAD if m >= thr else C.COLOR_NARROW for m in mids], name="Zahl der Regeln",
                           hovertemplate="Breite ÷ t um %{x:.3f}: %{y} Regeln<extra></extra>"))
    fig.add_vline(x=thr, line=dict(color="#7f7f7f", dash="dash"), annotation_text="Schwelle", annotation_position="top")
    fig.update_xaxes(title_text=f"Breite ÷ t bei t = {t} (Klassen der Breite 0,05)")
    fig.update_yaxes(title_text="Zahl der Regeln", type="log")
    return _fix(fig, 330)


def build_iv_grid(grid: dict, current: tuple) -> go.Figure:
    """Zahl der IV-Regeln je Zelle des Schwellenrasters, als Zahl in der Zelle (nicht nur Farbe); die gewählte Zelle ist umrandet."""
    z = [[grid[(s, b)] for b in C.BROAD_GRID] for s in C.SURV_GRID]
    fig = go.Figure(go.Heatmap(z=z, x=[f"{b:.1f}".replace(".", ",") for b in C.BROAD_GRID], y=[f"{s:.2f}".replace(".", ",") for s in C.SURV_GRID], colorscale="Blues", showscale=False,
                               text=[[str(v) for v in row] for row in z], texttemplate="%{text}", hovertemplate="Breiteschwelle %{x}, Überlebensschwelle %{y}: %{z} Regeln<extra></extra>"))
    s, b = current
    if s in C.SURV_GRID and b in C.BROAD_GRID:
        i, j = C.SURV_GRID.index(s), C.BROAD_GRID.index(b)
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line=dict(color=C.COLOR_DAMAGE, width=3))
    fig.update_xaxes(title_text="Breiteschwelle (Breite ÷ t ab …)", type="category")
    fig.update_yaxes(title_text="Überlebensschwelle", type="category")
    return _fix(fig, 330)


def build_s1_bars(rows: list) -> go.Figure:
    """Je Wert von s1 die Zahl der Regeln, getrennt in breit und schmal nach Breite (Zahl über dem Balken)."""
    labels = [str(v) for v, _, _ in rows]
    broad = [b for _, _, b in rows]
    narrow = [n - b for _, n, b in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=narrow, name="schmal nach Breite", marker_color=C.COLOR_NARROW, text=narrow, textposition="inside"))
    fig.add_trace(go.Bar(x=labels, y=broad, name="breit nach Breite", marker_color=C.COLOR_BROAD, text=broad, textposition="inside", marker_pattern_shape="/"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Ein-Schritt-Empfindlichkeit s1 (Bruch)", type="category")
    fig.update_yaxes(title_text="Zahl der Regeln")
    return _fix(fig, 330)


def build_exact_vs_measured(points: list) -> go.Figure:
    """Messung (y) gegen exakten Wert (x) des mittleren Hamming-Abstands für Regel x t = 1..4; Diagonale = Übereinstimmung."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    top = max(xs + ys + [1.0]) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color="#7f7f7f", dash="dot"), name="Messung = exakt"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(color=C.COLOR_LINE, size=5, opacity=0.6), name="Regel x Schritt", text=[p[2] for p in points],
                             hovertemplate="%{text}<br>exakt %{x:.3f}, gemessen %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="exakter mittlerer Hamming-Abstand", range=[0, top])
    fig.update_yaxes(title_text="gemessen (Mittel über die Läufe)", range=[0, top])
    return _fix(fig, 360)
