"""Exakte Aufzählung des mittleren Schadens auf der unendlichen Geraden (kein Ring, keine Stichprobe).

Der Schaden nach t Schritten hängt nur von den 4t + 1 Zellen um die Mittelzelle ab (jeder Schritt braucht je einen Nachbarn mehr). Alle 2^(4t+1) Konfigurationen
werden aufgezählt und mit ihrer Wahrscheinlichkeit p^k (1-p)^(n-k) gewichtet (k = Zahl der Einsen). Für t <= 4 sind das 17 Zellen und 131 072 Konfigurationen."""

import numpy as np

from ear_core import rule_table


def _all_configs(n: int, p: float):
    idx = np.arange(1 << n, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    w = np.prod(np.where(bits == 1, p, 1.0 - p), axis=1)
    return bits, w


def exact_damage(rule: int, tmax: int, p: float, _cache=None) -> dict:
    """{t: (mittlerer Hamming-Abstand, Wahrscheinlichkeit eines Unterschieds)} für t = 1..tmax, Anfangsdichte p, eine gekippte Mittelzelle."""
    n = 4 * tmax + 1
    bits, w = _cache if _cache is not None else _all_configs(n, p)
    tb = rule_table(rule)
    x = bits.copy()
    y = bits.copy()
    y[:, n // 2] ^= 1
    out = {}
    for t in range(1, tmax + 1):
        x = tb[(x[:, :-2] << 2) | (x[:, 1:-1] << 1) | x[:, 2:]]
        y = tb[(y[:, :-2] << 2) | (y[:, 1:-1] << 1) | y[:, 2:]]
        h = (x ^ y).sum(axis=1)
        out[t] = (float((w * h).sum()), float((w * (h > 0)).sum()))
    return out


def exact_table(p: float, tmax: int = 4, rules=range(256)) -> dict:
    """exact_damage für alle genannten Regeln (die Konfigurationen und Gewichte werden einmal angelegt)."""
    cache = _all_configs(4 * tmax + 1, p)
    return {r: exact_damage(r, tmax, p, _cache=cache) for r in rules}
