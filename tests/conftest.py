"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


@pytest.fixture
def ring8():
    """Ring aus 8 Zellen mit einer 1 in Zelle 3. Handrechnung Regel 110: 00110000, 01110000, 11010000 (Zelle 0 bis 7 von links)."""
    return [0, 0, 0, 1, 0, 0, 0, 0]


def step_python(x, rule):
    """Zweites Verfahren für die Orakel: Schritt auf dem Ring in reinem Python (Liste), Tabelle aus der Definition `Bit 4l + 2c + r der Regelnummer`."""
    n = len(x)
    return [(rule >> ((x[(i - 1) % n] << 2) | (x[i] << 1) | x[(i + 1) % n])) & 1 for i in range(n)]
