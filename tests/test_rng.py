"""Zufallsgenerator: Referenzfolge von SplitMix64, Zählerform gleich sequenzieller Form, Kopie gleich Vorlage (wenn das Website-Repo daneben liegt)."""

from pathlib import Path

import pytest

import ear_core as K
import ear_rng

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def test_referenzfolge_von_splitmix64_bei_zufalls_seed_null():
    g = ear_rng.SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_zaehlerform_gibt_dieselben_zahlen_wie_die_klasse_auch_bei_grossen_zufalls_seeds():
    for seed in (0, 1, 999_999_999, 2**63 + 5):
        g = ear_rng.SplitMix64(seed)
        assert [g.random() for _ in range(64)] == list(K.uniform_stream(seed, 64))


def test_gleiche_zufalls_seeds_gleiche_konfigurationen_andere_andere():
    a = K.start_configs(7, 5, 40, 0.5)
    assert (a == K.start_configs(7, 5, 40, 0.5)).all() and not (a == K.start_configs(8, 5, 40, 0.5)).all()


def test_dichte_der_startkonfigurationen_liegt_nahe_p():
    x = K.start_configs(20261208, 300, 500, 0.2)
    assert abs(x.mean() - 0.2) < 0.005          # 150.000 Zellen, Standardfehler 0,001
    assert K.start_configs(1, 3, 30, 0.0).sum() == 0 and K.start_configs(1, 3, 30, 1.0).sum() == 90


@pytest.mark.skipif(not VORLAGE.is_file(), reason="Website-Repo liegt nicht neben der Demo (z. B. in der CI)")
def test_kopie_ist_bytegleich_zur_vorlage():
    assert (ROOT / "ear_rng.py").read_bytes() == VORLAGE.read_bytes()
