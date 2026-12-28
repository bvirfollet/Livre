"""Garde-fous de l'étude H0 (§5). Aucun résultat de cloche n'est affiché."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import exp_etude_h0 as h
import exp_kana_optimal as x

SEED = 9950


def test_f1_reference_redonne_la_v2():
    ref = json.loads((ROOT / "docs/results/kana_optimal_v2_serie.json").read_text())["graines"][0]
    S = h.system(ref["seed"], np.diag(h.o.lam), 0.05)
    cues = h.cue_set(S, ref["seed"], 0.3)
    assert S["tau"] == pytest.approx(ref["tau"])
    assert cues["H"] == pytest.approx(ref["helstrom"])
    for i in (0, 12, 24):
        assert h.quantum(S, cues, x.C_GRID[i])["juste"] == pytest.approx(ref["quantique"][i]["juste"], abs=1e-8)
        assert h.classical(S, cues, x.C_GRID[i])["juste"] == pytest.approx(ref["classique"][i]["juste"], abs=1e-8)


def test_compression_des_indices_exacte():
    S = h.system(SEED, np.diag(h.o.lam), 0.05)
    cues = h.cue_set(S, SEED, 0.3)
    T = 10 * S["tau"]
    for c in (0.1, 3.0):
        P, N, _ = x.decide(S["H0"], S["XI"], cues["psi"], c / S["tau"], T)
        full = x.outcomes(P, N, cues["targets"])
        got = h.quantum(S, cues, c)
        assert got["juste"] == pytest.approx(full["juste"], abs=1e-9)
        assert got["juste_A"] == pytest.approx(full["juste_A"], abs=1e-9)
        assert got["fermeture"] < 1e-8


@pytest.mark.parametrize("family", h.FAMILIES)
def test_operateur_hermitien_meme_etendue(family):
    for seed in (SEED, SEED + 1):
        M = h.draw(family, seed)[0]
        ev = np.linalg.eigvalsh(M)
        assert np.allclose(M, M.conj().T)
        assert ev[-1] - ev[0] == pytest.approx(h.WIDTH)


@pytest.mark.parametrize("family", h.FAMILIES)
def test_helstrom_borne_tout_c(family):
    M, kappa, delta, sigma, perm, _ = h.draw(family, SEED)
    S = h.system(SEED, M, kappa, delta, perm)
    cues = h.cue_set(S, SEED, sigma)
    for c in (0.01, 1.0, 100.0):
        for f in (h.quantum, h.classical):
            assert f(S, cues, c)["juste"] <= cues["H"] + 1e-8


def test_flux_et_desordre_nuls_redonnent_le_carre():
    square = h.laplacian(h.square_edges())
    assert np.allclose(h.laplacian(h.square_edges(), h.flux_phases(0.0)), square)
    assert np.allclose(h.disordered(np.random.default_rng(0), 0.0), square)


def test_flux_uniforme_par_maille():
    L = h.laplacian(h.square_edges(), h.flux_phases(0.3))
    A = np.diag(np.diag(L)) - L
    for row in (0, 5):
        for col in (0, 7):
            i = row * 12 + col
            loop = A[i, i + 1] * A[i + 1, i + 13] * A[i + 13, i + 12] * A[i + 12, i]
            assert np.angle(loop * np.exp(-2j * np.pi * 0.3)) == pytest.approx(0, abs=1e-12)


def test_petit_monde_garde_le_nombre_de_liens():
    edges = h.small_world(np.random.default_rng(1), 0.3)
    assert len({frozenset(e) for e in edges}) == len(h.square_edges())
    assert all(i != j for i, j in edges)


def test_stade_niveaux_et_loi_de_weyl():
    lev = h.quarter_stadium_levels(1.0) * 40 ** 2
    assert len(lev) == 144 and np.all(np.diff(lev) >= -1e-9) and lev[0] > 0
    area, perim = 0.5 + np.pi / 4, 2 + 1.0 + np.pi / 2
    E = lev[99]
    assert (area * E - perim * np.sqrt(E)) / (4 * np.pi) == pytest.approx(100, rel=0.15)


def fake(juste, juste_A=0.8, fermeture=0.0):
    return dict(juste=juste, juste_A=juste_A, fermeture=fermeture)


def test_verdict_sur_cas_fabriques():
    assert h.bell(fake(0.70), fake(0.60), fake(0.55), 0.75)["cloche"]
    assert not h.bell(fake(0.64), fake(0.60), fake(0.55), 0.75)["cloche"]           # trop plat
    assert not h.bell(fake(0.70), fake(0.60), fake(0.67), 0.75)["cloche"]           # la marche classique suit
    assert not h.bell(fake(0.70, 0.70), fake(0.60, 0.80), fake(0.55), 0.75)["cloche"]  # veto sur A
    r = h.bell(fake(0.70), fake(0.60), fake(0.55), 0.62)
    assert not r["cloche"] and r["sans_marge"]
    assert h.bell(fake(0.70, fermeture=1e-3), fake(0.60), fake(0.55), 0.75)["mal_conditionne"]


def test_wilson_et_lecture():
    assert h.wilson(0, 100)[0] == 0 and h.wilson(0, 100)[1] == pytest.approx(0.037, abs=1e-3)
    assert [h.reading(k) for k in (0, 9, 10)] == ["non observée", "rare", "favorable"]


def test_recherche_respecte_la_borne():
    S, bound = h.base_system(SEED)
    rng = np.random.default_rng(0)
    for _ in range(5):
        m = h.clip(h.hermitian_direction(rng) * 2 * bound, bound)
        assert np.allclose(m, m.conj().T) and np.linalg.norm(m, 2) <= bound * (1 + 1e-12)
    assert np.allclose(h.modified(S, 0 * m)["H0"], S["H0"])


@pytest.mark.parametrize("family", ["F1", "F5", "F6"])
def test_pente_asymptotique_contre_calcul_direct(family):
    import diag_etude_h0 as d
    M, kappa, delta, sigma, perm, _ = h.draw(family, SEED)
    S = h.system(SEED, M, kappa, delta, perm)
    cues = h.cue_set(S, SEED, sigma)
    p_inf, a = d.slope(S, cues)
    c1, c2 = 1e5, 2e5
    p1, p2 = h.quantum(S, cues, c1)["juste"], h.quantum(S, cues, c2)["juste"]
    assert 2 * p2 - p1 == pytest.approx(p_inf, abs=1e-6)
    assert (p1 - p2) / (1 / c1 - 1 / c2) == pytest.approx(a, abs=2e-4)
