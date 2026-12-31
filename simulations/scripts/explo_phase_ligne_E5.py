"""E5 en ligne : mémoire hermitienne à deux traces, erreurs issues de la gigue de phase (Journal §19). Exploratoire.

Chaque paire vécue « x puis y » porte la phase θ = ω·Δt, Δt variable. Trace rapide (s'efface) et résidu (s'accumule).
Un nœud par élément ; ψ calculé par diagonalisation et poids rapportés à leur moyenne : approximations numériques
provisoires (opérations globales).

Usage : OMP_NUM_THREADS=1 python scripts/explo_phase_ligne_E5.py
"""
import json
from pathlib import Path

import numpy as np

THETA = np.radians(15)        # phase moyenne ; la chaîne de 7 demande 6·θ < π
ETA = 0.1                     # effacement de la trace rapide
MONDES = 400
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "explo_phase_ligne_E5.json"
CHAINE = [(i, i + 1) for i in range(6)]
CYCLE = [(0, 1), (1, 2), (2, 0)]


def apprendre(aretes, n, contacts, sigma, residu, rng):
    """H après un flux de paires tirées au hasard, `contacts` par paire en moyenne."""
    rapide, lent = np.zeros((n, n), complex), np.zeros((n, n), complex)
    for k in rng.integers(0, len(aretes), contacts * len(aretes)):
        x, y = aretes[k]
        t = np.exp(1j * THETA * (1 + sigma * rng.standard_normal()))
        rapide *= 1 - ETA
        rapide[x, y] += ETA * (1 - residu) * t
        rapide[y, x] += ETA * (1 - residu) * np.conj(t)
        lent[x, y] += ETA * residu * t
        lent[y, x] += ETA * residu * np.conj(t)
    H = rapide + lent
    lies = np.abs(H) > 0
    return H / np.abs(H)[lies].mean()


def lire(H):
    v = np.linalg.eigh(H)[1][:, -1]
    return np.imag(v.conj()[:, None] * (H - 1) * v[None, :])


def mesure(contacts, sigma, residu):
    justes = {k: [0, 0] for k in (1, 2, 3, 4)}
    cycle = [0, 0]
    for g in range(MONDES):
        rng = np.random.default_rng([g, 19])
        R = lire(apprendre(CHAINE, 7, contacts, sigma, residu, rng))
        for k in justes:                                   # paires intérieures b..f
            for x in range(1, 6 - k):
                justes[k][0] += int(R[x, x + k] > 0)
                justes[k][1] += 1
        R = lire(apprendre(CYCLE, 3, contacts, sigma, residu, rng))
        cycle[0] += sum(int(R[x, y] > 0) for x, y in CYCLE)
        cycle[1] += 3
    return {"contacts": contacts, "sigma": sigma, "residu": residu,
            "chaine": {k: j / n for k, (j, n) in justes.items()}, "cycle": cycle[0] / cycle[1]}


def main():
    res = []
    for residu in (0.0, 0.3):
        for sigma in (1.0, 2.0, 4.0):
            for contacts in (5, 30, 200):
                r = mesure(contacts, sigma, residu)
                res.append(r)
                c = r["chaine"]
                print(f"résidu {residu:.1f}  σ {sigma:.0f}  contacts {contacts:4d}  chaîne d=1 {c[1]:.2f}  d=2 {c[2]:.2f}  "
                      f"d=3 {c[3]:.2f}  d=4 {c[4]:.2f}  cycle {r['cycle']:.2f}", flush=True)
    OUT.write_text(json.dumps({"theta_deg": 15, "eta": ETA, "mondes": MONDES, "resultats": res}, indent=1))


if __name__ == "__main__":
    main()
