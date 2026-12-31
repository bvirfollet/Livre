"""Effet de K_ana sur la lecture de l'ordre dans la mémoire à phase (Journal §20). Exploratoire.

L'état évolue pendant une durée fixe T : ψ(T) ∝ exp((K − i)·H·T)·ψ0 ; K = 0 unitaire, K grand : relaxation.
Trois états de départ : indice (les deux éléments demandés), uniforme, spontané (aléatoire).
Mémoire : traces exactes, ou apprise en ligne avec gigue de phase (σ = 2, 200 contacts, sans résidu ; §19).
Évolution calculée par diagonalisation : approximation numérique provisoire.

Usage : OMP_NUM_THREADS=1 python scripts/explo_kana_ordre_E5.py
"""
import json
from pathlib import Path

import numpy as np

import explo_phase_ligne_E5 as m

T = 5.0
KS = (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 6.4)
MONDES = 400
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "explo_kana_ordre_E5.json"


def evoluer(H, psi0, K):
    lam, V = np.linalg.eigh(H)
    f = np.exp((K - 1j) * T * (lam - lam[-1]))        # facteur commun retiré (évite le débordement)
    psi = V @ (f * (V.conj().T @ psi0))
    return psi / np.linalg.norm(psi)


def marge(H, x, y, depart, K, rng):
    n = len(H)
    if depart == "indice":
        psi0 = np.zeros(n, complex)
        psi0[[x, y]] = 1
    elif depart == "uniforme":
        psi0 = np.ones(n, complex)
    else:
        psi0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    psi = evoluer(H, psi0 / np.linalg.norm(psi0), K)
    return np.imag(np.conj(psi[x]) * (H[x, y] - 1) * psi[y])


def juste(r):
    return 0.5 if abs(r) < 1e-12 else float(r > 0)


def mesure(sigma, depart, K):
    chaine = {k: [0.0, 0] for k in (1, 2, 3, 4)}
    cycle = [0.0, 0]
    for g in range(MONDES):
        rng = np.random.default_rng([g, 20])
        H = m.apprendre(m.CHAINE, 7, 200, sigma, 0.0, rng)
        for k in chaine:
            for x in range(1, 6 - k):
                chaine[k][0] += juste(marge(H, x, x + k, depart, K, rng))
                chaine[k][1] += 1
        H = m.apprendre(m.CYCLE, 3, 200, sigma, 0.0, rng)
        for x, y in m.CYCLE:
            cycle[0] += juste(marge(H, x, y, depart, K, rng))
            cycle[1] += 1
    return {"sigma": sigma, "depart": depart, "K": K, "chaine": {k: j / n for k, (j, n) in chaine.items()},
            "cycle": cycle[0] / cycle[1]}


def main():
    res = []
    for sigma in (0.0, 2.0):
        for depart in ("indice", "uniforme", "spontane"):
            print(f"--- traces {'exactes' if sigma == 0 else 'bruitées (σ=2)'}, départ {depart}", flush=True)
            for K in KS:
                r = mesure(sigma, depart, K)
                res.append(r)
                c = r["chaine"]
                print(f"  K {K:5.2f}  d=1 {c[1]:.2f}  d=2 {c[2]:.2f}  d=3 {c[3]:.2f}  d=4 {c[4]:.2f}  "
                      f"cycle {r['cycle']:.2f}", flush=True)
    OUT.write_text(json.dumps({"T": T, "mondes": MONDES, "resultats": res}, indent=1))


if __name__ == "__main__":
    main()
