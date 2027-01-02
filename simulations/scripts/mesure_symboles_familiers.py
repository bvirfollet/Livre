"""Combien de descriptions (triplets de valeurs) ont un symbole, selon σ et la période d'oubli (Journal §72).

Cellule d'un triplet v : +1 à chaque scène qui le contient (un instant sur deux est une scène) ; tous les T instants
× γ, coupée sous τ. Symbole créé quand la force atteint σ, gardé tant que la cellule vit.

Usage : OMP_NUM_THREADS=1 python scripts/mesure_symboles_familiers.py
"""
import json
from pathlib import Path

import numpy as np

import banc_E1_n8 as b

INSTANTS, PART_SCENES, GAMMA, TAU, GRAINE = 3000, 0.5, 0.5, 0.3, 60001
PERIODES, SEUILS, MONDES = (50, 200, 800, 0), (2, 3, 5, 10, 20, 40), 200                    # période 0 : sans oubli
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "mesure_symboles_familiers.json"


def monde(graine, periode):
    J = b.monde(graine)
    cible, temoin, ref, _ = b.banc(J)
    items = (cible | temoin).sum(axis=1)                                # items par description
    rng = np.random.default_rng([graine, 72])
    f, symbole = np.zeros(448), np.zeros((len(SEUILS), 448), bool)
    pas = periode or INSTANTS
    for _ in range(INSTANTS // pas):
        etats = rng.multinomial(rng.binomial(pas, PART_SCENES), J)
        f += b.M @ etats
        symbole |= f >= np.array(SEUILS)[:, None]
        if periode:
            f *= GAMMA
            mortes = f < TAU
            f[mortes] = 0
            symbole[:, mortes] = False
    p = b.M @ J                                                          # P(v)
    return [(s.sum(), p[s].sum() / p.sum(), items[s].sum() / items.sum()) for s in symbole], int((f > 0).sum())


def main():
    res = []
    for periode in PERIODES:
        R = [monde(GRAINE + w, periode) for w in range(MONDES)]
        vivantes = float(np.mean([r[1] for r in R]))
        for i, sigma in enumerate(SEUILS):
            A = np.array([r[0][i] for r in R], float)
            nb, vecu, items = A.mean(axis=0)
            res.append({"periode": periode, "sigma": sigma, "cellules_vivantes": vivantes, "symboles": nb,
                        "part_du_vecu": vecu, "part_des_questions": items,
                        "symboles_q10_q90": np.percentile(A[:, 0], (10, 90)).tolist()})
            print(f"T {periode:4d} σ {sigma:2d} | cellules vivantes {vivantes:5.0f} | symboles {nb:5.0f} sur 448 "
                  f"({res[-1]['symboles_q10_q90'][0]:.0f}-{res[-1]['symboles_q10_q90'][1]:.0f}) | part du vécu "
                  f"{vecu:.2f} | part des questions du banc {items:.2f}", flush=True)
        OUT.write_text(json.dumps({"mondes": MONDES, "graine": GRAINE, "instants": INSTANTS, "resultats": res}, indent=1))


if __name__ == "__main__":
    main()
