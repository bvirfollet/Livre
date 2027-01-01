"""Effet de distance du §56 à contexte-candidat égal (Journal §65). Mêmes mondes et mêmes tirages que le §56.

Les paires éloignées commencent plus près du contexte. On refait la différence (d = 3, 4 moins d = 2) sur les seules
questions à x = 2 ou 3, présents aux trois distances.

Usage : OMP_NUM_THREADS=1 python scripts/controle_x_egal_E5.py
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import couture_E5_urgence as u

RES = Path(__file__).resolve().parents[1] / "docs" / "results"
OUT = RES / "controle_x_egal_E5.json"


def monde(n, m, rho, graine):
    """La chaîne du §56 (construite et interrogée la première : mêmes tirages), question par question."""
    rng = np.random.default_rng(graine)
    chaine = u.c.vivre(u.Memoire(n, m, 9, rng, rho), u.k.CHAINE, rng)
    u.c.vivre(u.Memoire(n, m, 4, rng, rho), u.k.CYCLE4, rng)          # consomme les mêmes tirages que le §56
    u.c.vivre(u.Memoire(n, m, 8, rng, rho), u.k.DEUX, rng)
    q = {d: u.questions(chaine, [(0, x, x + d) for x in range(2, 8 - d)], u.e.g.GRAINS) for d in (2, 3, 4)}
    res = {}
    for j in u.URGENCES:
        juste = {d: u.sous_urgence(q[d], j)[0] for d in q}
        res[j] = (juste[2].mean(), np.concatenate([juste[3], juste[4]]).mean(),
                  juste[2][:2].mean(), np.concatenate([juste[3][:2], juste[4][:2]]).mean())
    return res


def mesurer(reglage):
    n, m, rho = reglage
    R = [monde(n, m, rho, [u.c.GRAINE, 55, w]) for w in range(u.c.MONDES)]
    tirages = np.random.default_rng(0).integers(0, len(R), (2000, len(R)))
    res = {"n": n, "m": m, "rho": rho}
    for j in u.URGENCES:
        A = np.array([r[j] for r in R])
        res[str(j)] = {}
        for nom, a, b in (("tous", 0, 1), ("x_egal", 2, 3)):
            diff = A[:, b] - A[:, a]
            res[str(j)][nom] = {"proches": float(A[:, a].mean()), "loin": float(A[:, b].mean()),
                                "bas": float(np.percentile(diff[tirages].mean(axis=1), 2.5))}
    return res


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else []
    faits = {(r["n"], r["m"], r["rho"]) for r in res}
    reste = [(n, m, rho) for n in u.e.DIMS for m in u.e.BATTEMENTS for rho in u.e.PARTS if (n, m, rho) not in faits]
    total, debut = len(res) + len(reste), time.time()
    with Pool(10) as groupe:
        for r in groupe.imap_unordered(mesurer, reste):
            res.append(r)
            res.sort(key=lambda r: (r["n"], r["m"], r["rho"]))
            OUT.write_text(json.dumps(res, indent=1))
            print(f"[{len(res)}/{total}] {time.time() - debut:.0f} s  n {r['n']} m {r['m']} rho {r['rho']}  "
                  + "  ".join(f"j{j} tous {r[str(j)]['tous']['bas']:+.3f} x égal {r[str(j)]['x_egal']['proches']:.2f}/"
                              f"{r[str(j)]['x_egal']['loin']:.2f}[{r[str(j)]['x_egal']['bas']:+.3f}]" for j in (1, 2, 3)),
                  flush=True)


if __name__ == "__main__":
    main()
