"""Une seule loi : chaque cellule estime P(suite | parent, décalage), au taux de la part systématique de la surprise
(Journal §75-§76). Exploratoire.

    δ = x − w ; d ← d + η(δ − d) ; v ← v + η(δ² − v) ; α = max(1/n, Σd²/Σv) par parent ; w ← w + α δ

Témoins à mémoire égale : taux fixe, max(1/n, α₀), et comptage sans oubli (1/n).

Usage : OMP_NUM_THREADS=1 python scripts/loi_surprise.py
"""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import banc_E1_n8 as b
import cellules_conjonction as cc
import reserve_unique as ru

PHASE, PART_SCENES, SEUIL_LIEN, POINT = 3000, 0.5, 0.1, 300
GRILLE_ETA = GRILLE_FIXE = (0.003, 0.01, 0.02, 0.05, 0.1)
REGLAGE, EVALUATION = range(72001, 72011), range(73001, 73101)
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "loi_surprise.json"

PARENTS = len(cc.CLES)                                                             # contextes d'ordre 1 à 3
SUITES = np.vstack([b.X[:, a] == val for a in range(b.N) for val in (0, 1)]
                   + [b.X[:, b.F] .T * b.X[:, b.B].T]).astype(float).T             # 256 situations × (16 + 56)
PAR_FB = np.array([cc._cellule((f, 1), (bb, 1)) for f, bb in b.PAIRES])
PAR_B = np.array([cc.INDICE[(int(bb),), (1,)] for _, bb in b.PAIRES])
ENFANTS = np.array([[ru.el(a, v) for a, v in zip(*c)] for c in b.CONTEXTES])        # 448 × 3
POIDS_ERREUR = cc.ACTIVE[:16 + 112]                                                # parents d'ordre 1 et 2


class Loi:
    """regle : ("surprise", η), ("fixe", α₀) ou ("compte", _)."""

    def __init__(self, parents, suites, regle):
        self.regle, self.valeur = regle
        self.w, self.d, self.v = (np.zeros((parents, suites)) for _ in range(3))
        self.n = np.zeros(parents)
        self.alpha = np.zeros(parents)

    def vivre(self, actifs, x):
        """Les parents `actifs` voient les suites x."""
        self.n[actifs] += 1
        delta = x - self.w[actifs]
        a = 1 / self.n[actifs]
        if self.regle == "surprise":
            d = self.d[actifs] + self.valeur * (delta - self.d[actifs])
            v = self.v[actifs] + self.valeur * (delta ** 2 - self.v[actifs])
            self.d[actifs], self.v[actifs] = d, v
            somme = v.sum(axis=1)
            a = np.maximum(a, np.divide((d ** 2).sum(axis=1), somme, out=np.zeros_like(somme), where=somme > 0))
        elif self.regle == "fixe":
            a = np.maximum(a, self.valeur)
        self.alpha[actifs] = a
        self.w[actifs] += a[:, None] * delta


def erreur(presence, joint):
    """Écart moyen |w − P(suite | parent)| sur les éléments, parents d'ordre 1 et 2, pondéré par P(parent)."""
    p = POIDS_ERREUR * joint
    poids = p.sum(axis=1)
    vrai = p @ SUITES[:, :16] / poids[:, None]
    ecart = np.abs(presence.w[:len(poids), :16] - vrai).mean(axis=1)
    return float((poids * ecart).sum() / poids.sum())


def reponses_E1(presence):
    q = []
    for parents in (PAR_FB, PAR_B):
        w = presence.w[parents][:, ENFANTS].mean(axis=2).T                          # descriptions × paires
        q.append(np.where(presence.n[parents] > 0, w, 0.0))
    a, d = q[0] * (1 - q[1]), q[1] * (1 - q[0])
    return np.divide(a, a + d, out=np.full_like(a, 0.5), where=a + d > 0)


def monde(regle, graine, complet):
    mondes = (b.monde(graine), b.monde(graine + 10000))
    rng = np.random.default_rng([graine, 76])
    presence, succession = Loi(PARENTS, SUITES.shape[1], regle), Loi(16, 16, regle)
    res, apres, violations = {}, [], 0
    for phase, joint in enumerate(mondes):
        for t in range(1, PHASE + 1):
            if rng.random() < PART_SCENES:
                etat = int(rng.choice(256, p=joint))
                presence.vivre(np.flatnonzero(cc.ACTIVE[:, etat]), SUITES[etat])
            else:
                u, v = ru.PAIRES[rng.integers(len(ru.PAIRES))]
                succession.vivre(np.array([u]), np.eye(16)[v])
            if phase == 1 and t % POINT == 0:
                apres.append(erreur(presence, joint))
        if phase == 0:
            res["stable"] = erreur(presence, joint)
            if complet:
                une = reponses_E1(presence)
                res["E1"] = ru.cases_E1(joint, une)
                liens = type("Liens", (), {"g": (succession.w > SEUIL_LIEN).astype(float)})
                theta = cc.g.RAPIDE * 2.0 ** -rng.uniform(0, cc.g.OCTAVES, cc.N) * rng.choice((-1, 1), cc.N)
                res["E5"] = cc.questions_E5(liens, theta, rng)
    trip = presence.w[cc.TRIPLETS]
    violations = int((trip[:, 16:] > trip[:, [ru.el(bb, 1) for _, bb in b.PAIRES]] + 1e-9).sum())
    res.update(apres=float(np.mean(apres)), courbe=apres, violations=violations,
               alpha=float(presence.alpha[presence.n > 0].mean()))
    return res


def _monde(a):
    return monde(*a)


def petit_monde(regle, essais=2000, instants=1000, graine=7):
    """Un parent, une suite oui/non : p = 0,8 puis 0,2. Moyennes de w et de α."""
    rng = np.random.default_rng(graine)
    m = Loi(essais, 1, regle)
    tous, w, a = np.arange(essais), [], []
    for t in range(instants):
        x = (rng.random(essais) < (0.8 if t < instants // 2 else 0.2)).astype(float)
        m.vivre(tous, x[:, None])
        w.append(m.w[:, 0].copy())
        a.append(m.alpha.mean())
    w = np.array(w)
    p = np.where(np.arange(instants) < instants // 2, 0.8, 0.2)[:, None]
    ecart = np.abs(w - p).mean(axis=1)
    return w.mean(axis=1), np.array(a), float(ecart[300:500].mean()), float(ecart[500:].mean())


def main():
    debut = time.time()
    res = {"petit_monde": {}, "reglage": {}}
    for regle in [("surprise", e) for e in GRILLE_ETA] + [("fixe", a) for a in GRILLE_FIXE] + [("compte", 0)]:
        w, a, stable, apres = petit_monde(regle)
        res["petit_monde"][f"{regle[0]} {regle[1]}"] = {"stable": stable, "apres": apres,
                                                       "w": w[[499, 510, 550, 600, 999]].tolist(),
                                                       "alpha": a[[499, 510, 550, 600, 999]].tolist()}
    with Pool(10) as groupe:
        for nom, grille in (("surprise", GRILLE_ETA), ("fixe", GRILLE_FIXE), ("compte", (0,))):
            for valeur in grille:
                R = groupe.map(_monde, [((nom, valeur), g, False) for g in REGLAGE])
                res["reglage"][f"{nom} {valeur}"] = [float(np.mean([r[k] for r in R])) for k in ("stable", "apres")]
                print(f"réglage {nom} {valeur} : stable {res['reglage'][f'{nom} {valeur}'][0]:.4f} après "
                      f"{res['reglage'][f'{nom} {valeur}'][1]:.4f} ({time.time() - debut:.0f} s)", flush=True)
        choix = {nom: min(grille, key=lambda v: sum(res["reglage"][f"{nom} {v}"]))
                 for nom, grille in (("surprise", GRILLE_ETA), ("fixe", GRILLE_FIXE))}
        choix["compte"] = 0
        res["choix"] = choix
        print("gelés :", choix, flush=True)
        E = {}
        for nom, valeur in choix.items():
            E[nom] = groupe.map(_monde, [((nom, valeur), g, True) for g in EVALUATION])
            print(f"évaluation {nom} faite ({time.time() - debut:.0f} s)", flush=True)
    tirages = np.random.default_rng(0).integers(0, len(EVALUATION), (2000, len(EVALUATION)))
    bas = lambda x: float(np.percentile(np.asarray(x)[tirages].mean(axis=1), 2.5))
    total = {nom: np.array([r["stable"] + r["apres"] for r in R]) for nom, R in E.items()}
    res["evaluation"] = {}
    for nom, R in E.items():
        A = np.array([r["E1"] for r in R], float)
        somme = A[tirages].sum(axis=1)
        e5 = {}
        for j in (2, 3):
            vals = [r["E5"][j] for r in R]
            e5[j] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            e5[j]["distance_x_egal_bas"] = bas([v["d34_x"] - v["d2_x"] for v in vals])
        plein = [r["E5"][5] for r in R]
        res["evaluation"][nom] = {
            "stable": float(np.mean([r["stable"] for r in R])), "apres": float(np.mean([r["apres"] for r in R])),
            "total": float(total[nom].mean()), "courbe": np.mean([r["courbe"] for r in R], axis=0).tolist(),
            "E1_score": (A[..., 0].sum(0) / A[..., 1].sum(0)).tolist(),
            "E1_bas": np.percentile(somme[..., 0] / somme[..., 1], 2.5, axis=0).tolist(),
            "E5": {**e5, "plein": {k: float(np.mean([v[k] for v in plein])) for k in plein[0]}},
            "violations": int(sum(r["violations"] for r in R)), "alpha": float(np.mean([r["alpha"] for r in R]))}
    res["ecart"] = {nom: {"moyenne": float((total[nom] - total["surprise"]).mean()),
                          "bas": bas(total[nom] - total["surprise"])} for nom in ("fixe", "compte")}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res["petit_monde"].items():
        print(f"petit monde {k:15s} stable {v['stable']:.3f} après {v['apres']:.3f} α " + " ".join(f"{a:.3f}" for a in v["alpha"]))
    for nom, r in res["evaluation"].items():
        p = r["E5"]["plein"]
        print(f"{nom:9s} stable {r['stable']:.4f} après {r['apres']:.4f} total {r['total']:.4f} α {r['alpha']:.3f} | E1 bas "
              + "/".join(f"{x:.3f}" for x in r["E1_bas"])
              + f" | E5 chaîne {p['juste']:.2f} cycle {p['cycle4']:.2f} sans lien {p['sans_lien']:.2f} distance "
              + " ".join(f"{r['E5'][j]['distance_x_egal_bas']:+.3f}" for j in (2, 3)) + f" | violations {r['violations']}")
    print("écart témoin − surprise (total) :", res["ecart"])


if __name__ == "__main__":
    main()
