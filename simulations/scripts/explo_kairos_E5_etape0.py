"""Étape 0 exploratoire : la règle du §10.13 apprend-elle les transitions locales d'une chaîne et d'un cycle ?

Analyse préalable et prédictions : docs/Cahier_admissibilite.md §10.15. Graines jetables, sans seuil.
Mémoire : un plan (a, b) et une intensité par symbole ; W par symbole ; surprise -log(P + PLANCHER), kappa = 1
(absorbé par l'intensité apprise).
*Approximation numérique provisoire* : les questions sont tirées par diagonalisation exacte de D_v.

Usage : OMP_NUM_THREADS=1 python scripts/explo_kairos_E5_etape0.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DIM = 8
EPISODES = 20000
ETA_W = 0.01
PAS0, TAU = 0.05, 5000
PLANCHER = 0.01
MONDES = {  # épisodes de deux valeurs, équiprobables
    "chaine": (5, [(0, 1), (1, 2), (2, 3), (3, 4)]),
    "cycle": (3, [(0, 1), (1, 2), (2, 0)]),
}
PSI0 = np.eye(DIM)[0]


def rotation(a, b, angle, s):
    bs, as_ = b @ s, a @ s
    return s + np.sin(angle) * (a * bs - b * as_) + (np.cos(angle) - 1) * (a * as_ + b * bs)


def perte_gradient(a, b, inten, surprise, s, V):
    """Perte -log(P + PLANCHER), P = |V^T R s|^2, et son gradient en (a, b, intensité)."""
    angle = surprise * inten
    r = rotation(a, b, angle, s)
    Vr = V @ (V.T @ r)
    P = r @ Vr
    g = -2 * Vr / (P + PLANCHER)
    bs, as_, ga, gb = b @ s, a @ s, g @ a, g @ b
    sin, cm = np.sin(angle), np.cos(angle) - 1
    d_angle = g @ (np.cos(angle) * (a * bs - b * as_) - sin * (a * as_ + b * bs))
    da = sin * (bs * g - gb * s) + cm * (as_ * g + ga * s)
    db = sin * (ga * s - as_ * g) + cm * (bs * g + gb * s)
    return -np.log(P + PLANCHER), da, db, d_angle * surprise


def base(a, b):
    a = a / np.linalg.norm(a)
    b = b - (a @ b) * a
    return a, b / np.linalg.norm(b)


class Memoire:
    def __init__(self, n, lam, rang, rng):
        self.n, self.lam, self.rang = n, lam, rang
        self.plans = [base(*rng.standard_normal((2, DIM))) for _ in range(n)]
        self.inten = rng.uniform(0.1, 0.6, n)
        self.Wv = np.zeros((n, DIM, DIM))
        self.W = np.zeros((DIM, DIM))
        self.p = np.full(n, 1 / n)

    def question(self, v):
        non = (self.W - self.p[v] * self.Wv[v]) / max(1 - self.p[v], 1e-9)
        w, U = np.linalg.eigh(self.Wv[v] - self.lam * non)
        return U[:, ::-1][:, : self.rang][:, w[::-1][: self.rang] > 1e-6]

    def proba(self, v, psi):
        return float(np.sum((self.question(v).T @ psi) ** 2))

    def surprise(self, v, psi):
        return max(-np.log(self.proba(v, psi) + PLANCHER), 0.0)

    def consolide(self, v, psi):
        rho = np.outer(psi, psi)
        self.Wv[v] += ETA_W * (rho - self.Wv[v])
        self.W += ETA_W * (rho - self.W)
        self.p += ETA_W * ((np.arange(self.n) == v) - self.p)

    def etat(self, x):
        return rotation(*self.plans[x], self.surprise(x, PSI0) * self.inten[x], PSI0)


def apprend(args):
    monde, lam, rang, graine = args
    n, paires = MONDES[monde]
    rng = np.random.default_rng(graine)
    m = Memoire(n, lam, rang, rng)
    for k in range(EPISODES):
        x, y = paires[rng.integers(len(paires))]
        sx_surprise = m.surprise(x, PSI0)
        m.consolide(x, PSI0)
        psi = rotation(*m.plans[x], sx_surprise * m.inten[x], PSI0)
        V = m.question(y)
        if V.shape[1]:
            _, da, db, di = perte_gradient(*m.plans[x], m.inten[x], sx_surprise, PSI0, V)
            pas = PAS0 / (1 + k / TAU)
            a, b = m.plans[x]
            m.plans[x] = base(a - pas * da, b - pas * db)
            m.inten[x] -= pas * di
        m.consolide(y, psi)
    return mesure(m, monde, lam, rang, graine)


def mesure(m, monde, lam, rang, graine):
    n, paires = MONDES[monde]
    P = np.array([[m.proba(v, m.etat(x)) for v in range(n)] for x in range(n)])
    succ = dict(paires)

    def pas_vers(x, cible):
        """Enchaînement : nouvel épisode à chaque pas ; arrêt si aucune valeur ne dépasse 1/2."""
        for k in range(1, n + 1):
            v = int(P[x].argmax())
            if P[x, v] <= 0.5:
                break
            if v == cible:
                return k
            x = v
        return np.inf

    bon = [float(P[x, y]) for x, y in paires]
    autres = [float(P[x, v]) for x, y in paires for v in range(n) if v != y]
    argmax = [bool(P[x].argmax() == y and P[x, y] > 0.5) for x, y in paires]
    if monde == "chaine":
        chaine = bool(pas_vers(1, 3) < pas_vers(3, 1))
    else:
        chaine = all(pas_vers(x, succ[x]) < pas_vers(succ[x], x) for x in succ)
    return {
        "monde": monde, "lambda": lam, "rang": rang, "graine": graine,
        "p_successeur": bon, "p_autres_max": max(autres), "p_autres_moy": float(np.mean(autres)),
        "transitions_justes": argmax, "enchainement": chaine,
        "p_premiere": [m.proba(v, PSI0) for v in range(n)],
        "cos_etat_psi0": [float(m.etat(x) @ PSI0) for x, _ in paires],
    }


def controle_gradient():
    """TU : gradient analytique contre différences finies."""
    rng = np.random.default_rng(0)
    a, b = base(*rng.standard_normal((2, DIM)))
    V = np.linalg.qr(rng.standard_normal((DIM, 2)))[0]
    s = PSI0
    _, da, db, di = perte_gradient(a, b, 0.4, 2.0, s, V)
    h = 1e-6
    f = lambda a_, b_, i_: perte_gradient(a_, b_, i_, 2.0, s, V)[0]
    E = np.eye(DIM)
    num = [(f(a + h * e, b, 0.4) - f(a - h * e, b, 0.4)) / (2 * h) for e in E]
    num += [(f(a, b + h * e, 0.4) - f(a, b - h * e, 0.4)) / (2 * h) for e in E]
    num.append((f(a, b, 0.4 + h) - f(a, b, 0.4 - h)) / (2 * h))
    assert np.allclose(num, np.r_[da, db, di], atol=1e-5), "gradient faux"
    print("gradient vérifié")


def main():
    controle_gradient()
    taches = [(mo, lam, r, g) for mo in MONDES for lam in (0.5, 1.5, 3.0) for r in (1, 2) for g in range(1, 21)]
    res = []
    with Pool(16) as pool:
        for i, r in enumerate(pool.imap(apprend, taches), 1):
            res.append(r)
            if i % 20 == 0:
                print(f"{i}/{len(taches)}", flush=True)
    print(f"\n{'monde':7} {'λ_c':>4} {'r':>2} | P(succ) méd | P(autre) moy | transitions | graines complètes | "
          f"enchaînement | états confondus")
    for mo in MONDES:
        for lam in (0.5, 1.5, 3.0):
            for rang in (1, 2):
                R = [r for r in res if (r["monde"], r["lambda"], r["rang"]) == (mo, lam, rang)]
                just = np.array([r["transitions_justes"] for r in R])
                print(f"{mo:7} {lam:4} {rang:2} | {np.median([r['p_successeur'] for r in R]):11.3f} | "
                      f"{np.mean([r['p_autres_moy'] for r in R]):12.3f} | {just.mean():11.2f} | "
                      f"{just.all(1).sum():11d}/20    | {sum(r['enchainement'] for r in R):8d}/20 | "
                      f"{np.mean([np.array(r['cos_etat_psi0']) > 0.999 for r in R]):.2f}")
    print("\nchaîne, part des graines justes par transition (a→b, b→c, c→d, d→e) :")
    for lam in (0.5, 1.5, 3.0):
        for rang in (1, 2):
            R = [r for r in res if (r["monde"], r["lambda"], r["rang"]) == ("chaine", lam, rang)]
            print(f"  λ_c={lam} r={rang} :", np.mean([r["transitions_justes"] for r in R], axis=0).round(2))
    sortie = Path(__file__).resolve().parent.parent / "docs/results/explo_kairos_E5_etape0.json"
    sortie.write_text(json.dumps(res))
    print("écrit :", sortie)


if __name__ == "__main__":
    main()
