"""E1 et son garde-fou par rappels comparés (Journal §57). Calcul exact sur les fréquences vraies, sans apprentissage.

Pour chaque candidat X, un rappel depuis la description v rend une scène ; X est « vu » s'il y figure, sauf si, avec la
probabilité α, il figure aussi dans un rappel sans description (il n'apprend alors rien). Si un seul candidat est vu, on
répond ; sinon on recommence. X l'emporte donc avec la probabilité q_x(1−q_y) / [q_x(1−q_y) + q_y(1−q_x)],
q_x = P(x|v)(1 − α P(x)).

Usage : python scripts/explo_rappels_compares_E1.py
"""
import numpy as np

import banc_E1_n8 as b

ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)


def choisit(qx, qy):
    a, c = qx * (1 - qy), qy * (1 - qx)
    return np.divide(a, a + c, out=np.full_like(a, 0.5), where=a + c > 0)


def main():
    lignes = {a: ([], []) for a in ALPHAS}
    for graine in range(30001, 30201):
        J = b.monde(graine)
        cible, temoin, ref, ignore = b.banc(J)
        if cible.sum() < b.MIN_ITEMS or temoin.sum() < b.MIN_ITEMS:
            continue
        pv, m, mfb = (b.M @ J)[:, None], J @ b.X, J @ (b.X[:, b.F] * b.X[:, b.B])
        fb = b.M @ (J[:, None] * b.X[:, b.F] * b.X[:, b.B]) / pv
        f = b.M @ (J[:, None] * b.X) / pv
        pf, pb = f[:, b.F], f[:, b.B]
        proba, conf = pb > pf + b.EPS, pb / m[b.B] > pf / m[b.F] + b.EPS
        for alpha in ALPHAS:
            qfb, qf, qb = fb * (1 - alpha * mfb), pf * (1 - alpha * m[b.F]), pb * (1 - alpha * m[b.B])
            for sortie, oui, juste_si, div, masques in (
                    (0, choisit(qfb, qb), ref, ref != ignore, (cible, temoin)),
                    (1, choisit(qb, qf), proba, proba != conf, (b.LIBRE, b.LIBRE))):
                juste = np.where(juste_si, oui, 1 - oui)
                lignes[alpha][sortie].append([[[juste[g & d].sum(), (g & d).sum()] for g in masques] for d in (div, ~div)])
    rng = np.random.default_rng(0)
    for alpha, sorties in lignes.items():
        texte = f"α {alpha:4.2f}"
        for nom, L in zip(("E1", "garde"), sorties):
            A = np.array(L, float)
            s = lambda i: (A[i].sum(axis=0)[..., 0] / A[i].sum(axis=0)[..., 1]).mean(axis=1)
            bas = np.percentile([s(rng.integers(0, len(A), len(A))) for _ in range(2000)], 2.5, axis=0)
            v = s(np.arange(len(A)))
            texte += f" | {nom} div {v[0]:.3f} [{bas[0]:.3f}] conv {v[1]:.3f} [{bas[1]:.3f}]"
        print(texte)


if __name__ == "__main__":
    main()
