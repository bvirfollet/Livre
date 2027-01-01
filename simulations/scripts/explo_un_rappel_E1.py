"""E1 et son garde-fou avec un seul rappel (Journal §32). Calcul exact sur les fréquences vraies, sans apprentissage.

Un rappel rend une scène compatible avec l'indice, avec sa probabilité. « F et B plus probable que B ? » : oui si la
scène porte F et B. « B plus probable que F ? » : oui si elle porte B sans F, non si F sans B ; si elle porte les deux,
le plus rare l'emporte (règle du §14, α > 0) ; si elle ne porte ni l'un ni l'autre, réponse à pile ou face.

Usage : python scripts/explo_un_rappel_E1.py
"""
import numpy as np

import banc_E1_n8 as b


def main():
    E, G = [], []
    for graine in range(30001, 30201):
        J = b.monde(graine)
        cible, temoin, ref, ignore = b.banc(J)
        if cible.sum() < b.MIN_ITEMS or temoin.sum() < b.MIN_ITEMS:
            continue
        pv, m = (b.M @ J)[:, None], J @ b.X
        F, B = b.X[:, b.F], b.X[:, b.B]
        fb = b.M @ (J[:, None] * F * B) / pv
        f = b.M @ (J[:, None] * b.X) / pv
        pf, pb = f[:, b.F], f[:, b.B]
        aucun = 1 - pf - pb + fb
        proba, conf = pb > pf + b.EPS, pb / m[b.B] > pf / m[b.F] + b.EPS
        oui2 = (pb - fb) + fb * (m[b.B] < m[b.F]) + aucun / 2
        for sortie, oui, juste_si, divergent, masques in (
                (E, fb, ref, ref != ignore, (cible, temoin)),
                (G, oui2, proba, proba != conf, (b.LIBRE, b.LIBRE))):
            juste = np.where(juste_si, oui, 1 - oui)
            sortie.append([[[juste[g & d].sum(), (g & d).sum()] for g in masques] for d in (divergent, ~divergent)])
    rng = np.random.default_rng(0)
    for nom, lignes in (("E1", E), ("garde-fou", G)):
        A = np.array(lignes, float)                       # mondes × (divergents, convergents) × 2 × [justes, total]
        s = lambda i: (A[i].sum(axis=0)[..., 0] / A[i].sum(axis=0)[..., 1]).mean(axis=1)
        bas = np.percentile([s(rng.integers(0, len(A), len(A))) for _ in range(2000)], 2.5, axis=0)
        v = s(np.arange(len(A)))
        print(f"{nom:9s} div {v[0]:.3f} [{bas[0]:.3f}]  conv {v[1]:.3f} [{bas[1]:.3f}]")


if __name__ == "__main__":
    main()
