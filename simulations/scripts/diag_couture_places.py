"""D'où viennent les places en trop de la chaîne cousue (Journal §38). Diagnostic sur la mémoire du §37.

Sur la chaîne, chaque élément devrait figurer une fois. On tient à côté de la mémoire le contenu réel de chaque suite
(élément, rang posé), inaccessible au mécanisme, et l'on classe chaque ajout d'un élément déjà présent.

Usage : OMP_NUM_THREADS=1 python scripts/diag_couture_places.py
"""
from collections import Counter

import numpy as np

import couture_E5 as c
import couture_E5_contexte as k
import couture_E5_souvenirs as s


class Suivie(s.Memoire):
    def __init__(self, *a):
        super().__init__(*a)
        self.reel, self.causes, self.erreurs = [], Counter(), []

    def coudre(self, u, v):
        ou_u = [(i, p) for i, x in enumerate(self.suites) for p in self.places(x, u)]
        ou_v = [(i, q) for i, x in enumerate(self.suites) for q in self.places(x, v)]
        for e, vues in ((u, ou_u), (v, ou_v)):
            for i, contenu in enumerate(self.reel):
                for f, vrai in contenu:
                    if f == e:
                        lues = [p for j, p in vues if j == i]
                        if lues:
                            self.erreurs.append(min(abs(p - vrai) for p in lues))
        present = {e for contenu in self.reel for e, _ in contenu}
        avant = [list(x) for x in self.reel]
        meme = [i for i, p in ou_u for j, q in ou_v if i == j]
        fusion = not meme and ou_u and ou_v
        super().coudre(u, v)
        if fusion:
            (i, p), (j, q) = ou_u[0], ou_v[0]
            if {e for e, _ in avant[i]} & {e for e, _ in avant[j]}:
                self.causes["fusion de deux suites qui partagent déjà un élément (suite d'une faute antérieure)"] += 1
            self.reel[i] = avant[i] + [(e, r + p + 1 - q) for e, r in avant[j]]
            del self.reel[j]
            return
        ajoutes = Counter(e for x in self.reel for e, _ in x) - Counter(e for x in avant for e, _ in x)
        for e in ajoutes:
            if e not in present:
                continue
            if meme:
                i = meme[0]
                pu = [r for f, r in avant[i] if f == u]
                pv = [r for f, r in avant[i] if f == v]
                juste = pu and pv and max(pv) > min(pu)
                self.causes["ordre mal lu : jugé contraire alors qu'il s'accorde" if juste
                            else "présence lue à tort dans la suite"] += 1
            else:
                self.causes["élément présent mais non retrouvé"] += 1

    def poser(self, i, e, p):
        if self.tailles[i] < c.TAILLE_MAX:
            self.reel[i].append((e, p))
        super().poser(i, e, p)

    def nouvelle(self, u, v):
        self.reel.append([(u, 0.0), (v, 1.0)])
        super().nouvelle(u, v)


def main():
    for n, w, rho in ((128, 0.6, 0.25), (256, 0.3, 0.25), (1024, 0.15, 0.1), (1024, 0.15, 1.0), (1024, 2.0, 0.25)):
        causes, erreurs, places = Counter(), [], []
        for g in range(c.MONDES):
            rng = np.random.default_rng([c.GRAINE, 38, g])
            m = c.vivre(Suivie(n, w, 9, rng, rho), k.CHAINE, rng)
            causes += m.causes
            erreurs += m.erreurs
            places.append(sum(m.tailles))
        e = np.array(erreurs)
        print(f"n {n} w {w} rho {rho} : places {np.mean(places):.1f} ; rang lu à plus de 0,5 du vrai : "
              f"{np.mean(e > 0.5):.0%}, plus de 1,5 : {np.mean(e > 1.5):.0%}")
        for cause, nb in causes.most_common():
            print(f"    {nb / c.MONDES:5.2f} par chaîne : {cause}")


if __name__ == "__main__":
    main()
