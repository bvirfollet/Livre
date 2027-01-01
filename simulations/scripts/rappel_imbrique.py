"""Rappel pas à pas de l'ordre, à une seule vitesse, sur des suites imbriquées d'au plus quatre membres (Journal §66).

Apprentissage : une paire vécue « u puis v » à la fois, sans liste. Un membre est un élément ou un symbole ; chaque
symbole regroupe au plus PLACES membres. Cellules de paire entre membres d'un même symbole.
Rappel : le point de départ est tenu à la phase 0 ; à chaque pas chacun additionne les messages de ses voisins, tournés
de +θ vers l'aval et de −θ vers l'amont, et garde la phase seule.

Non représenté : vecteurs bruités, oubli, présence commune (partie réelle des cellules).
"""
import numpy as np

PLACES, THETA = 4, np.pi / 2


class Suites:
    def __init__(self, places=PLACES):
        self.places = places
        self.parent = {}                      # membre → symbole qui le contient
        self.membres = {}                     # symbole → membres
        self.cellules = set()                 # (amont, aval), entre membres d'un même symbole
        self._n = 0

    def _symbole(self, *membres):
        s = ("S", self._n)
        self._n += 1
        self.membres[s] = []
        for m in membres:
            self._ranger(m, s)
        return s

    def _ranger(self, m, s):
        self.parent[m] = s
        self.membres[s].append(m)

    def vivre(self, u, v):
        """« u puis v »."""
        s, t = self.parent.get(u), self.parent.get(v)
        if s is None and t is None:
            self._symbole(u, v)
        elif s is None or t is None:
            plein, seul = (t, u) if s is None else (s, v)
            if len(self.membres[plein]) < self.places:
                self._ranger(seul, plein)
            else:                                           # plus de place : un symbole neuf, relié au niveau au-dessus
                neuf = self._symbole(seul)
                self.vivre(*((neuf, plein) if s is None else (plein, neuf)))
                return
        elif s != t:
            if s not in self.parent and t not in self.parent and len(self.membres[s]) + len(self.membres[t]) <= self.places:
                for m in self.membres.pop(t):
                    self._ranger(m, s)
            else:
                self.vivre(s, t)
                return
        self.cellules.add((u, v))

    def lignee(self, x):
        res = [x]
        while res[-1] in self.parent:
            res.append(self.parent[res[-1]])
        return res

    def rappel(self, depart, pas):
        """Phases des membres atteints en au plus `pas` pas depuis `depart`, dans son symbole."""
        membres = self.membres[self.parent[depart]]
        z = {depart: 1 + 0j}
        for _ in range(pas):
            neuf = {}
            for m in membres:
                somme = z.get(m, 0) + sum(z[a] * np.exp(1j * THETA) for a, b in self.cellules if b == m and a in z) \
                    + sum(z[b] * np.exp(-1j * THETA) for a, b in self.cellules if a == m and b in z)
                if abs(somme) > 1e-9:
                    neuf[m] = somme / abs(somme)
            neuf[depart] = 1 + 0j
            z = neuf
        return {m: float(np.mod(np.round(np.angle(v), 6), 2 * np.pi)) for m, v in z.items()}

    def premier(self, ctx, x, y, pas=PLACES):
        """1 : x rencontré avant y depuis ctx ; 0 : y d'abord ; None : hésitation."""
        lc, lx, ly = self.lignee(ctx), self.lignee(x), self.lignee(y)
        communs = [s for s in lx[1:] if s in ly]
        if not communs or lc[-1] != lx[-1]:                       # rien qui relie au contexte
            return None
        s = communs[0]
        cx, cy = lx[lx.index(s) - 1], ly[ly.index(s) - 1]
        if s in lc:
            depart = lc[lc.index(s) - 1]
        else:                                                     # contexte ailleurs : on entre par la tête
            tetes = [m for m in self.membres[s] if not any(b == m for a, b in self.cellules if a in self.membres[s])]
            if len(tetes) != 1:
                return None
            depart = tetes[0]
        phases = self.rappel(depart, pas)
        px, py = phases.get(cx, np.inf), phases.get(cy, np.inf)
        return None if px == py else float(px < py)

    def profondeur(self):
        return max((len(self.lignee(m)) - 1 for m in self.parent if not isinstance(m, tuple)), default=0)
