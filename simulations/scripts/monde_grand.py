"""La loi à la surprise sur un monde quatre fois plus grand, réglages gelés (Journal §78). Exploratoire.

32 attributs ; un instant tient 8 éléments tirés au hasard. Parents d'ordre 1 et 2 (E1 à m = 1). La présence d'un attribut
se lit par compétition entre ses deux valeurs.

Usage : OMP_NUM_THREADS=1 python scripts/monde_grand.py
"""
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import cellules_conjonction as cc
import loi_surprise as ls

NA, TENUS, PHASES, MONDES, GRAINE = 32, 8, (3000, 54000), 50, 74001
ETA, FIXE, KAPPA, CANDIDATS, POINTS = 0.01, 0.02, 1.5, 200000, 10
REGLES = {"surprise": ("surprise", ETA), "fixe": ("fixe", FIXE), "compte": ("compte", 0)}
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "monde_grand.json"

el = lambda a, v: 2 * a + v
PAIRES_ATTR = list(itertools.combinations(range(NA), 2))
RANG = np.full((NA, NA), -1)
for k, (a, c) in enumerate(PAIRES_ATTR):
    RANG[a, c] = RANG[c, a] = k
PARENTS = 2 * NA + 4 * len(PAIRES_ATTR)


def parent_paire(a, va, c, vc):
    """Indice du parent « attribut a à va et attribut c à vc » (a ≠ c)."""
    a, va, c, vc = np.broadcast_arrays(a, va, c, vc)
    ordre = a < c
    return 2 * NA + 4 * RANG[a, c] + 2 * np.where(ordre, va, vc) + np.where(ordre, vc, va)


CHAINE = [el(a, 1) for a in range(NA)]
CYCLE = [el(a, 0) for a in range(4)]
COURTES = [(el(4, 0), el(5, 0)), (el(6, 0), el(7, 0))]
PAIRES = list(zip(CHAINE, CHAINE[1:])) + list(zip(CYCLE, CYCLE[1:] + CYCLE[:1])) + COURTES


class Monde:
    def __init__(self, graine):
        rng = np.random.default_rng(graine)
        K = int(rng.integers(3, 9))
        self.poids = rng.dirichlet(np.ones(K))
        self.p = rng.beta(0.5, 0.5, (K, NA))
        self.paires, self.tables = [], []
        self.corr = np.ones((K, NA, NA, 2, 2))                # loi jointe / produit des marginales
        for k in range(K):
            ordre = rng.permutation(NA)
            paires, tables = ordre.reshape(NA // 2, 2), []
            for i, j in paires:
                pi, pj = self.p[k, i], self.p[k, j]
                borne = min(pi, pj) if rng.random() < 0.5 else max(0.0, pi + pj - 1)
                p11 = pi * pj + rng.uniform(0.3, 0.8) * (borne - pi * pj)
                t = np.clip(np.array([[1 - pi - pj + p11, pj - p11], [pi - p11, p11]]), 0, None)
                tables.append(t / t.sum())
                mi, mj = np.array([1 - pi, pi]), np.array([1 - pj, pj])
                self.corr[k, i, j] = tables[-1] / np.clip(np.outer(mi, mj), 1e-12, None)
                self.corr[k, j, i] = self.corr[k, i, j].T
            self.paires.append(paires)
            self.tables.append(np.array(tables).reshape(NA // 2, 4).cumsum(axis=1))

    def proba(self, attrs, vals):
        """P(les attributs `attrs` valent `vals`), pour des tableaux (items × r)."""
        p = self.p[:, attrs]                                              # K × items × r
        res = np.where(vals == 1, p, 1 - p).prod(axis=2)
        for i, j in itertools.combinations(range(attrs.shape[1]), 2):
            res = res * self.corr[:, attrs[:, i], attrs[:, j], vals[:, i], vals[:, j]]
        return self.poids @ res

    def tirer(self, rng):
        k = rng.choice(len(self.poids), p=self.poids)
        code = (rng.random((NA // 2, 1)) > self.tables[k]).sum(axis=1).clip(0, 3)
        etat = np.empty(NA, int)
        etat[self.paires[k][:, 0]], etat[self.paires[k][:, 1]] = code // 2, code % 2
        return etat


def items(monde, rng):
    """Items de E1 tirés au hasard : (parents F∧B, parents B, suites de v, cible|témoin, référence, « ignorer B »)."""
    choix = rng.random((CANDIDATS, NA)).argpartition(5, axis=1)[:, :5]
    f, bb, a = choix[:, 0], choix[:, 1], choix[:, 2:]
    v = rng.integers(0, 2, a.shape)
    un = np.ones((CANDIDATS, 1), int)
    joindre = lambda *x: np.concatenate(x, axis=1)
    F, B = f[:, None], bb[:, None]
    pv, pf, pb = monde.proba(a, v), monde.proba(F, un), monde.proba(B, un)
    pvf, pvb = monde.proba(joindre(a, F), joindre(v, un)), monde.proba(joindre(a, B), joindre(v, un))
    pfb = monde.proba(joindre(F, B), joindre(un, un))
    pvfb = monde.proba(joindre(a, F, B), joindre(v, un, un))
    rf, rb = pvf / pf / pv, pvb / pb / pv
    base = rb <= 1 / KAPPA
    garde = base & (((rf >= KAPPA) & (pvf > pvb)) | (rf <= 1))
    ref = pvfb / pfb > pvb / pb + 1e-12
    ignore = pvf / pv > pf + 1e-12
    suites = el(a, v)
    return (parent_paire(f, 1, bb, 1)[garde], el(bb, 1)[garde], suites[garde], ref[garde], ignore[garde])


def verites(monde):
    """P(a = 1 | parent) exact et P(parent), pour les parents d'ordre 1 puis 2."""
    attrs = [np.arange(NA).repeat(2)[:, None]]
    vals = [np.tile([0, 1], NA)[:, None]]
    paires = np.array(PAIRES_ATTR).repeat(4, axis=0)
    attrs.append(paires)
    vals.append(np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (len(PAIRES_ATTR), 1)))
    p_parent, p_cond, libre = [], [], []
    for A, V in zip(attrs, vals):
        pp = monde.proba(A, V)
        cond = np.empty((len(A), NA))
        for c in range(NA):
            col = np.full((len(A), 1), c)
            cond[:, c] = monde.proba(np.hstack([A, col]), np.hstack([V, np.ones_like(col)])) / np.clip(pp, 1e-300, None)
        p_parent.append(pp)
        p_cond.append(cond)
        libre.append(~(A[:, :, None] == np.arange(NA)).any(axis=1))
    return np.concatenate(p_parent), np.vstack(p_cond), np.vstack(libre)


def competition(w):
    """w(a=1) / (w(a=1) + w(a=0)) ; 0,5 si rien n'a été vu."""
    oui, non = w[..., 1::2], w[..., 0::2]
    return np.divide(oui, oui + non, out=np.full_like(oui, 0.5), where=oui + non > 0)


def erreur(presence, vrai):
    p_parent, p_cond, libre = vrai
    poids = p_parent[:, None] * libre
    return float((poids * np.abs(competition(presence.w) - p_cond)).sum() / poids.sum())


def reponses(presence, it):
    pfb, pb, suites, _, _ = it
    q = []
    for parents in (pfb, pb):
        w = presence.w[parents]
        oui = np.take_along_axis(w, suites, axis=1)
        tot = oui + np.take_along_axis(w, suites ^ 1, axis=1)
        q.append(np.divide(oui, tot, out=np.zeros_like(oui), where=tot > 0).mean(axis=1))
    a, d = q[0] * (1 - q[1]), q[1] * (1 - q[0])
    return np.divide(a, a + d, out=np.full_like(a, 0.5), where=a + d > 0)


def cases(it, oui):
    ref, ignore = it[3], it[4]
    return [[float((oui if att else 1 - oui)[k].sum()), int(k.sum())]
            for d in (ref != ignore, ref == ignore) for att in (True, False) for k in (d & (ref == att),)]


def questions(succession, rng):
    lien = (succession.w > ls.SEUIL_LIEN).astype(float)
    theta = cc.g.RAPIDE * 2.0 ** -rng.uniform(0, cc.g.OCTAVES, cc.N) * rng.choice((-1, 1), cc.N)
    rappels = {}

    def poser(ctx, x, y):
        if ctx not in rappels:
            rappels[ctx] = cc.Rappel(lien, ctx, theta, rng)
        inverse = rng.random() < 0.5
        r, grains, sur = rappels[ctx].premier(*((y, x) if inverse else (x, y)))
        return (1 - r if inverse and sur else r), grains, sur

    q = {(d, x): poser(CHAINE[0], CHAINE[x], CHAINE[x + d]) for d in (2, 3, 4) for x in range(2, NA - d)}
    quat = [poser(CYCLE[i], CYCLE[(i + 2) % 4], CYCLE[(i + 3) % 4]) for i in range(4)]
    (p, r), (s, t) = COURTES
    etr = [poser(p, s, t), poser(p, t, s), poser(s, p, r), poser(s, r, p)]
    res = {}
    for j in (1, 2, 3, 5):
        juste = lambda L: float(np.mean([v if sur and gr <= j else 0.5 for v, gr, sur in L]))
        res[j] = {"d2": juste([q[k] for k in q if k[0] == 2]), "d34": juste([q[k] for k in q if k[0] > 2]),
                  "juste": juste(list(q.values())), "cycle4": juste(quat),
                  "sans_lien": float(np.mean([sur and gr <= j for _, gr, sur in etr]))}
    return res


def essai(phase, regle, graine):
    mondes = (Monde(graine), Monde(graine + 10000))
    rng = np.random.default_rng([graine, 78])
    presence, succession = ls.Loi(PARENTS, 2 * NA, regle), ls.Loi(2 * NA, 2 * NA, regle)
    it = items(mondes[0], np.random.default_rng([graine, 79]))
    res, apres, ci, cj = {}, [], *np.triu_indices(TENUS, 1)
    for k, monde in enumerate(mondes):
        vrai = verites(monde)
        for t in range(1, phase + 1):
            if rng.random() < 0.5:
                attrs = rng.choice(NA, TENUS, replace=False)
                vals = monde.tirer(rng)[attrs]
                x = np.zeros(2 * NA)
                x[el(attrs, vals)] = 1
                actifs = np.concatenate([el(attrs, vals), parent_paire(attrs[ci], vals[ci], attrs[cj], vals[cj])])
                presence.vivre(actifs, x)
            else:
                u, v = PAIRES[rng.integers(len(PAIRES))]
                succession.vivre(np.array([u]), np.eye(2 * NA)[v])
            if k == 1 and t % (phase // POINTS) == 0:
                apres.append(erreur(presence, vrai))
        if k == 0:
            res["stable"] = erreur(presence, vrai)
            res["E1"] = cases(it, reponses(presence, it))
            res["E5"] = questions(succession, rng)
            res["activations"] = float(presence.n[it[0]].mean()) if len(it[0]) else 0.0
    res["apres"] = float(np.mean(apres))
    return res


def _essai(a):
    return essai(*a)


def main():
    res, debut = [], time.time()
    tirages = np.random.default_rng(0).integers(0, MONDES, (2000, MONDES))
    bas = lambda x: float(np.percentile(np.asarray(x)[tirages].mean(axis=1), 2.5))
    with Pool(10) as groupe:
        for phase in PHASES:
            total = {}
            for nom, regle in REGLES.items():
                R = []
                for r in groupe.imap(_essai, [(phase, regle, GRAINE + w) for w in range(MONDES)]):
                    R.append(r)
                    if len(R) % 10 == 0:
                        print(f"    phase {phase} {nom} : {len(R)}/{MONDES}, {time.time() - debut:.0f} s", flush=True)
                total[nom] = np.array([r["stable"] + r["apres"] for r in R])
                A = np.array([r["E1"] for r in R], float)
                somme = A[tirages].sum(axis=1)
                e5 = {j: {k: float(np.mean([r["E5"][j][k] for r in R])) for k in R[0]["E5"][j]} for j in (2, 3, 5)}
                for j in (2, 3):
                    e5[j]["distance_bas"] = bas([r["E5"][j]["d34"] - r["E5"][j]["d2"] for r in R])
                res.append({"phase": phase, "regle": nom, "stable": float(np.mean([r["stable"] for r in R])),
                            "apres": float(np.mean([r["apres"] for r in R])), "total": float(total[nom].mean()),
                            "E1_score": (A[..., 0].sum(0) / A[..., 1].sum(0)).tolist(),
                            "E1_bas": np.nanpercentile(somme[..., 0] / somme[..., 1], 2.5, axis=0).tolist(),
                            "E1_items": (A[..., 1].sum(0)).tolist(), "E5": e5,
                            "activations_FB": float(np.mean([r["activations"] for r in R]))})
                r = res[-1]
                print(f"phase {phase:6d} {nom:8s} activations {r['activations_FB']:.0f} stable {r['stable']:.4f} après "
                      f"{r['apres']:.4f} | E1 bas " + "/".join(f"{x:.3f}" for x in r["E1_bas"])
                      + f" items {'/'.join(f'{x:.0f}' for x in r['E1_items'])} | E5 chaîne {e5[5]['juste']:.2f} cycle "
                        f"{e5[5]['cycle4']:.2f} sans lien {e5[5]['sans_lien']:.2f} distance "
                      + " ".join(f"{e5[j]['distance_bas']:+.3f}" for j in (2, 3)), flush=True)
            for nom in ("fixe", "compte"):
                d = total[nom] - total["surprise"]
                print(f"    écart {nom} − surprise : {d.mean():+.4f} [borne basse {bas(d):+.4f}]", flush=True)
                res.append({"phase": phase, "ecart": nom, "moyenne": float(d.mean()), "bas": bas(d)})
            OUT.write_text(json.dumps({"mondes": MONDES, "graine": GRAINE, "resultats": res}, indent=1))


if __name__ == "__main__":
    main()
