"""Étape 0 exploratoire du test de composant statique E1-E3 (docs/Cahier_admissibilite.md, §10).

Graines jetables 1-200, aucun seuil figé. Les seuils du §3 ne servent qu'à décrire les résultats.
"""
import itertools
import json
from pathlib import Path

import numpy as np

N_ATT, N_CLASS, N_OBS = 5, 4, 5000
SEEDS = range(1, 201)
RANKS, LAMBDAS = (1, 2, 3, 4), (0.0, 0.5)          # r = 1 : L1
NOISE, KAPPA = (0.0, 0.05, 0.1, 0.15, 0.2), (0.05, 0.1, 0.2, 0.4)  # témoin C
GAP, EPS = 1e-6, 1e-12
OUT = Path(__file__).resolve().parent.parent / "docs" / "results" / "explo_composant_E1E3_etape0.json"

X = np.array(list(itertools.product([0, 1], repeat=N_ATT)))
CODES = np.zeros((len(X), 2 * N_ATT))
for i, x in enumerate(X):
    CODES[i, 2 * np.arange(N_ATT) + x] = 1 / np.sqrt(N_ATT)
PAIRS = list(itertools.permutations(range(N_ATT), 2))


def monde(seed):
    rng = np.random.default_rng(seed)
    poids = rng.dirichlet(np.ones(N_CLASS))
    p = rng.beta(0.5, 0.5, size=(N_CLASS, N_ATT))
    vrai = sum(w * np.prod(np.where(X == 1, q, 1 - q), axis=1) for w, q in zip(poids, p))
    obs = rng.multinomial(N_OBS, vrai / vrai.sum()) / N_OBS
    return vrai, obs


def cond(table, j, v):
    """P(x_j = 1 | les trois autres attributs de v)."""
    masque = np.all([X[:, a] == val for a, val in v], axis=0)
    return table[masque & (X[:, j] == 1)].sum() / table[masque].sum()


def items(vrai, obs):
    cibles, temoins = [], []
    for F, B in PAIRS:
        reste = [a for a in range(N_ATT) if a not in (F, B)]
        for vals in itertools.product([0, 1], repeat=len(reste)):
            v = tuple(zip(reste, vals))
            if obs[np.all([X[:, a] == val for a, val in v], axis=0)].sum() == 0:
                continue  # description jamais observée : retirée pour tous les lecteurs
            pf, pb = cond(vrai, F, v), cond(vrai, B, v)
            if pb <= 0.3 and pf >= 0.7:
                cibles.append((F, B, v))
            elif pb <= 0.3 and pf <= 0.3:
                temoins.append((F, B, v))
    return cibles, temoins


def memoire(codes, obs):
    mom = lambda w: (codes.T * w) @ codes.conj() / w.sum()
    W = mom(obs)
    cl = [(mom(obs * (X[:, j] == 1)), mom(obs * (X[:, j] == 0))) for j in range(N_ATT)]
    return W, cl


def projecteurs(cl, r, lam):
    Pi, degen = [], []
    for plus, moins in cl:
        e, V = np.linalg.eigh(plus - lam * moins)
        V = V[:, -r:]
        Pi.append(V @ V.conj().T)
        degen.append(e[-r] - e[-r - 1] < GAP)
    return Pi, degen


def n2(u):
    return float(np.vdot(u, u).real)


def juge(Pi, psi, F, B):
    I = np.eye(len(psi))
    PF, PB = Pi[F], Pi[B]
    pf, pb = n2(PF @ psi), n2(PB @ psi)
    premier, second = (PF, PB) if pf > pb else (PB, PF)
    conj = n2(second @ (premier @ psi))
    apres_F = n2(PB @ (PF @ psi)) + n2(PB @ ((I - PF) @ psi))

    def diff(a, b):  # p(a oui, b non) + p(a non, b oui), a posée d'abord
        return n2((I - b) @ (a @ psi)) + n2(b @ ((I - a) @ psi))

    return pf, pb, conj, abs(apres_F - pb), abs(diff(PF, PB) - diff(PB, PF))


def reciprocite(Pi, W):
    def p(b, a):
        M = Pi[a] @ W @ Pi[a].conj().T
        return float(np.trace(Pi[b] @ M @ Pi[b].conj().T).real / np.trace(M).real)

    return np.array([abs(p(b, a) - p(a, b)) for a, b in itertools.combinations(range(N_ATT), 2)])


def evalue_L(codes, obs, cibles, temoins, r, lam):
    W, cl = memoire(codes, obs)
    Pi, degen = projecteurs(cl, r, lam)
    res = {}
    cache = {}
    for nom, liste in (("cible", cibles), ("temoin", temoins)):
        lignes = []
        for F, B, v in liste:
            if degen[F] or degen[B]:
                continue
            if v not in cache:
                cache[v] = indice(codes, W, v)
            lignes.append(juge(Pi, cache[v], F, B))
        res[nom] = np.array(lignes)
    c, t = res["cible"], res["temoin"]
    exclus = 1 - (len(c) + len(t)) / (len(cibles) + len(temoins))
    if len(c) == 0 or len(t) == 0:
        return {"exclus": exclus}
    return {
        "exclus": exclus,
        "E1_cible": float(np.mean(c[:, 2] > c[:, 1] + EPS)),
        "E1_temoin": float(np.mean(t[:, 2] <= t[:, 1] + EPS)),
        "F_dabord_cible": float(np.mean(c[:, 0] > c[:, 1])),
        "PF_cible": float(c[:, 0].mean()), "PB_cible": float(c[:, 1].mean()),
        "PF_temoin": float(t[:, 0].mean()), "PB_temoin": float(t[:, 1].mean()),
        "E2_ordre": float(np.median(c[:, 3])),
        "q": float(max(c[:, 4].max(), t[:, 4].max())),
        "E3": float(np.median(reciprocite(Pi, W))),
    }


def evalue_C(obs, cibles, temoins, d, kappa):
    bruit = lambda p, k=1: (1 - 2 * k * d) * p + k * d

    def conj(F, B, v):
        masque = np.all([X[:, a] == val for a, val in v], axis=0)
        return obs[masque & (X[:, F] == 1) & (X[:, B] == 1)].sum() / obs[masque].sum()

    def parts(liste):
        return np.array([(bruit(cond(obs, F, v)), bruit(cond(obs, B, v)), bruit(conj(F, B, v), 2))
                         for F, B, v in liste])

    c, t = parts(cibles), parts(temoins)

    def pc(b, a):
        return bruit(obs[(X[:, a] == 1) & (X[:, b] == 1)].sum() / obs[X[:, a] == 1].sum())

    return {
        "E1_cible": float(np.mean(c[:, 2] > c[:, 1] + EPS)),
        "E1_temoin": float(np.mean(t[:, 2] <= t[:, 1] + EPS)),
        "E2_ordre": float(np.median(kappa * np.abs(c[:, 0] - c[:, 1]))),
        "q": 0.0,
        "E3": float(np.median([abs(pc(b, a) - pc(a, b)) for a, b in itertools.combinations(range(N_ATT), 2)])),
    }


def controles(vrai, obs, cibles, temoins):
    """Arrêt au premier échec."""
    assert np.linalg.matrix_rank(CODES) == N_ATT + 1
    # profils orthonormés : projecteurs commutants, ni conjonction ni ordre
    W, cl = memoire(np.eye(len(X)), obs)
    for r in RANKS:
        Pi, _ = projecteurs(cl, r, 0.0)
        for F, B, v in cibles[:40] + temoins[:40]:
            masque = np.all([X[:, a] == val for a, val in v], axis=0)
            psi = np.where(masque, obs, 0.0)
            psi /= np.linalg.norm(psi)
            _, pb, conj, ordre, _ = juge(Pi, psi, F, B)
            assert conj <= pb + EPS and ordre < 1e-10, ("orthonormés", r, conj - pb, ordre)
    # L1 : réciprocité ; q = 0
    for lam in LAMBDAS:
        res = evalue_L(CODES, obs, cibles, temoins, 1, lam)
        W, cl = memoire(CODES, obs)
        assert reciprocite(projecteurs(cl, 1, lam)[0], W).max() < 1e-10
        assert res["q"] < 1e-10
    # invariance par rotation unitaire commune des codes
    global BASE
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((2 * N_ATT,) * 2) + 1j * rng.standard_normal((2 * N_ATT,) * 2))[0]
    ref = evalue_L(CODES, obs, cibles, temoins, 3, 0.5)
    base0 = BASE
    BASE = BASE @ U.T
    rot = evalue_L(CODES @ U.T, obs, cibles, temoins, 3, 0.5)
    BASE = base0
    for k in ref:
        assert abs(ref[k] - rot[k]) < 1e-9, ("rotation", k, ref[k], rot[k])


# e_{j,v} : base orthonormée des codes (tournée avec eux dans le contrôle d'invariance)
BASE = np.eye(2 * N_ATT).reshape(N_ATT, 2, 2 * N_ATT)


def indice(codes, W, v):
    """Un pas de rappel par la mémoire sur la description partielle v."""
    phi = sum(BASE[a, val] for a, val in v)
    psi = W @ phi
    return psi / np.linalg.norm(psi)


def main():
    sorties, retires = [], 0
    for k, seed in enumerate(SEEDS):
        vrai, obs = monde(seed)
        cibles, temoins = items(vrai, obs)
        if len(cibles) < 10 or len(temoins) < 10:
            retires += 1
            continue
        if len(sorties) < 5:
            controles(vrai, obs, cibles, temoins)
        s = {"graine": seed, "n_cibles": len(cibles), "n_temoins": len(temoins)}
        for r in RANKS:
            for lam in LAMBDAS:
                s[f"L|{r}|{lam}"] = evalue_L(CODES, obs, cibles, temoins, r, lam)
        for d in NOISE:
            for kap in KAPPA:
                s[f"C|{d}|{kap}"] = evalue_C(obs, cibles, temoins, d, kap)
        sorties.append(s)
        if k % 20 == 0:
            print(f"graine {seed} : {len(sorties)} mondes retenus, {retires} retirés", flush=True)
    OUT.write_text(json.dumps({"retires": retires, "mondes": sorties}))
    print(f"contrôles passés ; {len(sorties)} mondes retenus, {retires} retirés")


if __name__ == "__main__":
    main()
