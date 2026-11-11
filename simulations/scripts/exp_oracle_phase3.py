"""Oracle 9, phase 3 : stress et voix calme (V0, V1, V2, V2*, V3).  Spec : « Phase 3 » du document de base.  Omega = 0, calcul exact dans la base
des 144 modes (scripts/oracle_plaque.py, figures v2, delta = 0,6 comme en phase 0), beta = 16, kappa = 0,05, eta = 0,2.

CHOIX D'IMPLEMENTATION (la spec ne les fixe pas ; a valider) :
 (1) Jeu de cartes : K = 8 vecteurs propres de W (spatial, sans Omega, facteur 4, erratum du 11 nov.), projetes sur les 144 modes (norme conservee consignee).
 (2) Bruit de rappel : a chaque iteration psi <- cos(th) psi + sin(th) s, th ~ N(0, nu^2), s unitaire orthogonal a psi et i psi (norme conservee).
     V2 : s = combinaison de cartes = 1er vecteur propre de la covariance des o_k sur une fenetre glissante, recalcule toutes les 50 iterations.
     V3 : s = r tire au hasard (renouvele a chaque iteration), orthogonalise de meme.  V2* : s = mode le plus mou de la hessienne (BdG, exact), recalcule toutes les 50 it.
 (3) UNITE DE TEMPS : la spec dit « fenetre >= 20 unites de temps » sans fixer l'unite ; on prend t = eta x iterations, donc fenetre = 100 iterations (= 20).
 (4) Rien d'autre ne bruite le 6 en phase 3 (la spec ne decrit pas de bruit de dynamique) : sans le 9, la dynamique est deterministe.
 (5) Vallee quittee : recouvrement |<psi_vallee|psi>| < 0,95 a un instant quelconque ; recouvrement moyen = moyenne temporelle sur toute la trajectoire.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_plaque as pl
import exp_oracle_phase1 as p1

ETA = 0.2
WIN, RECOMP = 100, 50
RIGHT = [0, 1, 2, 3, 4, 5]          # A1, A2, m3..m6
ILLU = [6, 7]


class Plate:
    def __init__(self, seed, beta=16.0, delta=0.6):
        self.seed = seed
        self.XI, used, self.det = pl.make(seed, delta)
        self.mem = pl.Mem(self.XI, beta=beta)
        W1 = p1.World(seed, delta, beta)          # jeu de cartes spatial (K = 8), puis projection sur les 144 modes
        V = pl.U.conj().T @ W1.deck               # 144 x K
        self.retenue = [float(x) for x in np.linalg.norm(V, axis=0)]
        self.deck = V / np.linalg.norm(V, axis=0)
        self.K = self.deck.shape[1]

    def valleys(self):
        P, _ = self.mem.relax(self.XI.copy(), steps=60000, tol=1e-9)
        return P


def orth(s, psi):
    s = s - np.vdot(psi, s) * psi
    n = np.linalg.norm(s)
    return s / n if n > 1e-12 else s


def soft_mode(pl_, psi, mu_a=0.0):
    ev, vec = pl_.mem.bdg(psi)
    return orth(vec[:, 0], psi)


def run(plate, psi0, cond, nu, a=0.0, f=None, steps=20000, rng=None, record=None):
    """Une trajectoire. cond in V0, V1, V2, V2s, V3. Renvoie (psi_final, min recouvrement, recouvrement moyen, f0(t) optionnel)."""
    mem = plate.mem
    if cond == "V1":
        mem = pl.Mem(plate.XI, beta=12.0)
    psi = psi0.copy(); s = None; hist = []
    ov_min, ov_sum = 1.0, 0.0
    for t in range(steps):
        G = mem.grad(psi[:, None], f, a)[:, 0]
        mu = float(np.real(np.vdot(psi, G)))
        psi = psi - ETA * (G - mu * psi); psi /= np.linalg.norm(psi)
        if cond in ("V2", "V2s", "V3") and nu > 0:
            if cond == "V2":
                c = plate.deck.conj().T @ psi; hist.append(np.abs(c) ** 2 / (np.abs(c) ** 2).sum())
                if len(hist) > WIN: hist.pop(0)
                if s is None or t % RECOMP == 0:
                    if len(hist) >= 10:
                        C = np.cov(np.array(hist).T); w, v = np.linalg.eigh(C)
                        s = orth(plate.deck @ v[:, -1], psi)
                    else:
                        s = orth(rng.normal(size=pl.d) + 1j * rng.normal(size=pl.d), psi)
                else:
                    s = orth(s, psi)
            elif cond == "V2s":
                if s is None or t % RECOMP == 0: s = soft_mode(plate, psi)
                else: s = orth(s, psi)
            else:
                s = orth(rng.normal(size=pl.d) + 1j * rng.normal(size=pl.d), psi)
            th = rng.normal() * nu
            psi = np.cos(th) * psi + np.sin(th) * s; psi /= np.linalg.norm(psi)
        if record is not None:
            record(t, psi)
    return psi


def guard_nu(seed, nu, conds=("V2", "V3")):
    """Garde-fou de nu (graine, nu) : sans stress, 20 000 iterations depuis chaque vallee juste (et illusions, a part)."""
    pt = Plate(seed); P = pt.valleys(); out = {}
    for cond in conds:
        rng = np.random.default_rng(seed * 7 + 13)
        res = {}
        for k in range(8):
            ovs = []
            rec = lambda t, psi, k=k: ovs.append(abs(np.vdot(P[:, k], psi)))
            run(pt, P[:, k], cond, nu, steps=20000, rng=rng, record=rec)
            res[pt_name(k)] = {"min": float(min(ovs)), "moyen": float(np.mean(ovs)), "quittee": bool(min(ovs) < 0.95)}
        right = [res[pt_name(k)] for k in RIGHT]
        out[cond] = {"vallees": res, "nb_justes_quittees": int(sum(r["quittee"] for r in right)),
                     "recouvrement_moyen_justes": float(np.mean([r["moyen"] for r in right])),
                     "illusions_quittees": int(sum(res[pt_name(k)]["quittee"] for k in ILLU))}
    return {"seed": seed, "nu": nu, "retenue_cartes": pt.retenue, "K": pt.K, "conds": out}


def pt_name(k): return pl.NAMES[k]


def _g(a): return guard_nu(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.guard:
        from multiprocessing import Pool
        jobs = [(s, nu) for s in (9900, 9901, 9902) for nu in (0.002, 0.005, 0.01, 0.02)]
        t0 = time.time()
        with Pool(12) as pool: R = pool.map(_g, jobs)
        for r in R:
            print(r["seed"], r["nu"], {c: (v["nb_justes_quittees"], round(v["recouvrement_moyen_justes"], 4), v["illusions_quittees"]) for c, v in r["conds"].items()}, flush=True)
        print("duree", round(time.time() - t0))
        if a.out: json.dump(R, open(a.out, "w"))


if __name__ == "__main__":
    main()
