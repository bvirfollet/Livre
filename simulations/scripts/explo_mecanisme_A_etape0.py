"""Étape 0 exploratoire du mécanisme A : prédire un attribut masqué, en ligne.

docs/brouillons/Note_condition_E1_et_mecanismes.md (§4, §7). Graines jetables, aucun seuil.
Règle : un pas de gradient local par observation ; ni conjonction ni ordre dans la perte.
Codes et sous-espaces RÉELS. Ce n'est pas le BERT hermitien : seul le principe de l'attribut masqué est repris.
APPROXIMATIONS PROVISOIRES (hors modèle) : n = 5 attributs, d et r fixés ; codes préalloués au hasard
(équivalent à une attribution à la première rencontre) ; fréquences vraies pour items et évaluation.
Les passes sont vectorisées sur (monde, initialisation) : commodité de calcul, les apprentissages sont indépendants.
"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explo_composant_E1E3_etape0 as E  # mondes, items

N = E.N_ATT
X = E.X
N_WORLDS, N_INIT, T = 20, 8, 100_000
CONFIGS = ((4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 2), (16, 4))
ETA0, TAU, CLIP, EPS = 0.03, 20_000, 0.01, 1e-12   # pas choisi sur la seule perte de prédiction
HEBB = 30_000  # la mémoire de Hebb (moyenne glissante) n'est calculée que sur les derniers pas
OUT = E.OUT.parent / "explo_mecanisme_A_etape0.json"


def mondes():
    out = []
    for seed in E.SEEDS:
        vrai, _ = E.monde(seed)
        c, t = E.items(vrai, vrai)
        if len(c) >= 10 and len(t) >= 10:
            out.append((seed, vrai / vrai.sum(), c, t))
        if len(out) == N_WORLDS:
            return out
    raise RuntimeError("pas assez de mondes")


def alea(rng, shape):
    return rng.standard_normal(shape)


def orthonorme(V):
    """Gram-Schmidt vectorisé sur les r colonnes de V (R,d,r)."""
    for i in range(V.shape[2]):
        v = V[:, :, i]
        for j in range(i):
            u = V[:, :, j]
            v = v - (u * v).sum(1, keepdims=True) * u
        V[:, :, i] = v / np.sqrt((v * v).sum(1, keepdims=True))
    return V


def apprend(W_, d, r, seed, eta0=ETA0, steps=T):
    """Retourne codes U (R,N,2,d), cadres V (R,N,d,r), mémoire de Hebb (R,d,d), perte finale (R)."""
    R = len(W_) * N_INIT
    rng = np.random.default_rng([seed, d, r])
    U = alea(rng, (R, N, 2, d))
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    V = np.linalg.qr(alea(rng, (R, N, d, r)))[0]
    H = np.zeros((R, d, d))
    cdf = np.cumsum([w[1] for w in W_], axis=1)
    flux = np.random.default_rng(12345)  # même flux pour toutes les initialisations d'un monde
    run = np.arange(R)
    att = np.arange(N)
    perte, n_perte = np.zeros(R), 0
    for k in range(steps):
        tir = flux.random(len(W_))
        obs = np.minimum((cdf < tir[:, None]).sum(1), len(X) - 1)
        x = np.repeat(X[obs], N_INIT, axis=0)                    # (R,N)
        # masque : 1 cible cachée, plus 0 à 3 autres attributs cachés
        ordre = np.argsort(flux.random((len(W_), N)), axis=1)
        caches = 1 + flux.integers(0, N - 1, len(W_))
        rang = np.argsort(ordre, axis=1)
        m = np.repeat(ordre[:, 0], N_INIT)
        connus = np.repeat(rang >= caches[:, None], N_INIT, axis=0)  # (R,N)

        codes = U[run[:, None], att, x]                          # (R,N,d)
        s = (codes * connus[:, :, None]).sum(1)
        n2 = (np.abs(s) ** 2).sum(1, keepdims=True)
        Vm = V[run, m]                                           # (R,d,r)
        a = np.einsum("Rdr,Rd->Rr", Vm.conj(), s)
        Ps = np.einsum("Rdr,Rr->Rd", Vm, a)
        p = (np.abs(a) ** 2).sum(1) / n2[:, 0]
        y = x[run, m]
        pc = np.clip(p, CLIP, 1 - CLIP)
        g = np.where(y == 1, -1 / pc, 1 / (1 - pc))              # dL/dp
        eta = eta0 / (1 + k / TAU)
        # gradient sur V_m (puis réorthonormalisation des r vecteurs) et sur les codes présents
        Vm = Vm - eta * (g / n2[:, 0])[:, None, None] * s[:, :, None] * a.conj()[:, None, :]
        V[run, m] = orthonorme(Vm)
        grad_s = (g[:, None] / n2) * (Ps - p[:, None] * s)
        codes = codes - eta * grad_s[:, None, :] * connus[:, :, None]
        codes /= np.linalg.norm(codes, axis=-1, keepdims=True)
        U[run[:, None], att, x] = codes
        # mémoire de Hebb : moyenne courante des états des observations complètes
        if k >= steps - HEBB:
            full = codes.sum(1)
            full /= np.linalg.norm(full, axis=1, keepdims=True)
            H += (full[:, :, None] * full[:, None, :] - H) / min(k - (steps - HEBB) + 1, 5000)
        if k >= steps - 5000:
            perte += -np.log(np.where(y == 1, pc, 1 - pc))
            n_perte += 1
    return U, V, H, perte / n_perte


def mesure(U, V, H, cibles, temoins, vrai):
    """Toutes les mesures d'un apprentissage (un monde, une initialisation)."""
    def indice(v):
        s = sum(U[a, val] for a, val in v)
        return s / np.linalg.norm(s)

    Pi = [V[j] @ V[j].conj().T for j in range(N)]
    n2 = lambda u: float(np.vdot(u, u).real)

    def s_cond(F, B):
        return vrai[(X[:, F] == 1) & (X[:, B] == 1)].sum() / vrai[X[:, F] == 1].sum()

    res, items = {}, {}
    for nom, liste in (("cible", cibles), ("temoin", temoins)):
        L = []
        for F, B, v in liste:
            psi = indice(v)
            f, p, conj, ordre, q = E.juge(Pi, psi, F, B)
            # oubli du contexte : f et p du modèle, q1 = P(B|F) vraie
            conj_o = f * s_cond(F, B) if f > p else conj
            L.append((f, p, conj, ordre, q, conj_o, conj / f if f > p else np.nan))
        items[nom] = np.array(L)
    c, t = items["cible"], items["temoin"]
    res["E1_cible"] = float(np.mean(c[:, 2] > c[:, 1] + EPS))
    res["E1_temoin"] = float(np.mean(t[:, 2] <= t[:, 1] + EPS))
    res["oubli_cible"] = float(np.mean(c[:, 5] > c[:, 1] + EPS))
    res["oubli_temoin"] = float(np.mean(t[:, 5] <= t[:, 1] + EPS))
    res["E2"] = float(np.median(c[:, 3]))
    res["q"] = float(max(c[:, 4].max(), t[:, 4].max()))
    res["F_dabord"] = float(np.mean(c[:, 0] > c[:, 1]))
    res["E3"] = float(np.median(E.reciprocite(Pi, H)))
    # calibration des questions simples sur toutes les descriptions à 3 attributs
    ecarts, etats = [], []
    for j in range(N):
        for trois in itertools.combinations([a for a in range(N) if a != j], 3):
            for vals in itertools.product([0, 1], repeat=3):
                v = tuple(zip(trois, vals))
                psi = indice(v)
                ecarts.append(n2(Pi[j] @ psi) - E.cond(vrai, j, v))
                etats.append(psi)
    res["calib"] = float(np.mean(np.abs(ecarts)))
    # rang effectif de chaque question (diagnostic externe)
    etats = np.array(etats).T
    rangs = []
    for j in range(N):
        phi = V[j].conj().T @ etats
        phi /= np.linalg.norm(phi, axis=0)
        lam = np.linalg.eigvalsh(phi @ phi.conj().T / phi.shape[1])
        rangs.append(1.0 / float((lam ** 2).sum()))
    res["rangs"] = rangs
    res["overlap"] = [float(np.trace(Pi[a] @ Pi[b]).real / V.shape[2]) for a, b in itertools.combinations(range(N), 2)]
    res["err_cible"] = (c[:, 2] > c[:, 1] + EPS).astype(int).tolist()
    res["err_temoin"] = (t[:, 2] > t[:, 1] + EPS).astype(int).tolist()
    res["q1"] = np.nan_to_num(np.concatenate([c[:, 6], t[:, 6]]), nan=-1).tolist()
    return res


def une_config(cfg):
    d, r = cfg
    M = mondes()
    U, V, H, perte = apprend(M, d, r, seed=1)
    runs = []
    for w, (seed, vrai, c, t) in enumerate(M):
        for i in range(N_INIT):
            k = w * N_INIT + i
            res = mesure(U[k], V[k], H[k], c, t, vrai)
            res.update(monde=seed, init=i, perte=float(perte[k]))
            runs.append(res)
    return f"{d}|{r}", runs


def main():
    sorties, t0 = {}, time.time()
    with Pool(len(CONFIGS)) as pool:
        for cle, runs in pool.imap_unordered(une_config, CONFIGS):
            sorties[cle] = runs
            OUT.write_text(json.dumps(sorties))
            print(f"d|r={cle} perte={np.mean([x['perte'] for x in runs]):.4f} "
                  f"calib={np.mean([x['calib'] for x in runs]):.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
