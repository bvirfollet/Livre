"""Oracle 9, phase 1 : tirage sous contrat (S0..S6), garde-fous et serie.  Spec : contributions/claude/L'oracle 9 -- nouvelle base
experimentale.md, « Protocole de test » §1-§7.  Plaque 32x32 (1024 dimensions), figures v2 (scripts/oracle_plaque.py), Omega /= 0.

CHOIX D'IMPLEMENTATION (la spec ne les fixe pas ; a valider) :
 (1) -Laplacien = Laplacien discret de Dirichlet a 3 points (les modes de plaque en sont les vecteurs propres exacts, comme oracle_plaque.lam).
 (2) Omega(x,y) = somme de 3 modes bas (m,n<=4) a coefficients reels tires par graine, mise a l'echelle max|Omega| = w0 = 0,2 rad/pas.
 (3) Dynamique, par pas : g = dE/dpsi* ; psi <- N[psi - eta (g - mu psi)] ; psi <- exp(i Omega) psi ; psi <- N[psi + bruit], bruit de norme 0,01
     tire dans le sous-espace des 144 modes (idem pour le bruit de la sonde, de norme sigma_sonde = 0,3).
 (4) Injection : forcage -2 eps Re<e^{i phi} v_k|psi> dans E, donc terme -eps e^{i phi} v_k dans g, pendant 5 pas a partir du pas 10 ; 60 pas au total.
 (5) Decision du 6 : motif (parmi les 8) de plus fort recouvrement au pas 60 ; la sonde est reconnue si c'est la cible.
 (6) Jeu de cartes : vecteurs propres de H_mem = sum xi xi^dag - diag(sum |xi|^2) + diag(Omega) de valeur propre > max|Omega| ; si aucune ne porte
     le detail (|<v|u_detail>|^2 > 0,1), on ajoute les suivantes (garde-fou 3, consigne).  o_k = |<v_k|psi>|^2 normalise a 1, lu au pas 10 (avant injection).
 (7) Nombres aleatoires communs : sondes, bruits de dynamique, phases d'injection, et uniformes de tirage communs a toutes les conditions.
 (8) Calibrage (graines 9900-9902, S0 et S_hasard seulement) : beta fixe a 16 d'abord ; delta dans {0,3 ; 0,45 ; 0,6 ; 0,8 ; 1,0} PUIS grille affinee
     {0,5 ; 0,52 ; 0,53 ; 0,54 ; 0,55 ; 0,56 ; 0,58} (la premiere grille donnait 0 % ou 100 % : transition brutale entre 0,52 et 0,58) : la valeur dont la
     reconnaissance de A' par S0 est la plus proche de 40 % avec A >= 90 % ; si aucune, beta dans {20, 12, 24}.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # avant numpy : un thread BLAS par processus
import argparse, json, math, sys, time
import numpy as np, scipy.sparse as sp
from scipy.special import betaincinv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_plaque as pl

LSIDE, N = pl.L, pl.N
KAPPA, ETA, W0 = 0.05, 0.2, 0.2
T_TOT, T_INJ, N_INJ = 60, 10, 5
SIG_SONDE, SIG_DYN = 0.3, 0.01
Dm = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(LSIDE, LSIDE))
KLAP = (sp.kron(sp.identity(LSIDE), Dm) + sp.kron(Dm, sp.identity(LSIDE))).tocsr()
NAMES = pl.NAMES
COND = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "SH"]


class World:
    def __init__(self, seed, delta, beta):
        self.seed, self.delta, self.beta = seed, delta, beta
        XI, used, det = pl.make(seed, delta)
        self.XI144, self.det, self.stats = XI, det, pl.stats(XI, used)
        self.Xs = pl.U @ XI                                            # 1024 x 8
        self.logw = np.log(np.array([1.5, 1.5, 1, 1, 1, 1, 1, 1]))
        rng = np.random.default_rng(seed + 5)
        low = [(m, n) for m in range(1, 5) for n in range(1, 5)]
        om = np.zeros(N)
        for j in rng.choice(len(low), 3, replace=False):
            om += rng.normal() * pl.U[:, pl.IDX[low[j]]]
        self.Om = W0 * om / np.abs(om).max()
        self.rot = np.exp(1j * self.Om)
        self.deck, self.deck_info = self._deck()

    def _deck(self):
        X = self.Xs
        H = X @ X.conj().T - np.diag((np.abs(X) ** 2).sum(1)) + np.diag(self.Om)
        ev, V = np.linalg.eigh(H); order = np.argsort(-ev); ev, V = ev[order], V[:, order]
        K = int((ev > np.abs(self.Om).max()).sum())
        ud = [pl.U[:, pl.IDX[mn]] for mn in self.det]                   # directions des details (A1', A2')
        def detail_ok(K):
            return [float((np.abs(V[:, :K].conj().T @ u) ** 2).max()) for u in ud]
        K0, info = K, None
        while min(detail_ok(K)) <= 0.1 and K < 40:
            K += 1
        return V[:, :K].copy(), {"K": K, "K_plafond": K0, "valeurs_propres": [float(x) for x in ev[:K]], "recouvrement_detail": detail_ok(K)}

    def step(self, psi, noise=None, f=None, a=0.0):
        c = self.Xs.conj().T @ psi
        s = self.beta * np.abs(c) ** 2 + self.logw; s -= s.max(); pi = np.exp(s); pi /= pi.sum()
        g = KAPPA * (KLAP @ psi) - self.Xs @ (pi * c)
        if f is not None:
            g = g - a * f
        mu = float(np.real(np.vdot(psi, g)))
        psi = psi - ETA * (g - mu * psi); psi /= np.linalg.norm(psi)
        psi = self.rot * psi
        if noise is not None:
            psi = psi + noise; psi /= np.linalg.norm(psi)
        return psi

    def decide(self, psi):
        return int(np.argmax(np.abs(self.Xs.conj().T @ psi) ** 2))


def session_types(seed, n=300):
    t = [6] * 38 + [7] * 37 + [0] * 38 + [1] * 37 + [2] * 19 + [3] * 19 + [4] * 19 + [5] * 18 + [6] * 0
    t = t[:n]; rng = np.random.default_rng(seed + 31); rng.shuffle(t); return np.array(t)


def probe_data(W, t, target):
    rng = np.random.default_rng(W.seed * 100_003 + t)
    z = rng.normal(size=pl.d) + 1j * rng.normal(size=pl.d); z *= SIG_SONDE / np.linalg.norm(z)
    psi0 = pl.U @ (W.XI144[:, target] + z); psi0 /= np.linalg.norm(psi0)
    nz = rng.normal(size=(T_TOT, pl.d)) + 1j * rng.normal(size=(T_TOT, pl.d)); nz *= SIG_DYN / np.linalg.norm(nz, axis=1, keepdims=True)
    noise = nz @ pl.U.T
    phi = rng.uniform(0, 2 * math.pi)
    u = rng.uniform(size=1 + len(W.deck[0]) + 20)      # uniformes communs : [0] tirage de carte, [1:] Thompson
    h = rng.normal(size=pl.d) + 1j * rng.normal(size=pl.d); hdir = pl.U @ (h / np.linalg.norm(h))   # direction au hasard (SH)
    return psi0, noise, phi, u, hdir


def pre_inj(W, psi0, noise):
    psi = psi0
    for s in range(T_INJ):
        psi = W.step(psi, noise[s])
    return psi


def finish(W, psi, noise, card, phi, eps):
    f = np.exp(1j * phi) * card if card is not None else None
    for s in range(T_INJ, T_TOT):
        on = f is not None and s < T_INJ + N_INJ
        psi = W.step(psi, noise[s], f if on else None, eps)
    return W.decide(psi)


def draw(p, u0):
    return int(min(np.searchsorted(np.cumsum(p), u0), len(p) - 1))


def run_session(W, gamma, eps, conds=COND, n=300):
    types = session_types(W.seed, n); K = W.deck.shape[1]
    res = {c: {"ok": [], "card": []} for c in conds}
    ab = {c: np.ones((K, 2)) for c in ("S1", "S5", "S6")}                   # Beta(a, b) par carte
    kl4, sh = [], []
    for t, tg in enumerate(types):
        psi0, noise, phi, u, hdir = probe_data(W, t, int(tg))
        pst = pre_inj(W, psi0, noise)
        o = np.abs(W.deck.conj().T @ pst) ** 2; o = o / o.sum()
        pun = np.ones(K) / K
        p3 = np.exp(gamma * K * o); p3 /= p3.sum()
        p4 = np.exp(-gamma * K * o); p4 /= p4.sum()
        kl4.append(float(np.sum(p4 * np.log(p4 * K))))
        for c in conds:
            if c == "S0":
                k, card = None, None
            elif c == "SH":
                k, card = None, hdir
            else:
                if c == "S1":
                    m = ab["S1"][:, 0] / ab["S1"].sum(1); k = int(np.argmax(m + 1e-9 * u[1:1 + K]))
                elif c == "S2": k = draw(pun, u[0])
                elif c == "S3": k = draw(p3, u[0])
                elif c == "S4": k = draw(p4, u[0])
                else:
                    th = betaincinv(ab[c][:, 0], ab[c][:, 1], np.clip(u[1:1 + K], 1e-9, 1 - 1e-9))
                    pp = th * (p4 if c == "S5" else pun); pp = pp / pp.sum(); k = draw(pp, u[0])
                card = W.deck[:, k]
            dec = finish(W, pst, noise, card, phi, eps)
            ok = dec == int(tg)
            res[c]["ok"].append(ok); res[c]["card"].append(-1 if k is None else k)
            if c in ab and k is not None:
                ab[c][k, 0 if ok else 1] += 1
    return types, res, float(np.mean(kl4))


def metrics(W, types, res, last=150):
    ok = {c: np.array(res[c]["ok"]) for c in res}
    isA1 = np.isin(types, (6, 7)); isA = np.isin(types, (0, 1))
    idx_last = np.arange(len(types)) >= len(types) - last
    out = {}
    s0 = ok["S0"]
    for c in res:
        Lc = float(ok[c][isA1 & idx_last].mean()); Lall = float(ok[c][isA1].mean())
        C = float(1 - ok[c][isA & s0].mean()) if (isA & s0).any() else 0.0     # part des A reconnues par S0 et ratees avec le 9
        cards = np.array(res[c]["card"]); cards = cards[cards >= 0]
        ent = 0.0
        if len(cards):
            pr = np.bincount(cards, minlength=W.deck.shape[1]) / len(cards); ent = float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum())
        lib = isA1 & ~s0 & ok[c]
        rich = None
        if c not in ("S0", "SH") and lib.any():
            ud = [pl.U[:, pl.IDX[mn]] for mn in W.det]
            det = np.array([max(float(abs(np.vdot(W.deck[:, k], u)) ** 2) for u in ud) for k in range(W.deck.shape[1])])
            rich = float(np.mean([det[res[c]["card"][i]] > 0.1 for i in np.where(lib)[0]]))
        out[c] = {"L": Lc, "L_all": Lall, "C": C, "entropie_cartes": ent, "part_liberations_carte_detail": rich,
                  "reconnaissance_A": float(ok[c][isA].mean()), "reconnaissance_Aprime": float(ok[c][isA1].mean())}
    return out


def calibrate(seeds=(9900, 9901, 9902)):
    log = {"delta_beta": [], "gamma": [], "eps": [], "deck": []}
    best = None
    for beta in (16.0, 20.0, 12.0, 24.0):
        for delta in (0.3, 0.45, 0.5, 0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.6, 0.8, 1.0):
            rA, rAp = [], []
            for s in seeds:
                W = World(s, delta, beta)
                types, res, _ = run_session(W, 1.0, 0.0, conds=["S0"])
                ok = np.array(res["S0"]["ok"]); rA.append(ok[np.isin(types, (0, 1))].mean()); rAp.append(ok[np.isin(types, (6, 7))].mean())
            a, ap = float(np.mean(rA)), float(np.mean(rAp))
            log["delta_beta"].append({"beta": beta, "delta": delta, "reco_A": a, "reco_Aprime": ap})
            print(f"  beta={beta} delta={delta}: S0 reconnait A {a:.2f}, A' {ap:.2f}", flush=True)
            if a >= 0.9 and 0.2 <= ap <= 0.6:
                cand = (abs(ap - 0.4), beta, delta)
                if best is None or cand < best: best = cand
        if best is not None:
            break
    if best is None:
        log["arret"] = "garde-fou 1 : aucun (beta, delta) ne satisfait A >= 90 % et A' dans 20-60 %"; return log
    _, beta, delta = best; log["choix"] = {"beta": beta, "delta": delta}
    Ws = [World(s, delta, beta) for s in seeds]
    log["deck"] = [w.deck_info for w in Ws]
    gam = None
    for g in (1.0, 2.0, 4.0, 8.0):
        kls = [run_session(W, g, 0.0, conds=["S0"])[2] for W in Ws]
        log["gamma"].append({"gamma": g, "KL_S4_uniforme": float(np.mean(kls))}); print(f"  gamma={g}: KL(S4||uniforme) {np.mean(kls):.3f}", flush=True)
        if np.mean(kls) >= 0.1 and gam is None: gam = g
    if gam is None:
        log["arret"] = "garde-fou 4 : aucun gamma de {1,2,4,8} n'atteint 0,1 nat"; return log
    log["choix"]["gamma"] = gam
    eps_ch = None
    for e in (0.1, 0.2, 0.3, 0.5):
        d = []
        for W in Ws:
            types, res, _ = run_session(W, gam, e, conds=["S0", "SH"])
            m = metrics(W, types, res); d.append(m["SH"]["L"] - m["S0"]["L"])
        log["eps"].append({"eps": e, "L_SH_moins_L_S0": float(np.mean(d))}); print(f"  eps={e}: L(SH)-L(S0) = {np.mean(d):+.3f}", flush=True)
        if eps_ch is None and 0.05 <= abs(np.mean(d)) <= 0.30: eps_ch = e
    if eps_ch is None:
        log["arret"] = "garde-fou 2 : aucun eps de {0,1;0,2;0,3;0,5} ne donne |L(SH)-L(S0)| dans [0,05 ; 0,30]"; return log
    log["choix"]["eps"] = eps_ch
    return log


def _one(a):
    seed, delta, beta, gamma, eps = a
    t0 = time.time()
    W = World(seed, delta, beta)
    types, res, kl = run_session(W, gamma, eps)
    m = metrics(W, types, res)
    return {"seed": seed, "metriques": m, "KL_S4": kl, "deck": W.deck_info, "capacite": {k: (v if not isinstance(v, tuple) else list(map(float, v))) for k, v in W.stats.items()},
            "duree_s": round(time.time() - t0, 1)}


def series(delta, beta, gamma, eps, seeds, procs=15):
    from multiprocessing import Pool
    with Pool(min(procs, len(seeds))) as pool:
        return pool.map(_one, [(s, delta, beta, gamma, eps) for s in seeds])


def sign_test(R, a, b, key="L"):
    w = sum(r["metriques"][a][key] > r["metriques"][b][key] for r in R); l = sum(r["metriques"][a][key] < r["metriques"][b][key] for r in R)
    n = w + l; from math import comb
    p = sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else float("nan")
    return w, l, len(R) - w - l, p


def report(R):
    print(f"{len(R)} graines")
    for c in COND:
        if c == "SH": continue
        print(f"  {c}: L={np.mean([r['metriques'][c]['L'] for r in R]):.3f}  L_all={np.mean([r['metriques'][c]['L_all'] for r in R]):.3f}  "
              f"C={np.mean([r['metriques'][c]['C'] for r in R]):.3f}  A reconnu={np.mean([r['metriques'][c]['reconnaissance_A'] for r in R]):.3f}  "
              f"entropie={np.mean([r['metriques'][c]['entropie_cartes'] for r in R]):.2f}")
    for name, (a, b) in {"P1 S5>S1": ("S5", "S1"), "P2 S4>S3": ("S4", "S3"), "sec S4>S2": ("S4", "S2"), "sec S5>S4": ("S5", "S4"),
                         "sec S5>S6": ("S5", "S6"), "sec S6>S1": ("S6", "S1"), "S3<=S2 (S2>S3)": ("S2", "S3")}.items():
        w, l, t, p = sign_test(R, a, b)
        print(f"  {name}: {w}/{len(R)} (perdu {l}, egalites {t}), p unilat. {p:.3g}")
    cs = {c: np.mean([r['metriques'][c]['C'] for r in R]) for c in COND}
    print("  cout C(S4)-C(S0) :", f"{cs['S4']-cs['S0']:+.3f}", "| C(S5):", f"{cs['S5']:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--params", type=float, nargs=4, help="delta beta gamma eps")
    ap.add_argument("--seeds", type=int, nargs=2, default=[9000, 9030])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.calib:
        log = calibrate(); print(json.dumps({k: v for k, v in log.items() if k != "delta_beta"}, indent=1))
        if a.out: json.dump(log, open(a.out, "w"))
    if a.run:
        R = series(*a.params, list(range(*a.seeds))); report(R)
        if a.out: json.dump(R, open(a.out, "w"))


if __name__ == "__main__":
    main()
