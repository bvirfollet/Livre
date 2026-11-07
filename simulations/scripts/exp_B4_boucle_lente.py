"""Boucle lente du 9 (consigne 19, avenant v14) : le 9 ajuste lentement les temperaments Omega d'une tache a l'autre,
sans etiquettes, guide par un critere d'harmonie. PROPOSITION POUR RELECTURE : rien n'a ete lance.

Reutilise la dynamique de B4 (exp_B4_efficacite.py : powers, build_a, balanced_acc, eval_now, STABLE_N, constantes).
Seul ce qui change : la periode de base T0 est tiree par tache (le pas des impulsions est mis a l'echelle) ;
la dynamique (GAMMA, DT, T_TRIAL, BURN) reste celle de B4.

CONDITIONS  (meme tirage initial de Omega, memes taches, memes donnees, pour une graine de vie donnee)
  T0   Omega = 0, jamais modifie                       (V0)
  TOm  Omega tire comme V2 (stratifie), jamais modifie (comparaison principale)
  C1   le 9 maximise la coherence interne PLV_int en dynamique libre
  C2   le 9 maximise PLV_stim(structure) - PLV_stim(melange, meme energie)
  C3   le 9 maximise la metastabilite : ecart-type temporel de PLV_int (fenetres glissantes), pendant le stimulus
CRITERES (consigne 20, avenant v15 ; remplace la definition de 19.2, falsifiee par le garde-fou)
  theta_k(t) = arg (G c)_k(t) ; PLV_kl = |<exp i(theta_k - theta_l)>_t| ; PLV_int = moyenne sur les 6 paires ;
  PLV_stim = moyenne sur k de |<exp i(theta_k - phi_s)>_t|, phi_s(t) = 2 pi t / periode de la sequence.
  C1  PLV_int en dynamique libre (apres l'arret du stimulus, a partir de 0,25 T0)
  C2  PLV_stim(structure) - PLV_stim(melange, meme integrale de f^2 par essai apparie), pendant le stimulus
  C3  ecart-type temporel de PLV_int sur fenetres glissantes d'une periode de sequence, pendant le stimulus
  Essai du 9 : 8 unites de stimulation (fenetre = 75 % finaux) puis 2 T0_tache sans forcage.
VIE  10 taches ; par tache : a <- 0,1 N(0,1) et classifieur reinitialise ; 30 epoques (Omega gelee) ;
     critere du 9 sur 20 stimuli non etiquetes (+ 20 melanges pour C2) avec la memoire apprise ; 5 pas d'Adam (0,02)
     sur log omega (optimiseur neuf a chaque tache), borne [0,25 ; 4] x la bande des vitesses de l'ensemble des taches.
TRANSFERT  Omega gelee, 5 taches nouvelles (T0 et donnees neufs), memoire repartant de zero, epoques jusqu'au passage
     stable a 0,85 (censure a 200) ; score de la vie = moyenne sur les 5 taches.
Les conditions T0 et TOm n'ont pas de phase d'apprentissage de vie (Omega fixe) : seulement le transfert.

CHOIX D'INTERPRETATION (valides a l'avenant v15 : i, ii, iv ; les autres sont des precisions de ma part)
  (i)   Bande des vitesses [4,49 ; 15,5] rad/u, borne de log omega [1,12 ; 62,0]. TOm : tirage V2 de B4 ([3,14 ; 21,7]).
  (ii)  C1 et C3 sur 20 stimuli structures ; C2 sur 20 structures + 20 melanges.
  (iii) Periode de la sequence d'un essai = T0_tache / 1,2^k (4 impulsions par cycle), lue sur le stimulus ; le
        melange apparie reutilise la periode nominale de son essai structure.
  (iv)  Optimiseur d'Adam neuf a chaque tache.
  (v)   Fenetre libre : de 0,25 T0_tache a 2 T0_tache apres l'arret ; fenetre de stimulation : 75 % finaux des 8 unites.
  (vi)  La memoire a est detachee dans le critere du 9 : le 9 ne pilote que Omega.
  (vii) Phase libre/glissante : PLV sur fenetres glissantes de pas (periode / 4), moyennes sur les 6 paires.
  (viii) Duree de stimulation : 8 unites fixes (T_TRIAL de B4), et non 8 T0_tache ; soit 5,7 a 11,4 periodes de
        base selon la tache. Ecart a la consigne 20.3, consigne ici.
  (ix)  Graines : chaque tache recoit un bloc de 10 graines (base + 100 000 x vie + 10 x j) ; les decalages +1..+7
        restent dans le bloc. La version precedente (pas de 1) faisait coincider les donnees de la tache j+1 avec
        la validation de la tache j.
"""
import argparse, json, math, sys, time, os
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_B4_efficacite as B

CD, LAM, GAMMA, DT, NSTEPS, BURN = B.CD, B.LAM, B.GAMMA, B.DT, B.NSTEPS, B.BURN
Q_RATIO, T_TRIAL, A_STIM = B.Q_RATIO, B.T_TRIAL, B.A_STIM
T0_RANGE = (0.7, 1.4)
BAND = (2 * math.pi / T0_RANGE[1], 2 * math.pi * Q_RATIO ** 3 / T0_RANGE[0])      # vitesses de l'ensemble des taches
LOGW_BOUND = (math.log(0.25 * BAND[0]), math.log(4 * BAND[1]))
N_LEARN, N_LIFE_TASKS, N_TEST_TASKS, N_STIM = 30, 10, 5, 20
LR_A, LR_NINE, NINE_STEPS, CENSOR = 0.05, 0.02, 5, 200
CONDITIONS = ["T0", "TOm", "C1", "C2", "C3"]


# ---------------------------------------------------------------- taches et stimuli
T0_OUT_RANGE = (1.4, 2.0)   # transfert hors plage (consigne 23.2) : vitesses plus lentes que toutes celles vecues


def task_of(life, j, t0_range=None):
    """Tache j de la vie : periode de base et graine de donnees (identiques pour toutes les conditions)."""
    lo, hi = t0_range or T0_RANGE
    rng = np.random.default_rng(1_000_000 + 100_000 * life + j)
    return {"T0": float(np.exp(rng.uniform(math.log(lo), math.log(hi)))),
            "seed": 50_000_000 + 100_000 * life + 10 * j}


def forcing(classes, rng, T0t, shuffled=False):
    f = np.zeros((len(classes), NSTEPS, 4), np.float32)
    for b, k in enumerate(classes):
        step = T0t / Q_RATIO ** k / 4
        t, s = 0.0, 0
        while t < T_TRIAL:
            L = step * (rng.uniform(0.2, 1.8) if shuffled else rng.uniform(0.95, 1.05))
            amp = A_STIM * (1 + 0.05 * rng.standard_normal())
            i0 = int(round(t / DT)); i1 = int(round(min(t + L / 2, T_TRIAL) / DT))
            f[b, i0:i1, s] = amp
            t += L; s = (s + 1) % 4
    f += (0.05 * rng.standard_normal(f.shape) * (f != 0)).astype(np.float32)
    return torch.tensor(f)


def dataset(n_per_class, seed, T0t, shuffled=False):
    rng = np.random.default_rng(seed)
    cls = [k for k in range(4) for _ in range(n_per_class)]
    return forcing(cls, rng, T0t, shuffled), torch.tensor(cls)


def n_free(T0t):
    return int(round(2 * T0t / DT))


def unlabeled_pair(n, seed, T0t):
    """n stimuli structures + n melanges apparies, SANS etiquettes renvoyees, prolonges de 2 T0 sans forcage.
    Le melange est remis a l'echelle pour que l'integrale de f^2 egale celle de l'essai structure apparie.
    Renvoie (f_struct, f_mix, periodes)."""
    rng = np.random.default_rng(seed)
    cls = [int(k) for k in rng.integers(0, 4, n)]
    fs, fm = forcing(cls, rng, T0t), forcing(cls, rng, T0t, shuffled=True)
    fm = fm * (fs.pow(2).sum((1, 2)) / fm.pow(2).sum((1, 2))).sqrt()[:, None, None]
    pad = torch.zeros(n, n_free(T0t), 4)
    return torch.cat([fs, pad], 1), torch.cat([fm, pad], 1), torch.tensor([T0t / Q_RATIO ** k for k in cls])


# ---------------------------------------------------------------- dynamique et parametre d'ordre
def phasors(a, G, f, T0t):
    """Phases unitaires u_k = (G c)_k / |(G c)_k| sur la fenetre de stimulation (n dans [BURN, NSTEPS)) et sur la
    fenetre libre (n dans [NSTEPS + 0,25 T0/DT, fin)). Differentiable. Renvoie (U_stim, U_free) : (B,T,4) complexes."""
    Gc = G.to(CD)
    M = -GAMMA * torch.eye(4, dtype=CD) + LAM * (a @ Gc)
    E = torch.linalg.matrix_exp(M * DT)
    Fm = torch.linalg.solve(M, E - torch.eye(4, dtype=CD))
    ET, ft = E.T, f.to(CD) @ Fm.T
    c = torch.zeros(f.shape[0], 4, dtype=CD)
    GT, S, Fr = Gc.T, [], []
    free0 = NSTEPS + int(round(0.25 * T0t / DT))
    for n, fn in enumerate(ft.unbind(1)):
        c = c @ ET + fn
        if BURN <= n < NSTEPS or n >= free0:
            z = c @ GT
            (S if n < NSTEPS else Fr).append(z / (z.abs() + 1e-9))
    return torch.stack(S, 1), torch.stack(Fr, 1)


PAIRS = [(k, l) for k in range(4) for l in range(k + 1, 4)]


def pair_phasors(U):
    return torch.stack([U[..., k] * U[..., l].conj() for k, l in PAIRS], -1)       # (B,T,6)


def plv_int(U):
    """PLV interne par essai : moyenne sur les 6 paires de |<exp i(theta_k - theta_l)>_t|. (B,)"""
    return pair_phasors(U).mean(1).abs().mean(-1)


def plv_stim(U, periods):
    """Verrouillage au stimulus par essai : moyenne sur k de |<exp i(theta_k - phi_s)>_t|, phi_s = 2 pi t / periode."""
    t = torch.arange(BURN, NSTEPS, dtype=torch.float64) * DT
    ph = torch.exp(-2j * math.pi * t[None, :] / periods.double()[:, None]).to(CD)         # (B,T)
    return (U * ph[:, :, None]).mean(1).abs().mean(-1)


def plv_int_std(U, periods):
    """Ecart-type temporel de PLV_int sur fenetres glissantes d'une periode (pas = periode/4), moyenne sur les essais."""
    P, out = pair_phasors(U), []
    for b in range(U.shape[0]):
        L = int(round(float(periods[b]) / DT)); stride = max(L // 4, 1)
        cs = torch.cat([torch.zeros(1, P.shape[2], dtype=CD), P[b].cumsum(0)], 0)
        st = torch.arange(0, P.shape[1] - L + 1, stride)
        out.append(((cs[st + L] - cs[st]) / L).abs().mean(-1).std())
    return torch.stack(out).mean()


def criterion(code, a, logw, G, T0t, pair):
    """Critere maximise par le 9. a detachee (le 9 ne pilote que Omega). pair = (f_struct, f_mix, periodes)."""
    fs, fm, per = pair
    A = (a.detach() - torch.diag(torch.diag(a.detach()))) + 1j * torch.diag(torch.exp(logw) / LAM).to(CD)
    Us, Uf = phasors(A, G, fs, T0t)
    if code == "C1":
        return plv_int(Uf).mean()
    if code == "C2":
        Um, _ = phasors(A, G, fm, T0t)
        return plv_stim(Us, per).mean() - plv_stim(Um, per).mean()
    if code == "C3":
        return plv_int_std(Us, per)
    raise ValueError(code)


# ---------------------------------------------------------------- apprentissage d'une tache
def learn_task(omega, task, G, n_epochs, stop_at_stable=False, n_per_class=50):
    """a <- 0,1 N(0,1), classifieur neuf, Omega gelee. Renvoie (a, epoque du passage stable ou n_epochs, censure)."""
    seed, T0t = task["seed"], task["T0"]
    g = torch.Generator().manual_seed(seed)
    P = (B.INIT_SCALE * torch.randn(4, 4, generator=g, dtype=torch.float64)).requires_grad_(True)
    d = (torch.as_tensor(omega, dtype=torch.float64) / LAM).detach()
    torch.manual_seed(seed)
    clf = torch.nn.Linear(4, 4)
    opt = torch.optim.Adam([{"params": [P], "lr": LR_A}, {"params": clf.parameters(), "lr": B.LR_CLF}])
    ftr, ytr = dataset(n_per_class, seed + 1, T0t)
    fva, yva = dataset(25, seed + 2, T0t)
    stable, run_len = None, 0
    for ep in range(1, n_epochs + 1):
        opt.zero_grad()
        Ptr = B.powers(B.build_a(P, d), G, ftr)
        mu, sd = Ptr.mean(0).detach(), Ptr.std(0).detach() + 1e-12
        torch.nn.functional.cross_entropy(clf(((Ptr - mu) / sd).float()), ytr).backward(); opt.step()
        with torch.no_grad():
            nrm = (P - P.T).norm()
            if nrm > B.NORM_BOUND:
                P.mul_(B.NORM_BOUND / nrm)
        if B.eval_now(ep):
            with torch.no_grad():
                acc = B.balanced_acc(clf(((B.powers(B.build_a(P, d), G, fva) - mu) / sd).float()), yva)
            run_len = run_len + 1 if acc >= B.THRESH else 0
            if stable is None and run_len >= B.STABLE_N:
                stable = ep
                if stop_at_stable:
                    break
    a = B.build_a(P.detach(), d)
    return a, (stable if stable is not None else n_epochs), stable is None


# ---------------------------------------------------------------- une vie
def omega_init(cond, life):
    """Meme tirage initial pour toutes les conditions (graine de vie) ; T0 : Omega = 0."""
    if cond == "T0":
        return np.zeros(4)
    return B.stratified_omegas(np.random.default_rng(7_000_000 + life))


def test_tasks(life):
    return [task_of(life, 100 + j) for j in range(N_TEST_TASKS)]


def transfer_score(omega, life, G):
    """Mesure principale (taches 100-104) + deux mesures secondaires preenregistrees (consigne 23.2) :
    peu de donnees (taches 200-204, 25 exemples par classe) et hors plage (taches 300-304, T0 dans T0_OUT_RANGE)."""
    def run(tasks, n_per_class=50):
        ep = [learn_task(omega, t, G, CENSOR, stop_at_stable=True, n_per_class=n_per_class)[1:] for t in tasks]
        return [e for e, _ in ep], [c for _, c in ep], float(np.mean([e for e, _ in ep]))
    e, c, sc = run(test_tasks(life))
    el, cl, scl = run([task_of(life, 200 + j) for j in range(N_TEST_TASKS)], 25)
    eo, co, sco = run([task_of(life, 300 + j, T0_OUT_RANGE) for j in range(N_TEST_TASKS)])
    return {"epochs": e, "censored": c, "score": sc, "epochs_low": el, "censored_low": cl, "score_low": scl,
            "epochs_out": eo, "censored_out": co, "score_out": sco}


def plv_report(omega, a, task, G):
    """PLV_int libre, PLV_stim structure et melange, avec la memoire apprise (descriptif)."""
    A = (a - torch.diag(torch.diag(a))) + 1j * torch.diag(torch.as_tensor(omega, dtype=torch.float64) / LAM).to(CD)
    fs, fm, per = unlabeled_pair(N_STIM, task["seed"] + 7, task["T0"])
    with torch.no_grad():
        Us, Uf = phasors(A, G, fs, task["T0"]); Um, _ = phasors(A, G, fm, task["T0"])
        return {"plv_int_libre": float(plv_int(Uf).mean()), "plv_stim_structure": float(plv_stim(Us, per).mean()),
                "plv_stim_melange": float(plv_stim(Um, per).mean())}


def live(cond, life, G, log=True):
    """Phase de vie du 9 (C1-C3). Renvoie omega final et les trajectoires."""
    logw = torch.tensor(np.log(omega_init(cond, life)), dtype=torch.float64)
    traj = {"crit": [], "crit_after": [], "std_logw": [], "omega": [], "plv": []}
    for j in range(N_LIFE_TASKS):
        task = task_of(life, j)
        a, ep, _ = learn_task(torch.exp(logw).numpy(), task, G, N_LEARN)
        pair = unlabeled_pair(N_STIM, task["seed"] + 3, task["T0"])
        lw = logw.clone().requires_grad_(True)
        opt = torch.optim.Adam([lw], lr=LR_NINE)
        crit0 = None
        for _ in range(NINE_STEPS):
            opt.zero_grad()
            crit = criterion(cond, a, lw, G, task["T0"], pair)
            (-crit).backward(); opt.step()
            with torch.no_grad():
                lw.clamp_(*LOGW_BOUND)
            crit0 = float(crit) if crit0 is None else crit0
        logw = lw.detach()
        with torch.no_grad():
            crit_after = float(criterion(cond, a, logw, G, task["T0"], pair))
        om = torch.exp(logw).numpy()
        traj["crit"].append(crit0); traj["crit_after"].append(crit_after); traj["std_logw"].append(float(logw.std())); traj["omega"].append(om.tolist())
        traj["plv"].append(plv_report(om, a, task, G))
        if log:
            print(f"    [{cond} vie={life}] tache {j}: crit={crit0:.3f}->{crit_after:.3f} std log w={float(logw.std()):.3f} "
                  f"omega={np.round(om, 1)} ({ep} ep. de la tache)", flush=True)
    return torch.exp(logw).numpy(), traj


def run_life(cond, life, G, log=True):
    t = time.time()
    if cond in ("T0", "TOm"):
        om, traj = omega_init(cond, life), None
    else:
        om, traj = live(cond, life, G, log)
    res = {"cond": cond, "life": life, "omega_init": omega_init(cond, life).tolist(), "omega_final": om.tolist(),
           "std_logw_final": float(np.log(om).std()) if cond != "T0" else 0.0,
           "displacement": float(np.linalg.norm(np.log(om) - np.log(omega_init(cond, life)))) if cond != "T0" else 0.0,
           "traj": traj}
    res.update(transfer_score(om, life, G))
    res["seconds"] = time.time() - t
    return res


# ---------------------------------------------------------------- garde-fous (19.7) et autotest
def _scan(a, G, task, pair, label):
    z = np.log(B.stratified_omegas(np.random.default_rng(1))); z = z - z.mean()
    lbar = math.log(math.sqrt(BAND[0] * BAND[1]))
    def crits(logw):
        lw = torch.tensor(logw, dtype=torch.float64)
        with torch.no_grad():
            return [float(criterion(c, a, lw, G, task["T0"], pair)) for c in ("C1", "C2", "C3")]
    print(f"  [{label}] dispersion s (omega_k = wbar exp(s z_k)) :")
    scan = [(s, crits(lbar + s * z)) for s in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)]
    for s, c in scan:
        print(f"    s={s:4.2f}  C1={c[0]:.3f}  C2={c[1]:+.3f}  C3={c[2]:.4f}")
    c1 = [c[0] for _, c in scan]; c2 = [c[1] for _, c in scan]; c3 = [c[2] for _, c in scan]
    c2_0 = crits(np.full(4, -30.0))[1]
    rng2 = max(c2) - min(c2)
    print(f"  (1) C1 maximal a la plus petite dispersion (s=0) : {'OUI' if int(np.argmax(c1)) == 0 else 'NON'}")
    print(f"  (2) |C2(Omega=0)| = {abs(c2_0):.4f} < 10 % de l'etendue de C2 ({0.1 * rng2:.4f}) : {'OUI' if abs(c2_0) < 0.1 * rng2 else 'NON'}")
    print(f"  (3) C3 : maximum intermediaire : {'OUI' if 0 < int(np.argmax(c3)) < len(c3) - 1 else 'NON'}")


def guardrail(G):
    """Garde-fou v2 (20.4) : sur memoire aleatoire fixe (critere), puis memoire apprise sur une tache (descriptif)."""
    print("== garde-fou 20.4 ==")
    g = torch.Generator().manual_seed(0)
    P = B.INIT_SCALE * torch.randn(4, 4, generator=g, dtype=torch.float64)
    a = B.build_a(P, torch.zeros(4, dtype=torch.float64))
    task = task_of(0, 0)
    pair = unlabeled_pair(N_STIM, 11, task["T0"])
    _scan(a, G, task, pair, "memoire aleatoire fixe (critere)")
    om = B.stratified_omegas(np.random.default_rng(7_000_000))
    a_l, ep, _ = learn_task(om, task, G, N_LEARN)
    _scan(a_l, G, task, pair, "memoire apprise sur la tache 0, 30 epoques (descriptif, sans critere)")


def selftest(G):
    """Gradient autograd du critere par rapport a log omega contre differences finies (C1, C2, C3)."""
    print("== autotest : gradient du critere par rapport a log omega ==")
    P = 0.1 * torch.randn(4, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    a = B.build_a(P, torch.zeros(4, dtype=torch.float64))
    task = task_of(0, 0)
    pair = unlabeled_pair(4, 21, task["T0"])
    lw0 = torch.log(torch.tensor(B.stratified_omegas(np.random.default_rng(3)), dtype=torch.float64))
    for c in ("C1", "C2", "C3"):
        lw = lw0.clone().requires_grad_(True)
        criterion(c, a, lw, G, task["T0"], pair).backward(); g_auto = lw.grad[1].item()
        eps = 1e-5
        with torch.no_grad():
            lp, lm = lw0.clone(), lw0.clone(); lp[1] += eps; lm[1] -= eps
            g_fd = (criterion(c, a, lp, G, task["T0"], pair) - criterion(c, a, lm, G, task["T0"], pair)).item() / (2 * eps)
        print(f"  {c}: autograd={g_auto:+.6f}  diff. finies={g_fd:+.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=CONDITIONS)
    ap.add_argument("--lives", type=int, nargs="+", default=[5000])
    ap.add_argument("--r", type=float, default=2.0)
    ap.add_argument("--guardrail", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    G = B.load_gram(args.r)
    if args.selftest:
        selftest(G); sys.exit(0)
    if args.guardrail:
        guardrail(G); sys.exit(0)
    results = []
    for life in args.lives:
        for cond in args.conds:
            res = run_life(cond, life, G)
            results.append(res)
            print(f"vie={life} {cond:3s} score={res['score']:.1f} bas={res['score_low']:.1f} hors={res['score_out']:.1f} depl={res['displacement']:.2f} epochs={res['epochs']} std log w={res['std_logw_final']:.3f} "
                  f"({res['seconds']:.0f}s)", flush=True)
            if args.out:
                json.dump(results, open(args.out, "w"), indent=1)
