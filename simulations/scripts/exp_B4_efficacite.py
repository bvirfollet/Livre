"""Test B4 (efficacite d'apprentissage d'un rythme) -- banc d'entrainement.
Consigne : contributions/claude/consignes_diagonale_frequences_propres.md, sections 9 a 14.

ETAT : version de l'avenant v10 (taux de la memoire seul). Series x0,5 et x2 relancees ; x1 inchange.

CONVENTION : psi' = W psi -> la precession est portee par Im(diag).
DYNAMIQUE (ecart a la 9.2, consigne 12.1) : B est simule SANS W_hebb :
    z' = -gamma z + lam * H(a) z + A * xi_s(t),    H = sum_ts a_ts xi_t xi_s^dag,  z = sum_k c_k xi_k
    c' = (-gamma + lam * a G) c + A e_s    (G = Gram des motifs ; propagateur exact par pas DT)
LECTURE : P_k = moyenne sur les 75 % finaux de |(G c)_k|^2 ; caracteristiques standardisees
(moyenne/ecart-type de l'apprentissage, derniere passe d'apprentissage) ; classifieur lineaire 4 -> 4
commun a toutes les variantes ; entropie croisee ; Adam plein lot ; 1 epoque = 1 pas.
PARAMETRISATION de a :  a = (P - P^T) + i diag(d)   (P reelle 4x4 apprise ; d reel)
  anti-hermitienne (conservative) pour toute valeur de P et d ; diagonale reelle de a nulle par structure.
  Borne : ||P - P^T||_F <= NORM_BOUND (40, consigne >= 12 ; voir constante), partie hors diagonale seulement.
VARIANTES  (d = diagonale imaginaire de a ; la frequence effective est lam*d)
  V0   d = 0
  V1   d appris librement, init 0, meme taux que a, non borne
  V1b  comme V1 mais d init = 0,01 N(0,1) (V1 : point selle, == V0)
  V0La avenant v11 : V0L avec O = identite (frequences sur les paires de motifs (0,1) et (2,3))
  V2-2 avenant v11 : V2 a deux frequences (w0=w1, w2=w3), une par moitie (log) de la bande ; le Gram les etale
  V0Ls consigne 17 : memes frequences que V2-2 (meme tirage, meme placement), mais en echange antisymetrique
       entre les paires de motifs (0,1) et (2,3), O = identite, d = 0 (seule la structure differe de V2-2)
  V2   d gele = omega_k / lam, omega_k tires par strates log dans [0,5 w_min ; 2 w_max_stim]
  V2u  d gele = omega_bar / lam, meme omega_bar pour les 4 motifs (tire dans la meme plage)
  V3   d init comme V2, appris au taux lr_a / 20, borne |lam d| <= 2 w_max_stim
  V0L  consigne 13.1 : comme V0 (diagonale nulle), a antisymetrique reelle ALEATOIRE dont les 2 frequences de
       lam*(aG) sont tirees log-uniformes dans la meme bande que V2 (egale la bande, pas seulement la norme)
Initialisation : P = 0,1 * N(0,1) (comme ABCD), meme graine pour toutes les variantes.
Mesures (section 14) : balance accuracy sur un lot gele (25/classe) a CHAQUE epoque jusqu'a 30, puis toutes
les 5 -> epoques jusqu'a >= 0,85 (premier passage, et passage stable = 3 releves consecutifs >= 0,85),
censure a N_EPOCHS ; aire sous la courbe d'exactitude sur les 60 premieres epoques (mesure secondaire) ;
balance accuracy finale sur test (50/classe) ; ||a||, max|lam d| ; frequences initiales ET finales de lam*aG.
Taux : seul le taux de la memoire (P, d) est multiplie par le facteur ; le classifieur garde 0,05.
Controle : --shuffled (intervalles aleatoires de meme moyenne ; le taux doit tomber).
"""
import argparse, json, math, os, sys, time
import numpy as np, torch

LAM, Q_RATIO, T0, A_STIM = 2.0, 1.2, 1.0, 1.0
W_MIN = 2 * math.pi / T0
GAMMA = W_MIN / 10
OMEGAS = [W_MIN * Q_RATIO ** i for i in range(4)]
OMEGA_BOUND = 2 * OMEGAS[-1]
DT = T0 / 200
T_TRIAL = 8 * T0
NSTEPS = int(round(T_TRIAL / DT))
BURN = int(0.25 * NSTEPS)
NORM_BOUND = 40.0   # consigne : >= 12 ; releve a 40 car la bande [0,5 w_min ; 2 w_max] monte a 21,7 rad/u (||a|| ~ 15-31 avec Gram)
INIT_SCALE = 0.1
D_NOISE = 0.01       # V1b : ecart-type du bruit initial sur d (avenant v9)
THRESH = 0.85

CD = torch.complex128


def load_gram(r):
    here = os.path.dirname(os.path.abspath(__file__))
    z = np.load(os.path.join(here, "..", "docs", "results", "gram_motifs_r1_r2.npz"))
    return torch.tensor(z[f"G_r{float(r)}"], dtype=torch.float64)


def make_forcing(classes, rng, shuffled=False):
    f = np.zeros((len(classes), NSTEPS, 4), np.float32)
    for b, k in enumerate(classes):
        step = T0 / Q_RATIO ** k / 4
        t, s = 0.0, 0
        while t < T_TRIAL:
            L = step * (rng.uniform(0.2, 1.8) if shuffled else rng.uniform(0.95, 1.05))
            amp = A_STIM * (1 + 0.05 * rng.standard_normal())
            i0 = int(round(t / DT)); i1 = int(round(min(t + L / 2, T_TRIAL) / DT))
            f[b, i0:i1, s] = amp
            t += L; s = (s + 1) % 4
    f += (0.05 * rng.standard_normal(f.shape) * (f != 0)).astype(np.float32)
    return torch.tensor(f)


def make_dataset(n_per_class, seed, shuffled):
    rng = np.random.default_rng(seed)
    cls = [k for k in range(4) for _ in range(n_per_class)]
    return make_forcing(cls, rng, shuffled), torch.tensor(cls)


def build_a(P, d):
    return (P - P.T).to(CD) + 1j * torch.diag(d).to(CD)


def powers(a, G, f):
    """P_k pour chaque essai : (B,4)."""
    Gc = G.to(CD)
    M = -GAMMA * torch.eye(4, dtype=CD) + LAM * (a @ Gc)
    E = torch.linalg.matrix_exp(M * DT)
    Fm = torch.linalg.solve(M, E - torch.eye(4, dtype=CD))
    ET, ft = E.T, f.to(CD) @ Fm.T
    c = torch.zeros(f.shape[0], 4, dtype=CD)
    acc = torch.zeros(f.shape[0], 4, dtype=torch.float64)
    GT = Gc.T
    # unbind : une seule operation, retro-propagation en O(N). L'indexation ft[:, n] allouait un
    # gradient de taille complete a chaque pas (23 s de passe arriere au lieu de quelques dixiemes).
    for n, fn in enumerate(ft.unbind(1)):
        c = c @ ET + fn
        if n >= BURN:
            acc = acc + (c @ GT).abs() ** 2
    return acc / (NSTEPS - BURN)


def balanced_acc(logits, y):
    pred = logits.argmax(1)
    return float(np.mean([(pred[y == k] == k).double().mean().item() for k in range(4)]))


def stratified_omegas(rng):
    lo, hi = 0.5 * OMEGAS[0], 2 * OMEGAS[-1]
    edges = np.exp(np.linspace(math.log(lo), math.log(hi), 5))
    om = np.array([np.exp(rng.uniform(math.log(edges[i]), math.log(edges[i + 1]))) for i in range(4)])
    return rng.permutation(om)


def init_variant(variant, seed, G):
    """Renvoie P0, d0, d_apprend (bool), d_lr_factor, d_gele."""
    g = torch.Generator().manual_seed(seed)
    P0 = INIT_SCALE * torch.randn(4, 4, generator=g, dtype=torch.float64)
    rng = np.random.default_rng(10_000 + seed)
    om = stratified_omegas(rng)
    lo, hi = 0.5 * OMEGAS[0], 2 * OMEGAS[-1]
    om_bar = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
    d0 = torch.zeros(4, dtype=torch.float64); learn_d, d_lr = False, 0.0
    if variant == "V1":
        learn_d, d_lr = True, 1.0
    elif variant == "V1b":
        # V1 corrige : d=0 est un point selle (gradient exactement nul si a reelle) -> V1 == V0 ; petit bruit initial
        d0 = D_NOISE * torch.randn(4, generator=g, dtype=torch.float64); learn_d, d_lr = True, 1.0
    elif variant == "V2":
        d0 = torch.tensor(om / LAM)
    elif variant == "V2u":
        d0 = torch.full((4,), om_bar / LAM, dtype=torch.float64)
    elif variant == "V3":
        d0 = torch.tensor(om / LAM); learn_d, d_lr = True, 1 / 20
    elif variant == "V0L":
        w = np.exp(rng.uniform(math.log(lo), math.log(hi), 2))
        O, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        S = np.zeros((4, 4)); S[0, 1], S[1, 0] = w[0], -w[0]; S[2, 3], S[3, 2] = w[1], -w[1]
        ev, U = np.linalg.eigh(G.numpy()); Gmh = U @ np.diag(ev ** -0.5) @ U.T
        a_real = Gmh @ (O @ S @ O.T) @ Gmh / LAM          # antisymetrique reelle
        P0 = torch.tensor(a_real / 2)                      # P - P^T = a_real
    elif variant == "V0La":
        # avenant v11 : comme V0L mais O = identite (fréquences portées par les paires de motifs (0,1) et (2,3))
        w = np.exp(rng.uniform(math.log(lo), math.log(hi), 2))
        S = np.zeros((4, 4)); S[0, 1], S[1, 0] = w[0], -w[0]; S[2, 3], S[3, 2] = w[1], -w[1]
        ev, U = np.linalg.eigh(G.numpy()); Gmh = U @ np.diag(ev ** -0.5) @ U.T
        P0 = torch.tensor(Gmh @ S @ Gmh / LAM / 2)
    elif variant == "V2-2":
        # avenant v11 : comme V2 mais 2 frequences : w0=w1, w2=w3 ; une par moitie (log) de la bande, attribuees au hasard
        r2 = np.random.default_rng(20_000 + seed)
        mid = math.sqrt(lo * hi)
        wa = float(np.exp(r2.uniform(math.log(lo), math.log(mid)))); wb = float(np.exp(r2.uniform(math.log(mid), math.log(hi))))
        pair = r2.permutation([wa, wb])
        d0 = torch.tensor([pair[0], pair[0], pair[1], pair[1]] ) / LAM
    elif variant == "V0Ls":
        # consigne 17 : memes frequences que V2-2 (meme graine 20_000+seed, meme ordre), portees par l'echange entre paires
        r2 = np.random.default_rng(20_000 + seed)
        mid = math.sqrt(lo * hi)
        wa = float(np.exp(r2.uniform(math.log(lo), math.log(mid)))); wb = float(np.exp(r2.uniform(math.log(mid), math.log(hi))))
        pair = r2.permutation([wa, wb])
        S = np.zeros((4, 4)); S[0, 1], S[1, 0] = pair[0], -pair[0]; S[2, 3], S[3, 2] = pair[1], -pair[1]
        ev, U = np.linalg.eigh(G.numpy()); Gmh = U @ np.diag(ev ** -0.5) @ U.T
        P0 = torch.tensor(Gmh @ S @ Gmh / LAM / 2)
    elif variant != "V0":
        raise ValueError(variant)
    return P0, d0, learn_d, d_lr


LR_CLF = 0.05
AUC_EPOCHS = 60
STABLE_N = 3


def eval_now(ep):
    return ep <= 30 or ep % 5 == 0


def auc_of(curve, horizon):
    """Aire normalisee sous la courbe (ep, acc) sur [1, horizon], interpolation par paliers."""
    pts = [(e, a) for e, a in curve if e <= horizon]
    if not pts:
        return None
    tot, prev_e, prev_a = 0.0, 0, 0.0
    for e, a in pts:
        tot += (e - prev_e) * prev_a; prev_e, prev_a = e, a
    tot += (horizon - prev_e) * prev_a
    return tot / horizon


def freqs_of(P, d, G):
    with torch.no_grad():
        return sorted((torch.linalg.eigvals(LAM * (build_a(P, d) @ G.to(CD)))).imag.tolist())


def run(variant, seed, G, n_epochs, n_per_class, lr_a, shuffled, log=False, return_state=False):
    P0, d0, learn_d, d_lr = init_variant(variant, seed, G)
    init_freqs = freqs_of(P0, d0, G)
    init_norm = float((P0 - P0.T).norm())
    if init_norm > NORM_BOUND:
        print(f"  ATTENTION [{variant} s={seed}] norme initiale {init_norm:.1f} > borne {NORM_BOUND} : "
              f"le premier pas changera les frequences initiales", flush=True)
    P = P0.clone().requires_grad_(True)
    d = d0.clone().requires_grad_(learn_d)
    torch.manual_seed(seed)
    clf = torch.nn.Linear(4, 4)
    groups = [{"params": [P], "lr": lr_a}, {"params": clf.parameters(), "lr": LR_CLF}]
    if learn_d:
        groups.append({"params": [d], "lr": lr_a * d_lr})
    opt = torch.optim.Adam(groups)
    ftr, ytr = make_dataset(n_per_class, 100 + seed, shuffled)
    fva, yva = make_dataset(25, 200 + seed, shuffled)
    fte, yte = make_dataset(50, 300 + seed, shuffled)
    mu = sd = None
    first_hit, stable_hit, run_len, curve = None, None, 0, []
    for ep in range(1, n_epochs + 1):
        opt.zero_grad()
        Ptr = powers(build_a(P, d), G, ftr)
        mu, sd = Ptr.mean(0).detach(), Ptr.std(0).detach() + 1e-12
        loss = torch.nn.functional.cross_entropy(clf(((Ptr - mu) / sd).float()), ytr)
        loss.backward(); opt.step()
        with torch.no_grad():
            A_ = P - P.T
            nrm = A_.norm()
            if nrm > NORM_BOUND:
                P.mul_(NORM_BOUND / nrm)       # rescale uniforme de P : preserve la direction de P - P^T
            if variant == "V3":
                d.clamp_(-OMEGA_BOUND / LAM, OMEGA_BOUND / LAM)
        if eval_now(ep):
            with torch.no_grad():
                acc = balanced_acc(clf(((powers(build_a(P, d), G, fva) - mu) / sd).float()), yva)
            curve.append((ep, acc))
            if first_hit is None and acc >= THRESH:
                first_hit = ep
            run_len = run_len + 1 if acc >= THRESH else 0
            if stable_hit is None and run_len >= STABLE_N:
                stable_hit = ep
            if log:
                print(f"    [{variant} s={seed}] ep={ep} loss={loss.item():.3f} val={acc:.2f} |a|={(P-P.T).norm():.2f}", flush=True)
    with torch.no_grad():
        acc_te = balanced_acc(clf(((powers(build_a(P, d), G, fte) - mu) / sd).float()), yte)
        a = build_a(P, d)
        herm = float((a + a.conj().T).norm())
    res = {"variant": variant, "seed": seed, "epochs_to_085": first_hit if first_hit is not None else n_epochs,
            "censored": first_hit is None,
            "epochs_to_085_stable": stable_hit if stable_hit is not None else n_epochs,
            "censored_stable": stable_hit is None,
            "auc_60": auc_of(curve, min(AUC_EPOCHS, n_epochs)),
            "acc_test": acc_te, "acc_val_curve": curve, "init_norm": init_norm,
            "final_freqs": freqs_of(P.detach(), d.detach(), G),
            "norm_offdiag": float((P - P.T).norm()), "max_lam_d": float(LAM * d.abs().max()),
            "anti_herm_dev": herm, "init_freqs": init_freqs, "loss_final": float(loss.item()), "nan": bool(not math.isfinite(loss.item()))}
    return (res, P.detach(), d.detach()) if return_state else res


def selftest(G):
    """Garde-fous du harnais, avant toute serie."""
    print("== selftest ==")
    # 1. gradient autograd vs differences finies sur un petit lot
    f, y = make_dataset(2, 0, False)
    P = (0.5 * torch.randn(4, 4, dtype=torch.float64)).requires_grad_(True)
    d = torch.zeros(4, dtype=torch.float64)
    clf = torch.nn.Linear(4, 4)
    def loss_of(Pv):
        Pw = powers(build_a(Pv, d), G, f); Z = ((Pw - Pw.mean(0).detach()) / (Pw.std(0).detach() + 1e-12)).float()
        return torch.nn.functional.cross_entropy(clf(Z), y)
    l = loss_of(P); l.backward(); g_auto = P.grad[0, 1].item()
    eps = 1e-5; Pp = P.detach().clone(); Pp[0, 1] += eps; Pm = P.detach().clone(); Pm[0, 1] -= eps
    with torch.no_grad():
        # statistiques gelees comme dans loss_of (detach) -> on fige mu/sd sur P non perturbe
        Pw0 = powers(build_a(P.detach(), d), G, f); mu0, sd0 = Pw0.mean(0), Pw0.std(0) + 1e-12
        L = lambda Pv: torch.nn.functional.cross_entropy(clf(((powers(build_a(Pv, d), G, f) - mu0) / sd0).float()), y).item()
        g_fd = (L(Pp) - L(Pm)) / (2 * eps)
    print(f"  gradient dP[0,1] : autograd={g_auto:.5f}  diff. finies={g_fd:.5f}")
    # 2. oracle (a accorde sur les vitesses 0 et 3), classifieur seul -> doit approcher 1,00
    ev, U = np.linalg.eigh(G.numpy()); Gmh = torch.tensor(U @ np.diag(ev ** -0.5) @ U.T)
    O, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((4, 4)))
    S = np.zeros((4, 4)); S[0, 1], S[1, 0] = OMEGAS[0], -OMEGAS[0]; S[2, 3], S[3, 2] = OMEGAS[3], -OMEGAS[3]
    a_or = (Gmh @ torch.tensor(O @ S @ O.T) @ Gmh / LAM).to(CD)
    ftr, ytr = make_dataset(50, 1, False); fte, yte = make_dataset(50, 2, False)
    for name, a in (("oracle (0,3)", a_or), ("a = 0", torch.zeros(4, 4, dtype=CD))):
        with torch.no_grad():
            Ptr = powers(a, G, ftr); Pte = powers(a, G, fte)
        mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-12
        torch.manual_seed(0); c = torch.nn.Linear(4, 4); o = torch.optim.Adam(c.parameters(), lr=0.05)
        for _ in range(300):
            o.zero_grad(); torch.nn.functional.cross_entropy(c(((Ptr - mu) / sd).float()), ytr).backward(); o.step()
        print(f"  {name:14s} classifieur seul : acc4 = {balanced_acc(c(((Pte - mu) / sd).float()), yte):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["V0", "V0L", "V1b", "V2", "V2u", "V3"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--lr-factors", type=float, nargs="+", default=[1.0])
    ap.add_argument("--r", type=float, default=2.0)
    ap.add_argument("--shuffled", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()
    G = load_gram(args.r)
    if args.selftest:
        selftest(G); sys.exit(0)
    results = []
    for lrf in args.lr_factors:
        for seed in args.seeds:
            for v in args.variants:
                t = time.time()
                res = run(v, seed, G, args.epochs, args.n_per_class, 0.05 * lrf, args.shuffled, log=args.log)
                res.update({"lr_factor": lrf, "shuffled": args.shuffled, "n_per_class": args.n_per_class, "epochs": args.epochs})
                results.append(res)
                print(f"lr x{lrf} seed={seed} {v:4s} ep->0.85={res['epochs_to_085']:3d}{'*' if res['censored'] else ' '} "
                      f"stable={res['epochs_to_085_stable']:3d} auc60={res['auc_60']:.2f} "
                      f"test={res['acc_test']:.2f} |a|={res['norm_offdiag']:.2f} max|lam d|={res['max_lam_d']:.1f} "
                      f"({time.time() - t:.0f}s)", flush=True)
                if args.out:
                    json.dump(results, open(args.out, "w"), indent=1)
