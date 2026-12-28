"""Étude H0 (docs/Protocole_etude_H0.md) : familles d'opérateurs, verdict « cloche », recherche de H0."""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_kana_optimal as x

o = x.o
D, SIDE = 144, 12
FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F6")
TEST_OFFSET = 100_000
MARGIN = 0.05
CLOSURE_TOL = 1e-6
WIDTH = float(o.lam.max() - o.lam.min())
I100 = len(x.C_GRID) - 1                                                 # c = 100
E_CS = (0.1, 0.3, 1.0, 3.0, 10.0)
H_BOUND = 10.0


# --- opérateurs M ----------------------------------------------------------

def rescale(M):
    """M ramené à l'étendue spectrale du laplacien de la plaque."""
    ev = np.linalg.eigvalsh(M)
    return M * (WIDTH / (ev[-1] - ev[0]))


def rank_matched(levels):
    """Diagonale dans les modes de la plaque : le k-ième niveau va au mode de k-ième plus petite valeur propre."""
    lam = np.empty(D)
    lam[np.argsort(o.lam, kind="stable")] = np.sort(levels)[:D]
    lam *= WIDTH / (lam.max() - lam.min())
    return np.diag(lam)


def rectangle_levels(ratio):
    m, n = np.meshgrid(np.arange(1, 60), np.arange(1, 60))
    return np.sort((m ** 2 / ratio ** 2 + n ** 2).ravel())[:D]


def quarter_stadium_levels(length, ny=40):
    """144 plus petites valeurs propres de Dirichlet du quart de stade (rayon 1, demi-segment droit length/2)."""
    h = 1.0 / ny
    a = length / 2
    xs = np.arange(1, int(np.ceil((a + 1) / h))) * h
    ys = np.arange(1, ny) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    inside = (X <= a) | ((X - a) ** 2 + Y ** 2 < 1)
    index = -np.ones(inside.shape, int)
    index[inside] = np.arange(inside.sum())
    rows, cols = [], []
    for a_, b_ in [(index[1:], index[:-1]), (index[:, 1:], index[:, :-1])]:
        ok = (a_ >= 0) & (b_ >= 0)
        rows += [a_[ok], b_[ok]]
        cols += [b_[ok], a_[ok]]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n = int(inside.sum())
    L = 4 * sp.identity(n) - sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return np.sort(eigsh(L.tocsc(), k=D, sigma=0, which="LM", v0=np.ones(n), return_eigenvectors=False))


def square_edges():
    idx = np.arange(D).reshape(SIDE, SIDE)
    return [(int(i), int(j)) for a, b in [(idx[:-1], idx[1:]), (idx[:, :-1], idx[:, 1:])]
            for i, j in zip(a.ravel(), b.ravel())]


def laplacian(edges, phases=None):
    A = np.zeros((D, D), complex)
    for k, (i, j) in enumerate(edges):
        t = 1.0 if phases is None else np.exp(1j * phases[k])
        A[i, j], A[j, i] = t, np.conj(t)
    degree = np.bincount(np.array(edges).ravel(), minlength=D)
    return np.diag(degree).astype(complex) - A


def small_world(rng, p):
    """Réseau carré dont chaque lien est recâblé avec probabilité p (une extrémité tirée au hasard)."""
    edges = square_edges()
    present = {frozenset(e) for e in edges}
    for k, (i, j) in enumerate(edges):
        if rng.random() < p:
            new = int(rng.integers(D))
            if new != i and frozenset((i, new)) not in present:
                present.remove(frozenset((i, j)))
                present.add(frozenset((i, new)))
                edges[k] = (i, new)
    return edges


def flux_phases(flux):
    """Jauge de Landau : phase 2 pi flux * colonne sur les liens verticaux."""
    return np.array([2 * np.pi * flux * (i % SIDE) if j - i == SIDE else 0.0 for i, j in square_edges()])


def disordered(rng, a):
    L = laplacian(square_edges())
    ev = np.linalg.eigvalsh(L)
    A = a * (ev[-1] - ev[0])
    return L + np.diag(rng.uniform(-A / 2, A / 2, D))


def draw(family, seed):
    """Paramètres et opérateur M d'un tirage. Retourne (M, kappa, delta, sigma, permutation des sites ou None, info)."""
    rng = np.random.default_rng([seed, FAMILIES.index(family) + 1, 77])
    kappa = float(np.exp(rng.uniform(np.log(0.005), np.log(0.5))))
    delta, sigma, perm, info = x.DELTA, x.SIGMA, None, {}
    if family == "F1":
        delta, sigma = float(rng.uniform(0.3, 1.0)), float(rng.uniform(0.1, 0.6))
        M = np.diag(o.lam)
    elif family == "F2":
        if seed % 2 == 0:
            ratio = float(rng.uniform(1.1, 2.0))
            M, info = rank_matched(rectangle_levels(ratio)), dict(forme="rectangle", rapport=ratio)
        else:
            length = float(rng.uniform(0.5, 2.0))
            M, info = rank_matched(quarter_stadium_levels(length)), dict(forme="stade", longueur=length)
    elif family == "F3":
        if seed % 2 == 0:
            M, info = rescale(laplacian(square_edges())), dict(reseau="carre")
        else:
            p = float(rng.uniform(0.05, 0.3))
            M, info = rescale(laplacian(small_world(rng, p))), dict(reseau="petit monde", p=p)
    elif family == "F4":
        a = float(rng.uniform(0.5, 5.0))
        M, info = rescale(disordered(rng, a)), dict(desordre=a)
    elif family == "F5":
        flux = float(rng.uniform(0.0, 1.0))
        M, info = rescale(laplacian(square_edges(), flux_phases(flux))), dict(flux=flux)
    else:
        G = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
        M = rescale((G + G.conj().T) / 2)
    if family in ("F3", "F4", "F5"):
        perm = rng.permutation(D)
    return M, kappa, delta, sigma, perm, info


def system(seed, M, kappa, delta=x.DELTA, perm=None):
    XI = o.make(seed, delta)[0]
    if perm is not None:
        XI = XI[perm]
    W = (XI * x.W_P) @ XI.conj().T
    return with_h0(XI, kappa * M - W)


def with_h0(XI, H0):
    EL = x.lowdin(XI)
    ev = np.linalg.eigvalsh(EL.conj().T @ H0 @ EL)
    return dict(XI=XI, H0=H0, EL=EL, tau=2 * np.pi / (ev[-1] - ev[0]))


# --- indices, réussite, verdict --------------------------------------------

def cue_set(S, seed, sigma):
    """Indices et, par groupe, au plus 8 vecteurs de même matrice densité moyenne."""
    psi, targets = x.battery(S["XI"], seed, sigma=sigma)
    comp, labels = [], []
    for g in x.GROUPS:
        U, s, _ = np.linalg.svd(psi[:, targets == g], full_matrices=False)
        k = min(8, len(s))
        comp.append(U[:, :k] * (s[:k] / np.sqrt(np.sum(targets == g))))
        labels += [g] * k
    H = float(np.mean([x.helstrom(psi[:, targets == a], psi[:, targets == b]) for a, b in x.PAIRS]))
    return dict(psi=psi, targets=targets, comp=np.concatenate(comp, 1), labels=np.array(labels), H=H)


def summarize(P, N, labels):
    """Juste, juste sur A, erreur de fermeture ; P et N sont sommés sur les vecteurs de chaque groupe."""
    right, closure = {}, 0.0
    for g in x.GROUPS:
        cols = labels == g
        right[g] = float(P[g, cols].sum())
        closure = max(closure, abs(float(P[:, cols].sum() + N[cols].sum()) - 1))
    return dict(juste=float(np.mean(list(right.values()))),
                juste_A=float(np.mean([v for g, v in right.items() if g < 6])), fermeture=closure)


def quantum(S, cues, c):
    P, N, _ = x.decide(S["H0"], S["XI"], cues["comp"], c / S["tau"], x.T_OVER_TAU * S["tau"])
    return summarize(P, N, cues["labels"])


def classical(S, cues, c):
    """Marche classique, avec une population initiale moyenne par groupe (linéarité en |psi><psi|)."""
    E = x.lowdin(S["XI"])
    U = np.linalg.svd(E, full_matrices=True)[0]
    B = np.concatenate([E, U[:, E.shape[1]:]], axis=1)
    amp = B.conj().T @ cues["comp"]
    pop = np.stack([(np.abs(amp[:, cues["labels"] == g]) ** 2).sum(1) for g in x.GROUPS], 1)
    P, N = x.classical_walk(S["H0"], S["XI"], B @ np.sqrt(pop), c / S["tau"], x.T_OVER_TAU * S["tau"], S["tau"])
    return summarize(P, N, np.array(x.GROUPS))


def bell(q_star, q_100, cl_star, H):
    """Verdict « cloche » du §2 sur le jeu de test."""
    closed = max(q_star["fermeture"], q_100["fermeture"], cl_star["fermeture"]) <= CLOSURE_TOL
    margin = H - q_100["juste"] >= MARGIN
    ok = (closed and margin
          and q_star["juste"] - q_100["juste"] >= MARGIN
          and q_star["juste"] - cl_star["juste"] >= MARGIN
          and q_star["juste_A"] >= q_100["juste_A"] - MARGIN)
    return dict(cloche=bool(ok), sans_marge=not margin, mal_conditionne=not closed)


def evaluate(family, seed):
    """Un tirage du volet F."""
    M, kappa, delta, sigma, perm, info = draw(family, seed)
    S = system(seed, M, kappa, delta, perm)
    choice, test = cue_set(S, seed, sigma), cue_set(S, seed + TEST_OFFSET, sigma)
    qc = [quantum(S, choice, c) for c in x.C_GRID]
    cc = [classical(S, choice, c) for c in x.C_GRID]
    i_q = int(np.argmax([v["juste"] for v in qc]))
    i_c = int(np.argmax([v["juste"] for v in cc]))
    q_star = quantum(S, test, x.C_GRID[i_q])
    q_100 = quantum(S, test, x.C_GRID[I100])
    cl_star = classical(S, test, x.C_GRID[i_c])
    for q in (q_star, q_100, cl_star):
        assert q["juste"] <= test["H"] + 1e-6 or q["fermeture"] > CLOSURE_TOL, "borne de Helstrom dépassée"
    closure = max(v["fermeture"] for v in qc + cc + [q_star, q_100, cl_star])
    verdict = bell(q_star, q_100, cl_star, test["H"])
    if closure > CLOSURE_TOL:
        verdict.update(cloche=False, mal_conditionne=True)
    return dict(famille=family, graine=seed, kappa=kappa, delta=delta, sigma=sigma, info=info, helstrom=test["H"],
                c_q=float(x.C_GRID[i_q]), c_cl=float(x.C_GRID[i_c]), P_star=q_star["juste"], P_100=q_100["juste"],
                P_cl=cl_star["juste"], PA_star=q_star["juste_A"], PA_100=q_100["juste_A"], fermeture=closure,
                courbe_q=[v["juste"] for v in qc], courbe_cl=[v["juste"] for v in cc], **verdict)


def wilson(k, n, z=1.959964):
    p = k / n
    center = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def reading(k):
    """Lecture fixée au §3, pour 100 tirages."""
    return "favorable" if k >= 10 else "rare" if k >= 1 else "non observée"


# --- volet E ---------------------------------------------------------------

def clip(h, bound):
    n = np.linalg.norm(h, 2)
    return h if n <= bound else h * (bound / n)


def hermitian_direction(rng):
    G = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    G = G + G.conj().T
    return G / np.linalg.norm(G, 2)


def base_system(seed):
    S = system(seed, np.diag(o.lam), x.KAPPA)
    ev = np.linalg.eigvalsh(S["EL"].conj().T @ S["H0"] @ S["EL"])
    return S, H_BOUND * float(ev[-1] - ev[0])


def modified(S, h):
    return with_h0(S["XI"], S["H0"] + S["EL"] @ h @ S["EL"].conj().T)


def objective(S, cues, c):
    q = quantum(S, cues, c)
    q100 = quantum(S, cues, x.C_GRID[I100])
    cl = classical(S, cues, c)
    if max(q["fermeture"], q100["fermeture"], cl["fermeture"]) > CLOSURE_TOL:
        return -np.inf
    return min(q["juste"] - q100["juste"], q["juste"] - cl["juste"])


def search(seed, r, n_eval=3000):
    """Une recherche (graine de motifs, relance r). Verdict sur le jeu de test."""
    S0, bound = base_system(seed)
    choice = cue_set(S0, seed, x.SIGMA)
    c = E_CS[r]
    rng = np.random.default_rng([seed, 500 + r])
    h = hermitian_direction(rng) * (bound * rng.random())
    best = objective(modified(S0, h), choice, c)
    s0 = step = 0.2 * bound
    for _ in range(n_eval - 1):
        cand = clip(h + step * hermitian_direction(rng), bound)
        value = objective(modified(S0, cand), choice, c)
        if value > best:
            h, best, step = cand, value, step * 1.5
        else:
            step *= 1.5 ** -0.25
        if step < 1e-4 * bound:
            step = s0
    S = modified(S0, h)
    test = cue_set(S0, seed + TEST_OFFSET, x.SIGMA)
    i_c = int(np.argmax([classical(S, choice, cc)["juste"] for cc in x.C_GRID]))
    q_star = quantum(S, test, c)
    q_100 = quantum(S, test, x.C_GRID[I100])
    cl_star = classical(S, test, x.C_GRID[i_c])
    curve = [quantum(S, test, cc)["juste"] for cc in x.C_GRID]
    return dict(graine=seed, relance=r, c=c, c_cl=float(x.C_GRID[i_c]), objectif_choix=float(best),
                norme_h=float(np.linalg.norm(h, 2)), borne=bound, helstrom=test["H"], P_star=q_star["juste"],
                P_100=q_100["juste"], P_cl=cl_star["juste"], PA_star=q_star["juste_A"], PA_100=q_100["juste_A"],
                courbe_q=curve, h_re=h.real.tolist(), h_im=h.imag.tolist(),
                **bell(q_star, q_100, cl_star, test["H"]))
