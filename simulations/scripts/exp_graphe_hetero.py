"""Briques du test de composant « graphe hétéro-associatif » (docs/Protocole_graphe_heteroassociatif.md)."""
import numpy as np
from math import lgamma

N, S, N_OBS, N_CUES = 256, 50, 50, 500
SIGMAS = (0.0, 1.0, 4.0, 6.0, 8.0)
FAMILIES = ("separes", "voisins")
BETAS = np.logspace(0, 4, 41)


def _cgauss(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def _unit(v):
    return v / np.linalg.norm(v, axis=0)


def states(rng, family, n_states=S, n=N):
    """Matrice n x n_states des états unitaires ; voisins : groupes de 4 avec |<xi|xj>|^2 = 0,5."""
    if family == "separes":
        return _unit(_cgauss(rng, (n, n_states)))
    a = 2 ** -0.25
    cols = []
    for start in range(0, n_states, 4):
        k = min(4, n_states - start)
        basis, _ = np.linalg.qr(_cgauss(rng, (n, k + 1)))
        cols.append(a * basis[:, :1] + np.sqrt(1 - a * a) * basis[:, 1:])
    return np.concatenate(cols, axis=1)


def graph(rng, n_states=S, n_obs=N_OBS):
    """P[t, s] = fréquence observée de la transition s -> t (1 à 4 successeurs distincts, source exclue)."""
    P = np.zeros((n_states, n_states))
    for s in range(n_states):
        k = rng.integers(1, 5)
        succ = rng.choice(np.delete(np.arange(n_states), s), size=k, replace=False)
        P[succ, s] = rng.multinomial(n_obs, rng.dirichlet(np.ones(k))) / n_obs
    return P


def duals(X):
    """X̃ tel que X̃†X = I (règle de projection)."""
    return X @ np.linalg.inv(X.conj().T @ X)


def world(seed, family, n_states=S):
    rng = np.random.default_rng([seed, FAMILIES.index(family), n_states])
    X = states(rng, family, n_states)
    P = graph(rng, n_states)
    Xd = duals(X)
    W = (X @ np.sqrt(P)) @ Xd.conj().T
    return dict(X=X, Xd=Xd, P=P, W=W, cond=float(np.linalg.cond(X.conj().T @ X)))


def cues(X, seed, family, sigma, m=N_CUES):
    """Causes tirées uniformément et indices q = normalisé(e^{iφ} x_s + σ g), E||g||^2 = 1."""
    n, n_states = X.shape
    rng = np.random.default_rng([seed, FAMILIES.index(family), n_states, int(round(10 * sigma)), 1])
    idx = rng.integers(0, n_states, m)
    phase = np.exp(2j * np.pi * rng.random(m))
    q = X[:, idx] * phase + sigma * _cgauss(rng, (n, m)) / np.sqrt(n)
    return idx, _unit(q)


def overlaps(X, q):
    return np.abs(X.conj().T @ q) ** 2


def alpha_soft(z2, beta):
    a = np.exp(beta * (z2 - z2.max(0)))
    return a / a.sum(0)


def alpha_hard(z2):
    return (z2 == z2.max(0)).astype(float)


def _norm(p):
    return p / p.sum(0)


def read(w, alpha):
    """Étage 2 : a = X sqrt(alpha), P(t) ∝ |<x̃_t| W a>|^2."""
    a = w["X"] @ np.sqrt(alpha)
    return _norm(np.abs(w["Xd"].conj().T @ (w["W"] @ a)) ** 2)


def log_1f1(a, x):
    """log 1F1(a ; 1 ; x) pour a entier >= 1 : e^x · somme finie positive (transformation de Kummer)."""
    x = np.asarray(x, float)
    k = np.arange(a)
    logc = np.array([lgamma(a) - lgamma(j + 1) - lgamma(a - j) - lgamma(j + 1) for j in k])
    terms = logc + k * np.log(np.maximum(x, 1e-300))[..., None]
    top = terms.max(-1)
    return x + top + np.log(np.exp(terms - top[..., None]).sum(-1))


def posterior(z2, sigma, n):
    """P(s|q), a priori uniforme, phase globale inconnue."""
    ll = log_1f1(n, n * z2 / sigma ** 2)
    p = np.exp(ll - ll.max(0))
    return p / p.sum(0)


def bayes(w, z2, sigma, idx):
    if sigma == 0:
        return w["P"][:, idx]
    return w["P"] @ posterior(z2, sigma, w["X"].shape[0])


def table(w, alpha):
    return w["P"] @ alpha


def tv(p, q):
    return float(0.5 * np.abs(p - q).sum(0).mean())


def rare_found(P_hat, P, idx):
    """Part des branches rares (0 < p < 0,1) de la vraie cause retrouvées avec P̂ >= p/2."""
    p = P[:, idx]
    rare = (p > 0) & (p < 0.1)
    return float((P_hat[rare] >= p[rare] / 2).mean()) if rare.any() else None


def multi_step(w):
    """Deux et trois pas depuis des causes nettes (§7)."""
    X, Xd, W, P = w["X"], w["Xd"], w["W"], w["P"]
    amp = lambda n: _norm(np.abs(Xd.conj().T @ np.linalg.matrix_power(W, n) @ X) ** 2)
    markov2, markov3 = P @ P, P @ P @ P
    edges = (P > 0).astype(int)
    conv = ((edges @ edges) >= 2).any(0)                                # un effet atteint par deux chemins
    d2 = 0.5 * np.abs(amp(2) - markov2).sum(0)
    one = _norm(np.abs(Xd.conj().T @ W @ X) ** 2)                       # liste de branches hors du réseau
    return dict(deux_pas_tv_convergents=float(d2[conv].mean()) if conv.any() else None,
                deux_pas_tv_sans=float(d2[~conv].mean()) if (~conv).any() else None,
                n_convergents=int(conv.sum()),
                trois_pas_liste_tv=tv(one @ one @ one, markov3),
                trois_pas_reinjecte_tv=tv(amp(3), markov3))


def backward(w):
    """Remontée depuis un effet par W†, contre la loi de Bayes des causes (a priori uniforme)."""
    X, Xd, W, P = w["X"], w["Xd"], w["W"], w["P"]
    effects = np.flatnonzero(P.sum(1) > 0)
    ref = _norm(P.T[:, effects])
    naive = _norm(np.abs(X.conj().T @ W.conj().T @ X[:, effects]) ** 2)
    dual = _norm(np.abs(X.conj().T @ W.conj().T @ Xd[:, effects]) ** 2)
    return dict(remontee_tv_naive=tv(naive, ref), remontee_tv_duale=tv(dual, ref))
