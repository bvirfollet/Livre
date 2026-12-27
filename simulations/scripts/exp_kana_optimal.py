"""K_ana optimal : système, décision au premier saut, comparateurs (docs/Protocole_K_ana_optimal_v2.md).

Étape 1 : briques de calcul seulement. Les pilotes de calibrage et de série viennent à l'étape 2.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_plaque as o

DELTA, SIGMA = 0.6, 0.3
GROUPS = (0, 6, 1, 7)                           # A1, A1', A2, A2'
PAIRS = ((0, 6), (1, 7))
W_P = np.array([1.5, 1.5, 1, 1, 1, 1, 1, 1.0])
KAPPA, BETA = 0.05, 16.0
T_OVER_TAU = 10.0
C_GRID = np.logspace(-2, 2, 25)                # c = K * tau
OVERLAP_MIN = 0.9                              # reconnaissance par la descente


def lowdin(XI):
    """Motifs rendus orthogonaux, sans ordre privilégié."""
    g, V = np.linalg.eigh(XI.conj().T @ XI)
    return XI @ (V @ np.diag(g ** -0.5) @ V.conj().T)


def system(seed, delta=DELTA):
    """Motifs XI, mémoire W, H0, base de Löwdin EL, tau. Les sauts projettent sur XI (motifs bruts)."""
    XI = o.make(seed, delta)[0]
    W = (XI * W_P) @ XI.conj().T
    H0 = np.diag(KAPPA * o.lam) - W
    EL = lowdin(XI)
    ev = np.linalg.eigvalsh(EL.conj().T @ H0 @ EL)
    return dict(XI=XI, W=W, H0=H0, EL=EL, tau=2 * np.pi / (ev[-1] - ev[0]))


def indicators(S):
    """Indicateurs descriptifs du paysage (§3)."""
    XI, H0 = S["XI"], S["H0"]
    Q, _ = np.linalg.qr(XI)
    energy = np.real(np.sum(XI.conj() * (H0 @ XI), 0))
    return dict(R_F=float(np.linalg.norm(S["W"]) / np.linalg.norm(KAPPA * o.lam)),
                dE_A1=float(energy[0] - energy[6]), dE_A2=float(energy[1] - energy[7]),
                fuite=float(np.linalg.norm(H0 @ Q - Q @ (Q.conj().T @ H0 @ Q), 2)))


def cues(XI, seed, c, n, sigma=SIGMA):
    """n indices normalisés xi_c + sigma*z (colonnes), z de norme 1 dans le sous-espace des motifs."""
    rng = np.random.default_rng([seed, c])
    g = rng.normal(size=(XI.shape[1], n)) + 1j * rng.normal(size=(XI.shape[1], n))
    psi = XI[:, [c]] + sigma * lowdin(XI) @ (g / np.linalg.norm(g, axis=0))
    return psi / np.linalg.norm(psi, axis=0)


def battery(XI, seed, n=100, sigma=SIGMA):
    """Indices des quatre groupes, à la suite, et motif d'origine de chacun."""
    psi = np.concatenate([cues(XI, seed, c, n, sigma) for c in GROUPS], axis=1)
    return psi, np.repeat(GROUPS, n)


def helstrom(a, b):
    """Meilleure réussite moyenne d'une mesure pour départager les ensembles d'indices a et b (colonnes)."""
    D = a @ a.conj().T / a.shape[1] - b @ b.conj().T / b.shape[1]
    return float(0.5 + 0.25 * np.abs(np.linalg.eigvalsh(D)).sum())


def pair_success(P, targets):
    """Réussite moyenne sur les indices de chaque paire (A, A')."""
    right = P[targets, np.arange(len(targets))]
    return [float(0.5 * (right[targets == a].mean() + right[targets == b].mean())) for a, b in PAIRS]


def _integral(z, T):
    """(exp(zT) - 1) / z, égal à T en z = 0."""
    small = np.abs(z * T) < 1e-12
    return np.where(small, T, np.expm1(z * T) / np.where(small, 1, z))


def heff(H0, E, K):
    return H0 - 0.5j * K * (E @ E.conj().T)


def decide(H0, E, psi0, K, T):
    """Premier saut avant T. Retourne P [canal, sonde], N [sonde], conditionnement des vecteurs propres."""
    lam, V = np.linalg.eig(heff(H0, E, K))
    a = np.linalg.solve(V, psi0)
    M = E.conj().T @ V
    F = _integral(-1j * (lam[:, None] - lam.conj()[None, :]), T)
    X = M[:, :, None] * a[None, :, :]                                  # [canal, mode, sonde]
    P = K * np.real(np.einsum("pks,kl,pls->ps", X, F, X.conj(), optimize=True))
    N = np.sum(np.abs(V @ (np.exp(-1j * lam * T)[:, None] * a)) ** 2, 0)  # calculé à part de P
    return P, N, float(np.linalg.cond(V))


def classical_walk(H0, XI, psi0, K, T, tau):
    """Marche aléatoire sur la base de Löwdin complétée (hbar = 1) ; depuis e_i, canal p au taux K|<e_i|xi_p>|^2."""
    E = lowdin(XI)
    d, m = E.shape
    U, _, _ = np.linalg.svd(E, full_matrices=True)
    B = np.concatenate([E, U[:, m:]], axis=1)
    G = np.abs(B.conj().T @ H0 @ B) ** 2 * tau
    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 0)
    G -= np.diag(G.sum(0))
    A = np.abs(XI.conj().T @ E) ** 2                                    # [canal, site]
    G[np.arange(m), np.arange(m)] -= K * A.sum(0)
    mu, V = np.linalg.eigh(G)
    a = V.T @ (np.abs(B.conj().T @ psi0) ** 2)
    P = K * A @ (V[:m] @ (_integral(mu, T)[:, None] * a))
    N = np.sum(V @ (np.exp(mu * T)[:, None] * a), 0)
    return P, N


def descent(S, psi0):
    """Motif reconnu par la descente de Hopfield pour chaque sonde (-1 : non résolue)."""
    mem = o.Mem(S["XI"], w=tuple(W_P), kappa=KAPPA, beta=BETA)
    Pf, _ = mem.relax(psi0, steps=20000, tol=1e-8)
    ov = np.abs(S["XI"].conj().T @ Pf) ** 2
    return np.where(ov.max(0) > OVERLAP_MIN, ov.argmax(0), -1)


def outcomes(P, N, targets):
    """Moyennes sur les indices : juste, fausse, non résolue ; juste sur A et sur A'."""
    right = P[targets, np.arange(len(targets))]
    illusion = targets >= 6
    return dict(juste=float(right.mean()), fausse=float((P.sum(0) - right).mean()), non_resolue=float(N.mean()),
                juste_A=float(right[~illusion].mean()), juste_Ap=float(right[illusion].mean()))
