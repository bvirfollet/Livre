"""[Copie de contributions/claude/plaque2.py (instance Claude de relecture, 2026-11-11), version de reference de l'oracle 9 ; non modifiee.]
Oracle 9, figures v2 : motifs à supports disjoints, charge <= 0,14 N_eff.
- 6 motifs de base : chacun 10 modes de plaque tirés SANS remise dans le réservoir (m, n) <= 8 (64 modes),
  coefficients gaussiens complexes -> motifs de base exactement orthogonaux.
- 2 illusions : A' = A + delta * mode de détail, détails tirés sans remise dans (m, n) in {10, 11, 12} (9 modes).
- N_eff (prudent) = nombre de modes portant au moins un motif = 60 + 2 = 62 ; charge = 8/62 = 0,129 < 0,14.
- Calcul exact dans la base des modes (m, n) <= 12 (144 modes), où le laplacien est diagonal (Omega = 0)."""
import numpy as np
L = 32; N = L*L
x = np.arange(1, L+1)/(L+1)
def mode(m, n): u = np.outer(np.sin(m*np.pi*x), np.sin(n*np.pi*x)).ravel(); return u/np.linalg.norm(u)
MN = [(m, n) for m in range(1, 13) for n in range(1, 13)]
IDX = {mn: i for i, mn in enumerate(MN)}
U = np.array([mode(m, n) for m, n in MN]).T                    # N x 144
lam = np.array([(2-2*np.cos(m*np.pi/(L+1))) + (2-2*np.cos(n*np.pi/(L+1))) for m, n in MN])
d = len(MN)
NAMES = ["A1", "A2", "m3", "m4", "m5", "m6", "A1'", "A2'"]

def make(seed, delta=0.6, per=10):
    rng = np.random.default_rng(seed)
    pool = [mn for mn in MN if mn[0] <= 8 and mn[1] <= 8]; rng.shuffle(pool)
    det = [mn for mn in MN if mn[0] >= 10 and mn[1] >= 10]; rng.shuffle(det)
    XI = np.zeros((d, 8), complex); used = set()
    for p in range(6):
        for mn in pool[p*per:(p+1)*per]:
            XI[IDX[mn], p] = rng.normal() + 1j*rng.normal(); used.add(mn)
        XI[:, p] /= np.linalg.norm(XI[:, p])
    for i in range(2):
        v = XI[:, i].copy(); v[IDX[det[i]]] += delta*np.exp(2j*np.pi*rng.random()); used.add(det[i])
        XI[:, 6+i] = v/np.linalg.norm(v)
    return XI, sorted(used), det[:2]

def stats(XI, used):
    G = np.abs(XI.conj().T @ XI)**2; np.fill_diagonal(G, 0)
    pairs = {(0, 6), (6, 0), (1, 7), (7, 1)}
    off = max(G[i, j] for i in range(8) for j in range(8) if i != j and (i, j) not in pairs)
    return dict(neff=len(used), charge=8/len(used), recouvr_max_hors_paires=off, recouvr_illusion=(G[0, 6], G[1, 7]))

class Mem:
    def __init__(self, XI, w=(1.5, 1.5, 1, 1, 1, 1, 1, 1), kappa=0.05, beta=16.0):
        self.XI, self.w, self.lw = XI, np.array(w, float), np.log(np.array(w, float)); self.kappa, self.beta = kappa, beta
    def grad(self, P, f=None, a=0.0):
        C = self.XI.conj().T @ P; s = self.beta*np.abs(C)**2 + self.lw[:, None]; s -= s.max(0); p = np.exp(s); p /= p.sum(0)
        G = self.kappa*lam[:, None]*P - self.XI @ (p*C)
        return G if f is None else G - a*f[:, None]
    def energy(self, P):
        C = self.XI.conj().T @ P; s = self.beta*np.abs(C)**2 + self.lw[:, None]; m = s.max(0)
        return self.kappa*np.sum(lam[:, None]*np.abs(P)**2, 0) - (m + np.log(np.exp(s-m).sum(0)))/self.beta
    def relax(self, P, f=None, a=0.0, steps=20000, eta=0.2, tol=1e-9):
        P = P/np.linalg.norm(P, axis=0)
        for t in range(steps):
            G = self.grad(P, f, a); mu = np.real(np.sum(P.conj()*G, 0)); T = G - P*mu
            if np.abs(T).max() < tol: return P, t
            P = P - eta*T; P = P/np.linalg.norm(P, axis=0)
        return P, steps
    def bdg(self, psi, f=None, a=0.0):
        XI = self.XI; c = XI.conj().T @ psi; s = self.beta*np.abs(c)**2 + self.lw; s -= s.max(); p = np.exp(s); p /= p.sum()
        mu = np.real(psi.conj() @ self.grad(psi[:, None], f, a)[:, 0])
        Mc = self.beta*(np.diag(p) - np.outer(p, p)); Xc = XI*c
        A = np.diag(self.kappa*lam - mu) - (XI*p) @ XI.conj().T - Xc @ Mc @ Xc.conj().T; B = -Xc @ Mc @ Xc.T
        ev, vec = np.linalg.eig(np.block([[A, B], [-B.conj(), -A.conj()]]))
        keep = (ev.real > 0.05) & (np.abs(ev.imag) < 1e-6); o = np.argsort(ev.real[keep])
        return ev[keep][o].real, vec[:d, keep][:, o]
    def catalogue(self, M=400, rng=None):
        rng = rng or np.random.default_rng(0)
        P, _ = self.relax(rng.normal(size=(d, M)) + 1j*rng.normal(size=(d, M)), steps=8000, tol=1e-8)
        att = []
        for j in range(M):
            for A in att:
                if abs(np.vdot(A["psi"], P[:, j])) > 0.995: A["n"] += 1; break
            else: att.append(dict(psi=P[:, j].copy(), n=1))
        for A in att:
            ov = np.abs(self.XI.conj().T @ A["psi"])**2; A["ov"] = ov; k = int(np.argmax(ov))
            A["name"] = NAMES[k] if ov[k] > 0.9 else "mélange"; A["E"] = float(self.energy(A["psi"][:, None])[0])
        att.sort(key=lambda A: -A["n"]); return att
