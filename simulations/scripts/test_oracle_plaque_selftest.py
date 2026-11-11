"""Autotest de oracle_plaque (figures v2) : orthogonalite, charge, gradient et energie coherents, relaxation (energie non croissante,
etat de norme 1), et timbre de Bogoliubov compare a une hessienne par differences finies de l'energie.  Lancer : python scripts/test_oracle_plaque_selftest.py"""
import numpy as np, oracle_plaque as p

def hess_fd(m, psi, mu, h=1e-5):
    """Hessienne reelle de E - mu |psi|^2 en coordonnees (Re, Im), par differences finies du gradient analytique -> frequences du BdG."""
    n = psi.size
    def gradx(x):
        z = x[:n] + 1j * x[n:]
        g = m.grad(z[:, None])[:, 0] - mu * z          # dL/dpsi* , L = E - mu(|psi|^2 - 1)
        return np.concatenate([2 * g.real, -2 * g.imag * (-1)])   # (dL/dq, dL/dp) = 2 (Re g, Im g)
    H = np.zeros((2 * n, 2 * n))
    x0 = np.concatenate([psi.real, psi.imag])
    for i in range(2 * n):
        e = np.zeros(2 * n); e[i] = h
        gp, gm = gradx(x0 + e), gradx(x0 - e)
        H[:, i] = (np.concatenate([gp[:n], gp[n:]]) - np.concatenate([gm[:n], gm[n:]])) / (2 * h)
    return 0.5 * (H + H.T)

XI, used, det = p.make(9000); st = p.stats(XI, used)
assert abs(st["charge"] - 8 / 62) < 1e-12 and st["recouvr_max_hors_paires"] < 1e-12, st
m = p.Mem(XI)
P0 = np.random.default_rng(0).normal(size=(p.d, 5)) + 1j * np.random.default_rng(1).normal(size=(p.d, 5))
P0 /= np.linalg.norm(P0, axis=0); E0 = m.energy(P0)
P1, it = m.relax(P0, steps=40000, tol=1e-10)
assert np.all(m.energy(P1) <= E0 + 1e-12) and np.allclose(np.linalg.norm(P1, axis=0), 1)
# gradient analytique contre difference finie de l'energie
psi = P1[:, 0]; g = m.grad(psi[:, None])[:, 0]; rng = np.random.default_rng(2); d = rng.normal(size=p.d) + 1j * rng.normal(size=p.d); h = 1e-6
E = lambda z: float(m.energy(z[:, None])[0])
num = (E(psi + h * d) - E(psi - h * d)) / (2 * h); ana = 2 * np.real(np.vdot(d, g))
print("gradient : numerique %.8f analytique %.8f" % (num, ana)); assert abs(num - ana) < 1e-6
# timbre : frequences du BdG analytique contre linearisation par differences finies (i dpsi/dt = dE/dpsi* - mu psi)
fr, _ = m.bdg(psi)
mu = float(np.real(np.vdot(psi, m.grad(psi[:, None])[:, 0])))
n = psi.size; HL = hess_fd(m, psi, mu)
J = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
ev = np.linalg.eigvals(0.5 * J @ HL); om = np.sort(np.abs(ev.imag)[ev.imag > 0.05])
print("timbre analytique  :", np.round(fr[:6], 4)); print("timbre diff. finies:", np.round(om[:6], 4))
assert np.allclose(fr[:6], om[:6], atol=2e-3), "BdG != hessienne"
print("autotest vert")
