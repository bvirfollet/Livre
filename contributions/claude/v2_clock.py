"""Version locale à neurones « horloge » (phase quantifiée en q états, Noest 1988) : la saturation agit aussi sur la phase."""
import numpy as np, scipy.sparse as sp, sys, plaque2 as p
L, N = p.L, p.N
I = sp.identity(L); D = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(L, L)); K = (sp.kron(I, D) + sp.kron(D, I)).tocsr()
q = int(sys.argv[1]) if len(sys.argv) > 1 else 8
def quant(z): return np.exp(2j*np.pi*np.round(np.angle(z)*q/(2*np.pi))/q)
for wv in ([1.5, 1.5, 1, 1, 1, 1, 1, 1],):
    XIm, _, _ = p.make(9000); XI = quant(p.U @ XIm)/np.sqrt(N); w = np.array(wv, float)
    Wd = (np.abs(XI)**2) @ w; SC = np.sqrt(N)
    act = lambda u: np.tanh(3*np.abs(u))*quant(u)
    J = lambda v: XI @ (w[:, None]*(XI.conj().T @ v)) - Wd[:, None]*v - 0.02*(K @ v)
    def run(u, steps=3000):
        for t in range(steps): u = u + 0.1*(-u + J(act(u)))
        return act(u)
    v = run(SC*XI.copy()); O = np.abs(XI.conj().T @ v)**2/np.sum(np.abs(v)**2, 0)
    print(f"q={q} stabilité (départ exact) :", " ".join(f"{p.NAMES[k]}:{O[k,k]:.2f}" for k in range(8)))
    rng = np.random.default_rng(1); M = 300
    v = run(SC*(p.U @ (rng.normal(size=(p.d, M)) + 1j*rng.normal(size=(p.d, M))))/12)
    O = np.abs(XI.conj().T @ v)**2/np.sum(np.abs(v)**2, 0); k = O.argmax(0); good = O.max(0) > 0.8
    print("   bassins (300 départs) :", " ".join(f"{p.NAMES[i]}:{np.mean((k==i)&good):.0%}" for i in range(8)), f"mélanges:{np.mean(~good):.0%}")
