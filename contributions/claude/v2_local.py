import numpy as np, scipy.sparse as sp, sys, plaque2 as p
L, N = p.L, p.N
I = sp.identity(L); D = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(L, L)); K = (sp.kron(I, D) + sp.kron(D, I)).tocsr()
G, KAPPA = 3.0, 0.05
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    XIm, _, _ = p.make(s); F = p.U @ XIm
    XI = np.exp(1j*np.angle(F))/np.sqrt(N)                      # motifs phaseurs
    Gm = np.abs(XI.conj().T @ XI)**2; np.fill_diagonal(Gm, 0)
    w = np.array([1.5, 1.5, 1, 1, 1, 1, 1, 1]); Wd = (np.abs(XI)**2) @ w; SC = np.sqrt(N)
    act = lambda u: np.tanh(G*np.abs(u))*np.exp(1j*np.angle(u))
    J = lambda v: XI @ (w[:, None]*(XI.conj().T @ v)) - Wd[:, None]*v - KAPPA*(K @ v)
    rng = np.random.default_rng(s); M = 300
    u = SC*(p.U @ (rng.normal(size=(p.d, M)) + 1j*rng.normal(size=(p.d, M))))/12
    for t in range(6000):
        v = act(u); du = -u + J(v); u = u + 0.1*du
        if np.abs(du).max() < 1e-7: break
    v = act(u); O = np.abs(XI.conj().T @ v)**2/np.sum(np.abs(v)**2, 0)
    att = []
    for j in range(M):
        vj = v[:, j]/np.linalg.norm(v[:, j])
        for A in att:
            if abs(np.vdot(A["v"], vj)) > 0.98: A["n"] += 1; break
        else: att.append(dict(v=vj, n=1, o=O[:, j]))
    att.sort(key=lambda A: -A["n"])
    lab = lambda o: p.NAMES[int(o.argmax())] + ("" if o.max() > 0.8 else "~")
    print(s, f"recouvr. phaseurs max hors paires {max(Gm[i,j] for i in range(8) for j in range(8) if (i,j) not in {(0,6),(6,0),(1,7),(7,1)}):.3f}",
          f"| {len(att)} états :", "  ".join(f"{lab(A['o'])}({A['o'].max():.2f}) {A['n']/M:.0%}" for A in att[:10]), flush=True)
