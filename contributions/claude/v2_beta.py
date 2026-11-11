import numpy as np, sys, plaque2 as p
NOISE = 2.5
def cues(rng, t, M, noise):
    Z = (rng.normal(size=(p.d, M)) + 1j*rng.normal(size=(p.d, M)))/np.sqrt(2*p.d)
    P = t[:, None] + noise*Z; return P/np.linalg.norm(P, axis=0)
res = {}
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    XI, _, _ = p.make(s)
    for beta in (2, 4, 8, 12, 16, 24, 32, 48):
        m = p.Mem(XI, beta=beta); rng = np.random.default_rng(s)
        gen, trap, disc = [], [], []
        for t in range(6):
            P, _ = m.relax(cues(rng, XI[:, t], 100, NOISE), steps=8000, tol=1e-8)
            O = np.abs(XI.conj().T @ P)**2; k = O.argmax(0)
            gen.append(np.mean((k == t) & (O.max(0) > 0.9)))
            if t < 2:
                trap.append(np.mean(k == t+6))
                Pi, _ = m.relax(cues(rng, XI[:, t+6], 100, 0.3), steps=8000, tol=1e-8); Oi = np.abs(XI.conj().T @ Pi)**2
                disc.append(np.mean((Oi.argmax(0) == t+6) & (Oi.max(0) > 0.9)))
        res.setdefault(beta, []).append((np.mean(gen[:2]), np.mean(gen[2:]), np.mean(trap), np.mean(disc)))
for beta, r in res.items():
    r = np.array(r).mean(0)
    print(f"beta={beta:3d}  A1,A2 {r[0]:4.0%}  m3-m6 {r[1]:4.0%}  piège {r[2]:4.0%}  discernement {r[3]:4.0%}")
