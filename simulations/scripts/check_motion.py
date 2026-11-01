"""Exploratory principle check (not the protocol): can the DIRECTION of an elementary
motion be read from intensity-only traces (R) vs complex traces (C) at the receivers?
Three stationary snapshots T, T+dt, T+2dt (adiabatic), object = smooth bump in C,
random initial position over more than one wavelength, 4 directions (+x away from A,
-x toward A, +y, -y), step delta = lambda/16. Curtains on, W = 0."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from dataclasses import replace
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
import triade as T

cfg = replace(T.Config(), Ny=40)
geo = T.Geometry(cfg, 0)
k = cfg.k0
lam = 2 * np.pi / k
delta = lam / 16                     # 2 k delta = pi/4 per step for radial motion
s_bump = 0.03 * cfg.L
c = np.ones(cfg.P, complex) / np.sqrt(cfg.P)
src = geo.E_A @ c
W0 = np.zeros(geo.N, complex)
lapH = geo.lap / geo.h ** 2
base = k ** 2 * (1.0 - geo.V_static) + 1j * cfg.eps + 1j * cfg.eps_ag_rel * cfg.eps * geo.mask_agents
maskC = geo.mask_C.astype(float)
dirs = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}   # 0/1 radial, 2/3 transverse

def snapshot(x, y):
    V = cfg.V0 * np.exp(-((geo.X.ravel() - x) ** 2 + (geo.Y.ravel() - y) ** 2) / (2 * s_bump ** 2)) * maskC
    H = (lapH + sp.diags(base - k ** 2 * V)).tocsc()
    return geo.R_B @ spla.spsolve(H, src)

rng = np.random.default_rng(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
Y, labels = [], []
for i in range(N):
    d = i % 4
    x0 = rng.uniform(1.30, 1.70) * cfg.L     # range 0.4 L > lambda = 0.25 L: random phase
    y0 = rng.uniform(0.30, 0.70) * cfg.L
    dx, dy = dirs[d]
    Y.append([snapshot(x0 + t * delta * dx, y0 + t * delta * dy) for t in range(3)])
    labels.append(d)
Y = np.array(Y)          # (N, 3, Q) complex
labels = np.array(labels)
sig_ref = np.sqrt(np.mean(np.abs(Y) ** 2))
print(f"samples={N}  lambda={lam:.3f}  delta={delta:.4f}  h={geo.h:.3f}", flush=True)

def features(Yn, kind):
    if kind == "R":
        return (np.abs(Yn) ** 2).reshape(len(Yn), -1)
    return np.concatenate([Yn.real, Yn.imag], axis=2).reshape(len(Yn), -1)

def score(X, yl):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08)
    return cross_val_score(clf, X, yl, cv=5).mean()

subsets = {"Q=1": [3], "Q=2": [3, 4], "Q=4": [2, 3, 4, 5], "Q=8": list(range(8))}
for jitter in (0.0, 0.5, np.pi):
    rngn = np.random.default_rng(11)
    noise = 0.02 * sig_ref * (rngn.standard_normal(Y.shape) + 1j * rngn.standard_normal(Y.shape)) / np.sqrt(2)
    phase = np.exp(1j * rngn.uniform(-jitter, jitter, size=(N, 3, 1))) if jitter > 0 else 1.0
    Yn = (Y + noise) * phase
    for name, q in subsets.items():
        Ys = Yn[:, :, q]
        rad = labels < 2
        out = []
        for kind in ("R", "C"):
            out.append(score(features(Ys, kind), labels))          # 4-way, chance 0.25
            out.append(score(features(Ys[rad], kind), labels[rad]))  # radial +/- only, chance 0.5
        print(f"jitter={jitter:4.2f} {name}:  4 directions R={out[0]:.3f} C={out[2]:.3f}   "
              f"radial sign R={out[1]:.3f} C={out[3]:.3f}", flush=True)
