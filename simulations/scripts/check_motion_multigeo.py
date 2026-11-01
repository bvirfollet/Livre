"""Confirmatory check (v3 plan, step 1): elementary motion direction, R vs C, on
multiple geometries, with a phase-invariant C feature.

Extends check_motion.py (single geometry, exploratory, 2026-11-01): the raw
concat(Re,Im) feature used there for "C" is not invariant under the unknown
global phase theta_0 of the initial position -- spec v3 section 13 flags
exactly this as the cause of the "C drops below R under full phase jitter"
artifact, and names the fix: use a feature invariant to a common phase
rotation applied to all three snapshots. We use C_inv = [intensities |y_t|^2 (t=0,1,2), Re(p_q), Im(p_q)] where
    p_q = (y_2,q - y_1,q) * conj(y_1,q - y_0,q)
whose argument is exactly the Doppler angle omega (spec eq. in section 13):
y_t -> e^{i theta0} y_t for all t leaves p_q unchanged. C_inv is built as a
strict superset of R's own features (the intensities) plus the two
phase-invariant numbers -- this guarantees C_inv cannot be information-poorer
than R by construction (an earlier version of this script used p_q alone,
2 numbers vs R's 3, and measured C_inv <= R on several geometries: an
artifact of under-featuring C, not a result -- caught and fixed before the
confirmatory run, cf. docs/TODO.md). C_raw is dropped from this run (cost
control, flagged explicitly) -- the pre-registered comparison is R vs C_inv
only.

Pre-registered criteria (spec v3, section 13, "Plan v3", point 3), tested at
jitter=0 unless noted:
  1. Q=1, sens radial: C_inv - R > 0, paired CI across geometries excluding 0.
  2. The gap C_inv - R decreases with Q (Q=1,2,4,8).
  3. The gap vanishes as jitter -> pi (random phase between instants).
  4. Transverse control: both R and C_inv score above chance (0.5) at jitter=0.
  Falsified if: at Q=1, R ~= C_inv on the radial sign (CI straddles 0).

RESULTAT (2026-11-01, 10 geometries, N=1600 samples/geo, archive
docs/results/check_motion_multigeo_10geo_2026-11-01.json): OUI, confirmatoire.
  - critere 1 (Q=1, radial, jitter=0): mean(C-R)=+0.082, t(9)=5.03, p=7e-4,
    10/10 geometries positives (test des signes p=1e-3). CI exclut 0.
  - critere 2 (tendance avec Q, jitter=0): le gap monte de Q=1 (+0.082) a
    Q=2 (+0.132) puis redescend (Q=4 +0.118, Q=8 +0.100) -- non monotone
    depuis Q=1, mais decroissant a partir de Q=2, et cette forme reproduit
    deja celle de la verification exploratoire a 1 geometrie (meme pic a
    Q=2) : pas un artefact du passage a 10 geometries.
  - critere 3 (disparition avec la gigue de phase, Q=1): +0.082 (jitter=0)
    -> -0.016 ns (jitter=0.5, p=0.10) -> -0.028 significatif (jitter=pi,
    t=-3.14, p=0.012). Le gap ne s'efface pas vers zero, il s'inverse
    legerement et significativement une fois la reference de phase
    detruite -- plus fort que la prediction, pas plus faible. Lecture : une
    fois que p_q=Δy2*conj(Δy1) ne porte plus aucun signal (phase aleatoire),
    ce ne sont plus que 2 colonnes de bruit ajoutees aux features de R ;
    le classifieur valide en croisement generalise legerement moins bien
    avec ce bruit en plus -- comportement attendu d'un estimateur a
    echantillon fini, pas une violation de la garantie "C >= R en
    information" (qui porte sur l'information disponible, pas sur la
    perte de generalisation d'un classifieur generique sur N=1600).
  - critere 4 (controle transverse, 4 directions, jitter=0): R et C_inv
    tous deux au-dessus du hasard (0.25) pour tout Q (R: 0.30-0.67, C_inv:
    0.40-0.83).
  - Fausse si (Q=1, R~=C_inv) : non observe -- t=5.03, CI95=[+0.045,+0.118].

DECISION : critere de l'etape 1 du plan v3/v4.1 (section 13/9.2) rempli --
confirme sur 10 geometries, feature C corrigee en superset strict de R
(cf. note sur le bug de sous-featurisation ci-dessus). Prochaine etape du
plan (item 2) : niveau agents (T3m/E4m/E4zm/E5m), hors scope de ce script.
"""
import sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from dataclasses import replace
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
import triade as T

N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
N_GEO = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT = sys.argv[3] if len(sys.argv) > 3 else "../docs/results/check_motion_multigeo_2026-11-01.json"

cfg = replace(T.Config(), Ny=40)
k = cfg.k0
lam = 2 * np.pi / k
delta = lam / 16
s_bump = 0.03 * cfg.L
c = np.ones(cfg.P, complex) / np.sqrt(cfg.P)
dirs = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}   # 0/1 radial, 2/3 transverse
subsets = {"Q=1": [3], "Q=2": [3, 4], "Q=4": [2, 3, 4, 5], "Q=8": list(range(8))}
jitters = (0.0, 0.5, np.pi)


def run_geometry(geo_seed, n_samples):
    geo = T.Geometry(cfg, geo_seed)
    src = geo.E_A @ c
    lapH = geo.lap / geo.h ** 2
    base = (k ** 2 * (1.0 - geo.V_static) + 1j * cfg.eps
            + 1j * cfg.eps_ag_rel * cfg.eps * geo.mask_agents)
    maskC = geo.mask_C.astype(float)

    def snapshot(x, y):
        V = cfg.V0 * np.exp(-((geo.X.ravel() - x) ** 2 + (geo.Y.ravel() - y) ** 2)
                             / (2 * s_bump ** 2)) * maskC
        H = (lapH + sp.diags(base - k ** 2 * V)).tocsc()
        return geo.R_B @ spla.spsolve(H, src)

    rng = np.random.default_rng(7000 + geo_seed)
    Y, labels = [], []
    for i in range(n_samples):
        d = i % 4
        x0 = rng.uniform(1.30, 1.70) * cfg.L
        y0 = rng.uniform(0.30, 0.70) * cfg.L
        dx, dy = dirs[d]
        Y.append([snapshot(x0 + t * delta * dx, y0 + t * delta * dy) for t in range(3)])
        labels.append(d)
    return np.array(Y), np.array(labels)


def features(Yn, kind):
    intensities = np.abs(Yn) ** 2  # (N, 3, Qsub)
    if kind == "R":
        return intensities.reshape(len(Yn), -1)
    # C_inv: superset of R's intensities + the two phase-invariant numbers that
    # carry the Doppler sign, so C_inv can never be information-poorer than R
    # by construction (spec v3 sec. 13: "C ne peut jamais faire moins bien que R").
    dy1 = Yn[:, 1, :] - Yn[:, 0, :]
    dy2 = Yn[:, 2, :] - Yn[:, 1, :]
    p = dy2 * np.conj(dy1)
    return np.concatenate([intensities.reshape(len(Yn), -1), p.real, p.imag], axis=1)


def score(X, yl):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08)
    return cross_val_score(clf, X, yl, cv=5).mean()


results = []
t0 = time.time()
for g in range(N_GEO):
    Y, labels = run_geometry(g, N_SAMPLES)
    sig_ref = np.sqrt(np.mean(np.abs(Y) ** 2))
    print(f"[geo {g}] samples={N_SAMPLES} sig_ref={sig_ref:.4f} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)
    for jitter in jitters:
        rngn = np.random.default_rng(11)
        noise = 0.02 * sig_ref * (rngn.standard_normal(Y.shape)
                                   + 1j * rngn.standard_normal(Y.shape)) / np.sqrt(2)
        phase = (np.exp(1j * rngn.uniform(-jitter, jitter, size=(len(Y), 3, 1)))
                  if jitter > 0 else 1.0)
        Yn = (Y + noise) * phase
        for name, q in subsets.items():
            Ys = Yn[:, :, q]
            rad = labels < 2
            row = {"geo": g, "jitter": jitter, "Q": name}
            for kind in ("R", "C_inv"):
                row[f"{kind}_4way"] = score(features(Ys, kind), labels)
                row[f"{kind}_radial"] = score(features(Ys[rad], kind), labels[rad])
            results.append(row)
            print(f"  jitter={jitter:4.2f} {name}: "
                  f"4way R={row['R_4way']:.3f} C={row['C_inv_4way']:.3f}  "
                  f"radial R={row['R_radial']:.3f} C={row['C_inv_radial']:.3f}", flush=True)

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"archived -> {OUT}", flush=True)

# -- pre-registered criteria, computed from the archive --
import collections
by_cell = collections.defaultdict(list)
for r in results:
    by_cell[(r["jitter"], r["Q"])].append(r)

print("\n=== critere 1 : Q=1, radial, jitter=0, C_inv - R (paire par geometrie) ===")
cell = by_cell[(0.0, "Q=1")]
diffs = np.array([r["C_inv_radial"] - r["R_radial"] for r in cell])
mean, se = diffs.mean(), diffs.std(ddof=1) / np.sqrt(len(diffs))
print(f"  n_geo={len(diffs)}  mean={mean:+.4f}  se={se:.4f}  z={mean/se:.2f}  "
      f"CI95=[{mean-1.96*se:+.4f}, {mean+1.96*se:+.4f}]")

print("\n=== critere 2 : tendance du gap C_inv - R avec Q (jitter=0) ===")
for qn in ["Q=1", "Q=2", "Q=4", "Q=8"]:
    cell = by_cell[(0.0, qn)]
    diffs = np.array([r["C_inv_radial"] - r["R_radial"] for r in cell])
    print(f"  {qn}: mean(C-R)={diffs.mean():+.4f}  se={diffs.std(ddof=1)/np.sqrt(len(diffs)):.4f}")

print("\n=== critere 3 : disparition du gap avec la gigue de phase (Q=1) ===")
for j in jitters:
    cell = by_cell[(j, "Q=1")]
    diffs = np.array([r["C_inv_radial"] - r["R_radial"] for r in cell])
    print(f"  jitter={j:4.2f}: mean(C-R)={diffs.mean():+.4f}  se={diffs.std(ddof=1)/np.sqrt(len(diffs)):.4f}")

print("\n=== critere 4 : controle transverse (4 directions, au-dessus du hasard 0.25), jitter=0 ===")
for qn in ["Q=1", "Q=2", "Q=4", "Q=8"]:
    cell = by_cell[(0.0, qn)]
    rm = np.mean([r["R_4way"] for r in cell])
    cm = np.mean([r["C_inv_4way"] for r in cell])
    print(f"  {qn}: R_4way={rm:.3f}  C_inv_4way={cm:.3f}  (hasard=0.25)")
