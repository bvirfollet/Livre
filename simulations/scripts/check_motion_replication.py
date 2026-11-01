"""Pre-registered replication of check_motion_multigeo.py's criterion 1 and 3,
on fresh geometries, with a noise witness.

Why this script exists (methodological correction, raised by another Claude
instance, 2026-11-01): check_motion_multigeo.py's confirmatory run used a
feature "C_inv" that was corrected (from a strict subset of R's information
to a strict superset) only after six geometries had already shown null/
negative results. The fix was mathematically justified, but the decision to
change the feature was made after seeing data on those geometries -- not a
clean pre-registration, even though the final run covered 10 geometries not
yet seen in that corrected form. This script replicates on geometries never
touched by either version of check_motion_multigeo.py (seeds 10-19), with
the criteria fixed in this docstring BEFORE any run, and adds a witness that
check_motion_multigeo.py did not have: "R_noise" = R's 3 intensities plus 2
columns of label-independent Gaussian noise, scaled to the empirical marginal
std of Re(p_q)/Im(p_q) in that (geometry, jitter) cell. If C_inv's advantage
were merely an artifact of having 2 extra feature dimensions for the
classifier to (over)fit on, R_noise should show the same advantage over R
that C_inv does. If it is specifically the Doppler phase content, R_noise
should look like R, and C_inv should still beat R_noise.

Scope reduction vs check_motion_multigeo.py (cost control, documented): only
Q=1 (the cell under scrutiny) across the 3 jitter levels (0, 0.5, pi) -- not
the full Q sweep (criterion 2, trend with Q, is not in question here).

HYPOTHESE: the Doppler-phase information in p_q=(y2-y1)*conj(y1-y0), not
merely the extra dimensionality, drives C_inv's advantage over R on the
radial-sign task at Q=1, jitter=0, and this replicates on unseen geometries.

PRE-ENREGISTRE (fixe avant le run, 2026-11-01) :
  1. Replication: Q=1, radial, jitter=0, 10 geometries neuves (seeds 10-19):
     C_inv - R > 0, CI appariee (test de Student + test des signes) exclut 0.
  2. R_noise ~= R: pas de difference significative (p>0.05, test de Student
     apparie) -- elimine l'hypothese "juste plus de dimensions".
  3. C_inv - R_noise > 0, CI exclut 0 -- isole que c'est le contenu de
     phase, pas le nombre de colonnes.
  Fausse si: critere 1 non replique (CI straddle 0), OU R_noise ~= C_inv
  (differe significativement moins de C_inv que de R).

RESULTAT (2026-11-01, 10 geometries neuves, seeds 10-19, N=1600, archive
docs/results/check_motion_replication_seeds10-19_2026-11-01.json): OUI,
les trois criteres tiennent, aucun n'est falsifie.
  1. Replication : mean(C_inv-R)=+0.105, t(9)=11.04, p=1.6e-6, 10/10
     geometries positives (p_sign=1e-3). Plus fort que le run original
     (+0.082) -- pas une regression vers zero sur donnees neuves.
  2. R_noise ~= R : mean=+0.005, t(9)=0.63, p=0.55. Pas de difference
     significative -- l'ajout de 2 colonnes de bruit, meme echelle que
     p_q, n'aide pas R. Rejette l'hypothese "l'avantage de C_inv vient
     juste d'avoir plus de dimensions".
  3. C_inv - R_noise : mean=+0.100, t(9)=10.03, p=3.5e-6, 10/10 positives.
     C_inv bat le temoin a dimensionnalite egale aussi nettement qu'il
     bat R -- isole proprement que c'est le contenu de phase (Doppler),
     pas le nombre de colonnes.
  Reference (disparition avec la gigue, meme forme que l'original) :
  +0.105 (jitter=0) -> +0.006 ns (jitter=0.5) -> -0.014 (jitter=pi).

DECISION : la correction de featurisation de check_motion_multigeo.py
n'etait pas un artefact du peek sur les 6 premieres geometries -- elle
replique sur donnees jamais vues, et le temoin R_noise exclut l'
explication alternative la plus simple (dimensionnalite). Le critere 1
du plan v3/v4.1 ("niveau information") est maintenant confirme sur deux
jeux de geometries independants (0-9 et 10-19), 20 geometries au total.
Figure : check_motion_replication_seeds10-19_2026-11-01.png.
"""
import sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from dataclasses import replace
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
import triade as T

N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
GEO_SEEDS = list(range(10, 20))
OUT = sys.argv[2] if len(sys.argv) > 2 else "../docs/results/check_motion_replication_seeds10-19_2026-11-01.json"

cfg = replace(T.Config(), Ny=40)
k = cfg.k0
lam = 2 * np.pi / k
delta = lam / 16
s_bump = 0.03 * cfg.L
c = np.ones(cfg.P, complex) / np.sqrt(cfg.P)
dirs = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}
Q1 = [3]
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


def features(Yn, kind, noise_rng):
    intensities = np.abs(Yn) ** 2
    flat_int = intensities.reshape(len(Yn), -1)
    if kind == "R":
        return flat_int
    dy1 = Yn[:, 1, :] - Yn[:, 0, :]
    dy2 = Yn[:, 2, :] - Yn[:, 1, :]
    p = dy2 * np.conj(dy1)
    if kind == "C_inv":
        return np.concatenate([flat_int, p.real, p.imag], axis=1)
    if kind == "R_noise":
        sigma = np.concatenate([p.real, p.imag], axis=1).std()
        noise = noise_rng.standard_normal((len(Yn), 2 * Yn.shape[2])) * sigma
        return np.concatenate([flat_int, noise], axis=1)
    raise ValueError(kind)


def score(X, yl):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08)
    return cross_val_score(clf, X, yl, cv=5).mean()


results = []
t0 = time.time()
for g in GEO_SEEDS:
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
        Ys = Yn[:, :, Q1]
        rad = labels < 2
        row = {"geo": g, "jitter": jitter}
        noise_rng = np.random.default_rng(1000 + g)
        for kind in ("R", "C_inv", "R_noise"):
            row[f"{kind}_4way"] = score(features(Ys, kind, noise_rng), labels)
            row[f"{kind}_radial"] = score(features(Ys[rad], kind, noise_rng), labels[rad])
        results.append(row)
        print(f"  jitter={jitter:4.2f}: "
              f"radial R={row['R_radial']:.3f} C_inv={row['C_inv_radial']:.3f} "
              f"R_noise={row['R_noise_radial']:.3f}", flush=True)

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"archived -> {OUT}", flush=True)

from scipy import stats

print("\n=== critere 1 : replication, Q=1, radial, jitter=0, C_inv - R ===")
cell = [r for r in results if r["jitter"] == 0.0]
diffs = np.array([r["C_inv_radial"] - r["R_radial"] for r in cell])
t, p_t = stats.ttest_1samp(diffs, 0.0)
n_pos = int((diffs > 0).sum())
p_sign = stats.binomtest(n_pos, len(diffs), 0.5, alternative="greater").pvalue
print(f"  mean={diffs.mean():+.4f} t({len(diffs)-1})={t:.2f} p={p_t:.2e} "
      f"n_pos={n_pos}/{len(diffs)} p_sign={p_sign:.2e}")

print("\n=== critere 2 : R_noise ~= R (jitter=0) ===")
diffs = np.array([r["R_noise_radial"] - r["R_radial"] for r in cell])
t, p_t = stats.ttest_1samp(diffs, 0.0)
print(f"  mean={diffs.mean():+.4f} t({len(diffs)-1})={t:.2f} p={p_t:.2e}")

print("\n=== critere 3 : C_inv - R_noise > 0 (jitter=0) ===")
diffs = np.array([r["C_inv_radial"] - r["R_noise_radial"] for r in cell])
t, p_t = stats.ttest_1samp(diffs, 0.0)
n_pos = int((diffs > 0).sum())
p_sign = stats.binomtest(n_pos, len(diffs), 0.5, alternative="greater").pvalue
print(f"  mean={diffs.mean():+.4f} t({len(diffs)-1})={t:.2f} p={p_t:.2e} "
      f"n_pos={n_pos}/{len(diffs)} p_sign={p_sign:.2e}")

print("\n=== disparition avec la gigue (reference), Q=1 ===")
for j in jitters:
    cell = [r for r in results if r["jitter"] == j]
    diffs = np.array([r["C_inv_radial"] - r["R_radial"] for r in cell])
    print(f"  jitter={j:4.2f}: mean(C_inv-R)={diffs.mean():+.4f}")
