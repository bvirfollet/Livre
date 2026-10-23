"""Axe 1 -- caractérisation systématique du moteur de rappel dynamique
(2026-10-10, demande Gémini -- même discipline que l'Expérience A' sur le
socle statique) : 3 balayages, moyennés sur plusieurs graines.

1. Bruit de phase (sigma) a angle de depart fixe (45 deg, a mi-chemin) :
   taux de succes (atteinte du repere aval attendu) et taux de timeout.
2. Resolution angulaire : angle de depart de 0 a 90 deg (pas de 10 deg),
   mesure de la frontiere de transition effective entre 0 deg et 90 deg.
3. Capacite / nombre d'ancres : 4 ancres (pas 90 deg) vs 8 ancres
   (pas 45 deg).

PORTÉE: réutilise `run_rotation_recall`/`precompute`/`next_anchor_deg`
  (`experiment_hopfield_rotation_recall.py`, validés) -- aucune nouvelle
  primitive physique.
"""
import json
import sys
import time

sys.path.insert(0, ".")
from scripts.experiment_hopfield_rotation_recall import run_rotation_recall, precompute, next_anchor_deg

SEEDS = [0, 1, 2]  # 3 graines par point (n_trials_total = len(SEEDS)*N_TRIALS_PER_SEED)
N_TRIALS_PER_SEED = 20


def sweep_noise(start_angle_deg=45.0, sigmas=None, n_anchors=4):
    if sigmas is None:
        sigmas = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
    pre = precompute(n_anchors=n_anchors)
    expected = next_anchor_deg(start_angle_deg, n_anchors)
    results = []
    for sigma in sigmas:
        n_success, n_timeout, n_total = 0, 0, 0
        for base_seed in SEEDS:
            for trial in range(N_TRIALS_PER_SEED):
                seed = base_seed * 100000 + trial
                res = run_rotation_recall(start_angle_deg=start_angle_deg, noise_sigma=sigma,
                                           seed=seed, n_anchors=n_anchors, precomputed=pre)
                n_total += 1
                if not res["collapsed"]:
                    n_timeout += 1
                elif abs(res["anchor_angle_deg"] - expected) < 1e-6:
                    n_success += 1
        results.append({"sigma": sigma, "taux_succes": n_success / n_total,
                         "taux_timeout": n_timeout / n_total, "n_total": n_total})
    return {"start_angle_deg": start_angle_deg, "expected": expected, "results": results}


def sweep_angular_resolution(angles_deg=None, n_anchors=4, sigma=0.3):
    if angles_deg is None:
        angles_deg = list(range(0, 91, 10))
    pre = precompute(n_anchors=n_anchors)
    results = []
    for angle in angles_deg:
        expected = next_anchor_deg(float(angle), n_anchors)
        counts = {}
        n_timeout, n_total = 0, 0
        for base_seed in SEEDS:
            for trial in range(N_TRIALS_PER_SEED):
                seed = base_seed * 100000 + trial
                res = run_rotation_recall(start_angle_deg=float(angle), noise_sigma=sigma,
                                           seed=seed, n_anchors=n_anchors, precomputed=pre)
                n_total += 1
                if not res["collapsed"]:
                    n_timeout += 1
                else:
                    a = res["anchor_angle_deg"]
                    counts[a] = counts.get(a, 0) + 1
        taux_vers_aval = counts.get(expected, 0) / n_total
        results.append({"angle_depart": angle, "expected_aval": expected,
                         "taux_vers_aval": taux_vers_aval, "repartition": counts,
                         "taux_timeout": n_timeout / n_total})
    return {"n_anchors": n_anchors, "sigma": sigma, "results": results}


def sweep_capacity(n_anchors_values=None, start_fracs=None, sigma=0.3):
    """Compare le succes (atteinte du repere aval) pour differents nombres
    d'ancres -- angle de depart exprime en FRACTION du pas inter-ancres
    (ex. 0.5 = a mi-chemin), pour comparer les memes situations relatives
    quel que soit n_anchors."""
    if n_anchors_values is None:
        n_anchors_values = [4, 8]
    if start_fracs is None:
        start_fracs = [0.25, 0.5, 0.75]
    results = []
    for n_anchors in n_anchors_values:
        step = 360.0 / n_anchors
        pre = precompute(n_anchors=n_anchors)
        for frac in start_fracs:
            start_angle = frac * step
            expected = next_anchor_deg(start_angle, n_anchors)
            n_success, n_timeout, n_total = 0, 0, 0
            for base_seed in SEEDS:
                for trial in range(N_TRIALS_PER_SEED):
                    seed = base_seed * 100000 + trial
                    res = run_rotation_recall(start_angle_deg=start_angle, noise_sigma=sigma,
                                               seed=seed, n_anchors=n_anchors, precomputed=pre)
                    n_total += 1
                    if not res["collapsed"]:
                        n_timeout += 1
                    elif abs(res["anchor_angle_deg"] - expected) < 1e-6:
                        n_success += 1
            results.append({"n_anchors": n_anchors, "step_deg": step, "start_frac": frac,
                             "start_angle_deg": start_angle, "taux_succes": n_success / n_total,
                             "taux_timeout": n_timeout / n_total})
    return {"sigma": sigma, "results": results}


if __name__ == "__main__":
    t0 = time.time()
    out = {}

    print("1/3 -- balayage de bruit (sigma), angle=45 deg...")
    out["noise_sweep"] = sweep_noise()
    for r in out["noise_sweep"]["results"]:
        print(f"  sigma={r['sigma']:.1f}  succes={r['taux_succes']:.3f}  timeout={r['taux_timeout']:.3f}")
    print(f"  t={time.time()-t0:.1f}s\n")

    print("2/3 -- balayage de resolution angulaire (0 a 90 deg)...")
    out["angular_sweep"] = sweep_angular_resolution()
    for r in out["angular_sweep"]["results"]:
        print(f"  angle={r['angle_depart']:3d}  vers_aval({r['expected_aval']:.0f})={r['taux_vers_aval']:.3f}  "
              f"repartition={r['repartition']}  timeout={r['taux_timeout']:.3f}")
    print(f"  t={time.time()-t0:.1f}s\n")

    print("3/3 -- balayage de capacite (4 vs 8 ancres)...")
    out["capacity_sweep"] = sweep_capacity()
    for r in out["capacity_sweep"]["results"]:
        print(f"  n_anchors={r['n_anchors']}  frac={r['start_frac']:.2f}  "
              f"depart={r['start_angle_deg']:.1f} deg  succes={r['taux_succes']:.3f}  timeout={r['taux_timeout']:.3f}")
    print(f"  t={time.time()-t0:.1f}s\n")

    with open("docs/results/rotation_recall_characterization_2026-10-10.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Sauvegarde. Temps total : {time.time()-t0:.1f}s")
