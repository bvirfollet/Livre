"""Diagramme de phase de sélection (Expérience B) avec K_ana homéostatique
à amorce LOCALE basée sur ΔE(z0) (2026-10-10, proposition Gémini --
dispersion d'énergie de l'état initial sous l'hamiltonien W, cf. docs/DevPlan.md).

PORTÉE: `k0_init=BETA*delta_E(z0,w)`, recalculé À CHAQUE POINT de grille
  (contrairement aux amorces précédentes, constante ou fonction de P
  seul -- celle-ci dépend du mélange précis `(a,b,c)`, pas seulement de
  P=3 global). `BETA=31,6602` -- régression `k0_final ~ beta*DeltaE`
  sur les données déjà acquises du balayage de capacité (cf. DevPlan.md).
"""
import json
import sys
import time

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import run_mixture_selection_diagram_homeostatic

SEEDS = [0, 100000, 200000, 300000, 400000]
N_TRIALS = 100
TIMEOUT_CIBLE = 0.01
STEP = 0.1
BETA = 31.6602

if __name__ == "__main__":
    t0 = time.time()
    per_seed_results = []
    for s in SEEDS:
        res = run_mixture_selection_diagram_homeostatic(
            n_trials=N_TRIALS, seed=s, timeout_cible=TIMEOUT_CIBLE, step=STEP, k0_init_beta=BETA)
        per_seed_results.append(res)
        print(f"seed={s} terminé, t={time.time()-t0:.1f}s", flush=True)

    n_points = len(per_seed_results[0])
    averaged = []
    for i in range(n_points):
        a, b, c = per_seed_results[0][i]["a"], per_seed_results[0][i]["b"], per_seed_results[0][i]["c"]
        p0 = sum(r[i]["p_select_0"] for r in per_seed_results) / len(SEEDS)
        p1 = sum(r[i]["p_select_1"] for r in per_seed_results) / len(SEEDS)
        p2 = sum(r[i]["p_select_2"] for r in per_seed_results) / len(SEEDS)
        pt = sum(r[i]["p_timeout"] for r in per_seed_results) / len(SEEDS)
        k0f = sum(r[i]["k0_final"] for r in per_seed_results) / len(SEEDS)
        k0i = sum(r[i]["k0_init_point"] for r in per_seed_results) / len(SEEDS)
        averaged.append({"a": a, "b": b, "c": c,
                          "p_select_0": p0, "p_select_1": p1, "p_select_2": p2,
                          "p_timeout": pt, "k0_final_mean": k0f, "k0_init_mean": k0i})

    out = {
        "seeds": SEEDS, "n_trials": N_TRIALS, "timeout_cible": TIMEOUT_CIBLE, "step": STEP,
        "beta": BETA, "gamma": 8.0, "dt_small": 0.05, "t_max": 20.0, "n_nodes": 100,
        "results_averaged": averaged,
        "results_per_seed": per_seed_results,
    }
    with open("docs/results/mixture_selection_diagram_homeostatic_deltaE_warmstart_multiseed_2026-10-10.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Sauvegardé. Temps total : {time.time()-t0:.1f}s")
