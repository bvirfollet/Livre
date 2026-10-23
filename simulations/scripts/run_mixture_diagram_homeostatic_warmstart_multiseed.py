"""Diagramme de phase de sélection (Expérience B) avec K_ana homéostatique
À DÉMARRAGE CHAUD (2026-10-10, demande de Bertrand -- rejouer la variante
homéostatique froide déjà testée, mais avec l'amorce par régression validée
sur l'Expérience A'), moyenné sur les 5 mêmes graines de base.

PORTÉE: identique à `run_mixture_diagram_homeostatic_multiseed.py`, seule
  différence : `k0_init=K0_WARM` (valeur de la régression affine de la
  trace P=150 à l'essai 0, cf. docs/DevPlan.md) au lieu du démarrage à
  froid par défaut (k0_init=1,0).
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
K0_WARM = 12.2891  # regression affine(essai=0) sur la trace P=150, cf. DevPlan.md

if __name__ == "__main__":
    t0 = time.time()
    per_seed_results = []
    for s in SEEDS:
        res = run_mixture_selection_diagram_homeostatic(
            n_trials=N_TRIALS, seed=s, timeout_cible=TIMEOUT_CIBLE, step=STEP, k0_init=K0_WARM)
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
        averaged.append({"a": a, "b": b, "c": c,
                          "p_select_0": p0, "p_select_1": p1, "p_select_2": p2,
                          "p_timeout": pt, "k0_final_mean": k0f})

    out = {
        "seeds": SEEDS, "n_trials": N_TRIALS, "timeout_cible": TIMEOUT_CIBLE, "step": STEP,
        "k0_init": K0_WARM, "gamma": 8.0, "dt_small": 0.05, "t_max": 20.0, "n_nodes": 100,
        "results_averaged": averaged,
        "results_per_seed": per_seed_results,
    }
    with open("docs/results/mixture_selection_diagram_homeostatic_warmstart_multiseed_2026-10-10.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Sauvegardé. Temps total : {time.time()-t0:.1f}s")
