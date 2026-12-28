"""Pilote de l'étude H0 : « faisabilite » (9950-9952), « F » (volet F et confirmation), « E » (volet E)."""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"                                               # un fil par processus

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import scipy
import exp_etude_h0 as h

RES = Path(__file__).resolve().parent.parent / "docs" / "results"
FEAS_SEEDS = (9950, 9951, 9952)
F_SEEDS, CONFIRM_SEEDS = range(9600, 9700), range(9800, 9900)
E_SEEDS = range(9700, 9705)
WORKERS = 12
VERSIONS = dict(numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0])


def feasibility():
    out = dict(versions=VERSIONS, volet_F=[], volet_E={})
    for family in h.FAMILIES:
        for seed in FEAS_SEEDS:
            t0 = time.time()
            r = h.evaluate(family, seed)
            row = dict(famille=family, graine=seed, duree=time.time() - t0, fermeture=r["fermeture"])
            out["volet_F"].append(row)
            print(f"{family} {seed} : {row['duree']:.1f} s, fermeture {row['fermeture']:.1e}", flush=True)
    t0 = time.time()
    h.search(FEAS_SEEDS[0], 0, n_eval=100)
    out["volet_E"] = dict(evaluations=100, duree=time.time() - t0)
    print(f"volet E : 100 évaluations en {out['volet_E']['duree']:.1f} s")
    (RES / "etude_h0_faisabilite.json").write_text(json.dumps(out, indent=1))


def pool_map(fn, jobs, label, every):
    rows, t0 = [None] * len(jobs), time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fn, *job): i for i, job in enumerate(jobs)}
        for n, future in enumerate(as_completed(futures), 1):
            rows[futures[future]] = future.result()
            if n % every == 0 or n == len(jobs):
                print(f"{label} [{n}/{len(jobs)}] {time.time() - t0:.0f} s", flush=True)
    return rows


def family_summary(rows):
    k = sum(r["cloche"] for r in rows)
    diff = np.array([r["P_star"] - r["P_100"] for r in rows])
    return dict(cloches=k, tirages=len(rows), wilson=h.wilson(k, len(rows)), lecture=h.reading(k),
                sans_marge=sum(r["sans_marge"] for r in rows),
                mal_conditionnes=sum(r["mal_conditionne"] for r in rows),
                ecart_quantiles={q: float(np.quantile(diff, q)) for q in (0, 0.5, 0.9, 1)},
                ecart_au_moins_marge=int((diff >= h.MARGIN).sum()))


def volet_f():
    path = RES / "etude_h0_volet_F.json"
    out = dict(versions=VERSIONS, familles={}, confirmation={})
    for key, seeds in (("familles", F_SEEDS), ("confirmation", CONFIRM_SEEDS)):
        for family in h.FAMILIES:
            if key == "confirmation" and out["familles"][family]["bilan"]["lecture"] != "favorable":
                continue
            rows = pool_map(h.evaluate, [(family, s) for s in seeds], f"{key} {family}", 20)
            out[key][family] = dict(bilan=family_summary(rows), tirages=rows)
            print(family, out[key][family]["bilan"], flush=True)
            path.write_text(json.dumps(out))


def volet_e():
    path = RES / "etude_h0_volet_E.json"
    jobs = [(seed, r) for seed in E_SEEDS for r in range(len(h.E_CS))]
    rows = pool_map(h.search, jobs, "recherche", 1)
    k = sum(r["cloche"] for r in rows)
    path.write_text(json.dumps(dict(versions=VERSIONS, cloches=k, existence=k >= 1, recherches=rows)))
    for r in rows:
        print(f"graine {r['graine']} c={r['c']:<4} objectif_choix={r['objectif_choix']:+.3f} "
              f"P*={r['P_star']:.3f} P100={r['P_100']:.3f} cl={r['P_cl']:.3f} H={r['helstrom']:.3f} "
              f"cloche={r['cloche']}")
    print(f"cloches : {k}/25")


if __name__ == "__main__":
    {"faisabilite": feasibility, "F": volet_f, "E": volet_e}[sys.argv[1]]()
