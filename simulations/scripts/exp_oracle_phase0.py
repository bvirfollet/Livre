"""Oracle 9, phase 0 : cartographie du paysage et du timbre (descriptive).  Spec : contributions/claude/L'oracle 9 -- nouvelle base
experimentale.md, §10.  Figures v2 (scripts/oracle_plaque.py), Omega = 0, kappa = 0,05, base de 144 modes.
Par graine : capacite (N_eff, charge, recouvrement max hors paires), catalogue de 400 relaxations (descente sur la sphere, pas 0,2,
arret quand le gradient tangent < 1e-9, plafond d'iterations rapporte), vallees (meme vallee si |<a|b>| > 0,995 ; bassin, energie,
recouvrements), timbre (10 notes de Bogoliubov les plus basses, paire nulle ecartee), et -- descriptif ajoute -- relaxation depuis chacun des
8 motifs exacts (un motif est-il une vallee meme si son bassin depuis le hasard est minuscule ?).
Criteres (descriptifs, fixes d'avance) : (a) A1' et A2' sont des vallees dans >= 20 graines sur 30 ; (b) dans ces graines, la note la plus grave
de chaque illusion est inferieure d'au moins 0,05 a celle de sa vraie forme.  Si (a) echoue : beta +4 par paliers jusqu'a 24.
Usage : python scripts/exp_oracle_phase0.py [--beta 16] [--seeds 9000..9029] --out docs/results/....json
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # avant numpy : un thread BLAS par processus
import argparse, json, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_plaque as p

STEPS, TOL = 60000, 1e-9


def one(args):
    seed, beta = args
    t0 = time.time()
    XI, used, det = p.make(seed)
    st = p.stats(XI, used)
    m = p.Mem(XI, beta=beta)
    rng = np.random.default_rng(seed)
    P, it = m.relax(rng.normal(size=(p.d, 400)) + 1j * rng.normal(size=(p.d, 400)), steps=STEPS, tol=TOL)
    att = []
    for j in range(400):
        for A in att:
            if abs(np.vdot(A["psi"], P[:, j])) > 0.995: A["n"] += 1; break
        else: att.append(dict(psi=P[:, j].copy(), n=1))
    # relaxation depuis les 8 motifs exacts
    Pm, _ = m.relax(XI.copy(), steps=STEPS, tol=TOL)
    stay = [float(abs(np.vdot(XI[:, k], Pm[:, k]))) for k in range(8)]
    vall = []
    for A in att:
        ov = np.abs(XI.conj().T @ A["psi"]) ** 2; k = int(np.argmax(ov))
        fr, _ = m.bdg(A["psi"])
        vall.append({"bassin": A["n"] / 400, "energie": float(m.energy(A["psi"][:, None])[0]), "nom": p.NAMES[k] if ov[k] > 0.9 else "melange",
                     "ov_max": float(ov[k]), "timbre": [float(x) for x in fr[:10]]})
    vall.sort(key=lambda v: -v["bassin"])
    # timbre des vallees atteintes depuis les motifs (si c'est une vallee : relaxation a converge et reste proche)
    timbre_motif = {}
    for k in range(8):
        if stay[k] > 0.95:
            fr, _ = m.bdg(Pm[:, k]); timbre_motif[p.NAMES[k]] = float(fr[0]) if len(fr) else None
    return {"seed": seed, "beta": beta, "capacite": {k: (v if not isinstance(v, tuple) else list(map(float, v))) for k, v in st.items()},
            "iters_max": int(it), "vallees": vall, "recouvrement_motif_apres_relaxation": stay, "note_grave_depuis_motifs": timbre_motif,
            "duree_s": round(time.time() - t0, 1)}


def summarize(R):
    n = len(R)
    ca = {}
    for ill in ("A1'", "A2'"):
        a = sum(1 for r in R if r["recouvrement_motif_apres_relaxation"][p.NAMES.index(ill)] > 0.95)
        b = sum(1 for r in R if any(v["nom"] == ill for v in r["vallees"]))
        ca[ill] = {"vallee_depuis_motif": a, "vallee_depuis_hasard": b}
    gaps = {}
    for ill, tru in (("A1'", "A1"), ("A2'", "A2")):
        g = [r["note_grave_depuis_motifs"][tru] - r["note_grave_depuis_motifs"][ill] for r in R
             if ill in r["note_grave_depuis_motifs"] and tru in r["note_grave_depuis_motifs"]]
        gaps[ill] = {"n": len(g), "ecart_moyen": float(np.mean(g)) if g else None, "n_ge_0.05": int(sum(x >= 0.05 for x in g))}
    return {"n_graines": n, "nb_vallees_moyen": float(np.mean([len(r["vallees"]) for r in R])),
            "nb_vallees_min_max": [min(len(r["vallees"]) for r in R), max(len(r["vallees"]) for r in R)],
            "illusions_vallee": ca, "ecart_note_illusion": gaps,
            "bassin_illusions_max": max((v["bassin"] for r in R for v in r["vallees"] if v["nom"] in ("A1'", "A2'")), default=0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[9000, 9030])
    ap.add_argument("--beta", type=float, default=16.0)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = list(range(a.seeds[0], a.seeds[1]))
    with Pool(min(a.procs, len(seeds))) as pool:
        R = pool.map(one, [(s, a.beta) for s in seeds])
    S = summarize(R)
    print(json.dumps(S, indent=1))
    if a.out: json.dump({"resume": S, "graines": R}, open(a.out, "w"))


if __name__ == "__main__":
    main()
