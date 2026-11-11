"""Sentir avant de voir, version porteuse continue dans le bruit (consignes 27 et 29.1, avenants v22 et v24).
Stimulus : canal k = A cos(w_c t + psi_k) + sigma*A*N(0,1)/sqrt(DT)  (bruit blanc de densite spectrale sigma^2 A^2,
independant par pas et par canal) ; w_c = frequence de la classe (OMEGAS[c]) ; psi_k ~ U(0, 2pi) independant par canal et par essai (consigne 31.2 ; la version 27.2 avec 2 pi k/4 mettait les motifs voisins en quadrature, biais en faveur de l'echange) ; A = 1.
--noise-only : sans porteuse (controle, etiquettes arbitraires).  Grille tau (en T0) : 0,1 0,2 0,3 0,5 1 2 3 4 6 8 (consigne 30.2).
Etape 1 : apprentissage B4-eff (200 epoques) sur ce stimulus, meme sigma ; etape 2 : classifieur reappris a chaque tau
(exp_B4_ecoute_tronquee.curve_for : P_k sur [0,tau] sans transitoire rejete, 300 pas d'Adam, taux 0,05).
Modes : --calib (graines 6900-6902, sigma dans {0,5 ; 1 ; 2 ; 4}, V2 et V0L) ; --analyze fichiers... (criteres 29.1).
Critere principal (consigne 30.2) : Delta = D_tot - D_fin (D_tot = moyenne de acc(V2)-acc(V0L) sur la ZONE DE MONTEE = durees ou la
moyenne de V2 et V0L est dans [0,40 ; 0,75] sur les graines reservees, fixee avant la serie ; --zone ; sinon les 2 durees les plus proches de 0,55 ; D_fin = meme ecart a tau=8),
Delta > 0 sur >= 22/30. Secondaire : aire (en log tau, tau <= 2, trapezes normalises) V2 contre V0L, meme seuil.
Descriptifs : aire totale, tau_50 (premiere duree a >= 0,5 qui y reste a la suivante).
JOURNAL DU CALIBRAGE DE SIGMA (graines 6900-6902, cible : moyenne V2/V0L a tau=8 dans [0,85 ; 0,95]) :
 - grille {0,5 ; 1 ; 2 ; 4} : aucune valeur conforme (0,5 -> 0,836 ; 1 -> 0,468).
 - ECHEC 1 (erreur d'interpretation de la plage utile) : l'extension {0,6 ; 0,7 ; 0,8 ; 0,9} (consigne 30.1) a ete choisie en lisant
   la plage utile "entre 0,5 et 1". A sigma=0,5 la moyenne etait deja SOUS la cible : il fallait descendre, pas monter.
   Resultat : 0,747 ; 0,673 ; 0,634 ; 0,557, aucune conforme. V0L devant V2 a tau=8 de 0,05 a 0,11 (3 graines, descriptif).
 - ECHEC 2 : stimulus a phases 2 pi k/4 (quadrature) biaise en faveur de V0L (consigne 31.2) ; scan descendant lance avec ce stimulus INTERROMPU et ANNULE.
 - stimulus a phases independantes ; grille descendante {0,3 ; 0,35 ; 0,4 ; 0,45 ; 0,5} (consigne 31.3, deuxieme deviation du 27.3).
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_B4_efficacite as B
import exp_B4_ecoute_tronquee as ET

ET.TAUS = [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 4, 6, 8]   # consigne 30.2 : ajout de 3 et 6
TAUS = ET.TAUS


def carrier_dataset(n_per_class, seed, sigma, noise_only=False):
    rng = np.random.default_rng(seed)
    cls = [k for k in range(4) for _ in range(n_per_class)]
    t = (np.arange(B.NSTEPS) + 0.5) * B.DT
    f = np.zeros((len(cls), B.NSTEPS, 4), np.float32)
    for b, c in enumerate(cls):
        psi = rng.uniform(0, 2 * math.pi, 4)   # consigne 31.2 : phase tiree independamment par motif et par essai
        if not noise_only:
            for k in range(4):
                f[b, :, k] = B.A_STIM * np.cos(B.OMEGAS[c] * t + psi[k])
    f += (sigma * B.A_STIM * rng.standard_normal(f.shape) / math.sqrt(B.DT)).astype(np.float32)
    return torch.tensor(f), torch.tensor(cls)


def area_log(accs, tmax=None):
    """Aire normalisee sous acc(log tau), trapezes, sur [tau_min, tmax]."""
    pts = [(math.log(t), a) for t, a in zip(TAUS, accs) if tmax is None or t <= tmax]
    tot = sum((x1 - x0) * (a0 + a1) / 2 for (x0, a0), (x1, a1) in zip(pts, pts[1:]))
    return tot / (pts[-1][0] - pts[0][0])


def tau50(accs):
    for i, (t, a) in enumerate(zip(TAUS, accs)):
        if a >= 0.5 and (i == len(TAUS) - 1 or accs[i + 1] >= 0.5):
            return t
    return 8


def run_one(variant, seed, sigma, noise_only, epochs):
    G = B.load_gram(2.0)
    B.make_dataset = lambda n, s, shuffled: carrier_dataset(n, s, sigma, noise_only)
    res, P, d = B.run(variant, seed, G, epochs, 50, 0.05, False, return_state=True)
    accs = ET.curve_for(P, d, G, seed, False)
    return {"variant": variant, "seed": seed, "sigma": sigma, "noise_only": noise_only, "acc_curve": accs,
            "taus": TAUS, "acc_test_full_b4": res["acc_test"], "area_all": area_log(accs), "area_le2": area_log(accs, 2),
            "tau50": tau50(accs)}


def sign_p(w, n):
    from math import comb
    return sum(comb(n, k) for k in range(w, n + 1)) / 2 ** n if n else float("nan")


def analyze(paths, calib=False, zone=None):
    R = [r for p in paths for r in json.load(open(p))]
    if calib:
        for sg in sorted({r["sigma"] for r in R}):
            Rs = [r for r in R if r["sigma"] == sg]
            c = {v: np.mean([r["acc_curve"] for r in Rs if r["variant"] == v], 0) for v in ("V2", "V0L")}
            m = (c["V2"] + c["V0L"]) / 2
            ok = 0.85 <= m[-1] <= 0.95 and c["V2"][2] < 0.5 and c["V0L"][2] < 0.5
            near = sorted(TAUS, key=lambda t: abs(m[TAUS.index(t)] - 0.55))[:2]
            zone = [t for t, x in zip(TAUS, m) if 0.40 <= x <= 0.75] or sorted(near)
            print(f"sigma={sg}: zone de montee {zone} ; moyenne(V2,V0L) a tau=8 {m[-1]:.3f} ; a tau=0,3 V2 {c['V2'][2]:.3f} V0L {c['V0L'][2]:.3f} ; "
                  f"ecart V2-V0L a 8 : {c['V2'][-1]-c['V0L'][-1]:+.3f} ; conforme : {ok}")
            for v in c: print(f"   {v}: {np.round(c[v],2).tolist()}")
        return
    by = {}
    for r in R:
        by.setdefault(r["variant"], {})[r["seed"]] = r
    seeds = sorted(set(by["V2"]) & set(by["V0L"]))
    assert zone, "--zone requis (consigne 30.2)"
    zi = [TAUS.index(t) for t in zone]
    dl = {s: np.array(by["V2"][s]["acc_curve"]) - np.array(by["V0L"][s]["acc_curve"]) for s in seeds}
    delta = {s: np.mean(dl[s][zi]) - dl[s][-1] for s in seeds}
    w = sum(v > 0 for v in delta.values()); l = sum(v < 0 for v in delta.values())
    print(f"PRINCIPAL Delta = D_tot - D_fin > 0 : {w}/{len(seeds)} (negatif {l}, nul {len(seeds)-w-l}), seuil 22, p unilat. {sign_p(w, w+l):.3g}")
    print(f"  ecart moyen V2-V0L : zone {zone} {np.mean([np.mean(dl[s][zi]) for s in seeds]):+.3f}, tau=8 {np.mean([dl[s][-1] for s in seeds]):+.3f}"
          f" ; |ecart a 8| > 0,05 : {abs(np.mean([dl[s][-1] for s in seeds])) > 0.05}")
    for key, name in (("area_le2", "SECONDAIRE aire tau<=2"), ("area_all", "descriptif aire totale")):
        w = sum(by["V2"][s][key] > by["V0L"][s][key] for s in seeds); l = sum(by["V2"][s][key] < by["V0L"][s][key] for s in seeds)
        print(f"{name} : V2 > V0L {w}/{len(seeds)} (perdu {l}), p {sign_p(w, w+l):.3g}")
    for v, d in by.items():
        ss = [d[s] for s in seeds if s in d]
        print(f"{v}: courbe moyenne {np.round(np.mean([r['acc_curve'] for r in ss],0),3).tolist()}, tau50 moyen {np.mean([r['tau50'] for r in ss]):.2f}")
    print("ecart V2-V0L par duree :", np.round(np.mean([dl[s] for s in seeds], 0), 3).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["V2", "V0L", "V0"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[6000])
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--noise-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--analyze", nargs="+", default=None)
    ap.add_argument("--calib", action="store_true", help="avec --analyze : lecture du calibrage")
    ap.add_argument("--zone", type=float, nargs="+", default=None, help="durees de la zone de montee (obligatoire pour la serie)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.analyze:
        return analyze(a.analyze, a.calib, a.zone)
    torch.set_num_threads(1)
    out = []
    for seed in a.seeds:
        for v in a.variants:
            t0 = time.time()
            r = run_one(v, seed, a.sigma, a.noise_only, a.epochs); out.append(r)
            print(f"[{v} s={seed} sigma={a.sigma}] acc={np.round(r['acc_curve'],2).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            if a.out: json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
