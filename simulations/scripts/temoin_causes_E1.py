"""Étape 3, témoins classiques en ligne sur le banc à 8 attributs (Journal §10.29, §12). EXPLORATOIRE, graines jetables.

Modèles : causes cachées (K_max = 12, 107 paramètres), log-linéaire d'ordre 3 (92 paramètres), table avec oubli
(repère). Flux : un monde, puis un autre tiré entièrement au sort (changement au milieu).

Approximations numériques provisoires, hors règle d'apprentissage : lois lues sur la table des 256 situations ;
espérance exacte sur 256 situations dans le gradient du log-linéaire (avantage donné au comparateur).

La lecture de E1 (c > g) et du garde-fou (comparaison de probabilités) est un aiguillage : contrôle (Journal §12).
Seule la précision des estimations est mesurée ici.

Usage : OMP_NUM_THREADS=1 python scripts/temoin_causes_E1.py {calibrage|evaluation} [--coeurs 8]
Reprenable : chaque course terminée est une ligne du fichier .jsonl ; les courses déjà faites sont sautées.
"""
import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banc_E1_n8 as b  # noqa: E402

L = 20000                      # observations par phase
PAS = 250                      # intervalle des points de mesure
TOT = (500, 2000)              # lectures précoces (phase A), tant qu'il reste des combinaisons jamais observées
SAUT = 100000                  # graine du second monde = graine + SAUT
K_MAX, PLANCHER, ETA_MAX = 12, 0.1, 0.5
CALIBRAGE = range(40001, 40011)
EVALUATION = range(41001, 41041)
GRILLES = {
    "causes": [(e, 0.0) for e in (0.003, 0.01, 0.03, 0.1, 0.3)],
    "causes_surprise": list(itertools.product((0.003, 0.01, 0.03, 0.1), (0.1, 0.25, 0.5, 1.0, 2.0))),
    "loglineaire": [(e, 0.0) for e in (0.003, 0.01, 0.03, 0.1, 0.3)],
    "table": [(e, 0.0) for e in (0.0003, 0.001, 0.003, 0.01)],
}
RES = Path(__file__).resolve().parents[1] / "docs" / "results"

ORDRES = [c for k in (1, 2, 3) for c in itertools.combinations(range(b.N), k)]
PHI = np.stack([b.X[:, c].prod(axis=1) for c in ORDRES], axis=1).astype(float)   # 256 × 92


class Causes:
    """Mélange de causes, mise à jour locale en ligne. gamma > 0 : la surprise module le pas."""

    def __init__(self, graine, eta, gamma):
        rng = np.random.default_rng(graine)
        self.theta = rng.uniform(0.25, 0.75, (K_MAX, b.N))
        self.pi = np.full(K_MAX, 1 / K_MAX)
        self.eta, self.gamma, self.s_moy = eta, gamma, b.N * np.log(2)

    def apprend(self, i):
        x = b.X[i]
        v = self.pi * np.where(x, self.theta, 1 - self.theta).prod(axis=1)
        z = v.sum()
        r = v / z
        eta = self.eta
        if self.gamma:
            s = -np.log(z)
            eta = min(ETA_MAX, eta * max(PLANCHER, (s / self.s_moy) ** self.gamma))
            self.s_moy += 0.01 * (s - self.s_moy)
        self.theta += eta * r[:, None] * (x - self.theta)
        np.clip(self.theta, 1e-3, 1 - 1e-3, out=self.theta)
        self.pi += eta * (r - self.pi)

    def loi(self):
        q = np.where(b.X[:, None, :], self.theta, 1 - self.theta).prod(axis=2) @ self.pi
        return q / q.sum()


class LogLineaire:
    def __init__(self, graine, eta, gamma):
        self.w, self.eta = np.zeros(PHI.shape[1]), eta

    def loi(self):
        u = PHI @ self.w
        q = np.exp(u - u.max())
        return q / q.sum()

    def apprend(self, i):
        self.w += self.eta * (PHI[i] - self.loi() @ PHI)


class Table:
    def __init__(self, graine, eta, gamma):
        self.q, self.eta = np.full(len(b.X), 1 / len(b.X)), eta

    def apprend(self, i):
        self.q *= 1 - self.eta
        self.q[i] += self.eta

    def loi(self):
        return self.q / self.q.sum()


MODELES = {"causes": Causes, "causes_surprise": Causes, "loglineaire": LogLineaire, "table": Table}


def kl(p, q):
    m = p > 0
    return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())


def conditionnelles(joint):
    pv = b.M @ joint
    f_v = (b.M @ (joint[:, None] * b.X)) / pv[:, None]
    pfb = b.M @ (joint[:, None] * (b.X[:, b.F] * b.X[:, b.B]))
    c = pfb / np.maximum(pv[:, None] * f_v[:, b.B], 1e-300)
    return f_v, c


def mesures(vrai, q, compte):
    """Lectures E1, garde-fou, E3 et erreur sur c. `compte` : observations de la phase par situation."""
    cible, temoin, ref, ignore = b.banc(vrai)
    ref_q = b.banc(q)[2]
    (f_v, c), (f_q, c_q) = conditionnelles(vrai), conditionnelles(q)
    items = cible | temoin
    jamais = items & ((b.M @ (compte[:, None] * b.X[:, b.B])) == 0)
    e = np.abs(c_q - c)
    # E1 : [justes, total] pour (div, conv) × (cible, témoin)
    e1 = [[[int((ref_q == ref)[g & d].sum()), int((g & d).sum())] for g in (cible, temoin)]
          for d in (ref != ignore, ref == ignore)]
    # garde-fou : « B plus probable que F ? », tous les contextes libres
    m = vrai @ b.X
    pb, pf, qb, qf = f_v[:, b.B], f_v[:, b.F], f_q[:, b.B], f_q[:, b.F]
    proba, confirme = pb > pf + b.EPS, pb / m[b.B] > pf / m[b.F] + b.EPS
    garde = [[int((qb > qf)[b.LIBRE & d] .__eq__(proba[b.LIBRE & d]).sum()), int((b.LIBRE & d).sum())]
             for d in (proba != confirme, proba == confirme)]
    paires = q @ (b.X[:, b.F] * b.X[:, b.B])
    mq = q @ b.X
    return {"kl": kl(vrai, q), "err_c": float(e[items].mean()) if items.any() else None,
            "jamais_n": int(jamais.sum()), "jamais_err": float(e[jamais].sum()), "e1": e1, "garde": garde,
            "e3_ecart": float(np.median(np.abs(paires / mq[b.F] - paires / mq[b.B]))),
            "retenu": bool(cible.sum() >= b.MIN_ITEMS and temoin.sum() >= b.MIN_ITEMS)}


def course(tache):
    nom, eta, gamma, graine = tache
    mondes = [b.monde(graine), b.monde(graine + SAUT)]
    rng = np.random.default_rng([graine, 7])                         # même flux pour tous les modèles
    flux = [rng.choice(len(b.X), size=L, p=m) for m in mondes]
    modele = MODELES[nom](graine, eta, gamma)
    courbe, fins, tot = [], [], {}
    for vrai, obs in zip(mondes, flux):
        for t, i in enumerate(obs, 1):
            modele.apprend(i)
            if t % PAS == 0:
                courbe.append(kl(vrai, modele.loi()))
            if not fins and t in TOT:
                m = mesures(vrai, modele.loi(), np.bincount(obs[:t], minlength=len(b.X)).astype(float))
                tot[str(t)] = {k: m[k] for k in ("err_c", "jamais_n", "jamais_err")}
        fins.append(mesures(vrai, modele.loi(), np.bincount(obs, minlength=len(b.X)).astype(float)))
    return {"modele": nom, "eta": eta, "gamma": gamma, "graine": graine, "courbe": courbe, "fins": fins, "tot": tot}


def cle(r):
    return r["modele"], r["eta"], r["gamma"], r["graine"]


def lire(chemin):
    if not chemin.exists():
        return {}
    return {cle(r): r for r in map(json.loads, chemin.read_text().splitlines())}


def lancer(taches, chemin, coeurs):
    faits = lire(chemin)
    reste = [t for t in taches if t not in faits]
    print(f"{len(taches)} courses, {len(faits)} déjà faites, {len(reste)} à faire ({coeurs} cœurs)", flush=True)
    t0 = time.perf_counter()
    with Pool(coeurs) as pool, chemin.open("a") as f:
        for n, r in enumerate(pool.imap_unordered(course, reste), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n == 1 or n % 20 == 0 or n == len(reste):
                print(f"  {n}/{len(reste)}  {time.perf_counter() - t0:.0f} s", flush=True)
    faits = lire(chemin)
    return [faits[t] for t in taches]


def choisir(courses):
    """Réglage de chaque modèle : KL moyenne sur tous les points des deux phases, mondes de calibrage."""
    choix = {}
    for nom, grille in GRILLES.items():
        notes = {g: np.mean([np.mean(r["courbe"]) for r in courses
                             if r["modele"] == nom and (r["eta"], r["gamma"]) == g]) for g in grille}
        choix[nom] = min(notes, key=notes.get)
        bords = [k for k in (0, 1) if len({g[k] for g in grille}) > 1
                 and choix[nom][k] in (min(g[k] for g in grille), max(g[k] for g in grille))]
        print(f"  {nom:16s} eta={choix[nom][0]} gamma={choix[nom][1]}  KL={notes[choix[nom]]:.4f}"
              f"{'  (au bord de la grille)' if bords else ''}")
    return choix


def pooled(fins, champ, tirages=2000):
    """S_div, S_conv (ou leurs analogues du garde-fou) avec borne basse à 95 % par mondes."""
    A = np.array([f[champ] for f in fins if f["retenu"]], float)     # mondes × (div, conv) × [...] × [justes, total]
    if champ == "garde":
        A = A[:, :, None, :]

    def score(idx):
        s = A[idx].sum(axis=0)
        return (s[..., 0] / s[..., 1]).mean(axis=1)

    rng = np.random.default_rng(0)
    tir = np.array([score(rng.integers(0, len(A), len(A))) for _ in range(tirages)])
    return score(np.arange(len(A))), np.percentile(tir, 2.5, axis=0)


def resumer(courses):
    par = {nom: sorted([r for r in courses if r["modele"] == nom], key=lambda r: r["graine"]) for nom in GRILLES}
    n_a = L // PAS
    sortie = {}
    ref_a = {r["graine"]: r["fins"][0]["kl"] for r in par["causes"]}
    for nom, rs in par.items():
        d = {}
        for k, phase in enumerate(("avant", "apres")):
            fins = [r["fins"][k] for r in rs]
            s, bas = pooled(fins, "e1")
            sg, basg = pooled(fins, "garde")
            nj = sum(f["jamais_n"] for f in fins)
            d[phase] = {"kl": float(np.median([f["kl"] for f in fins])),
                        "err_c": float(np.median([f["err_c"] for f in fins if f["err_c"] is not None])),
                        "jamais_n": nj, "jamais_err": sum(f["jamais_err"] for f in fins) / max(nj, 1),
                        "S_div": float(s[0]), "S_conv": float(s[1]), "bas": bas.tolist(),
                        "garde_div": float(sg[0]), "garde_conv": float(sg[1]), "garde_bas": basg.tolist(),
                        "e3_ecart": float(np.median([f["e3_ecart"] for f in fins]))}
        # récupération : premier point après le changement sous 1,2 × la KL de fin de phase A des causes à pas constant
        rec = []
        for r in rs:
            sous = np.nonzero(np.array(r["courbe"][n_a:]) <= 1.2 * ref_a[r["graine"]])[0]
            rec.append((int(sous[0]) + 1) * PAS if len(sous) else None)
        finis = [x for x in rec if x is not None]
        d["recuperation"] = {"atteinte": len(finis), "sur": len(rec), "mediane": float(np.median(finis)) if finis else None,
                             "par_monde": rec}
        d["kl_moy_apres"] = float(np.median([np.mean(r["courbe"][n_a:]) for r in rs]))
        for t in map(str, TOT):
            n = sum(r["tot"][t]["jamais_n"] for r in rs)
            d[t] = {"err_c": float(np.median([r["tot"][t]["err_c"] for r in rs])), "jamais_n": n,
                    "jamais_err": sum(r["tot"][t]["jamais_err"] for r in rs) / max(n, 1)}
        sortie[nom] = d
        a = d["avant"]
        print(f"{nom:16s} KL {a['kl']:.4f}  err_c {a['err_c']:.3f}  S_div {a['S_div']:.2f} [{a['bas'][0]:.2f}]  "
              f"S_conv {a['S_conv']:.2f} [{a['bas'][1]:.2f}]  garde {a['garde_div']:.2f}/{a['garde_conv']:.2f}  "
              f"E3 {a['e3_ecart']:.3f}  jamais {a['jamais_n']} ({a['jamais_err']:.3f})  "
              f"récup {len(finis)}/{len(rec)} med {d['recuperation']['mediane']}  KL après moy {d['kl_moy_apres']:.4f}")
        for t in map(str, TOT):
            print(f"{'':16s} à {t:>5s} : err_c {d[t]['err_c']:.3f}  jamais observées {d[t]['jamais_n']} "
                  f"(erreur {d[t]['jamais_err']:.3f})")
    return sortie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["calibrage", "evaluation"])
    ap.add_argument("--coeurs", type=int, default=8)
    a = ap.parse_args()
    cal = [(nom, e, g, s) for nom, grille in GRILLES.items() for e, g in grille for s in CALIBRAGE]
    courses = lancer(cal, RES / "temoin_causes_calibrage.jsonl", a.coeurs)
    choix = choisir(courses)
    if a.etape == "calibrage":
        return
    taches = [(nom, *choix[nom], s) for s in EVALUATION for nom in GRILLES]
    courses = lancer(taches, RES / "temoin_causes_evaluation.jsonl", a.coeurs)
    sortie = resumer(courses)
    (RES / "temoin_causes_resume.json").write_text(json.dumps(
        {"L": L, "calibrage": [CALIBRAGE.start, CALIBRAGE.stop - 1], "evaluation": [EVALUATION.start, EVALUATION.stop - 1],
         "choix": choix, "modeles": sortie}, indent=1))


if __name__ == "__main__":
    main()
