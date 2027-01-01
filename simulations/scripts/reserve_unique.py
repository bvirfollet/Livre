"""Une seule réserve de traces pour E1 et E5, avec oubli périodique (Journal §60-§61). Exploratoire.

Même format (éléments à des places, vecteurs de phases), même oubli, même m. Scène : les 8 valeurs d'un état à la même
place. Paire vécue : deux places, cousue en suite (couture du §37, comparaison et reprise des §53 et §55).
E1 : réveil des scènes qui contiennent le candidat, examen de m des 3 attributs de la description.

Approximations numériques provisoires : recherche sur toutes les traces, suites et éléments, grille de places.
Reprenable : les réglages déjà écrits dans le fichier de résultats sont sautés.

Usage : OMP_NUM_THREADS=1 python scripts/reserve_unique.py
"""
import json
import time
from math import comb
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import banc_E1_n8 as b
import couture_E5 as c
import couture_E5_urgence as u

N, RHO, INSTANTS, PART_SCENES = 512, 0.25, 3000, 0.5
GAMMA, SEUIL_OUBLI, MEME = 0.5, 0.3, 0.98          # MEME : cosinus de deux traces
PERIODES, BATTEMENTS, MONDES, GRAINE = (50, 200, 800, 0), (1, 2, 3), 30, 60001          # période 0 : sans oubli
OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "reserve_unique.json"

el = lambda a, val: 2 * a + val                                  # élément : attribut a à la valeur val
CHAINE = [el(a, 1) for a in range(8)]
CYCLE = [el(a, 0) for a in range(4)]
COURTES = [(el(4, 0), el(5, 0)), (el(6, 0), el(7, 0))]
PAIRES = list(zip(CHAINE, CHAINE[1:])) + list(zip(CYCLE, CYCLE[1:] + CYCLE[:1])) + COURTES


class Reserve(u.Memoire):
    def __init__(self, n, m, rng):
        super().__init__(n, m, 16, rng, RHO)
        self.forces = []                                          # une force par suite
        self.scenes, self.forces_scenes = np.empty((0, n), complex), np.empty(0)
        self.norme = (np.abs(self.bloc) ** 2).sum()

    def voir_scene(self, elements):
        s = self.bloc * self.x[elements].sum(axis=0)
        if len(self.scenes):
            accord = (self.scenes @ s.conj()).real / (np.linalg.norm(self.scenes, axis=1) * np.linalg.norm(s))
            i = int(accord.argmax())
            if accord[i] > MEME:
                self.forces_scenes[i] += 1
                return
        self.scenes = np.vstack([self.scenes, s])
        self.forces_scenes = np.append(self.forces_scenes, 1.0)

    def coudre(self, x, y):
        """Comme k.Memoire.coudre, en tenant la force de chaque suite."""
        self.vecues.add((x, y))
        ou_x = [(i, p) for i, s in enumerate(self.suites) for p in self.places(s, x)]
        ou_y = [(i, q) for i, s in enumerate(self.suites) for q in self.places(s, y)]
        ensemble = [(i, p, q) for i, p in ou_x for j, q in ou_y if i == j]
        if ensemble:
            en_ordre = [i for i, p, q in ensemble if q > p]
            i = en_ordre[0] if en_ordre else ensemble[0][0]
            if not en_ordre:
                self.poser(i, y, ensemble[0][1] + 1)
            self.forces[i] += 1
        elif ou_x and ou_y:
            (i, p), (j, q) = ou_x[0], ou_y[0]
            self.suites[i] = self.suites[i] + self.tourner(p + 1 - q) * self.suites[j]
            self.tailles[i] += self.tailles[j]
            self.forces[i] = max(self.forces[i], self.forces[j]) + 1
            del self.suites[j], self.tailles[j], self.forces[j]
        elif ou_x or ou_y:
            i, p = (ou_x or ou_y)[0]
            self.poser(i, y if ou_x else x, p + (1 if ou_x else -1))
            self.forces[i] += 1
        else:
            self.nouvelle(x, y)
            self.forces.append(1.0)

    def oublier(self):
        self.forces_scenes *= GAMMA
        garde = self.forces_scenes >= SEUIL_OUBLI
        self.scenes, self.forces_scenes = self.scenes[garde], self.forces_scenes[garde]
        forces = [f * GAMMA for f in self.forces]
        garde = [i for i, f in enumerate(forces) if f >= SEUIL_OUBLI]
        self.suites, self.tailles, self.forces = ([self.suites[i] for i in garde], [self.tailles[i] for i in garde],
                                                  [forces[i] for i in garde])

    def presents(self):
        """(traces × 16) : éléments lus dans chaque scène par résonance."""
        return (self.scenes @ (self.x * self.bloc).conj().T).real / self.norme > 0.5


def reponses_E1(presents, forces, m):
    """P(oui) par (description, paire F-B) : une trace par candidat, et à la limite de nombreuses traces."""
    valeurs = presents[:, 1::2].astype(float)                                    # traces × 8 : attribut à 1
    accord = np.array([sum(presents[:, el(a, val)].astype(int) for a, val in zip(*v)) for v in b.CONTEXTES])
    G = np.array([comb(j, m) / comb(3, m) for j in range(4)])[accord]            # descriptions × traces
    q = []
    for masque in (valeurs[:, b.F] * valeurs[:, b.B], valeurs[:, b.B]):
        p = forces[:, None] * masque
        total = p.sum(axis=0)
        q.append(G @ (p / np.where(total > 0, total, 1)))                        # aucun réveil : 0
    a, d = q[0] * (1 - q[1]), q[1] * (1 - q[0])
    une = np.divide(a, a + d, out=np.full_like(a, 0.5), where=a + d > 0)
    beaucoup = np.where(np.abs(q[0] - q[1]) <= 1e-12, 0.5, (q[0] > q[1]).astype(float))
    return une, beaucoup


def cases_E1(joint, oui):
    """4 cases (divergent/convergent × oui/non attendu) : [justes, total]."""
    cible, temoin, ref, ignore = b.banc(joint)
    res = []
    for d in (ref != ignore, ref == ignore):
        for attendu in (True, False):
            k = (cible | temoin) & d & (ref == attendu)
            res.append([float((oui if attendu else 1 - oui)[k].sum()), int(k.sum())])
    return res


def questions_E5(memoire):
    """Critères du §55 : exactitude quand seuls les j premiers grains sont permis."""
    grains = u.e.g.GRAINS
    q = {d: u.questions(memoire, [(CHAINE[0], CHAINE[x], CHAINE[x + d]) for x in range(2, 8 - d)], grains) for d in (2, 3, 4)}
    loin = np.vstack([q[3], q[4]])
    quat = u.questions(memoire, [(CYCLE[i], CYCLE[(i + 2) % 4], CYCLE[(i + 3) % 4]) for i in range(4)], grains)
    (p, r), (s, v) = COURTES                                   # contexte d'une chaîne, candidats de l'autre
    etr = u.questions(memoire, [(p, s, v), (p, v, s), (s, p, r), (s, r, p)], grains)
    tout = np.vstack([q[2], loin, quat])
    res = {}
    for j in u.URGENCES:
        juste = lambda L: float(u.sous_urgence(L, j)[0].mean())
        res[str(j)] = {"d2": juste(q[2]), "d34": juste(loin), "cycle4": juste(quat), "juste": juste(tout),
                       "fausse": float(u.sous_urgence(tout, j)[1].mean()),
                       "sans_lien": float((u.sous_urgence(etr, j)[0] != 0.5).mean())}
    return res


def monde(m, periode, graine, instants=INSTANTS):
    joint = b.monde(graine)
    rng = np.random.default_rng([graine, 61])
    memoire = Reserve(N, m, rng)
    for t in range(1, instants + 1):
        if rng.random() < PART_SCENES:
            etat = b.X[rng.choice(256, p=joint)]
            memoire.voir_scene([el(a, int(val)) for a, val in enumerate(etat)])
        else:
            memoire.coudre(*PAIRES[rng.integers(len(PAIRES))])
        if periode and t % periode == 0:
            memoire.oublier()
    presents = memoire.presents()
    une, beaucoup = reponses_E1(presents, memoire.forces_scenes, m)
    return {"une": cases_E1(joint, une), "beaucoup": cases_E1(joint, beaucoup), "E5": questions_E5(memoire),
            "scenes": len(memoire.scenes), "suites": len(memoire.suites),
            "lecture_fausse": float((presents.sum(axis=1) != 8).mean()) if len(presents) else 0.0}


def _monde(a):
    return monde(*a)


def resumer(m, periode, R):
    tirages = np.random.default_rng(0).integers(0, len(R), (2000, len(R)))
    res = {"m": m, "periode": periode}
    for nom in ("une", "beaucoup"):
        A = np.array([r[nom] for r in R], float)                                  # mondes × 4 × 2
        somme = A[tirages].sum(axis=1)
        res[nom] = {"score": (A[..., 0].sum(0) / A[..., 1].sum(0)).tolist(),
                    "bas": np.percentile(somme[..., 0] / somme[..., 1], 2.5, axis=0).tolist()}
    res["E5"] = {}
    for j in R[0]["E5"]:
        e = {k: float(np.mean([r["E5"][j][k] for r in R])) for k in R[0]["E5"][j]}
        diff = np.array([r["E5"][j]["d34"] - r["E5"][j]["d2"] for r in R])
        e["distance_bas"] = float(np.percentile(diff[tirages].mean(axis=1), 2.5))
        res["E5"][j] = e
    for k in ("scenes", "suites", "lecture_fausse"):
        res[k] = float(np.mean([r[k] for r in R]))
    return res


def main():
    res = json.loads(OUT.read_text())["resultats"] if OUT.exists() else []
    faits = {(r["m"], r["periode"]) for r in res}
    reste = [(m, p) for m in BATTEMENTS for p in PERIODES if (m, p) not in faits]
    total, debut = len(res) + len(reste), time.time()
    with Pool(10) as groupe:
        for m, periode in reste:
            R = []
            for r in groupe.imap(_monde, [(m, periode, GRAINE + w) for w in range(MONDES)]):
                R.append(r)
                if len(R) % 10 == 0:
                    print(f"    m {m} T {periode} : {len(R)}/{MONDES} mondes, {time.time() - debut:.0f} s", flush=True)
            res.append(resumer(m, periode, R))
            OUT.write_text(json.dumps({"mondes": MONDES, "graine": GRAINE, "instants": INSTANTS, "resultats": res}, indent=1))
            r = res[-1]
            e = r["E5"]["5"]
            print(f"[{len(res)}/{total}] m {m} T {periode:4d} scènes {r['scenes']:.0f} suites {r['suites']:.1f} | E1 une "
                  + "/".join(f"{x:.3f}" for x in r["une"]["bas"]) + " beaucoup "
                  + "/".join(f"{x:.3f}" for x in r["beaucoup"]["bas"])
                  + f" | E5 juste {e['juste']:.2f} cycle4 {e['cycle4']:.2f} sans lien {e['sans_lien']:.2f} fausse "
                    f"{e['fausse']:.3f} distance j=1,2,3 "
                  + " ".join(f"{r['E5'][j]['d2']:.2f}/{r['E5'][j]['d34']:.2f}[{r['E5'][j]['distance_bas']:+.3f}]" for j in "123")
                  + f" | lecture fausse {r['lecture_fausse']:.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
