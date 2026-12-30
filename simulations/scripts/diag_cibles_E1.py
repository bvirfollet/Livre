"""Diagnostic du banc E1 : que valent les cibles ? Fréquences vraies seules, sans aucun modèle.

Pour chaque item (F, B, v), avec f = P(F | v) et p = P(B | v) :
  oubli          : f · P(B | F) > p       (négliger v suffit à préférer « F et B » à B)
  représentativité : P(v | F, B) > P(v | B) (v est plus typique de « F et B » que de B)
  F favorise B   : P(B | F) > P(B)

Usage : python scripts/diag_cibles_E1.py
"""
import json

import numpy as np

import explo_composant_E1E3_etape0 as E
import explo_mecanisme_A_etape0 as A

OUT = E.OUT.parent / "diag_cibles_E1.json"


def proba(vrai, *valeurs):
    m = np.ones(len(E.X), bool)
    for a, val in valeurs:
        m &= E.X[:, a] == val
    return vrai[m].sum()


def classe(vrai, F, B, v):
    f, p = E.cond(vrai, F, v), E.cond(vrai, B, v)
    s = proba(vrai, (F, 1), (B, 1)) / proba(vrai, (F, 1))  # P(B | F)
    return {
        "oubli": bool(f * s > p),
        "representativite": bool(proba(vrai, *v, (F, 1), (B, 1)) / proba(vrai, (F, 1), (B, 1))
                                 > proba(vrai, *v, (B, 1)) / proba(vrai, (B, 1))),
        "F_favorise_B": bool(s > proba(vrai, (B, 1))),
        "seuil": float(p / f), "s": float(s),
    }


def resume(mondes):
    out = []
    for graine, vrai, cibles, temoins in mondes:
        res = {"monde": int(graine)}
        for nom, liste in (("cible", cibles), ("temoin", temoins)):
            cl = [classe(vrai, *it) for it in liste]
            res[nom] = {"n": len(cl), **{k: sum(c[k] for c in cl) for k in ("oubli", "representativite", "F_favorise_B")},
                        "oubli_et_representativite": sum(c["oubli"] and c["representativite"] for c in cl),
                        "seuil_median": float(np.median([c["seuil"] for c in cl])),
                        "s_median": float(np.median([c["s"] for c in cl]))}
        out.append(res)
    return out


def main():
    tous = []
    for graine in E.SEEDS:
        vrai, _ = E.monde(graine)
        c, t = E.items(vrai, vrai)
        if len(c) >= 10 and len(t) >= 10:
            tous.append((graine, vrai / vrai.sum(), c, t))
    sorties = {"20_mondes": resume(A.mondes()), "tous_les_mondes": resume(tous)}
    OUT.write_text(json.dumps(sorties))
    for nom, R in sorties.items():
        print(f"\n{nom} : {len(R)} mondes")
        for g in ("cible", "temoin"):
            n = sum(r[g]["n"] for r in R)
            print(f"  {g}s ({n}) : " + ", ".join(f"{k} {sum(r[g][k] for r in R) / n:.2f}" for k in
                  ("oubli", "representativite", "oubli_et_representativite", "F_favorise_B"))
                  + f" | p/f médian {np.median([r[g]['seuil_median'] for r in R]):.2f}, P(B|F) médian {np.median([r[g]['s_median'] for r in R]):.2f}")
        part = np.array([r["cible"]["oubli"] / r["cible"]["n"] for r in R])
        print(f"  part des cibles « oubli » par monde : médiane {np.median(part):.2f}, de {part.min():.2f} à {part.max():.2f} ; "
              f"mondes à 0,80 ou plus : {(part >= .8).sum()}")
        for seuil in (5, 10):
            k = sum(r["cible"]["oubli"] >= seuil and r["temoin"]["n"] - r["temoin"]["oubli"] >= seuil for r in R)
            print(f"  mondes gardant au moins {seuil} cibles « oubli » et {seuil} témoins sans oubli : {k}")


if __name__ == "__main__":
    main()
