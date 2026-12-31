"""Comparateur à classes cachées pour le §10.25. À lancer APRÈS diag_kairos_horsdist.py. Données seules, aucune mémoire.

Ajuste un mélange de K classes à attributs indépendants sur les mêmes fréquences que le maximum d'entropie, puis lit les
mêmes items. K = 4 connaît la forme du monde : c'est une borne (« interprétation juste »), non un comparateur à
information égale. K = 8 ne connaît pas le nombre de classes. Départ retenu : la plus petite perte d'ajustement.

Usage : OMP_NUM_THREADS=1 python -u scripts/diag_kairos_horsdist_classes.py
"""
import numpy as np
import torch

import diag_kairos_horsdist as H

B, C, E, N = H.B, H.C, H.E, H.N
OUT = E.OUT.parent / "diag_kairos_horsdist_classes.json"
CLASSES, DEPARTS, ITERS = (4, 8), 30, 6000


def contraintes(vrai, caches):
    """Mêmes informations que H.maxent : (matrice d'appartenance des événements aux 32 cases, fréquences).

    Chaque ensemble de 4 attributs donne une partition des 32 cases (cases séparées si retenu, réunies sinon) : la vraie
    loi est alors le minimum de la perte. Ajouter la paire EN PLUS des cases retenues biaisait l'ajustement."""
    A = []
    for q in H.QUADRUPLETS:
        m = np.all([E.X[:, a] == val for a, val in q], axis=0)
        if q in caches:
            A.append(m.astype(float))
        else:
            A += [np.eye(len(E.X))[i] for i in np.flatnonzero(m)]
    A = np.array(A)
    return A, A @ vrai


def ajuste(vrai, caches, K, graine):
    A, t = (torch.tensor(x) for x in contraintes(vrai, caches))
    X = torch.tensor(E.X, dtype=torch.float64)
    g = torch.Generator().manual_seed(graine)
    poids = torch.randn(DEPARTS, K, generator=g, dtype=torch.float64).requires_grad_()
    logits = (2 * torch.randn(DEPARTS, K, N, generator=g, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([poids, logits], lr=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=1e-3)

    def joint():
        q = torch.sigmoid(logits)[:, :, None, :]                      # (départ, classe, 1, attribut)
        cases = torch.where(X == 1, q, 1 - q).prod(-1)                # (départ, classe, case)
        return torch.einsum("sk,skx->sx", torch.softmax(poids, 1), cases)

    for _ in range(ITERS):
        perte = -(t * torch.log((joint() @ A.T).clamp_min(1e-12))).sum(1)
        opt.zero_grad()
        perte.sum().backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        P = joint()
        s = int((-(t * torch.log((P @ A.T).clamp_min(1e-12))).sum(1)).argmin())
        p = P[s].numpy()
    return p, float(np.abs(A.numpy() @ p - t.numpy()).max())


def main():
    torch.set_num_threads(1)
    sorties = B.lit_json(OUT)
    M = H.mondes_neufs()
    for regime in H.REGIMES:
        for n, (graine, vrai, cibles, temoins) in enumerate(M):
            cle = f"{regime}|{graine}"
            if cle in sorties:
                continue
            caches = H.retires(graine, regime)
            res = {}
            for K in CLASSES:
                p, ecart = ajuste(vrai, caches, K, 100 * graine + K)
                items = []
                for nom, liste in (("cible", cibles), ("temoin", temoins)):
                    for F, Bq, v in liste:
                        items.append({"groupe": nom, "retire": tuple(sorted(v + ((Bq, 1),))) in caches,
                                      "lecture": C.reference(p, F, Bq, v), "reference": C.reference(vrai, F, Bq, v),
                                      "ignorer_B": [E.cond(vrai, F, v), C.proba(vrai, ((F, 1),))]})
                res[str(K)] = {"ecart_ajustement": ecart, "items": items}
            sorties[cle] = res
            B.ecrit_json(OUT, sorties)
            print(f"FIN {cle} ({n + 1}/{len(M)})", flush=True)

    for regime in H.REGIMES:
        for K in map(str, CLASSES):
            R = [v[K] for c, v in sorties.items() if c.startswith(regime + "|")]
            I = [x for r in R for x in r["items"]]
            print(f"\n{regime}  K = {K}  écart d'ajustement max médian {np.median([r['ecart_ajustement'] for r in R]):.1e}")
            for titre, sous in (("retirés", [x for x in I if x["retire"]]), ("appris", [x for x in I if not x["retire"]])):
                if not sous:
                    continue
                acc = [np.mean([H.dit_oui(x["lecture"]) == H.dit_oui(x["reference"]) for x in sous
                                if x["groupe"] == g and H.dit_oui(x["reference"]) != H.dit_oui(x["ignorer_B"])])
                       for g in ("cible", "temoin")]
                err = np.mean([abs(x["lecture"][0] - x["reference"][0]) for x in sous])
                print(f"  {titre} : erreur c {err:.3f} | divergents {acc[0]:.2f} / {acc[1]:.2f}")


if __name__ == "__main__":
    main()
