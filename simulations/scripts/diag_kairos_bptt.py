"""Diagnostic (§10.18) : rotations et questions apprises ensemble, par gradient, sur toute la séquence.

INSTRUMENT DE MESURE, PAS UN MODÈLE : perte exacte sur la population (fréquences vraies, tous les ordres),
rétropropagation de bout en bout, Adam. Ni en ligne, ni local.

Usage : OMP_NUM_THREADS=1 python scripts/diag_kairos_bptt.py
"""
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

import explo_composant_E1E3_etape0 as E
import explo_mecanisme_A_etape0 as A
import explo_kairos_E5_etape0 as K5

N, S = E.N_ATT, 2 * E.N_ATT
N_INIT, ITERS, LR, PLANCHER, CLIP = 4, 3000, 0.02, 0.01, 1e-4
TAILLES = ((8, 1), (8, 2), (16, 2), (16, 4))
BRAS = ("additif", "plan_surprise", "plan_fixe", "complete")
OUT = E.OUT.parent / "diag_kairos_bptt.json"
MEMOIRES = E.OUT.parent / "memoires_kairos_bptt"  # points de reprise, hors git
PAS_SAUVE = 100


def ecrit_json(chemin, contenu):
    """Écriture atomique : un arrêt en cours ne tronque pas le fichier."""
    tmp = chemin.with_suffix(".tmp")
    tmp.write_text(json.dumps(contenu))
    os.replace(tmp, chemin)


def lit_json(chemin):
    return json.loads(chemin.read_text()) if chemin.exists() else {}


def arbre():
    """Contextes ordonnés de 0 à 4 valeurs : parent, symbole ajouté, liste des (attribut, valeur)."""
    niveaux = [[()]]
    liens = []
    for _ in range(N - 1):
        suivant, parents, syms = [], [], []
        for i, c in enumerate(niveaux[-1]):
            for j in set(range(N)) - {a for a, _ in c}:
                for v in (0, 1):
                    suivant.append(c + ((j, v),))
                    parents.append(i)
                    syms.append(2 * j + v)
        niveaux.append(suivant)
        liens.append((torch.tensor(parents), torch.tensor(syms)))
    return niveaux, liens


def poids(niveaux, vrai):
    """Pour chaque niveau : masses (n, N, 2) = P(ordre du contexte) P(attribut suivant) P(valeurs, x_j = v)."""
    out = []
    for k, ctx in enumerate(niveaux):
        ordre = 1.0
        for i in range(k):
            ordre /= N - i
        W = np.zeros((len(ctx), N, 2))
        for n, c in enumerate(ctx):
            m = np.ones(len(E.X), bool)
            for a, v in c:
                m &= E.X[:, a] == v
            for j in set(range(N)) - {a for a, _ in c}:
                for v in (0, 1):
                    W[n, j, v] = ordre / (N - k) * vrai[m & (E.X[:, j] == v)].sum()
        assert np.isclose(W.sum(), 1), "poids faux"
        out.append(W)
    return out


def orthonorme_plan(a, b):
    a = a / a.norm(dim=-1, keepdim=True)
    b = b - (a * b).sum(-1, keepdim=True) * a
    return a, b / b.norm(dim=-1, keepdim=True)


def tourne_plan(a, b, angle, s):
    bs, as_ = (b * s).sum(-1, keepdim=True), (a * s).sum(-1, keepdim=True)
    angle = angle.unsqueeze(-1)
    return s + torch.sin(angle) * (a * bs - b * as_) + (torch.cos(angle) - 1) * (a * as_ + b * bs)


class Modele(torch.nn.Module):
    def __init__(self, bras, R, d, r, liens, graine):
        super().__init__()
        g = torch.Generator().manual_seed(graine)
        alea = lambda *s: torch.nn.Parameter(torch.randn(*s, generator=g, dtype=torch.float64))
        self.bras, self.liens, self.R, self.d = bras, liens, R, d
        self.V = alea(R, N, d, r)
        if bras == "additif":
            self.codes = alea(R, S, d)
        elif bras == "complete":
            self.M = torch.nn.Parameter(0.2 * torch.randn(R, S, d, d, generator=g, dtype=torch.float64))
        else:
            self.a, self.b = alea(R, S, d), alea(R, S, d)
            self.inten = torch.nn.Parameter(0.1 + 0.5 * torch.rand(R, S, generator=g, dtype=torch.float64))

    def forward(self):
        """États (R, n, d) et probabilités P(j = 1) (R, n, N), par niveau."""
        V = torch.linalg.qr(self.V)[0]
        lire = lambda psi: (torch.einsum("Rnd,Rjdr->Rnjr", psi, V) ** 2).sum(-1)
        psi = torch.zeros(self.R, 1, self.d, dtype=torch.float64)
        psi[..., 0] = 1
        somme = torch.zeros_like(psi)
        etats, probas = [psi], [lire(psi)]
        if self.bras.startswith("plan"):
            a, b = orthonorme_plan(self.a, self.b)
        if self.bras == "complete":
            Ex = torch.matrix_exp(self.M - self.M.transpose(-1, -2))
        for parents, syms in self.liens:
            if self.bras == "additif":
                somme = somme[:, parents] + self.codes[:, syms]
                psi = somme / somme.norm(dim=-1, keepdim=True)
            elif self.bras == "complete":
                neuf = torch.empty(self.R, len(syms), self.d, dtype=torch.float64)
                for s in range(S):
                    ou = torch.nonzero(syms == s)[:, 0]
                    neuf = neuf.index_copy(1, ou, psi[:, parents[ou]] @ Ex[:, s].transpose(-1, -2))
                psi = neuf
            else:
                angle = self.inten[:, syms]
                if self.bras == "plan_surprise":
                    j, v = syms // 2, syms % 2
                    p1 = probas[-1][:, parents, j].clamp(0, 1)
                    p = torch.where(v == 1, p1, 1 - p1)
                    angle = angle * torch.clamp(-torch.log(p + PLANCHER), min=0)
                psi = tourne_plan(a[:, syms], b[:, syms], angle, psi[:, parents])
            etats.append(psi)
            probas.append(lire(psi))
        return etats, probas


def perte(probas, W, debut):
    """Perte par lecture (R,) ; debut = 1 pour le bras additif, qui n'a pas d'état pour le contexte vide."""
    L = 0
    for p, w in zip(probas[debut:], W[debut:]):
        p = p.clamp(CLIP, 1 - CLIP)
        L = L - (w[..., 1] * torch.log(p) + w[..., 0] * torch.log(1 - p)).sum((1, 2))
    return L / (len(W) - debut)


def entraine(cfg):
    """Apprentissage déterministe (un fil, graine fixée) d'une configuration ; aussi utilisé par la lecture E1-E3."""
    torch.set_num_threads(1)
    bras, d, r = cfg
    M = A.mondes()
    niveaux, liens = arbre()
    par_monde = [poids(niveaux, m[1]) for m in M]
    W = [torch.tensor(np.repeat(np.stack([p[k] for p in par_monde]), N_INIT, axis=0)) for k in range(len(niveaux))]
    R = len(M) * N_INIT
    mod = Modele(bras, R, d, r, liens, graine=1000 * d + r)
    opt = torch.optim.Adam(mod.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=LR / 20)
    debut = 1 if bras == "additif" else 0
    MEMOIRES.mkdir(exist_ok=True)
    fichier = MEMOIRES / f"{bras}_{d}_{r}.pt"
    signature = (bras, d, r, ITERS, LR, N_INIT)
    histo, debut_it, t0 = [], 0, time.time()
    if fichier.exists():
        c = torch.load(fichier, weights_only=False)
        if c["signature"] == signature:
            mod.load_state_dict(c["modele"])
            opt.load_state_dict(c["optimiseur"])
            sch.load_state_dict(c["pas"])
            histo, debut_it = c["histo"], c["iterations"]
            print(f"  {bras} d|r={d}|{r} reprise à l'itération {debut_it}", flush=True)

    def sauve(n):
        tmp = fichier.with_suffix(".tmp")
        torch.save({"signature": signature, "modele": mod.state_dict(), "optimiseur": opt.state_dict(),
                    "pas": sch.state_dict(), "histo": histo, "iterations": n}, tmp)
        os.replace(tmp, fichier)

    for it in range(debut_it, ITERS):
        _, probas = mod()
        L = perte(probas, W, debut)
        opt.zero_grad()
        L.sum().backward()  # les R apprentissages sont indépendants
        opt.step()
        sch.step()
        histo.append(float(L.mean()))
        if (it + 1) % PAS_SAUVE == 0 or it + 1 == ITERS:
            sauve(it + 1)
        if (it + 1) % 500 == 0:
            print(f"  {bras} d|r={d}|{r} it {it + 1} perte {histo[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return mod, M, niveaux, W, histo


def une_config(cfg):
    bras, d, r = cfg
    mod, M, niveaux, W, histo = entraine(cfg)
    with torch.no_grad():
        _, probas = mod()
        L = perte(probas, W, 1).numpy()  # perte comparable entre bras : contextes non vides
        p3 = probas[3].numpy()
    ctx3 = niveaux[3]
    runs = []
    for w, (graine, vrai, _, _) in enumerate(M):
        for i in range(N_INIT):
            k = w * N_INIT + i
            groupes = {}
            for n, c in enumerate(ctx3):
                groupes.setdefault(tuple(sorted(c)), []).append(n)
            moy, par_ordre, disp = [], [], []
            for v, ns in groupes.items():
                for j in set(range(N)) - {a for a, _ in v}:
                    p = p3[k, ns, j]
                    verite = E.cond(vrai, j, v)
                    moy.append(abs(p.mean() - verite))
                    par_ordre.append(np.abs(p - verite).mean())
                    disp.append(p.std())
            runs.append({"monde": graine, "init": i, "perte": float(L[k]), "calib": float(np.mean(moy)),
                         "calib_par_ordre": float(np.mean(par_ordre)), "dispersion_ordre": float(np.mean(disp))})
    return f"{bras}|{d}|{r}", {"runs": runs, "perte_histo": histo[::100] + [histo[-1]]}


def controles():
    """TU : la rotation par lot redonne celle déjà vérifiée."""
    rng = np.random.default_rng(0)
    a, b = K5.base(*rng.standard_normal((2, 8)))
    s = rng.standard_normal(8)
    t = tourne_plan(*[torch.tensor(x) for x in (a, b)], torch.tensor(0.7, dtype=torch.float64), torch.tensor(s))
    assert np.allclose(t.numpy(), K5.rotation(a, b, 0.7, s)), "rotation fausse"
    print("rotation vérifiée", flush=True)


def plancher():
    """Entropie conditionnelle vraie des contextes non vides : la perte minimale possible."""
    niveaux, _ = arbre()
    out = []
    for m in A.mondes():
        H = 0
        for w in poids(niveaux, m[1])[1:]:
            tot = w.sum(-1, keepdims=True)
            q = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
            H -= (w * np.log(np.where(q > 0, q, 1))).sum()
        out.append(H / (len(niveaux) - 1))
    return float(np.mean(out))


def main():
    controles()
    print(f"perte minimale (Bayes) = {plancher():.4f}", flush=True)
    sorties = lit_json(OUT)
    taches = [(b, d, r) for d, r in TAILLES for b in BRAS]
    with Pool(len(taches)) as pool:
        for cle, res in pool.imap_unordered(une_config, taches):
            sorties[cle] = res
            ecrit_json(OUT, sorties)
            m = lambda n: np.mean([x[n] for x in res["runs"]])
            print(f"FIN {cle} perte={m('perte'):.4f} calib={m('calib'):.3f} par ordre={m('calib_par_ordre'):.3f} "
                  f"dispersion={m('dispersion_ordre'):.3f}", flush=True)


if __name__ == "__main__":
    main()
