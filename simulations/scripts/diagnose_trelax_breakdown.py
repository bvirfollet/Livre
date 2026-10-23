"""Diagnostic de l'anomalie t_relax=1,0 (2026-10-09, proposé par Gémini) --
trace z(t) sur 20 phrases du cache (phase lexicale ALÉATOIRE, le générateur
déjà en cache `cache_examples_v14_n4000.pt`/`cache_examples_lexphase_full_n4000.pt`)
entre t=0 et t=1,5 par pas de 0,1, mesure à chaque pas :
  1. Norme moyenne par token (AVANT le clamp/seuil de bruit 1e-4 utilisé
     en aval dans train_epoch_harmonic_vicreg).
  2. Paramètre d'ordre R_cross(t) (cf. r_cross_token, déjà utilisé pour
     le déclenchement du collapse stochastique).
  3. Recouvrement cosinus |<z(0)|z(t)>|.
  4. Entropie de participation des modes de Lanczos (Σ|c_k(t)|²ln|c_k(t)|²,
     c_k(t)=<v_k|z(t)>, mesure si l'énergie reste concentrée sur peu de
     modes ou se disperse).

PORTÉE: diagnostic SEUL, aucun entraînement -- réutilise le cache déjà
  construit (`cache_examples_lexphase_full_n4000.pt`, base complète 80
  modes, nécessaire ici car on évolue dans le temps).
"""
import math
import sys

import torch

sys.path.insert(0, "scripts")
from train_cross_attention_interface import D_MODEL, r_cross_token


def participation_entropy(c):
    """Entropie de Shannon sur |c_k|^2 (déjà normalisé car z(t) reste de
    norme unité sous évolution unitaire pure)."""
    p = c.abs() ** 2
    p = p.clamp(min=1e-20)
    return -(p * p.log()).sum().item()


def trace_relaxation(ex, t_values):
    eigvals, eigvecs, z0, T = ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"]
    c0 = eigvecs.conj().T @ z0
    rows = []
    for t in t_values:
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        z_t = z_t / z_t.norm()  # cf. deterministic_relax_projection -- normalisation après rotation

        mem = z_t.reshape(T, D_MODEL)
        norm_per_token = mem.norm(dim=-1)  # AVANT clamp/seuil de bruit
        r_cross = r_cross_token(z_t, T, D_MODEL)
        overlap = (z0.conj() @ z_t).abs().item()
        c_t_renorm = c_t / c_t.norm()  # cohérent avec la renormalisation de z_t
        ent = participation_entropy(c_t_renorm)

        rows.append({
            "t": t,
            "norm_mean": norm_per_token.mean().item(),
            "norm_min": norm_per_token.min().item(),
            "norm_max": norm_per_token.max().item(),
            "r_cross": r_cross,
            "overlap_cos": overlap,
            "entropy": ent,
        })
    return rows


def main():
    cache = torch.load("docs/results/cache_examples_lexphase_full_n4000.pt")
    examples = cache["train_cached"][:20]
    t_values = [round(0.1 * i, 1) for i in range(16)]  # 0.0 .. 1.5 pas 0.1

    n_modes = examples[0]["eigvals"].shape[0]
    max_entropy = math.log(n_modes)

    print(f"{'t':>5}  {'norm_mean':>10}  {'norm_min':>9}  {'norm_max':>9}  "
          f"{'R_cross':>8}  {'overlap_cos':>11}  {'entropie':>9}  {'entropie/max':>12}")
    aggregated = {t: {"norm_mean": [], "r_cross": [], "overlap_cos": [], "entropy": []} for t in t_values}
    for ex in examples:
        rows = trace_relaxation(ex, t_values)
        for row in rows:
            t = row["t"]
            aggregated[t]["norm_mean"].append(row["norm_mean"])
            aggregated[t]["r_cross"].append(row["r_cross"])
            aggregated[t]["overlap_cos"].append(row["overlap_cos"])
            aggregated[t]["entropy"].append(row["entropy"])

    for t in t_values:
        a = aggregated[t]
        norm_mean = sum(a["norm_mean"]) / len(a["norm_mean"])
        r_cross = sum(a["r_cross"]) / len(a["r_cross"])
        overlap = sum(a["overlap_cos"]) / len(a["overlap_cos"])
        ent = sum(a["entropy"]) / len(a["entropy"])
        marker = "  <-- t_relax=0.5 (v33: 0.0867)" if t == 0.5 else ("  <-- t_relax=1.0 (v33: 0.0067, EFFONDRE)" if t == 1.0 else "")
        print(f"{t:>5.1f}  {norm_mean:>10.4f}  {min(a['norm_mean']):>9.4f}  {max(a['norm_mean']):>9.4f}  "
              f"{r_cross:>8.4f}  {overlap:>11.4f}  {ent:>9.4f}  {ent/max_entropy:>12.4f}{marker}")


if __name__ == "__main__":
    main()


def measure_inter_example_similarity(examples, t):
    """Similarite de Fubini-Study (cosinus complexe) entre les z(t) de
    PAIRES d'exemples DIFFERENTS (pas la meme phrase a deux temps) --
    teste si un effondrement de diversite inter-exemples (mecanisme deja
    observe sur v19/v21, cf. docs/DevPlan.md) explique la chute a t=1.0,
    plutot qu'une propriete de chaque z(t) pris isolement."""
    import itertools
    zs = []
    for ex in examples:
        eigvals, eigvecs, z0 = ex["eigvals"], ex["eigvecs"], ex["z0"]
        c0 = eigvecs.conj().T @ z0
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        z_t = z_t / z_t.norm()
        zs.append(z_t)
    # tailles T*D_MODEL differentes selon la phrase -- ne comparer que les paires de meme T
    by_T = {}
    for i, ex in enumerate(examples):
        by_T.setdefault(ex["T"], []).append(i)
    sims = []
    for T, idxs in by_T.items():
        if len(idxs) < 2:
            continue
        for i, j in itertools.combinations(idxs, 2):
            sims.append((zs[i].conj() @ zs[j]).abs().item())
    return sum(sims) / len(sims) if sims else float("nan"), len(sims)


if __name__ == "__main__":
    print("\n=== Similarite inter-exemples (Fubini-Study), t=0.5 vs t=1.0 ===")
    cache = torch.load("docs/results/cache_examples_lexphase_full_n4000.pt")
    examples = cache["train_cached"][:20]
    for t in (0.0, 0.5, 1.0, 1.5):
        sim, n_pairs = measure_inter_example_similarity(examples, t)
        print(f"  t={t:.1f}  similarite moyenne inter-exemples={sim:.4f}  ({n_pairs} paires)")
