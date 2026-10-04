"""Équivalence Hopfield 1-pas ≡ attention hermitienne.

Référence : réseaux de Hopfield modernes continus / dense associative
memories (Ramsauer et al. 2020), étendus au cas hermitien complexe dans
`contributions/gémini/BERT_hermitien_PoC`.

Formalisme :

    z^(1) = softmax(β · Re(q K†)) K

C'est exactement la même formule que l'attention hermitienne
`softmax(Re(QK†)/√d_k) · V` avec V = K et β = 1/√d_k — ce n'est pas une
coïncidence numérique, c'est la même fonction. L'équivalence est
inconditionnelle (Q, K, V quelconques) depuis la correction du
2026-08-14 : `HermitianSelfAttention` applique le softmax sur `Re(S)` brut,
*sans* symétrisation préalable (la symétrisation `H = (S+S†)/2` n'est
calculée que pour l'inspection/l'exploitation spectrale en aval, cf.
`attention.py`). Une version antérieure symétrisait avant le softmax, ce
qui aurait restreint l'équivalence au seul cas auto-associatif (Q = K) —
détecté par le test I-01 (portage de poids HuggingFace, `docs/test_plan.md`).

Fonction d'énergie de Liapounov (sert de substitut au calcul spectral
complet, cf. `docs/SW_Design.md`) :

    E(Z) = -1/β · Σ_i log(Σ_j exp(β · Re(Q_i K_j†))) + 1/2 · ||Z||_F²
"""

import torch


def build_dense_attention_generator(
    q_real: torch.Tensor,
    q_imag: torch.Tensor,
    k_real: torch.Tensor,
    k_imag: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Générateur `(T·d)×(T·d)` hermitien avec couplage inter-tokens réel
    (2026-09-30) — remplace `build_layer_operators`
    (`scripts/run_order_effect_validation.py`) pour tout usage nécessitant
    un vrai mélange d'information entre positions de la séquence.

    Construction : `H_scores=(S+S†)/2` (`T×T`, `S=β·QK†`) — même
    symétrisation que `HermitianSelfAttention` (`h_real,h_imag` en
    sortie), mais calculée sur toute la séquence plutôt que par token.
    Puis `W_att = H_scores ⊗ I_d` (produit de Kronecker). Additionné à
    `W_ffn=I_T⊗M_ffn` (toujours construit ainsi, cf. `build_layer_operators`),
    la somme `H_scores⊗I_d + I_T⊗M_ffn` est une **somme de Kronecker**
    (`A⊗I+I⊗B`) : ses vecteurs propres sont des produits
    `v_A(i)⊗v_B(j)` — `v_A(i)` porte les poids sur les `T` positions,
    généralement non localisés (sauf si `H_scores` est lui-même
    quasi-diagonal), contrairement au cas bloc-diagonal pur.

    PORTÉE: fournir un `W_att` à véritables termes croisés `(t,s)`, t≠s,
      pour la dynamique de collapse de l'interface encodeur/décodeur
      (cf. `docs/DevPlan.md`, extinction à 93% du 2026-09-30, cause
      racine = absence de ces termes dans `build_layer_operators`).
    INVALIDE_SI: utilisé comme s'il reproduisait le calcul réel de
      `HermitianSelfAttention.forward` (softmax non-linéaire sur `Re(S)`
      brut, par tête) — c'est un générateur linéaire simplifié pour
      l'analyse spectrale, pas l'attention réelle du modèle (même classe
      de réserve que `build_layer_operators`). Coût de `eigh` toujours
      cubique en `T·d` — le plafond pragmatique `T≲20-30` déjà documenté
      (`docs/TODO.md`, requalification `κ_i` local) reste inchangé, cette
      fonction ne le résout pas.
    """
    q = torch.complex(q_real, q_imag)
    k = torch.complex(k_real, k_imag)
    d = q_real.shape[-1]

    s_scores = beta * (q @ k.conj().transpose(-2, -1))  # (T, T)
    h_scores = 0.5 * (s_scores + s_scores.conj().transpose(-2, -1))
    identity_d = torch.eye(d, dtype=h_scores.dtype)
    return torch.kron(h_scores, identity_d)


def hopfield_step(
    q_real: torch.Tensor,
    q_imag: torch.Tensor,
    k_real: torch.Tensor,
    k_imag: torch.Tensor,
    v_real: torch.Tensor,
    v_imag: torch.Tensor,
    beta: float,
):
    """Un pas de mise à jour de Hopfield continu complexe.

    Retourne (out_real, out_imag, s_real) où s_real = Re(Q K†) (non mis
    à l'échelle : le facteur d'échelle est porté par beta).
    """
    s_real = torch.matmul(q_real, k_real.transpose(-2, -1)) + torch.matmul(
        q_imag, k_imag.transpose(-2, -1)
    )
    attn_weights = torch.softmax(beta * s_real, dim=-1)
    out_real = torch.matmul(attn_weights, v_real)
    out_imag = torch.matmul(attn_weights, v_imag)
    return out_real, out_imag, s_real


def hopfield_energy(
    s_real: torch.Tensor,
    z_real: torch.Tensor,
    z_imag: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """E(Z) pour l'état Z (real, imag), à partir de s_real = Re(Q K†).

    s_real : (..., T, T) ; z_real/z_imag : (..., T, d).
    Retourne un tenseur (...,) — une énergie scalaire par batch/tête.

    PORTÉE: `s_real` doit avoir été calculé avec `V=K` (cf. `hopfield_step`
      appelé avec `k_real=v_real, k_imag=v_imag`) pour que cette énergie
      garantisse une décroissance de Lyapunov sous la dynamique associée
      (Ramsauer et al. 2020, condition dérivée le 2026-09-20,
      `docs/DevPlan.md`).
    INVALIDE_SI: `s_real` vient d'une attention à `Q,K,V` indépendants
      (cas général BERT/`HermitianSelfAttention`, portage de poids réel)
      — la formule reste calculable mais ne garantit alors **aucune**
      décroissance d'énergie ; l'équivalence de *formule* Hopfield↔attention
      est inconditionnelle, l'équivalence *dynamique/énergétique* ne
      l'est pas. Ne jamais citer une décroissance d'énergie Strate 1 sur
      un modèle à poids réels sans vérifier `V=K` au préalable.
    """
    lse = torch.logsumexp(beta * s_real, dim=-1)  # (..., T), somme sur j
    energy_attraction = -(1.0 / beta) * lse.sum(dim=-1)  # somme sur i
    energy_norm = 0.5 * (z_real.pow(2) + z_imag.pow(2)).sum(dim=(-2, -1))
    return energy_attraction + energy_norm
