"""Validation de l'effet d'ordre opérationnel (non-commutativité au sens
mesure, pas seulement algébrique) sur le BERT Hermitien **réellement
entraîné** — répond à la demande de Bertrand du 2026-09-26 : vérifier
que le réseau a bien la qualité de non-commutativité attendue, dans le
sens précis du §2 du manuscrit (« mesurer = projeter sur la base propre
de l'observable ; deux bases non alignées → l'ordre de projection
change le résultat »), pas juste `[W_att,W_ffn]≠0` (déjà vérifié en
passant, cf. `run_kana_validation_trained.py`).

**Corrigé le 2026-09-26, suite à la revue croisée avec Gémini** (cf.
`contributions/claude/protocole_correctifs_non_commutativite_2026-09-26.md`) :
la première version évaluait `P(A→B)=‖Π_BΠ_Az₀‖²` à `Δτ=0` — un fait
d'algèbre linéaire triviale (deux projecteurs orthogonaux quelconques ne
commutent presque jamais), qui ne teste aucune physique. Deux
corrections :

1. **Évolution unitaire réelle entre les deux mesures** :
   `P(A→B;Δτ)=‖Π_B·U(Δτ)·Π_Az₀‖²`, `U(Δτ)=exp(-iW_totalΔτ)` — la partie
   imaginaire de `W` ne joue un rôle qu'à travers ce propagateur ; à
   `Δτ=0` on retombe exactement sur l'ancien test (vérifié). Balayage
   sur une grille de `Δτ` (pas un seul point choisi après coup).
2. **Projecteurs de rang 1** (vecteur propre dominant de `W_att`/`W_ffn`)
   plutôt qu'un partage médian du spectre en deux moitiés — un vrai
   sens d'« attracteur » (l'état vers lequel le réseau converge), pas
   une coupure arbitraire à 50/50.

**Réserve non résolue, signalée explicitement** : la comparaison à
`bert-tiny` classique perd une partie de son sens pour cette version —
le classique n'a aucune dynamique unitaire native (`Y` n'existe pas
dans son fonctionnement réel). Une comparaison resterait un contrôle
mathématique pur (cette construction est-elle générique à toute paire
de matrices entraînées ?), pas un test d'architecture à égalité — non
refaite ici pour cette raison.

Nécessite un checkpoint entraîné (cf. `run_kana_validation_trained.py`
pour la commande de génération).

**Frontière de strate, explicite** : Strate 1 pour le calcul
(déterministe, reproductible). L'analogie avec les effets d'ordre
humains (Busemeyer/Aerts) reste Strate 2.

Statut : exploratoire, pas un protocole confirmatoire.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from transformers import BertTokenizer

from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS = 128, 2, 512, 2
NORM_EPS = 1e-12
VOCAB_SIZE, MAX_POSITION, TYPE_VOCAB_SIZE = 30522, 512, 2
N_SENTENCES = 8

DT_TOTAL = 20.0
N_SUBSTEPS = 200
REPORT_EVERY = 20  # n'imprime qu'une fraction de la grille pour rester lisible


def build_layer_operators(layer, x_real, x_imag):
    """Construit `w_att`/`w_ffn` par blocs `d_model×d_model`, un bloc par
    token, sur la diagonale de la matrice `T·d_model × T·d_model`.

    PORTÉE: test d'effet d'ordre sur DEUX observables (A=W_att, B=W_ffn)
      réduit à une dynamique confinée au token saillant (cf.
      shared_ffn_attractor_projector, corrigé le 2026-09-26).
    INVALIDE_SI: réutilisé pour une dynamique censée mélanger
      l'information entre positions de la séquence — w_att ET w_ffn sont
      construits SANS AUCUN terme hors-diagonale (t,s), t≠s ; leur somme
      W_total est donc exactement bloc-diagonale, ses vecteurs propres
      vivent nécessairement à l'intérieur d'un seul bloc-token. Cause
      racine identifiée de l'extinction à 93% du mode dominant dans le
      spike interface encodeur/décodeur (cf. docs/DevPlan.md, 2026-09-30).
    """
    with torch.no_grad():
        k_r, k_i = layer.attention.k_proj(x_real, x_imag)
    T = k_r.shape[1]
    k = torch.complex(k_r[0], k_i[0]).to(torch.complex64)
    embed_dim = T * D_MODEL

    w_att = torch.zeros(embed_dim, embed_dim, dtype=torch.complex64)
    for t in range(T):
        kt = k[t]
        w_att[t * D_MODEL:(t + 1) * D_MODEL, t * D_MODEL:(t + 1) * D_MODEL] = torch.outer(kt, kt.conj())

    w1 = torch.complex(
        layer.ffn.fc1.fc_real.weight.detach(), layer.ffn.fc1.fc_imag.weight.detach()
    ).to(torch.complex64)
    block_ffn = w1.conj().T @ w1
    w_ffn = torch.zeros(embed_dim, embed_dim, dtype=torch.complex64)
    for t in range(T):
        w_ffn[t * D_MODEL:(t + 1) * D_MODEL, t * D_MODEL:(t + 1) * D_MODEL] = block_ffn

    return w_att, w_ffn


def dominant_eigenvector_projector(eigvecs: torch.Tensor) -> torch.Tensor:
    """Projecteur de rang 1 sur le vecteur propre dominant (plus grande
    valeur propre — `eigh` trie en ordre croissant, donc la dernière
    colonne) — l'« attracteur » réel de l'opérateur, pas une coupure
    médiane arbitraire. Utilisé pour `A` (`W_att`) : le spectre y est
    non dégénéré (chaque bloc-token diffère), le vecteur propre dominant
    se localise naturellement sur le token le plus saillant de la
    phrase — un vrai attracteur dépendant du contenu.

    PORTÉE: sélection d'UN token saillant (A) dans le test d'effet
      d'ordre à deux observables.
    INVALIDE_SI: interprété comme un mode global mélangeant plusieurs
      tokens — `w_att` est bloc-diagonal (cf. build_layer_operators),
      ce vecteur propre est structurellement confiné à un seul token.
    """
    v = eigvecs[:, -1]
    return torch.outer(v, v.conj())


def shared_ffn_attractor_projector(w_ffn: torch.Tensor, num_tokens: int, d_model: int) -> torch.Tensor:
    """Projecteur canonique pour `B` (`W_ffn`), corrigé le 2026-09-26
    suite à la revue croisée avec Gémini : le FFN est *position-wise*
    (même bloc `W₁†W₁` répété à l'identique à chaque token), son spectre
    est donc exactement dégénéré `T` fois — « le » vecteur propre
    dominant n'existe pas, `eigh` sur la matrice complète isole un
    token arbitraire (déconnecté du token saillant repéré par `A`,
    d'où l'orthogonalité artefactuelle observée). Correctif : diagonaliser
    directement le bloc partagé `128×128` (pas la matrice complète), et
    construire `Π_B = I_T ⊗ |u_max⟩⟨u_max|` — le même mode dominant du
    FFN, répété de façon cohérente à chaque position. Comme `W_total`
    est bloc-diagonal (aucun mélange entre tokens sous `U(Δτ)`), toute
    l'expérience se réduit exactement à une dynamique à deux
    projecteurs de rang 1 confinée dans le sous-espace `C^d` du token
    saillant `t*` (cf. contribution Gémini du 2026-09-26).

    PORTÉE: sélection d'UN mode FFN partagé (B) dans le test d'effet
      d'ordre à deux observables, confiné au token saillant repéré par A.
    INVALIDE_SI: réutilisé pour représenter un mélange d'information
      entre plusieurs positions de la séquence — `w_ffn` est bloc-diagonal
      (cf. build_layer_operators), aucun terme hors-diagonale.
    """
    block = w_ffn[:d_model, :d_model]
    _, eigvecs_block = torch.linalg.eigh(block)
    u_max = eigvecs_block[:, -1]
    proj_block = torch.outer(u_max, u_max.conj())
    embed_dim = num_tokens * d_model
    proj_b = torch.zeros(embed_dim, embed_dim, dtype=torch.complex64)
    for t in range(num_tokens):
        proj_b[t * d_model:(t + 1) * d_model, t * d_model:(t + 1) * d_model] = proj_block
    return proj_b


def sweep_order_effect(z0, proj_a, proj_b, u_small):
    """Balaie Δτ = n·dt_small, évolue Π_Az₀ (resp. Π_Bz₀) pas à pas, et
    rapporte ‖Π_B·U(Δτ)·Π_Az₀‖² (resp. l'inverse) à chaque pas — pas de
    Δτ unique choisi après coup."""
    dt_small = DT_TOTAL / N_SUBSTEPS
    state_ab = proj_a @ z0  # part de A, évolue, sera projeté sur B à chaque pas
    state_ba = proj_b @ z0
    p_ab_trace, p_ba_trace = [], []
    with torch.no_grad():
        for step in range(N_SUBSTEPS + 1):
            p_ab_trace.append((proj_b @ state_ab).norm().item() ** 2)
            p_ba_trace.append((proj_a @ state_ba).norm().item() ** 2)
            if step < N_SUBSTEPS:
                state_ab = u_small @ state_ab
                state_ba = u_small @ state_ba
    return p_ab_trace, p_ba_trace, dt_small


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    embeddings.eval()
    model.eval()

    print("Chargement de quelques phrases SST-2...")
    sst2 = load_dataset("stanfordnlp/sst2")
    sentences = [sst2["validation"][i]["sentence"] for i in range(N_SENTENCES)]

    layer0 = model.layers[0]
    summary = []
    for sentence in sentences:
        enc = tokenizer(sentence, return_tensors="pt")
        input_ids = enc["input_ids"]
        with torch.no_grad():
            x_real, x_imag = embeddings(input_ids)

        w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        w_total = w_att + w_ffn
        num_tokens = input_ids.shape[1]
        _, eigvecs_att = torch.linalg.eigh(w_att)
        proj_a = dominant_eigenvector_projector(eigvecs_att)
        proj_b = shared_ffn_attractor_projector(w_ffn, num_tokens, D_MODEL)

        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()

        dt_small = DT_TOTAL / N_SUBSTEPS
        u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)
        p_ab_trace, p_ba_trace, _ = sweep_order_effect(z0, proj_a, proj_b, u_small)

        ecarts = [abs(a - b) for a, b in zip(p_ab_trace, p_ba_trace)]
        max_ecart = max(ecarts)
        max_idx = ecarts.index(max_ecart)
        label = sentence[:38] + ".." if len(sentence) > 40 else sentence
        print(f"\n=== {label} ===")
        print(f"{'Δτ':>8}  {'P(A→B)':>12}  {'P(B→A)':>12}  {'écart':>12}")
        for step in range(0, N_SUBSTEPS + 1, REPORT_EVERY):
            tau = step * dt_small
            print(f"{tau:>8.2f}  {p_ab_trace[step]:>12.4e}  {p_ba_trace[step]:>12.4e}  {ecarts[step]:>12.4e}")
        print(f"  max écart = {max_ecart:.4f} à Δτ={max_idx*dt_small:.2f}  "
              f"(Δτ=0 : écart={ecarts[0]:.4f})")
        summary.append((label, ecarts[0], max_ecart, max_idx * dt_small))

    print("\n=== Résumé ===")
    print(f"{'phrase':>40}  {'écart Δτ=0':>10}  {'écart max':>10}  {'à Δτ':>6}")
    for label, e0, emax, tau_max in summary:
        print(f"{label:>40}  {e0:>10.4f}  {emax:>10.4f}  {tau_max:>6.2f}")


if __name__ == "__main__":
    main()
