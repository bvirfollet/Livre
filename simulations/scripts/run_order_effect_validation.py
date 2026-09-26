"""Validation de l'effet d'ordre opérationnel (non-commutativité au sens
mesure, pas seulement algébrique) sur le BERT Hermitien **réellement
entraîné** — répond à la demande de Bertrand du 2026-09-26 : vérifier
que le réseau a bien la qualité de non-commutativité attendue, dans le
sens précis du §2 du manuscrit (« mesurer = projeter sur la base propre
de l'observable ; deux bases non alignées → l'ordre de projection
change le résultat »), pas juste `[W_att,W_ffn]≠0` (déjà vérifié en
passant, cf. `run_kana_validation_trained.py`, `‖[W_att,W_ffn]‖=2470,6`
sur le réseau entraîné) — ceci est un test *opérationnel*, pas
seulement structurel.

Deux observables dichotomiques construits sur les VRAIS poids entraînés
(couche 0, k_proj et fc1) évalués sur de VRAIES phrases SST-2 :
  - `A` : le sous-espace propre supérieur (médiane) de `W_att`
    (la structure d'attracteurs de l'attention).
  - `B` : le sous-espace propre supérieur (médiane) de `W_ffn`
    (la structure d'attracteurs du FFN).

**Calcul exact, sans Monte-Carlo** (projecteurs orthogonaux — pas besoin
de tirages aléatoires) :
  P(A puis B) = ‖Π_B Π_A z₀‖²   (mesure A d'abord, collapse, puis B)
  P(B puis A) = ‖Π_A Π_B z₀‖²
Si ces deux quantités diffèrent, c'est un effet d'ordre authentique —
la signature exacte que le §2 du manuscrit décrit pour la cognition
humaine, ici démontrée sur le réseau lui-même.

**Frontière de strate, explicite** : ce test est Strate 1 (calcul
vérifiable, déterministe, reproductible). Son interprétation comme
analogue direct des effets d'ordre observés chez l'humain
(Busemeyer/Aerts) reste une analogie Strate 2 — le paradigme
expérimental humain (sujets répondant à des questions dans un ordre ou
l'autre) n'est pas reproduit ici à l'identique, seul le mécanisme
mathématique (projection non commutative) l'est.

Nécessite un checkpoint entraîné (cf. `run_kana_validation_trained.py`
pour la commande de génération).

**Remarque de Bertrand (2026-09-26)** : les deux observables `A`/`B`
sont construits précisément à l'interface attention/FFN (`W_att`/`W_ffn`
de la même couche) — ce test se situe donc déjà à ce niveau. Prochaine
étape naturelle, non faite ici : étudier comment l'écart `|P(A→B)-P(B→A)|`
évolue selon la couche, la position dans la séquence, ou dynamiquement
(rejoint le fil `a_rel(t)` déjà exploré, cf. `docs/DevPlan.md`).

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


def build_layer_operators(layer, x_real, x_imag):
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


def median_split_projector(eigvecs: torch.Tensor) -> torch.Tensor:
    """Projecteur orthogonal sur la moitié supérieure du spectre (médiane) —
    observable dichotomique "yes"/"no" équilibrée à ~50/50 par construction."""
    dim = eigvecs.shape[0]
    top_half = eigvecs[:, dim // 2:]  # eigh trie par ordre croissant : moitié haute = fin
    return top_half @ top_half.conj().T


def order_effect_probabilities(z0, proj_a, proj_b):
    identity_check_a = (proj_a @ z0).norm() ** 2 + ((torch.eye(len(z0), dtype=torch.complex64) - proj_a) @ z0).norm() ** 2
    p_a_then_b = (proj_b @ proj_a @ z0).norm().item() ** 2
    p_b_then_a = (proj_a @ proj_b @ z0).norm().item() ** 2
    return p_a_then_b, p_b_then_a, identity_check_a.item()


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
    print(f"\n{'phrase':>40}  {'P(A→B)':>8}  {'P(B→A)':>8}  {'écart':>8}  {'complétude A':>13}")
    ecarts = []
    for sentence in sentences:
        enc = tokenizer(sentence, return_tensors="pt")
        input_ids = enc["input_ids"]
        with torch.no_grad():
            x_real, x_imag = embeddings(input_ids)

        w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
        _, eigvecs_att = torch.linalg.eigh(w_att)
        _, eigvecs_ffn = torch.linalg.eigh(w_ffn)
        proj_a = median_split_projector(eigvecs_att)
        proj_b = median_split_projector(eigvecs_ffn)

        z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
        z0 = z0 / z0.norm()

        p_ab, p_ba, completeness = order_effect_probabilities(z0, proj_a, proj_b)
        ecart = abs(p_ab - p_ba)
        ecarts.append(ecart)
        label = sentence[:38] + ".." if len(sentence) > 40 else sentence
        print(f"{label:>40}  {p_ab:>8.4f}  {p_ba:>8.4f}  {ecart:>8.4f}  {completeness:>13.6f}")

    print(f"\nÉcart moyen |P(A→B)-P(B→A)| sur {len(sentences)} phrases : "
          f"{sum(ecarts)/len(ecarts):.4f}  (min={min(ecarts):.4f}, max={max(ecarts):.4f})")
    print("Garde-fou : la colonne « complétude A » doit valoir 1,000000 exactement "
          "(‖Π_A z‖²+‖(I-Π_A)z‖²=‖z‖²=1) — vérifie que les projecteurs sont bien construits.")


if __name__ == "__main__":
    main()
