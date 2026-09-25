"""Embeddings natifs pour l'architecture vectorielle hermitienne —
cf. `docs/SW_Design.md`.

Même schéma que le reste du portage (`WeightProjector`) : `Re` = table
HuggingFace copiée telle quelle, `Im` = bruit gaussien (`imag_std`, 0.0
pour le portage exact). Structure identique à `BertEmbeddings` (somme
word+position+token_type, puis normalisation) pour rester
portage-compatible.

**Correction du 2026-09-25** : `position_embeddings_imag` est initialisée
par une construction sinusoïdale (`sin(pos·ωₖ)`, cf.
`sinusoidal_position_imag_init`) plutôt que par bruit gaussien non
structuré — le codage positionnel original du Transformer (Vaswani et
al. 2017) est déjà construit en paires `sin`/`cos`, soit la partie
réelle et imaginaire d'une exponentielle complexe.

**Correctif du 2026-09-25 (suite)** : cette construction n'était en
réalité *jamais* active dans un pipeline d'entraînement réel —
`project_bert_embeddings` écrasait systématiquement `position_embeddings_imag`
par du bruit gaussien (`imag_std`), y compris quand ce bruit n'était pas
nécessaire pour la vérification de portage. `project_bert_embeddings`
accepte maintenant `structured_position_init`/`structured_word_init`
(cf. `src/weights/projector.py`) pour préserver, respectivement, la
construction sinusoïdale de la position et une construction analogue
pour les mots (`laplacian_phase_word_init`, ci-dessous) — désactivées
par défaut pour ne rien changer aux tests de portage exact existants
(I-01, `Im=0` doit toujours reproduire BERT classique).

Le cas du mot était resté un point ouvert (l'indice d'un mot n'est pas
un axe temporel — mais l'objection ne s'appliquait qu'à une transformée
de Hilbert le long de l'axe du *vocabulaire*, pas le long de l'axe des
`d_model` dimensions d'un même vecteur de mot, qui lui est bien posé).
Retenue : une approximation légère (PCA) d'un plongement laplacien du
graphe de similarité sémantique (cf. contribution externe
`implications_théorème_Stone_suite2`) — deux mots sémantiquement
proches (vecteurs BERT réels alignés) reçoivent des phases proches,
contrairement à un bruit gaussien indépendant qui détruirait
artificiellement leur proximité de départ.
"""

import math

import torch
import torch.nn as nn

from .norm import HermitianRMSNorm


def sinusoidal_position_imag_init(embedding: nn.Embedding, d_model: int) -> None:
    """`weight[pos,k] = sin(pos·ωₖ)`, `ωₖ=1/10000^(k/d_model)` — même
    schéma de fréquences que le codage positionnel de Vaswani et al.
    2017, appliqué ici uniquement à la partie imaginaire."""
    max_position, _ = embedding.weight.shape
    positions = torch.arange(max_position, dtype=torch.float32).unsqueeze(1)
    dims = torch.arange(d_model, dtype=torch.float32).unsqueeze(0)
    omega = 1.0 / (10000.0 ** (dims / d_model))
    with torch.no_grad():
        embedding.weight.copy_(torch.sin(positions * omega))


def laplacian_phase_word_init(
    word_embeddings_real: nn.Embedding,
    word_embeddings_imag: nn.Embedding,
    theta_max: float = math.pi / 10,
) -> None:
    """Redistribue des poids réels **déjà copiés** (BERT pré-entraîné) en
    paires (réel, imaginaire) selon une phase `θᵢ` dérivée du premier axe
    principal du lexique — approximation légère (PCA) d'un plongement
    laplacien du graphe de similarité sémantique, praticable sans
    diagonaliser un Laplacien `V_size×V_size` (cf.
    `implications_théorème_Stone_suite2`). Deux mots proches (vecteurs
    BERT alignés) reçoivent des phases proches ; conserve exactement la
    norme de départ (`‖z_i‖²=‖v_i‖²`).

    **Correctif du 2026-09-25** : la formule d'origine (`θ=π·tanh(...)`)
    couvre presque tout le cercle (`std(θ)≈1,44` sur `bert-tiny`,
    vérifié empiriquement) — `cos(θ)` s'effondre ou change de signe pour
    ~19% du vocabulaire, ce qui corrompt directement le canal réel
    (les « faits » pré-entraînés), pas seulement son accompagnement de
    phase. `theta_max` (petit angle par défaut, `π/10`) garde `cos(θ)`
    proche de 1 (réel quasi intact) tout en donnant à `sin(θ)` un signal
    non nul et corrélé à la proximité sémantique — un compagnon de phase
    discret, pas une réécriture du canal réel."""
    with torch.no_grad():
        w = word_embeddings_real.weight
        w_centered = w - w.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(w_centered, full_matrices=False)
        principal_axis = vt[0]
        projection = w_centered @ principal_axis
        theta = theta_max * torch.tanh(projection / projection.std())
        cos_theta = torch.cos(theta).unsqueeze(1)
        sin_theta = torch.sin(theta).unsqueeze(1)
        word_embeddings_imag.weight.copy_(w * sin_theta)
        word_embeddings_real.weight.copy_(w * cos_theta)


class HermitianEmbeddings(nn.Module):
    """`norm_cls=HermitianRMSNorm` par défaut, cohérent avec
    `HermitianBertLayer` (préservation de la phase, cf. `docs/SW_Design.md`
    et le correctif du 2026-09-18) — passer `HermitianLayerNorm`
    explicitement pour la vérification de portage (I-01 étendu).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_position_embeddings: int,
        type_vocab_size: int,
        norm_cls: type = HermitianRMSNorm,
        norm_eps: float = 1e-8,
        padding_idx: int | None = 0,
    ):
        super().__init__()
        self.word_embeddings_real = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.word_embeddings_imag = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.position_embeddings_real = nn.Embedding(max_position_embeddings, d_model)
        self.position_embeddings_imag = nn.Embedding(max_position_embeddings, d_model)
        sinusoidal_position_imag_init(self.position_embeddings_imag, d_model)
        self.token_type_embeddings_real = nn.Embedding(type_vocab_size, d_model)
        self.token_type_embeddings_imag = nn.Embedding(type_vocab_size, d_model)
        self.norm = norm_cls(d_model, eps=norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = input_ids.shape[-1]
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        real = (
            self.word_embeddings_real(input_ids)
            + self.position_embeddings_real(position_ids)
            + self.token_type_embeddings_real(token_type_ids)
        )
        imag = (
            self.word_embeddings_imag(input_ids)
            + self.position_embeddings_imag(position_ids)
            + self.token_type_embeddings_imag(token_type_ids)
        )
        return self.norm(real, imag)
