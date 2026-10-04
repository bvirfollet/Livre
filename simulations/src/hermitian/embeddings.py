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
    discret, pas une réécriture du canal réel.

    PORTÉE: approximation PCA superflue, conservée pour comparaison
      historique (`use_graph_laplacian=False` dans `project_bert_embeddings`).
    INVALIDE_SI: utilisée comme la construction de référence — l'axe
      principal n'explique que 7,3% de variance sur `bert-tiny` et sépare
      surtout « vocabulaire utilisé » de tokens réservés, pas une vraie
      proximité sémantique (cf. `graph_laplacian_phase_word_init`, qui
      corrige ce défaut et est le défaut réel du projet).
    """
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


def graph_laplacian_phase_word_init(
    word_embeddings_real: nn.Embedding,
    word_embeddings_imag: nn.Embedding,
    reserved_token_mask: torch.Tensor | None = None,
    k_neighbors: int = 15,
    theta_max: float = math.pi / 10,
    phase_scheme: str = "multiplicative",
) -> None:
    """Plongement laplacien **réel** (graphe des `k_neighbors` plus proches
    voisins par similarité cosinus, valeur propre de Fiedler du Laplacien
    normalisé du graphe) — remplace l'approximation PCA
    (`laplacian_phase_word_init`), diagnostiquée le 2026-09-25 comme trop
    grossière : sur `bert-tiny`, le premier axe principal n'expliquait que
    7,3% de la variance et séparait surtout « vocabulaire utilisé » de
    « tokens réservés/scripts rares » (`[unusedNNN]`, caractères CJK isolés)
    — une distinction déjà triviale dans le réel, pas une proximité
    sémantique utile (synonymes, champs lexicaux).

    `reserved_token_mask` (`(vocab_size,)`, booléen) : tokens à exclure du
    graphe (ni comme voisins, ni comme nœuds) et à laisser à `θ=0` (aucune
    information sémantique à coder pour eux) — typiquement les tokens
    `[unusedNNN]` d'un vocabulaire BERT.

    **Détail numérique important** : calcule les plus **grandes** valeurs
    propres de la matrice d'adjacence normalisée `M=D^-1/2 A D^-1/2`
    (`M=I-L`, mêmes vecteurs propres que le Laplacien `L`, valeurs propres
    complémentaires à 1) plutôt que les plus petites de `L` directement.
    Les deux sont mathématiquement équivalents, mais **pas** numériquement :
    sur le vocabulaire complet de `bert-tiny` (30522 tokens), les plus
    petites valeurs propres de `L` via inversion de décalage (`sigma=0`)
    n'ont pas convergé en plus de 25 minutes (factorisation coûteuse sur ce
    graphe creux), contre 0,3s pour les plus grandes de `M` (`which='LM'`,
    aucune factorisation) — vérifié empiriquement, cf. `docs/DevPlan.md`.

    PORTÉE: redistribue la phase de mots dont `word_embeddings_real`
      porte déjà les poids BERT pré-entraînés réels — doit être appelée
      APRÈS la copie des poids réels, jamais avant/sur une table encore
      aléatoire.
    INVALIDE_SI: `reserved_token_mask` omis sur un vocabulaire contenant
      des tokens `[unusedNNN]`/caractères rares — ils pollueraient le
      graphe de k-plus-proches-voisins (déjà diagnostiqué comme dominant
      l'ancien axe PCA). Coût `O(vocab²)` par blocs : praticable pour
      `bert-tiny` (30522 tokens, k-NN ~1,8s), pas testé à plus grande
      échelle.

    `phase_scheme` (2026-10-03, proposition Gémini, auditée dans
      `scripts/audits/scan_theta_max_phase_schemes.py`) :
      - `"multiplicative"` (défaut, historique) : `z=w_BERT·e^{iθ}` —
        `cos(θ)` écrase/inverse le canal réel pour les `θ` élevés
        (corruption mesurée : 3,7% du vocabulaire à `θ_max=60°`,
        effondrement numérique à `90°`). C'est la raison pour laquelle
        `theta_max` est resté bridé à `π/10` depuis le 2026-09-25.
      - `"additive"` : `z_real=w_BERT` intact (zéro corruption possible
        par construction, à tout `θ_max`), `z_imag=‖w_BERT‖·sin(θ)`.
        Coût : légère inflation de la norme totale (+4,9% mesuré à
        `θ_max=90°`, Post-LN alimentée directement par l'embedding —
        effet mesuré comme faible mais pas nul). Limite partagée avec le
        schéma multiplicatif, NON résolue par ce changement : `z_imag`
        reste colinéaire à `w_BERT` (même direction, juste mise à
        l'échelle par `sin(θ)`) — pour chaque dimension `d`,
        `z_d=w_d·e^{iθ}` : une seule phase globale par mot sur les
        `d_model` dimensions, aucune structure interne multi-harmonique
        possible (objection de Bertrand, 2026-10-03 — bloquant pour
        toute exploitation du scan d'angles/niveaux de résonance).
      - `"independent"` (2026-10-03, intuition Bertrand) : `z_real=w_BERT`
        intact (même garantie que `"additive"`), mais `z_imag` pointe
        selon une direction dérivée des `d_model` vecteurs propres
        suivants de la MÊME décomposition spectrale du graphe k-NN (pas
        seulement le vecteur de Fiedler) — une direction par mot
        quasi-orthogonale à `w_BERT` (`|cos|` moyen mesuré = 0,068,
        cf. `scripts/audits/test_spectral_direction.py`), pas colinéaire.
        Résout la limite de `"additive"`/`"multiplicative"` : chaque
        dimension peut désormais porter une phase locale différente,
        pas une seule phase globale par mot. Coût de calcul : `eigsh`
        passe de `k=2` à `k=d_model+1` (27,6s mesuré sur `bert-tiny`,
        30522 tokens — négligeable, une fois à la construction).
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    with torch.no_grad():
        w = word_embeddings_real.weight
        vocab_size = w.shape[0]
        if reserved_token_mask is None:
            reserved_token_mask = torch.zeros(vocab_size, dtype=torch.bool)

        w_norm = torch.nn.functional.normalize(w, dim=1)
        chunk = 2000
        topk_idx = torch.zeros(vocab_size, k_neighbors, dtype=torch.long)
        topk_val = torch.zeros(vocab_size, k_neighbors)
        for start in range(0, vocab_size, chunk):
            end = min(start + chunk, vocab_size)
            sims = w_norm[start:end] @ w_norm.T
            sims[torch.arange(end - start), torch.arange(start, end)] = -2.0
            sims[:, reserved_token_mask] = -2.0
            vals, idx = torch.topk(sims, k_neighbors, dim=1)
            topk_idx[start:end] = idx
            topk_val[start:end] = vals

        rows = torch.arange(vocab_size).unsqueeze(1).expand(-1, k_neighbors).reshape(-1).numpy()
        cols = topk_idx.reshape(-1).numpy()
        vals_np = topk_val.clamp_min(0).reshape(-1).numpy()
        adjacency = sp.coo_matrix((vals_np, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
        adjacency = adjacency.maximum(adjacency.T)
        keep_mask = sp.diags((~reserved_token_mask).numpy().astype(vals_np.dtype))
        adjacency = keep_mask @ adjacency @ keep_mask
        adjacency.eliminate_zeros()

        degree = torch.from_numpy(adjacency.sum(axis=1)).flatten().to(torch.float32)
        d_inv_sqrt = sp.diags((1.0 / degree.clamp_min(1.0).sqrt()).numpy())
        normalized_adjacency = d_inv_sqrt @ adjacency @ d_inv_sqrt

        d_model = w.shape[1]
        n_eigvecs = d_model + 1 if phase_scheme == "independent" else 2
        eigenvalues, eigenvectors = spla.eigsh(normalized_adjacency, k=n_eigvecs, which="LM")
        # eigsh retourne les valeurs propres par ordre croissant : la plus
        # grande (~1, dernier indice) est le vecteur constant trivial, on
        # garde les autres. Avec n_eigvecs=2, eigenvectors[:,0] est le
        # vecteur de Fiedler seul (historique). Avec n_eigvecs=d_model+1
        # (phase_scheme="independent"), eigenvectors[:,0] reste EXACTEMENT
        # le même vecteur de Fiedler (même calcul, juste plus de colonnes
        # demandées) -- rétrocompatible avec le contrôle d'amplitude
        # existant, cf. plus bas.
        fiedler = torch.from_numpy(eigenvectors[:, 0].copy()).to(torch.float32)

        theta = theta_max * torch.tanh(fiedler / fiedler.std())
        theta = torch.where(reserved_token_mask, torch.zeros_like(theta), theta)
        sin_theta = torch.sin(theta).unsqueeze(1)

        if phase_scheme == "additive":
            # z_real intact (aucune corruption possible par construction) ;
            # z_imag colinéaire à w, mis à l'échelle par sin(theta) -- cf.
            # réserve de portée ci-dessus (pas de direction indépendante).
            word_embeddings_imag.weight.copy_(w * sin_theta)
            word_embeddings_real.weight.copy_(w)
        elif phase_scheme == "independent":
            # Correctif (2026-10-03, intuition Bertrand) : réutilise la
            # MÊME décomposition spectrale du graphe k-NN, mais en gardant
            # les d_model vecteurs propres suivants (pas seulement Fiedler)
            # comme coordonnées d'une direction PAR MOT dans un espace à
            # d_model dimensions -- construite à partir de la topologie du
            # graphe sémantique, sans rapport mathématique avec w_BERT.
            # Similarité cosinus mesurée entre les deux directions, par mot
            # (scripts/audits/test_spectral_direction.py) : moyenne=-0,0016,
            # |cos| moyen=0,068 -- quasi orthogonale, résout la limite
            # "z_imag colinéaire à w_BERT" des deux schémas précédents.
            spectral_coords = torch.from_numpy(eigenvectors[:, :d_model].copy()).to(torch.float32)
            spectral_dir = spectral_coords / spectral_coords.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            spectral_dir = torch.where(reserved_token_mask.unsqueeze(1), torch.zeros_like(spectral_dir), spectral_dir)
            w_norm_per_token = w.norm(dim=-1, keepdim=True)
            word_embeddings_imag.weight.copy_(w_norm_per_token * sin_theta * spectral_dir)
            word_embeddings_real.weight.copy_(w)
        elif phase_scheme == "multiplicative":
            cos_theta = torch.cos(theta).unsqueeze(1)
            word_embeddings_imag.weight.copy_(w * sin_theta)
            word_embeddings_real.weight.copy_(w * cos_theta)
        else:
            raise ValueError(f"phase_scheme inconnu : {phase_scheme!r} (attendu 'multiplicative', 'additive' ou 'independent')")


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
