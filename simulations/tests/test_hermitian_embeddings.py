"""Tests structurels pour les embeddings natifs (cf. docs/SW_Design.md).
Le portage de poids réel est testé bout-en-bout dans test_weights.py."""

import math

import torch

from src.hermitian.embeddings import (
    HermitianEmbeddings,
    graph_laplacian_phase_word_init,
    laplacian_phase_word_init,
    sinusoidal_position_imag_init,
)
from src.hermitian.norm import HermitianLayerNorm, HermitianRMSNorm
from tests.conftest import ATOL, RTOL


def test_position_embeddings_imag_is_sinusoidal_by_default():
    """Correctif du 2026-09-25 : position_embeddings_imag n'est plus du
    bruit gaussien non structuré, mais sin(pos·ωₖ)."""
    emb = HermitianEmbeddings(
        vocab_size=50, d_model=8, max_position_embeddings=16, type_vocab_size=2
    )
    weight = emb.position_embeddings_imag.weight.detach()

    positions = torch.arange(16, dtype=torch.float32).unsqueeze(1)
    dims = torch.arange(8, dtype=torch.float32).unsqueeze(0)
    omega = 1.0 / (10000.0 ** (dims / 8))
    expected = torch.sin(positions * omega)

    assert torch.allclose(weight, expected, atol=ATOL, rtol=RTOL)
    # garde-fou de non-vacuité : à pos=0 tout vaut 0 (sin(0)=0), il faut
    # vérifier ailleurs qu'à pos=0 pour que le test soit significatif
    assert weight[1].abs().max().item() > 0.0


def test_sinusoidal_position_imag_init_reusable_standalone():
    """La fonction d'initialisation reste utilisable isolément (pas
    seulement via le constructeur)."""
    embedding = torch.nn.Embedding(10, 4)
    sinusoidal_position_imag_init(embedding, d_model=4)
    assert not torch.isnan(embedding.weight).any()
    expected_at_pos2_dim0 = math.sin(2 * 1.0)  # omega_0 = 1/10000^0 = 1
    assert abs(embedding.weight[2, 0].item() - expected_at_pos2_dim0) < 1e-5


def test_laplacian_phase_word_init_preserves_norm():
    """z_i = v_i*cos(theta_i) + i*v_i*sin(theta_i) : ‖z_i‖² = ‖v_i‖² par
    construction (cos²+sin²=1), quel que soit theta_i."""
    real_emb = torch.nn.Embedding(200, 16)
    imag_emb = torch.nn.Embedding(200, 16)
    torch.nn.init.normal_(real_emb.weight, std=1.0)
    original = real_emb.weight.detach().clone()

    laplacian_phase_word_init(real_emb, imag_emb)

    norm_sq_before = original.pow(2).sum(dim=1)
    norm_sq_after = real_emb.weight.detach().pow(2).sum(dim=1) + imag_emb.weight.detach().pow(2).sum(dim=1)
    assert torch.allclose(norm_sq_before, norm_sq_after, atol=ATOL, rtol=RTOL)


def test_laplacian_phase_word_init_gives_close_phase_to_aligned_words():
    """Deux mots dont le vecteur réel est (quasi) identique doivent recevoir
    une phase quasi identique — c'est la propriété recherchée (proximité
    sémantique -> proximité de phase), pas un bruit indépendant."""
    torch.manual_seed(0)
    real_emb = torch.nn.Embedding(100, 8)
    imag_emb = torch.nn.Embedding(100, 8)
    torch.nn.init.normal_(real_emb.weight, std=1.0)
    with torch.no_grad():
        real_emb.weight[1] = real_emb.weight[0] + 1e-4 * torch.randn(8)

    laplacian_phase_word_init(real_emb, imag_emb)

    theta_0 = torch.atan2(imag_emb.weight[0], real_emb.weight[0])
    theta_1 = torch.atan2(imag_emb.weight[1], real_emb.weight[1])
    assert torch.allclose(theta_0, theta_1, atol=1e-2)


def test_graph_laplacian_phase_word_init_preserves_norm():
    """Même propriété que l'approximation PCA : ‖z_i‖²=‖v_i‖² par
    construction, quelle que soit la structure du graphe."""
    torch.manual_seed(1)
    real_emb = torch.nn.Embedding(60, 8)
    imag_emb = torch.nn.Embedding(60, 8)
    torch.nn.init.normal_(real_emb.weight, std=1.0)
    original = real_emb.weight.detach().clone()

    graph_laplacian_phase_word_init(real_emb, imag_emb, k_neighbors=5)

    norm_sq_before = original.pow(2).sum(dim=1)
    norm_sq_after = real_emb.weight.detach().pow(2).sum(dim=1) + imag_emb.weight.detach().pow(2).sum(dim=1)
    assert torch.allclose(norm_sq_before, norm_sq_after, atol=1e-4, rtol=1e-4)


def test_graph_laplacian_phase_word_init_reserved_tokens_get_zero_theta():
    """Un token réservé (masqué) ne reçoit aucune information de phase :
    theta=0 exactement, donc Im=0 et Re inchangé pour cette ligne."""
    torch.manual_seed(2)
    real_emb = torch.nn.Embedding(60, 8)
    imag_emb = torch.nn.Embedding(60, 8)
    torch.nn.init.normal_(real_emb.weight, std=1.0)
    original = real_emb.weight.detach().clone()
    reserved = torch.zeros(60, dtype=torch.bool)
    reserved[:10] = True

    graph_laplacian_phase_word_init(real_emb, imag_emb, reserved_token_mask=reserved, k_neighbors=5)

    assert torch.allclose(imag_emb.weight[:10], torch.zeros(10, 8), atol=1e-6)
    assert torch.allclose(real_emb.weight[:10], original[:10], atol=1e-5, rtol=1e-5)


def test_graph_laplacian_phase_word_init_close_neighbors_get_close_phase():
    """Deux mots voisins dans le graphe de similarité (même petit cluster)
    doivent recevoir des phases plus proches que deux mots pris dans des
    clusters différents et éloignés — la propriété recherchée que
    l'approximation PCA ne garantissait pas (cf. docs/DevPlan.md)."""
    torch.manual_seed(3)
    d = 8
    cluster_a = torch.randn(1, d) * 3.0 + torch.eye(d)[0] * 20.0
    cluster_b = torch.randn(1, d) * 3.0 - torch.eye(d)[0] * 20.0
    weight = torch.cat([
        cluster_a + 0.1 * torch.randn(15, d),
        cluster_b + 0.1 * torch.randn(15, d),
    ], dim=0)

    real_emb = torch.nn.Embedding(30, d)
    imag_emb = torch.nn.Embedding(30, d)
    with torch.no_grad():
        real_emb.weight.copy_(weight)

    graph_laplacian_phase_word_init(real_emb, imag_emb, k_neighbors=5)

    theta = torch.atan2(imag_emb.weight.detach(), real_emb.weight.detach())
    theta_a = theta[:15]
    theta_b = theta[15:]
    within_cluster_spread = (theta_a - theta_a[0]).abs().mean() + (theta_b - theta_b[0]).abs().mean()
    between_cluster_gap = (theta_a[0] - theta_b[0]).abs().mean()
    assert between_cluster_gap > within_cluster_spread


def test_embeddings_forward_shape_and_finite():
    emb = HermitianEmbeddings(
        vocab_size=50, d_model=8, max_position_embeddings=16, type_vocab_size=2
    )
    input_ids = torch.randint(0, 50, (2, 5))

    out_real, out_imag = emb(input_ids)

    assert out_real.shape == (2, 5, 8)
    assert out_imag.shape == (2, 5, 8)
    assert torch.isfinite(out_real).all() and torch.isfinite(out_imag).all()


def test_embeddings_default_position_and_token_type_ids():
    """Sans position_ids/token_type_ids explicites : arange(seq_len) et
    zéros, comme HuggingFace."""
    emb = HermitianEmbeddings(
        vocab_size=50, d_model=8, max_position_embeddings=16, type_vocab_size=2
    )
    input_ids = torch.randint(0, 50, (2, 5))
    position_ids = torch.arange(5).unsqueeze(0).expand(2, -1)
    token_type_ids = torch.zeros_like(input_ids)

    out_real_default, out_imag_default = emb(input_ids)
    out_real_explicit, out_imag_explicit = emb(input_ids, token_type_ids, position_ids)

    assert torch.allclose(out_real_default, out_real_explicit, atol=ATOL, rtol=RTOL)
    assert torch.allclose(out_imag_default, out_imag_explicit, atol=ATOL, rtol=RTOL)


def test_embeddings_im_zero_stays_zero_when_no_source_of_phase():
    emb = HermitianEmbeddings(
        vocab_size=50, d_model=8, max_position_embeddings=16, type_vocab_size=2,
        norm_cls=HermitianLayerNorm,
    )
    with torch.no_grad():
        emb.word_embeddings_imag.weight.zero_()
        emb.position_embeddings_imag.weight.zero_()
        emb.token_type_embeddings_imag.weight.zero_()
        emb.norm.bias_imag.zero_()

    input_ids = torch.randint(0, 50, (2, 5))
    out_real, out_imag = emb(input_ids)

    assert torch.allclose(out_imag, torch.zeros_like(out_imag), atol=ATOL, rtol=RTOL)


def test_embeddings_works_with_rmsnorm_variant():
    emb = HermitianEmbeddings(
        vocab_size=50, d_model=8, max_position_embeddings=16, type_vocab_size=2,
        norm_cls=HermitianRMSNorm,
    )
    input_ids = torch.randint(0, 50, (2, 5))

    out_real, out_imag = emb(input_ids)

    assert torch.isfinite(out_real).all() and torch.isfinite(out_imag).all()
