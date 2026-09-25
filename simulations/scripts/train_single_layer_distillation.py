"""Premier entraînement par gradient du projet (2026-09-25) — portée
réduite à une seule couche, cf. docs/DevPlan.md.

Question posée (héritée de la dérivation Krotov du 2026-09-20, jamais
tranchée depuis) : en portant les poids de `bert-tiny` (variante
« portage », V≠K, W₂≠W₁ᵀ, aucune garantie d'énergie de Hopfield), puis en
poursuivant l'entraînement avec un terme `L_Hopfield` en plus de la
fidélité à l'enseignant, ce terme rapproche-t-il organiquement `V` de `K`
et `W₂` de `W₁ᵀ` ?

Élève : `HermitianBertLayer` seule (attention+FFN+2 normes), portage-
initialisée depuis la couche 0 de `bert-tiny` (`imag_std=1e-2` — un peu de
bruit imaginaire, pas 0 exact, pour laisser quelque chose à apprendre).
Entrée : embeddings gelés de `bert-tiny` (`x_imag=0` — ce test isole
l'effet des poids, pas celui d'une entrée à phase non nulle, question
distincte).

Perte composite (mode 1, cf. DevPlan.md « clarification mode 1/mode 2ᵈ) :
  L = α·L_état + β·L_attention + γ·L_Hopfield
  - L_état : MSE(sortie réelle élève, sortie réelle enseignant) — couche
    complète (attention+FFN+normes), ne contraint pas Im.
  - L_attention : KL(élève ‖ enseignant) sur les poids d'attention par
    tête (mêmes têtes, mêmes T×T) — calculée via `hopfield_step` (mêmes
    primitives que le sous-bloc attention lui-même, pas une
    réimplémentation parallèle).
  - L_Hopfield : **couplage explicite** `‖V-K‖²_F + ‖W₂-W₁ᵀ‖²_F`
    (réel+imag), pas l'énergie brute de Ramsauer.

**Correctif du 2026-09-25** : un premier essai avec `L_Hopfield =
hopfield_energy(...)` (énergie brute, Ramsauer et al. 2020) a divergé —
`L_état`/`L_attention` augmentent, et surtout `‖V-K‖` **augmente** au
lieu de diminuer. Diagnostic : cette énergie est un certificat de
Lyapunov valable *une fois* `V=K` acquis, elle n'a aucun couplage
explicite qui pousse *vers* `V=K` — rien n'empêche le gradient de la
faire décroître par une autre voie (gonfler l'amplitude de `V`/`K`) sans
rapprocher les deux. Remplacé par une pénalité directe `‖V-K‖²_F`.

**Second correctif (2026-09-25, scepticisme de Bertrand confirmé)** :
avec `‖V-K‖²` seul, `‖W₂-W₁ᵀ‖` (non couplé) **s'éloignait** de sa légère
tendance organique à converger (observée en `γ=0`) — le couplage ciblé
combat le FFN au lieu de l'ignorer. Étendu à `‖V-K‖²_F + ‖W₂-W₁ᵀ‖²_F`
(les deux couplages ensemble, même poids `γ`) pour voir si une pression
conjointe restaure une convergence cohérente sur les deux composantes.
`hopfield_energy` reste calculée et journalisée en diagnostic (hors
perte), pour comparaison.

Statut : exploratoire (spike de faisabilité sur le principe même de
l'entraînement composite), pas encore un protocole confirmatoire.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer

from src.hermitian.layer import HermitianBertLayer
from src.hermitian.norm import HermitianLayerNorm
from src.hopfield.equivalence import hopfield_energy, hopfield_step
from src.weights.projector import project_bert_layer

SEED = 9001
IMAG_STD = 1e-2
D_MODEL, NUM_HEADS, D_FF = 128, 2, 512
NORM_EPS = 1e-12
ALPHA, BETA, GAMMA = 1.0, 0.5, 1e-4
LR = 1e-4
N_EPOCHS = 200
LOG_EVERY = 10
GRAD_ACCUM = 8

SENTENCES = [
    "the sun rose slowly over the valley.",
    "my brother repaired his bicycle yesterday.",
    "the orchestra played a quiet melody.",
    "a thin layer of frost covered the grass.",
    "the company opened a new office downtown.",
    "the nurse checked on the patient twice.",
    "the kids drew pictures with colored chalk.",
    "the ferry crossed the bay before noon.",
    "she trimmed the hedges along the driveway.",
    "the volcano had been dormant for centuries.",
    "his cousin studies chemistry at university.",
    "the waiter brought the soup first.",
    "the airplane landed safely despite the wind.",
    "the carpenter measured the wood twice.",
    "a soft rain fell over the quiet street.",
    "the committee reviewed the proposal carefully.",
    "the puppy chased its tail in circles.",
    "the vineyard stretched across the hillside.",
    "the electrician fixed the wiring in an hour.",
    "the crowd cheered when the team scored.",
    "the archivist catalogued the old letters.",
    "the baker kneaded the dough by hand.",
    "the hikers reached the summit at dawn.",
    "the toddler stacked the blocks carefully.",
    "the journalist interviewed the mayor today.",
    "the tide came in earlier than expected.",
    "the tailor adjusted the sleeves slightly.",
    "the astronomer observed the comet at night.",
    "the shepherd led the flock down the hill.",
    "the printer jammed during the meeting.",
    "the gardener watered the roses at dusk.",
    "the sailors repaired the torn sail.",
    "the chemist labeled each sample carefully.",
    "the choir rehearsed the anthem twice.",
    "the miners descended into the tunnel.",
    "the potter shaped the clay on the wheel.",
    "the customs officer inspected the luggage.",
    "the beekeeper checked the hives in spring.",
    "the surgeon reviewed the scans before noon.",
    "the blacksmith hammered the glowing iron.",
]


def teacher_full_head_layout(model, hidden_states):
    """API `transformers` 5.x : `BertLayer.forward` ne retourne plus les
    poids d'attention (même avec `output_attentions=True`) — on les
    récupère directement depuis `BertSelfAttention.forward`, qui les
    retourne toujours en second élément du tuple."""
    layer = model.encoder.layer[0]
    layer_output = layer(hidden_states)
    _, attn_probs = layer.attention.self(hidden_states)
    return layer_output, attn_probs


def student_attention_internals(attn, x_real, x_imag, beta):
    """Reproduit le calcul interne de `HermitianSelfAttention.forward`
    via `hopfield_step` (mêmes primitives que Phase 1), pour exposer
    `s_real` brut et l'état reconstruit par tête — nécessaires à
    `L_Hopfield`/`L_attention`, non retournés par `forward()`."""
    q_r, q_i = attn._split_heads(*attn.q_proj(x_real, x_imag))
    k_r, k_i = attn._split_heads(*attn.k_proj(x_real, x_imag))
    v_r, v_i = attn._split_heads(*attn.v_proj(x_real, x_imag))
    out_r, out_i, s_real = hopfield_step(q_r, q_i, k_r, k_i, v_r, v_i, beta)
    return s_real, out_r, out_i


def v_minus_k_squared(attn):
    """‖V-K‖²_F différentiable (réel+imag) — couplage explicite pour
    `L_Hopfield`, cf. correctif du 2026-09-25 en tête de fichier."""
    return (
        (attn.v_proj.fc_real.weight - attn.k_proj.fc_real.weight).pow(2).sum()
        + (attn.v_proj.fc_imag.weight - attn.k_proj.fc_imag.weight).pow(2).sum()
    )


def w2_minus_w1t_squared(ffn):
    """‖W₂-W₁ᵀ‖²_F différentiable (réel+imag) — second couplage explicite,
    ajouté le 2026-09-25 après que le couplage ‖V-K‖² seul se soit révélé
    combattre la convergence organique du FFN (cf. tête de fichier)."""
    return (
        (ffn.fc2.fc_real.weight - ffn.fc1.fc_real.weight.T).pow(2).sum()
        + (ffn.fc2.fc_imag.weight - ffn.fc1.fc_imag.weight.T).pow(2).sum()
    )


def weight_gap_metrics(student):
    attn = student.attention
    v_minus_k = v_minus_k_squared(attn).detach() ** 0.5
    w2_minus_w1t = w2_minus_w1t_squared(student.ffn).detach() ** 0.5
    return v_minus_k.item(), w2_minus_w1t.item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=GAMMA)
    args = parser.parse_args()
    gamma = args.gamma

    torch.manual_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = HermitianBertLayer(
        D_MODEL, NUM_HEADS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS
    )
    project_bert_layer(student, teacher.encoder.layer[0], imag_std=IMAG_STD)

    beta = 1.0 / (D_MODEL // NUM_HEADS) ** 0.5

    v_minus_k_0, w2_minus_w1t_0 = weight_gap_metrics(student)
    print(f"Avant entraînement : ||V-K||={v_minus_k_0:.4f}  ||W2-W1^T||={w2_minus_w1t_0:.4f}\n")

    optimizer = torch.optim.AdamW(student.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=LR / 100)

    encoded = [
        tokenizer(s, return_tensors="pt") for s in SENTENCES
    ]

    history = {
        "l_etat": [], "l_attn": [], "l_hop": [], "v_minus_k": [], "w2_minus_w1t": [],
    }

    for epoch in range(N_EPOCHS):
        student.train()
        total_etat, total_attn, total_hop, n_steps = 0.0, 0.0, 0.0, 0
        optimizer.zero_grad()
        for step, enc in enumerate(encoded):
            input_ids = enc["input_ids"]
            with torch.no_grad():
                teacher_embed = teacher.embeddings(input_ids)
                teacher_out, teacher_attn = teacher_full_head_layout(teacher, teacher_embed)

            x_real = teacher_embed
            x_imag = torch.zeros_like(x_real)

            attn_real, attn_imag, _ = student.attention(x_real, x_imag)
            x1_real, x1_imag = student.attention_norm(x_real + attn_real, x_imag + attn_imag)
            ffn_real, ffn_imag = student.ffn(x1_real, x1_imag)
            out_real, _ = student.output_norm(x1_real + ffn_real, x1_imag + ffn_imag)

            l_etat = F.mse_loss(out_real, teacher_out)

            s_real, hop_out_r, hop_out_i = student_attention_internals(
                student.attention, x_real, x_imag, beta
            )
            student_log_probs = F.log_softmax(beta * s_real, dim=-1)
            l_attention = F.kl_div(student_log_probs, teacher_attn, reduction="batchmean")

            with torch.no_grad():
                l_hopfield_energy_diag = hopfield_energy(s_real, hop_out_r, hop_out_i, beta).mean()

            l_hopfield = v_minus_k_squared(student.attention) + w2_minus_w1t_squared(student.ffn)

            loss = (ALPHA * l_etat + BETA * l_attention + gamma * l_hopfield) / GRAD_ACCUM
            loss.backward()

            total_etat += l_etat.item()
            total_attn += l_attention.item()
            total_hop += l_hopfield_energy_diag.item()
            n_steps += 1

            if (step + 1) % GRAD_ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()

        v_minus_k, w2_minus_w1t = weight_gap_metrics(student)
        history["l_etat"].append(total_etat / n_steps)
        history["l_attn"].append(total_attn / n_steps)
        history["l_hop"].append(total_hop / n_steps)
        history["v_minus_k"].append(v_minus_k)
        history["w2_minus_w1t"].append(w2_minus_w1t)
        if epoch % LOG_EVERY == 0 or epoch == N_EPOCHS - 1:
            print(
                f"epoch {epoch:3d}  lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"L_état={total_etat/n_steps:.6f}  "
                f"L_attn={total_attn/n_steps:.6f}  L_Hop={total_hop/n_steps:.3f}  "
                f"||V-K||={v_minus_k:.5f}  ||W2-W1^T||={w2_minus_w1t:.5f}"
            )

    print(f"\nRésumé : ||V-K|| {v_minus_k_0:.4f} -> {v_minus_k:.4f}   "
          f"||W2-W1^T|| {w2_minus_w1t_0:.4f} -> {w2_minus_w1t:.4f}")

    plot_learning_curves(history, v_minus_k_0, w2_minus_w1t_0, gamma)


def plot_learning_curves(history, v_minus_k_0, w2_minus_w1t_0, gamma: float) -> None:
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = f"gamma{gamma:g}"
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results"
    )
    json_path = os.path.join(results_dir, f"single_layer_distillation_history_2026-09-25_{tag}.json")
    with open(json_path, "w") as f:
        json.dump(
            {"gamma": gamma, "v_minus_k_0": v_minus_k_0, "w2_minus_w1t_0": w2_minus_w1t_0, **history}, f
        )
    print(f"Historique sauvegardé : {json_path}")

    epochs = range(len(history["l_etat"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, history["l_etat"], label="L_état")
    axes[0].plot(epochs, history["l_attn"], label="L_attention")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("perte (échelle log)")
    axes[0].set_title(f"Fidélité de tâche (γ={gamma:g})")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Variation relative à la valeur initiale — les deux écarts évoluent de
    # quelques % seulement, invisibles sur une échelle absolue (15-27).
    v_rel = [x / v_minus_k_0 for x in history["v_minus_k"]]
    w2_rel = [x / w2_minus_w1t_0 for x in history["w2_minus_w1t"]]
    axes[1].plot(epochs, v_rel, label="||V-K|| / ||V-K||₀")
    axes[1].plot(epochs, w2_rel, label="||W2-W1^T|| / ||W2-W1^T||₀")
    axes[1].axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("fraction de l'écart initial")
    axes[1].set_title("Convergence organique V→K, W2→W1^T (relatif à t=0)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(results_dir, f"single_layer_distillation_curves_2026-09-25_{tag}.png")
    fig.savefig(out_path, dpi=150)
    print(f"Courbes sauvegardées : {out_path}")


if __name__ == "__main__":
    main()
