"""Compare deux historiques d'entraînement (γ=0 vs γ=1e-4) déjà produits
par `train_single_layer_distillation.py` — répond au scepticisme de
Bertrand sur le couplage explicite `L_Hopfield=||V-K||^2` (2026-09-25) :
que coûte-t-il réellement en fidélité de tâche, et que fait-il vraiment à
`||W2-W1^T||` (non couplé) ?
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results")


def load(tag):
    with open(os.path.join(RESULTS_DIR, f"single_layer_distillation_history_2026-09-25_{tag}.json")) as f:
        return json.load(f)


def main() -> None:
    h0 = load("gamma0")
    h1 = load("gamma0.0001")

    epochs = range(len(h0["l_etat"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(epochs, h0["l_etat"], label="γ=0")
    axes[0, 0].plot(epochs, h1["l_etat"], label="γ=1e-4")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("L_état")
    axes[0, 0].set_xlabel("epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs, h0["l_attn"], label="γ=0")
    axes[0, 1].plot(epochs, h1["l_attn"], label="γ=1e-4")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("L_attention")
    axes[0, 1].set_xlabel("epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    v0 = [x / h0["v_minus_k_0"] for x in h0["v_minus_k"]]
    v1 = [x / h1["v_minus_k_0"] for x in h1["v_minus_k"]]
    axes[1, 0].plot(epochs, v0, label="γ=0")
    axes[1, 0].plot(epochs, v1, label="γ=1e-4")
    axes[1, 0].axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    axes[1, 0].set_title("||V-K|| / ||V-K||₀")
    axes[1, 0].set_xlabel("epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    w0 = [x / h0["w2_minus_w1t_0"] for x in h0["w2_minus_w1t"]]
    w1 = [x / h1["w2_minus_w1t_0"] for x in h1["w2_minus_w1t"]]
    axes[1, 1].plot(epochs, w0, label="γ=0")
    axes[1, 1].plot(epochs, w1, label="γ=1e-4")
    axes[1, 1].axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    axes[1, 1].set_title("||W2-W1^T|| / ||W2-W1^T||₀ (non couplé)")
    axes[1, 1].set_xlabel("epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("Comparaison directe, même seed : effet du couplage explicite ||V-K||²")
    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "compare_gamma_runs_2026-09-25.png")
    fig.savefig(out_path, dpi=150)
    print(f"Comparaison sauvegardée : {out_path}")

    # Résumé chiffré direct
    print(f"\nL_état final     : γ=0 -> {h0['l_etat'][-1]:.6f}   γ=1e-4 -> {h1['l_etat'][-1]:.6f}")
    print(f"L_attn final      : γ=0 -> {h0['l_attn'][-1]:.6f}   γ=1e-4 -> {h1['l_attn'][-1]:.6f}")
    print(f"||V-K|| final     : γ=0 -> {h0['v_minus_k'][-1]:.4f}   γ=1e-4 -> {h1['v_minus_k'][-1]:.4f}")
    print(f"||W2-W1^T|| final : γ=0 -> {h0['w2_minus_w1t'][-1]:.4f}   γ=1e-4 -> {h1['w2_minus_w1t'][-1]:.4f}")


if __name__ == "__main__":
    main()
