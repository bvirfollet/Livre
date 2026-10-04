# simulations — Contrat de résultats (fichier d'échange inter-projet)

<!--
  CE FICHIER EST LE CONTRAT INTER-PROJET.
  Règles absolues :
  - Ne documenter ici que ce qui est STABLE ET CITABLE dans le manuscrit
    RadioHumaine : définitions de métriques, figures, seuils de
    significativité, tables de résultats validées par leur plan de test.
  - Ne jamais y décrire l'implémentation (voir SW_Design.md pour ça).
  - Bumper contract_version + ajouter une entrée [PENDING] dans
    Simulations_API_CHANGELOG.md à chaque modification d'un résultat déjà
    cité, dans le même commit.
  - Ce fichier n'existe que parce que ce projet est de rôle "Producteur"
    (voir CLAUDE.md).
-->

---

contract_version: 2026-09-26-v3
date: 2026-09-26
consumers:
  - RadioHumaine

---

## 1. Résultats disponibles

### Comparatif BERT Hermitien Bicanal vs BERT Classique (bert-tiny) sur SST-2 sous 3 Régimes Dynamiques

**Affirmation testée :** 
1. Le BERT Hermitien bicanal ($z_{\text{real}} \oplus z_{\text{imag}}$) atteint la parité de performance de classification SST-2 par rapport au modèle classique `bert-tiny`.
2. Le BERT Hermitien fait émerger de manière interne et contrôlable la dynamique d'effet d'ordre non-commutatif ($\Delta P > 0$) sous dissipation $K_{\text{ana}} > 0$, tandis que le modèle classique en est démuni ($\Delta P \equiv 0$).

**Méthode :** Protocole confirmatoire pré-enregistré dans `docs/protocole_comparatif_bert_hermitien_vs_tiny_2026-09-26.md`, exécuté par `scripts/compare_bert_hermitian_vs_tiny_regimes.py`.

**Seuil de significativité fixé a priori :** $p < 0.05$ (Test t de Welch à deux échantillons).

**Résultats empiriques :**
- **Accuracy validation SST-2** :
  - BERT Hermitien Bicanal : **71.71%** $\pm 0.42\%$ ($N=6$, Seeds backbone `[1337, 2024]`, Seeds head `[777, 778, 779]`).
  - BERT Classique `bert-tiny` : **71.79%** $\pm 0.41\%$ ($N=3$, Seeds head `[777, 778, 779]`).
  - Test de Welch : $t = -0.2561$, $p = 0.8096$ $\implies$ **Non-rejet de $H_0$ ($p \ge 0.05$)**, équivalence stricte de classification.
- **Diagnostics de dynamique dissipative ($\Delta P$)** :
  - Régime 1 ($K_{\text{ana}}=0, \tau=\tau_{\text{nat}}$) : $\Delta P = 4.80 \times 10^{-7}$ (réversibilité unitaire).
  - Régime 2a ($K_{\text{ana}}=1, \tau=\tau_{\text{nat}}$) : $\Delta P = 2.54 \times 10^{-5}$ (saut d'ordre $\times 53$).
  - Régime 2c ($K_{\text{ana}}=1, 2 \times T_{\text{resp}}$) : $\Delta P = 2.35 \times 10^{-4}$ (saut d'ordre $\times 490$).
  - Régime 3 ($K_{\text{ana}}=5, \tau=\tau_{\text{long}}$) : $\Delta P = 2.46 \times 10^{-4}$ (saturation Zénon $\times 512$).

**Figure/table :** `docs/results/comparison_hermitian_vs_tiny_regimes_2026-09-26.json`.

**Strate proposée pour le livre : Strate 1**.

---

### Violation de Leggett-Garg dans un réseau hermitien à deux motifs (régime unitaire cohérent)

**Affirmation testée :** un réseau de nœuds hermitiens (représentation
phasor, `W` construit par stockage hebbien de deux motifs concurrents)
viole une inégalité de Leggett-Garg généralisée à `nS=3` temps de mesure,
de façon statistiquement incompatible avec un taux de violation nul —
pour des tailles de réseau `nN=3` et `nN=10`.

**Méthode :** `docs/test_plan.md` (U-05 à U-07, I-04, protocole
confirmatoire pré-enregistré `docs/DevPlan.md`),
`scripts/run_superposition_confirmatory.py`.

**Seuil de significativité fixé a priori :** succès par tirage = 5σ (`M`
dimensionné sur la marge exacte, plafonné à `M≤200000`) ; décision globale
= `p_value` du test binomial `< p_null≈2,87×10⁻⁷` (30 tirages frais par
`nN`).

**Résultat :** `nN=3` : 17/30 succès, `p=7,13×10⁻¹⁰⁴`. `nN=10` : 24/30
succès, `p=5,63×10⁻¹⁵²`. Rejet net de l'hypothèse nulle pour les deux
tailles.

**Figure/table :** `docs/results/confirmatory_run_2026-09-18.json`.

**Strate proposée pour le livre : Strate 1**, avec une réserve explicite
à reporter dans le texte : le résultat est établi pour ce modèle
spécifique (phasor scalaire, deux motifs, régime unitaire cohérent,
mesure projective avec collapse) — pas une démonstration générale de
superposition dans tout réseau hermitien, et sa valeur principale est
méthodologique (falsifiabilité du protocole) plutôt qu'une découverte
physique nouvelle.


---

## 2. Définitions de métriques stables

<!-- À compléter au fur et à mesure : ex. définition exacte du score de
     cohérence spectrale C(X) si retenu, définition du seuil de tolérance
     du test de portage de poids. -->

---

## 3. Contraintes d'intégration pour le manuscrit

| Contrainte | Détail |
|---|---|
| Strate | Un résultat de ce fichier ne peut être cité en Strate 1 par RadioHumaine que s'il est listé ici avec un test associé vert — jamais un résultat encore en Phase de développement |
| Reproductibilité | Toute figure citée doit être régénérable depuis un commit taggé de ce projet |
