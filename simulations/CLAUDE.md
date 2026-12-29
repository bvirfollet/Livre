# CLAUDE.md — simulations (RadioHumaine)

## Documents projet chargés en permanence

@README.md
@docs/TODO.md
@docs/DevPlan.md

---

## Documents à charger avant de toucher certains domaines

| Domaine | Lire avant de commencer |
|---|---|
| Architecture des modules, flux de données | `docs/SW_Design.md` |
| Plan de développement, tâches en cours | `docs/DevPlan.md` |
| Correctifs appliqués, historique des bugs | `docs/CorrectifPlan.md` |
| Plan de test (TU/TI) | `docs/test_plan.md` |
| Gestion de la clé API Quandela Cloud | `docs/security_analysis.md` |
| Contrat de résultats exposé à RadioHumaine | `docs/Simulations_API.md` |

---

## Rôle du projet

| Rôle | Description | Fichiers activés |
|---|---|---|
| ☑ **Producteur** | Produit des résultats/figures/métriques que le manuscrit `RadioHumaine` cite comme preuve Strate 1 | `docs/Simulations_API.md`, `docs/Simulations_API_CHANGELOG.md` |
| ☐ Consommateur | — | — |
| ☐ Autonome | — | — |

### Règles Producteur

- Maintenir `docs/Simulations_API.md` : seul fichier décrivant ce qui est
  **stable et citable** dans le manuscrit (définitions de métriques, figures,
  seuils de significativité, tables de résultats) — jamais l'implémentation.
- Toute modification d'un résultat déjà cité (nouvelle méthode de calcul,
  correction d'un bug affectant un chiffre déjà publié dans le livre, seuil
  révisé) → bumper `contract_version` + ajouter une entrée
  `[PENDING: RadioHumaine]` dans `docs/Simulations_API_CHANGELOG.md` dans le
  **même commit**.
- Ne jamais présenter un résultat comme stable avant qu'il ait passé son
  propre plan de test (`docs/test_plan.md`) — un chiffre sans test
  statistique documenté n'est pas un résultat, conformément à la
  méthodologie du manuscrit (falsifiabilité, cf. `RadioHumaine/CLAUDE.md`).
- **Règle de non-trivialité** : une simulation ou un préenregistrement ne
  sont lancés que pour répondre à une question ouverte dont l'issue n'est pas
  immédiatement démontrable à la main (algèbre linéaire, bornes, cas limites).
  Une vérification numérique d'un fait déjà prouvé est un test unitaire, pas
  une expérience.
- **Séparation Contrôle vs Critère** :
  - *Contrôle* (issue connue d'avance, ex. témoins positifs/négatifs, hermiticité) :
    vérifie l'instrument (étape TU). En cas d'échec, on répare. **Ne compte jamais comme un succès scientifique.**
  - *Critère* (issue inconnue, comparateur à information et budget égaux) :
    répond à la question ouverte (étape TI / validation). Un critère qu'un témoin négatif satisfait sans le mécanisme visé est retiré ou redéfini avant toute série.

---

## Contraintes absolues du projet

- **Deux régimes distincts (Exploration vs Validation)** :
  1. *Régime exploratoire* : caractériser analytiquement le système (bornes, symétries, cas limites) et tester des hypothèses sur des **graines jetables**, sans seuil figé.
  2. *Régime de validation (préenregistrement)* : tout seuil de significativité (p-value, taille d'échantillon, tolérance de comparaison GLUE) est fixé *avant* de lancer les runs définitifs sur de nouvelles graines réservées, jamais ajusté après coup.
- **Comparateur à armes égales** : tout modèle comparateur (classique ou baseline) doit disposer des mêmes indices, de la même mémoire (signes/phases compris) et du même budget de paramètres réels et de réglage que le modèle évalué.
- **Reproductibilité** : seeds fixées et journalisées pour tout run cité
  dans `Simulations_API.md` ; versions de dépendances figées (fichier de
  lock, pas de `pip install` sans version dans un run cité).
- **Précision numérique** : BF16 pour le forward des couches complexes
  (FP16 classique proscrit — risque d'overflow documenté sur le produit
  hermitien QK†). Toute décomposition spectrale (`torch.linalg.eigh`) doit
  être castée en FP32 localement avant l'appel, jamais exécutée en BF16 —
  perte de résolution du gap spectral sinon. Quantification INT8/INT4
  proscrite tant que la phase complexe est physiquement signifiante.
- **Séparation stricte des strates de test** : ne jamais confondre un test
  de portage de poids (partie imaginaire ≈ 0 doit reproduire BERT classique)
  et un test d'effet de l'architecture hermitienne — un même run ne peut pas
  répondre aux deux questions à la fois (cf. `docs/test_plan.md`).
- **Portée factuelle** : décrire la portée d'un résultat en trois lignes neutres
  (montré, conditions, non testé), sans formule réductrice ni répétition de réserves déjà actées.
- La clé API Quandela Cloud ne doit **jamais** être commitée — variable
  d'environnement uniquement (`.env` ignoré par git, voir `.gitignore`).

---

## Protocole face à un résultat négatif ou un blocage

Lorsqu'un test, une simulation ou un prototype échoue (ou n'atteint pas les critères attendus) :

1. **Ne pas passer à l'étape suivante.** Il est interdit de proposer d'avancer vers un autre module, un autre critère ou une autre hypothèse tant que la cause de l'échec n'est pas isolée.
2. **Distinguer la théorie de l'instrument.** Avant de conclure qu'une piste est fausse, toujours séparer :
   - **Défaut du « joujou » (instrument / codage / approximation de test)** : biais de représentation, compression forcée, diagonalisation globale, hyperparamètre arbitraire.
   - **Défaut de la règle / de l'hypothèse elle-même** : impossibilité mathématique ou contradiction avec les données.
3. **Diagnostic analytique avant tout nouveau code.** Poser à la main la condition minimale nécessaire pour que le phénomène puisse apparaître (ou la preuve que le mécanisme ne peut pas la satisfaire) avant d'écrire ou de lancer un nouveau script.
4. **Corriger le mécanisme d'apprentissage, pas le codage.** Ne jamais bricoler un codage ad hoc ni fixer des paramètres à la main pour forcer un effet : identifier ce qui doit être *appris automatiquement* à partir de l'expérience.
5. **Clôture propre d'une piste.** Une piste n'est abandonnée ou reportée que si l'un des deux cas est établi par écrit :
   - Démonstration qu'elle est sur une fausse piste (contre-exemple ou borne analytique).
   - Justification explicite que le gain potentiel est marginal et documenté.

---

## Contrainte d'apprentissage en continu

Toute règle présentée comme un modèle d'apprentissage (et non comme un simple script de validation ponctuelle) doit respecter :
- **Aucune connaissance globale** : pas d'accès à l'ensemble du spectre (valeurs propres triées) ni à l'ensemble des valeurs possibles du monde.
- **Expliciter les approximations** : si une opération globale (ex. diagonalisation exacte, table complète de fréquences) est utilisée dans un script de test, la signaler explicitement comme *approximation numérique provisoire* et non comme partie intégrante du modèle.

---

## Règles de commit

- Format **Conventional Commits** obligatoire : `type(scope): description`
- Types valides : `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `build`,
  `style`, `perf`, `experiment`, `spike`, `release`
  - `experiment` : ajout/modification d'un run d'entraînement ou d'évaluation
    dont le résultat est destiné à `Simulations_API.md` — le commit doit
    référencer la config et le seed utilisés.
- Scopes valides pour ce projet : `hermitian` (couches complexes, attention),
  `hopfield` (équivalence 1-pas), `weights` (projecteur HuggingFace), `glue`
  (harnais d'évaluation), `perceval` (pont photonique), `qpu` (accès matériel
  Quandela Cloud), `superposition` (Monte-Carlo Leggett-Garg, cf.
  `docs/DevPlan.md`), `triade` (triade de résonateurs bicausaux, Helmholtz,
  cf. `docs/DevPlan.md`), `docs`.
- Ne **jamais** ajouter de trailer `Co-Authored-By` ni aucune mention d'un
  modèle ou service d'IA.
- **1 commit = 1 responsabilité** : si un diff touche > 1 scope logique,
  splitter avant de committer.
- Après chaque tâche complète, mettre à jour `docs/TODO.md` et
  `docs/DevPlan.md`.

---

## Stratégie de branches

| Branche | Rôle |
|---|---|
| `main` | Résultats validés — protégée, merge uniquement via revue |
| `dev/[feature]` | Développement de feature, durée max 2 semaines |
| `hotfix/[desc]` | Correction urgente d'un résultat déjà cité dans le livre |
| `explore/[scope]-[slug]` | Spike technique ou exploration sur graines jetables, jamais mergé directement |

**Règle** : ne jamais développer directement sur `main`. Les branches
`explore/` sont supprimées après squash.

---

## Procédure de release

Lors d'un commit `release: vX.Y.Z` :

1. Vérifier que tous les runs cités dans cette version sont reproductibles
   (config + seed + résultat archivés).
2. Mettre à jour `RELEASES.md` avec le changelog de la version.
3. Archiver les items résolus dans `docs/TODO.md` (déplacer vers "Historique").
4. Créer un tag Git : `git tag vX.Y.Z`.
5. Pousser le tag : `git push origin vX.Y.Z`.
6. Si des résultats cités changent, bumper `Simulations_API.md` +
   `Simulations_API_CHANGELOG.md` dans le même commit (cf. règles Producteur).

---

## Cycle de développement obligatoire

0. **Analyse préalable & exploration** — vérifier bornes analytiques, cas limites,
   symétries et petits cas à la main ; effectuer si besoin un essai sur graines jetables
   (sans seuil figé) pour s'assurer que la question est réellement ouverte et non triviale.
1. **Planification** — Q&R initiale, réponses aux questions non précisées
   dans `docs/SW_Design.md`
2. **Revue des objectifs** — séparer explicitement les **contrôles** (TU) des
   **critères de succès** (TI) avant de coder, et fixer les seuils de falsifiabilité
   pour la validation préenregistrée.
3. **Codage**
4. **Tests unitaires & contrôles** — maths déterministes (hermiticité, unitarité, cas
   N=2/N=3 vérifiés à la main, témoins positifs/négatifs), ~50 % de couverture du code essentiel
5. **Boucle debug TU** + mise à jour `docs/`
6. **Tests d'intégration & validation** — comparaison empirique à armes égales (GLUE, Perceval, séries préenregistrées)
7. **Boucle debug TI** + mise à jour `docs/`
8. **Revue des résultats** + décision de citation dans `Simulations_API.md`

Les features doivent être implémentées **dans une seule session de contexte**
autant que possible.

---

## Workflow spike technique — API et librairies externes uniquement

### Règle de déclenchement

Ce workflow (durée max 2h, question binaire) est **strictement réservé aux vérifications techniques** :
- Une librairie externe non encore utilisée dans le projet (`perceval-quandela`,
  `transformers` au-delà de ce qui est déjà validé)
- Un comportement numérique non documenté dans `docs/` (stabilité d'un
  algorithme de diagonalisation en précision réduite, comportement d'un
  simulateur Perceval sur un circuit > 12 modes)
- Une interaction avec un service tiers non encore validée (Quandela Cloud :
  authentification, quota, latence, coût réel)

*Note : ne jamais utiliser ce template binaire pour trancher une hypothèse théorique ou mathématique.*

**Durée max : 2h.** Au-delà → non concluant, décomposer ou escalader.

### Template spike

```
# Spike — [scope] : [question de faisabilité]

Branche : explore/[scope]-[slug]
Commit final : spike([scope]): [résultat en une ligne]  puis squash avant merge

## Question
<!-- Une seule question technique, précise et binaire -->

## Contraintes identifiées a priori

## Protocole de test minimal
- [ ] Vérification 1 :
- [ ] Vérification 2 :
- [ ] Vérification 3 (si nécessaire) :

## Résultat
- Réponse : OUI / NON / PARTIEL
- Contrainte découverte :
- Impact sur le design :
- Condition de succès pour le feat :

## Décision
- [ ] Le feat peut démarrer tel que spécifié
- [ ] Le feat nécessite une adaptation (décrire)
- [ ] Bloquer — contrainte insurmontable dans le scope actuel
```

### Cadre exploratoire

**Ne jamais explorer sur `main` ou une branche de feature.**

```
Étape 1 — Formuler l'hypothèse AVANT tout code
  "Je pense que [X] se comporte [ainsi] parce que [raison]"
  "L'hypothèse est fausse si [observation concrète]"

Étape 2 — Ouvrir une branche explore/[scope]-[slug]

Étape 3 — Définir la preuve minimale
  La plus petite vérification possible — pas d'implémentation complète.

Étape 4 — Exécuter : UN seul changement à la fois
  | Tentative | Changement unique | Observation | Hypothèse ? |
  Règle : ≥ 3 tentatives sans convergence → STOP. Reformuler ou consulter
  la documentation primaire (papier source, doc officielle de la librairie).

Étape 5 — Commit de conclusion (obligatoire avant de quitter la branche)
  explore([scope]): [conclusion en une ligne]
  Hypothèse : / Résultat : CONFIRMÉ / INFIRMÉ / PARTIEL / Cause réelle : / Impact :

Étape 6 — Retour sur la branche de travail
  Squash → spike([scope]): [résultat], branche explore/ supprimée après merge.
```

**Interdit :** commits `test: hypothesis-X` dans `main`, mélanger hypothèse
et correction, code debug sans retrait planifié.

---

## TODOs de sécurité ouverts

| Réf | Description | Fichier |
|-----|-------------|---------|
| S1 | Définir le mécanisme de stockage de la clé API Quandela Cloud (variable d'env vs gestionnaire de secrets) avant la Phase 5 | `docs/security_analysis.md` |

---

## Problèmes ouverts

| Réf | Description | Fichier/Scope |
|-----|-------------|--------------|
| P1 | **Résolu (2026-09-13)** : rattaché à ce projet comme sous-track de recherche, scope de commit `superposition`. Protocole complet (nN, nS, Q, seuils de significativité) fixé avec Bertrand. | `docs/DevPlan.md`, section « Recherche — Superposition quantique » |
