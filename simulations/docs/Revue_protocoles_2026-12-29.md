# Revue corrective des protocoles (2026-12-29)

Protocoles de la branche `dev/kana-optimal`, relus avec les règles de `CLAUDE.md` : non-trivialité, contrôle distinct du
critère, comparateur à information et budget égaux, régimes exploration et validation, portée en trois lignes. Les
critères préenregistrés ne sont pas réécrits : la revue dit ce que les résultats établissent.

## 1. Synthèse

| Protocole | État | Verdict de la revue |
|---|---|---|
| K_ana v1 | remplacé, sans données | C1 inatteignable, C2 à information inégale : clos |
| K_ana v2 | exécuté | C1 dérivable ; C3 contre une ablation ; C4 et veto vides |
| Graphe hétéro-associatif | exécuté | H1 et H2 sont des contrôles ; S a une forme close |
| Étude H₀ | exécuté | les deux volets étaient dérivables (théorème) |
| Voie A (brouillon) | suspendu | se réduit à une formule : exploration, pas préenregistrement |
| K_ana grande dimension (brouillon) | suspendu | étape 0 à faire ; comparateurs et seuil à refaire |
| Cahier d'admissibilité | validé | question ouverte ; témoin C à préciser ; identités à sortir des critères |

Aucune des trois séries exécutées (v2, graphe, H₀) ne portait sur une issue ouverte au sens des règles actuelles.

## 2. Par protocole

### K_ana v2
- **C1** : ρ_p = α·Π_p + β·I, gain borné par β = 0,011 pour un seuil de 0,05 (`Diagnostic_echec_H0.md`).
- **C3** : la marche classique ne reçoit ni les cohérences de l'indice ni les phases de H₀. C'est une ablation, donc un
  contrôle.
- **C4 et veto** : c* est le dernier point de la grille (c = 100), qui est aussi le comparateur de C1. L'écart de C4
  et celui du veto valent exactement 0 sur les 30 graines. Leurs « 30/30 » ne comptent pas.
- **Montré** : P(c) croît avec c ; aucun c ne dépasse la décision immédiate de 0,05.
- **Conditions** : détecteurs sur les huit motifs, H et K constants, σ = 0,3, δ = 0,6.
- **Non testé** : indice d'une autre forme que le détecteur, H ou K variables, dissipation avant mesure.

### Graphe hétéro-associatif
- **Forme close** : P_S(t) ∝ (Σ_s √(α_s·p_ts))². Le mélange classique T vaut Σ_s α_s·p_ts, et T = B quand α est la
  loi a posteriori (`tests/test_formes_closes.py`). L'écart entre S et T se calcule sans simulation d'architecture.
- **H1** : contrôle (annoncé « vérification »). Son « 30/30 » ne compte pas comme succès.
- **H2** : D est privé de l'ambiguïté que S conserve : ablation, donc contrôle.
- **Comparateur à armes égales** : T. Il était descriptif ; il fait mieux que S (0,080 contre 0,092).
- **Montré** : le graphe et ses probabilités se logent dans une matrice complexe 256 × 256.
- **Conditions** : états donnés, duaux (S ≤ N, tous les états connus à l'écriture), une passe.
- **Non testé** : états ou duaux appris, plusieurs pas avec interférences de signes opposés.

### Étude H₀
- Les volets F et E sont couverts par le théorème : ils relevaient d'un test unitaire
  (`tests/test_borne_immediate.py`).
- La marche classique : même remarque que pour C3.
- **Montré** : la borne, par démonstration. **Conditions** : ρ_p = α·Π_p + β·I, H et détecteurs constants.
  **Non testé** : les trois voies du §6 du diagnostic.

### Voie A (brouillon)
- **Forme close** : la SVD de U découple le système en p chaînes à trois sites (`tests/test_formes_closes.py`). La
  série du §5 évaluerait une formule : exploration sur graines jetables.
- **Critère 1** : presque acquis par blocage Zénon (témoin N2) : contrôle.
- **Critère 2** : marche privée des phases, plafonnée à 1/p : ablation, contrôle.
- **Critère 3** : seuil F/2 sans décision associée.
- **Comparateur à armes égales** : lecture en une passe G = U†U, P(i) ∝ |G_ij|² pour la cause j, mêmes phases, mêmes
  2pM réels. Sur indices exacts, M = 16, 500 tirages : 0,94 ; 0,85 ; 0,70 ; 0,52 pour p = 2, 4, 8, 16
  (≈ 1/(1 + (p − 1)/M)), à multiplier par environ F avec le bruit.
- **Question qui reste** : la dynamique à c optimal fait-elle mieux que cette lecture à forte charge ? Elle se
  calcule par la formule des chaînes avant toute décision de préenregistrer.

### K_ana grande dimension (brouillon)
- Le théorème ne s'applique pas : l'indice d'une classe vit surtout hors des détecteurs.
- « P > 0,5 » est attendu dès que H₀ couple F au reste ; seule l'ampleur est ouverte. Le seuil 0,55 n'est rattaché à
  aucune décision.
- La lecture immédiate sur F (0,5 exactement) et le témoin sans couplage sont des contrôles. La marche sans phases est
  une ablation.
- Comparateur à construire : une lecture classique de l'indice restreint à F après propagation, avec les mêmes
  complexes et le même budget.
- Étape 0 : borner à la main, ou mesurer sur petite dimension, ce qui fuit vers F.

### Cahier d'admissibilité
- E1 à E4 portent une question ouverte : la géométrie apprise des données donne-t-elle les bons signes avec les mêmes
  paramètres ?
- Contrôles, et non critères : échec de L1 sur E3, q = 0 sous L2, inégalité J. Dans E2, seul l'écart de marginale
  informe.
- Le témoin C doit recevoir les mêmes observations et un budget de paramètres réels et de réglage égal à celui de L2.
  À écrire par une révision datée avant toute série.

## 3. Avant tout nouveau protocole

Une fiche d'entrée : réponses cherchées à la main et essais jetables ; deux issues plausibles et la décision que chacune
change ; contrôles ; critères ; comparateur avec son budget ; portée attendue.

## 4. Corrections du 2026-12-29

- **Voie A (§2).** La lecture en une passe selon |G_ij|² n'est pas le comparateur le plus fort. Avec les duaux, la même
  mémoire retrouve l'indice (p ≤ M), et le maximum des modules réussit à coup sûr à σ = 0,3 (0,7 contre 0,3 au plus).
  La dynamique, à un clic, est plafonnée par F < 1 : contre ce témoin, l'issue est dérivable.
- **Grande dimension (§2).** « Lire sur F après propagation, avec les mêmes complexes » reproduit le modèle lui-même.
  Le comparateur retenu ne change que la propagation : e^(−H₀t) au lieu de e^(−iH₀t).
- **Cahier, §6.** L'identité de L1 sur E3 vaut pour |ξ⟩⟨ξ| seulement (note datée dans le cahier).
- **Brouillons** déplacés dans `docs/brouillons/` (non suivis).

## 5. Clôture du duel à lecture unique, grande dimension (2026-12-29)

Étape 0 exploratoire : calcul exact, 5 graines jetables, D = 128, 256, 1024, F = D/8, M = D/32, κ ∈ {0,05 ; 0,2 ; 1},
sans seuil. Script `scripts/explo_grande_dim_etape0.py` ; résultats `docs/results/explo_grande_dim_etape0.{json,png}`.
**Clos sans préenregistrement.**

- **Unitaire** : à D = 1024, plateau stable G ≈ 0,03 (0,028 à 0,035 selon κ), encore présent à 1000 τ (instants
  calculés hors grille : 30, 100, 300, 1000 τ).
- **Diffusif** : à D = 1024, il monte jusqu'à 80 % du pic unitaire (0,028 contre 0,035, κ = 0,2), puis retombe à 0.
- Rapport des maxima, κ choisi séparément : 2,1 ; 1,5 ; 1,26 pour D = 128, 256, 1024 (D et M varient ensemble).
  Les seuils provisoires (rapport 1,5) ne sont pas figés.
- Temps du maximum à D = 1024, κ = 0,2 : 7,5 τ (unitaire, sur le plateau), 3,2 τ (diffusif).
- Brassage unitaire à D = 1024, moyenne sur temps infini, κ = 0,05 / 0,2 / 1 : poids dans F 0,19 / 0,16 / 0,13
  (uniforme 0,125) ; retour sur l'indice 0,049 / 0,013 / 0,002.
- **Contrôle mal formulé** : « G_u/G_d → 1 quand t → 0 » échoue. La limite de G en 0+ est une fluctuation de moyenne
  nulle (le décodeur tranche sur le terme de premier ordre, différent pour les deux transports) ; son rapport n'est
  pas défini. Les autres contrôles passent.

**Portée.** Montré : à son meilleur instant, l'unitaire amène dans F plus d'information de paire. Conditions : ce
graphe, ces motifs, H₀ constant, une lecture unique, t et κ choisis sur les mêmes graines. Non testé : instant de
lecture non maîtrisé ou lecture continue, charge M/D variée à D fixé.

**Piste ouverte** : lecture à instant non maîtrisé (ou continue), qui porte sur la persistance plutôt que sur le pic.
Point à examiner par sa fiche d'entrée : si le décodeur connaît l'instant tiré, G est la moyenne des courbes
ci-dessus et l'issue se déduit ; la question est ouverte avec un instant inconnu du décodeur ou une lecture continue.

