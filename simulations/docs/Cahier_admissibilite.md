# Cahier d'admissibilité cognitive (version 1)

> **Revue du 2026-12-29** (`Revue_protocoles_2026-12-29.md`) : témoin C à préciser ; les identités sont des contrôles.

Rédigé le 2026-12-28. **Statut : validé par Bertrand le 2026-12-28 (liste E1-E4 et seuils ; J suivi, non bloquant ; témoin C).
Aucun code, aucune donnée.**

## 1. Règle

Un système n'est candidat comme modèle de la cognition que s'il reproduit **toute** la liste du §3 avec **une même
mémoire, les mêmes paramètres et la même règle de lecture**. D'un effet à l'autre, seuls changent l'indice et les
questions posées.

- Condition nécessaire, pas suffisante.
- Un système non admissible garde ses résultats mathématiques ; ils ne sont pas cités comme des résultats sur la
  cognition. Cela vaut pour les succès comme pour les échecs (dont K_ana v2 : C1, C3 non atteints).
- La liste est fermée. Un ajout se fait par une révision datée, avant toute série qui s'en servirait.

## 2. Protocole commun

- **Monde synthétique** : des individus décrits par des attributs, dont les fréquences conjointes sont connues. Elles
  obéissent à Kolmogorov : tout écart vient du système, pas du monde.
- La mémoire apprend sur des observations tirées de ce monde. **La géométrie des questions vient de la mémoire
  apprise** ; aucun angle ni sous-espace n'est réglé à la main.
- Paramètres choisis sur des items de calibrage, évaluation sur des items et des graines jamais utilisés.
- 30 graines ; un critère est acquis s'il est tenu sur au moins 22.

## 3. Liste fermée (bloquante)

| Code | Effet | Ce que le système doit montrer | Critère proposé | Source |
|---|---|---|---|---|
| E1 | Erreur de conjonction (Linda, scénarios de risque) | « F et B » jugé plus probable que B quand l'indice évoque F et pas B ; pas sur les items témoins | signe correct sur ≥ 80 % des items cibles **et** ≥ 80 % des témoins | Tversky & Kahneman 1983, *Psychol. Rev.* 90 |
| E2 | Effet d'ordre et égalité QQ | l'ordre de deux questions change les réponses, avec q = [p(AoBn)+p(AnBo)] − [p(BoAn)+p(BnAo)] = 0 | écart de marginale ≥ 0,05 sur les paires cibles ; \|q\| ≤ 0,02 | Wang et al. 2014, *PNAS* 111 |
| E3 | Non-réciprocité | P(B\|A) ≠ P(A\|B) | écart médian ≥ 0,05 | Boyer-Kassem et al. 2016, *Math. Soc. Sci.* 80 |
| E4 | Raisonnement correct quand le format s'y prête | l'erreur E1 diminue quand la question est posée en fréquences | taux d'erreur réduit d'au moins moitié, sans changer de paramètres | Hertwig & Gigerenzer 1999, *J. Behav. Decis. Mak.* 12 |

Les seuils chiffrés sont des choix de ce cahier, pas des valeurs tirées de la littérature.

## 4. Critère en attente : J, conjonction sans effet d'ordre

Pour des questions lues par projections successives, quel que soit le rang :

P(F oui puis B oui) ≤ P_{F d'abord}(B oui).

Si l'ordre ne change pas la marginale de B, la conjonction ne peut donc pas la dépasser : **une lecture purement
projective ne peut pas produire E1 sans effet d'ordre sur la même paire**. Boyer-Kassem et al. (2016, *Theory and
Decision*) rapportent des erreurs de conjonction que ce compte projectif n'explique pas, à partir de ce test et de deux
autres. Résultat d'une seule équipe, lu ici en résumé automatique du texte : **à vérifier sur le texte intégral**.
J n'est pas bloquant tant que ce n'est pas fait ; il est toujours mesuré et rapporté.

## 5. Surveillés, non bloquants

| Effet | Pourquoi hors liste |
|---|---|
| Effet de disjonction (Tversky & Shafir 1992) | réplication instable (échec de Kühberger et al. 2001) |
| Verbal overshadowing (Schooler) | répliqué (Alogna et al. 2014), mais porte sur la reconnaissance en mémoire ; demande un protocole propre |
| Indécision oscillante (§2 du manuscrit) | pas de cible quantitative ni de source identifiée à ce jour |
| Surextension des concepts (Hampton 1988), sous-additivité | à instruire |

## 6. Formes de lecture à comparer

| Forme | Lecture d'une question | Attendu |
|---|---|---|
| L1 | sauts actuels, rang 1 (\|ξ⟩⟨ξ\| ou \|x_t⟩⟨x̃_t\|·W) | **échoue E3** : P(B\|A) = P(A\|B) par construction |
| L2 | projecteur Π_F sur un sous-espace de rang r appris sur les observations « F », puis état renormalisé | E1, E2, E3 possibles ; E4 ouvert |
| L3 | L2 avec bruit de lecture | idem ; q ≠ 0 possible, à surveiller |
| C (témoin classique) | fréquences apprises plus bruit de lecture (Costello & Watts 2017) | si C passe toute la liste, la passer ne distingue rien |

- Sous L2, q = 0 est une identité mathématique : E2 vérifie alors que la lecture est bien projective, et seul l'écart
  de marginale est informatif.
- Des états aléatoires en grande dimension donnent des sous-espaces presque orthogonaux, donc commutants : les états
  doivent porter les attributs partagés (composition), sinon aucun effet n'apparaîtra.

> **Note du 2026-12-29 (correction de la ligne L1).** « P(B|A) = P(A|B) par construction » vaut pour la forme
> |ξ⟩⟨ξ| seulement. Pour |x_t⟩⟨x̃_t|·W, P(B|A) est la probabilité apprise p_AB, qui n'est pas réciproque. Les critères
> du §3 sont inchangés.

## 7. Point dur : E4

Il faut un mécanisme qui rende le raisonnement correct sans interrupteur réglé effet par effet. Candidat à formuler
avant tout code : le format en fréquences présente l'indice comme un mélange de cas plutôt que comme un état unique.
À lui seul cela ne suffit pas : des projections non commutantes sur un mélange peuvent encore violer la conjonction.
C'est ici que les deux régimes du manuscrit (et K_ana) doivent produire une prédiction, ou non.

## 8. Ordre de travail

1. Vérifier les sources du §3 et du §4 sur les textes intégraux.
2. Rédiger le mode opératoire : monde synthétique, composition des états.
3. Comparer L1, L2 et C sur **E1 à E3 d'abord**. E4 vient ensuite (pistes : indice en mélange ou état pur, régime
   analytique ou intuitif). L'admissibilité exige toujours les quatre.

Le protocole du graphe (`Protocole_graphe_heteroassociatif.md`) est un test de composant, mené en parallèle et sans
prétention cognitive.

## 9. Étape 0 en grande dimension : close (2026-12-29)

Duel transport unitaire contre diffusif à lecture unique, clos sans préenregistrement (commit `c72a3a4`,
`Revue_protocoles_2026-12-29.md` §5, `results/explo_grande_dim_etape0.{json,png}`). La fiche « instant de lecture non
maîtrisé » est **reportée**. La priorité passe à la règle d'apprentissage (§10).
