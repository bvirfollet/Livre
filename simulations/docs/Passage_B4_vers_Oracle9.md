# Passage de la lignée B4 à l'oracle 9 (2026-11-11)

Note de clôture de l'arc « diagonale de W / fréquences propres » (branche `dev/triade-bicausale`, consignes §9 à §31) et
de ce qui en est repris par la nouvelle base `contributions/claude/L'oracle 9 — nouvelle base expérimentale.md`
(branche `dev/oracle-9`). Strate 1 = résultat de simulation du projet, non cité dans `Simulations_API.md`.

## 1. Acquis conservés (portée exacte)

- **Tempérament donné d'emblée** : V2 bat V0L 27/30 (confirmation, r=2), 21/30 en témoin ; bat V0La 23/30. Une condition (r=2,
  4 vitesses, taux ×1).
- **Rotation sur soi contre échange** (V2-2 contre V0Ls) : 23/30 à r=2 ; **19/30 à r=1** (seuil 22 non atteint). Établi à r=2 seulement.
- **Boucle lente du 9 (Ω ajusté par cohérence)** : « tous ≈ TΩ » sur 15 vies (C2 8/15, C3 10/15 ; seuil 13). Lecture exacte : *pas de
  gain mesurable dans ce montage* (r=2, 5 pas par tâche, plancher de saturation non exclu : TΩ à 9-13 époques, minimum 3), et non
  « le 9 n'apporte rien ». Déplacement de ω suffisant (médiane 0,39-0,82), donc l'égalité est conclusive pour ce montage.
- **Porteuse continue dans le bruit** (descriptif, 3 graines) : avec phases indépendantes par motif, V2 devant V0L à τ = 8
  de +0,15 à +0,26 (σ de 0,3 à 0,5) ; avec phases en quadrature 2πk/4, V0L devant V2 de 0,05 à 0,11. Le stimulus fixait le
  résultat : un stimulus qui épouse la structure d'un des deux dispositifs le favorise. **Non conforme au calibrage** (aucune
  valeur de σ dans [0,85 ; 0,95] de moyenne à τ = 8 ; σ = 0,3 donne 0,655, la plage utile est plus bas encore). Série non lancée.

## 2. Ce qui a mal tourné, à ne pas refaire

1. **Plafond non vu avant la série** (écoute tronquée à impulsions) : à τ = 0,5, exactitude 1,00 pour toutes les variantes ; la
   cadence des impulsions donne la classe. Un essai sur 2 graines avant la série l'a révélé. *Règle : essai à 1-2 graines et
   courbe complète avant tout lancement ; chercher plafond et plancher.*
2. **Sens d'une condition de calibrage mal lu** (extension de σ vers le haut alors que la moyenne était déjà sous la cible).
   *Règle : écrire la direction attendue avant de choisir la grille ; recouper avec les chiffres.*
3. **Stimulus qui favorise un dispositif** (quadrature). *Règle : tirer indépendamment tout ce que le test ne doit pas porter.*
4. **Témoin non apparié** (C2 entraîné sur stimuli propres, transfert dissonant). *Règle : le témoin partage la distribution
   d'entraînement.*
5. **Résidu de comptage dans un contrôle « mélangé »** (0,65-0,78 d'exactitude) qui aurait invalidé tout résultat à tort. *Règle :
   un contrôle d'information se construit sans information de classe, pas à cadence moyenne conservée.*
6. **Critère qui n'attrape pas l'hypothèse** (aire globale) : un avantage global passe sans « sentir avant de voir ».

## 3. Méthode reprise (à garder telle quelle)

- Nombres aléatoires communs (CRN) et graines appariées entre conditions ; blocs de graines réservées au calibrage (jamais réutilisées).
- Test des signes unilatéral, 22/30 (p≈0,008), préenregistré avant toute donnée ; égalités exclues et rapportées ; censures rapportées.
- Calibrer sur une mesure neutre (jamais sur l'écart entre variantes) ; rapporter l'écart dès le calibrage.
- Bruit en densité spectrale (σ·A·N(0,1)/√DT, indépendant par pas et par canal), reproductible quel que soit DT.
- Limite temps-fréquence : séparer deux fréquences de raison q demande ~1/(q−1) cycles ; toute « avance » doit être jugée dans la
  zone de montée de la courbe, pas là où tout est au hasard. Pertinent pour D10 (timbre des vallées, note grave 0,89 contre 0,99 :
  durée d'écoute de l'ordre de plusieurs périodes).
- Critère de Lakatos : chaque révision énonce une prédiction nouvelle.
- Ne rien changer au protocole après avoir vu un résultat sans l'avenant qui le déclare.

## 4. Code et données réutilisables

| Objet | Où |
| --- | --- |
| Banc d'apprentissage B4-eff, Gram, variantes | `scripts/exp_B4_efficacite.py` |
| Boucle lente (vie, PLV, garde-fous) | `scripts/exp_B4_boucle_lente.py` |
| Porteuse dans le bruit, aire en log τ, calibrage, analyse | `scripts/exp_B4_porteuse.py` |
| Écoute tronquée (cumul de P_k, classifieur réappris) | `scripts/exp_B4_ecoute_tronquee.py` |
| Résultats | `docs/results/B4_*.json`, `B4_boucle_lente_serie_*`, `porteuse_calibrage_*`, `ecoute_tronquee_essai_*` |

Non archivés, décision à prendre : `scripts/garde_fou_B4_oracle.py` (dépend de modules d'une autre branche) et `scripts/ctrl_flux_loss_diag*.py`.

## 5. Ouvert, reporté (non repris par l'oracle 9)

Polyrythmie §12.3 ; tâche indépendante §8 ; test A (non-régression ABCD) ; recherche automatique de σ par dichotomie (§31.3) ;
§26 (taon, oubli du 9, faisceau) : repris sous une autre forme par l'oracle 9 (D7, désapprentissage, deux individus).
