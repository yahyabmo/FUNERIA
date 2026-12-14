# Brique 5 : des os cohérents en 3D (plan)

## Le but

Chaque os doit sortir comme **un seul objet 3D**. En défilant les coupes, il garde la même couleur et une forme qui évolue doucement, sans clignoter, sans changer d'identité, sans déborder sur ses voisins. Le nombre d'os retrouvés (IoU 3D ≥ 0,5) ne suffit pas à le dire.

## Où on en est (pipeline v7, R1 + R2, 134 gros os du GT plein)

| Mesure | Valeur |
|---|---|
| Os retrouvés (IoU 3D ≥ 0,5) | 75 |
| … qui gardent le même objet sur toute leur hauteur | 49 |
| … et dont l'objet ne déborde pas sur un voisin : **os 3D propres** | **41** |
| Changements d'objet le long de Z (tous les gros os) | 124, sur 54 os |
| Forme d'un os entre deux coupes voisines (Dice), pipeline / GT plein | 0,881 / 0,869 |

- **La forme est bonne et lisse** : aussi régulière que celle du GT.
- **L'identité ne l'est pas.** Les changements tombent surtout sur les coupes clés : 57 sur 124 aux positions 4 et 5 du cycle de 8.
- **Causes des 124 changements** :
  - deux objets côte à côte sur le même os : 39 ;
  - trou, c'est-à-dire os non couvert sur quelques coupes : 28 ;
  - relais simple : 26 ;
  - relais vers un objet mélangé : 16 ;
  - va-et-vient : 15.
- **La séparation 3D n'y est pour rien** (125 changements sans elle). Le raccord par relais ne retire que 23 changements.
- **Même un recollage parfait** (oracle) laisserait 67 changements sur 33 os. Le reste vient des objets mélangés et des os non couverts.

**Cause de fond.** Le pipeline relance SAM2 à neuf à chaque coupe clé : une session par coupe clé, propagée sur ± 8 coupes (`refine.propagate_candidates`). Il recolle ensuite les copies après coup. L'identité d'un os n'existe donc qu'à travers la fusion.

## Ce que dit la littérature

- **SAM2 sur des volumes.** MedSAM2 traite un volume comme une vidéo : il propage depuis une coupe annotée dans les deux sens, avec la mémoire de SAM2. C'est un suivi continu, pas des relances indépendantes.
- **Défaut connu de la mémoire.** Elle accumule les erreurs et dérive loin du prompt (SAM2Long, SLM-SAM 2). Un suivi long doit être corrigé régulièrement, ce que nos coupes clés peuvent faire.
- **Recoller des instances 2D en 3D.** C'est la méthode « stitching » de Cellpose. Elle est connue pour être fragile : sensible au seuil, et elle sur-segmente le long de l'axe d'empilement. CellStitch la remplace par un appariement optimal entre coupes voisines, puis utilise les deux autres axes pour lever les ambiguïtés. Notre raccord appartient à cette famille : utile en complément, pas comme solution.
- **Séparer des objets qui se touchent en 3D.** La pratique standard en bio-imagerie (PlantSeg) prédit d'abord les **frontières** entre objets avec un U-Net 3D, puis regroupe les régions sur un graphe (GASP, multicut). Une ligne de partage des eaux sur la seule carte de distance coupe aux « cous » les plus fins, qui ne sont pas toujours les vraies limites entre os.
- **Mesures standard.**
  - En suivi d'objets : changements d'identité (IDSW) et IDF1.
  - En segmentation 3D d'instances (connectomique) : variation d'information découpée en VOI *split*, qui mesure la sur-segmentation (os coupés, changements d'identité), et VOI *merge*, qui mesure la sous-segmentation (os mélangés).

## Le plan

### Étape 0 : le tableau de bord 3D (référence)

Un module de mesure unique (`coherence3d.py`), appliqué à chaque variante sur R1 + R2 :

1. **Os 3D propres** (mesure principale) : un gros os du GT est propre si un objet le retrouve (IoU 3D ≥ 0,5), si cet objet le couvre seul sur toute sa hauteur (aucun changement d'objet) et si l'objet ne couvre pas 20 % ou plus d'un autre os.
2. **Changements d'identité** par os, et leur position dans le cycle des coupes clés.
3. **VOI split / VOI merge** : mesures standard sans seuil, pour sortir des comptes à 0,5 et comparer à la littérature.
4. **Os retrouvés**, pour la continuité avec les résultats précédents.
5. **Vidéo napari** à trois panneaux, GT plein | v7 | variante, avec les mêmes couleurs pour un même os.

**Plafonds** mesurés avec la vérité terrain, pour savoir où sont les gains possibles en os propres : identité parfaite, séparation parfaite, les deux.

### Étape 1 : le suivi continu avec SAM2

Le changement central. On remplace les sessions indépendantes par une session de suivi :

- **Montée en Z.** À chaque coupe clé, les instances du U-Net sont **associées** aux os déjà suivis, par appariement optimal sur l'IoU entre la prédiction de SAM2 et l'instance.
  - Une instance associée corrige l'os suivi sous **le même identifiant**, avec `add_new_mask`, uniquement s'il a dérivé. Sinon, on laisse la mémoire faire, ce qui supprime aussi l'à-coup visible à chaque coupe clé.
  - Une instance qui n'est associée à rien **démarre un nouvel os**. SAM2 accepte l'ajout d'objets en cours de suivi (vérifié dans la version installée).
  - Un os qui n'est plus vu sur deux coupes clés de suite s'arrête.
- **Descente.** Chaque os est prolongé sous la coupe où il est né, en propagation inverse.
- **Après le suivi.** La séparation 3D reste en place pour les objets qui englobent plusieurs os.
- **Garde-fou.** Une option à part (`--suivi`), sans toucher la v7. On ne l'adopte que si les os propres montent sans perte d'os retrouvés.

### Étape 2 : séparer les os collés avec des frontières 3D

Le plus gros gisement restant : 69 os contre 88 avec une séparation parfaite, et les 67 changements qu'aucun recollage ne corrige.

- On ajoute au U-Net une sortie **frontière entre deux os**, apprise sur le GT plein : les voxels où deux os différents se touchent.
- Cette frontière remplace la carte de cœur dans la séparation 3D et dans les décisions de fusion. Les morceaux sont regroupés sur un graphe d'adjacence, dans l'esprit de PlantSeg : on coupe là où la frontière est forte, on regroupe là où elle est absente.

### Étape 3 : consolidations, selon les mesures

- **Le raccord par relais** comme filet de sécurité final, gardé seulement s'il fait encore gagner des os propres après les étapes 1 et 2.
- **Les autres axes** : passer aussi le pipeline selon Y et X, et ne garder que ce qui est cohérent sur les trois axes (idée de CellStitch). Coûteux (SAM2 trois fois), à tenter seulement si l'identité reste le défaut principal.
- **Les poids MedSAM2 à la place de SAM2.1.** Un test rapide, sans apprentissage. Le téléchargement des poids est à demander.

### Étape 4 : figer et rendre

1. Figer le pipeline retenu et mesurer R3 une seule fois.
2. Mettre à jour le document pour l'équipe et l'encadrant (`docs/avancement/`) : ajouter la brique 5, avec les os 3D propres comme mesure principale, le tableau de bord 3D et les plafonds.
3. Faire une vidéo napari de la différence entre le **pipeline de l'équipe** (version de départ) et la **version finale**, en deux colonnes seulement : équipe | finale, sur les mêmes coupes.
4. Faire la vidéo de l'urne entière avec la version finale (R3 masquée tant que le chiffre final n'est pas publié).

## Règles

- La v7 reste la référence intacte. Chaque étape est une option mesurée sur R1 + R2.
- On ne retient une étape que si les **os 3D propres** augmentent **sans perte d'os retrouvés**. Sinon, les chiffres sont présentés et la décision est prise ensemble.
- Chaque étape est vérifiée en vidéo napari, pas seulement en chiffres. Deux graines pour tout ce qui réentraîne un modèle.

## Sources

- MedSAM2 : https://arxiv.org/abs/2504.03600
- Medical SAM 2 : https://arxiv.org/html/2408.00874v2
- SLM-SAM 2, mémoire courte et longue : https://arxiv.org/html/2505.01854v2
- SAM2Long, dérive de la mémoire : https://arxiv.org/abs/2410.16268
- CellStitch : https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-023-05608-2
- Sur-segmentation le long de l'axe d'empilement : https://arxiv.org/html/2502.01890v4
- PlantSeg : https://elifesciences.org/articles/57613
- Mesures de connectomique (VOI, Rand) : https://arxiv.org/pdf/1611.06973
- Mesures d'identité en suivi (IDF1, HOTA) : https://link.springer.com/article/10.1007/s11263-020-01375-2
- nnInteractive (3D natif, boîtes 2D seulement, licence non commerciale) : https://arxiv.org/abs/2503.08373

## Pour aller plus loin : brique 6 (non lancée)

À reprendre si l'on veut avancer au-delà du pipeline final de la brique 5 (v8 + raccord) :

- **Vérification sur les autres axes (Y et X).** Passer aussi le pipeline en prenant Y puis X
  comme axe de défilement, et ne garder que ce qui est cohérent sur les trois axes (idée de
  CellStitch). Vise les changements d'identité restants (102 sur R1 + R2). Coût : SAM2 trois fois.
- **Les poids MedSAM2 à la place de SAM2.1.** Test sans apprentissage ; poids à télécharger
  (bowang-lab/MedSAM2, environ 150 Mo), appris sur du scanner et de l'IRM médicaux.
