# Avancement FUNERIA V2 — diagnostic et orientations

**Mise à jour : 10 octobre 2026. Statut : étude préalable, pas encore de pipeline SAM2 implémenté.**

> Document historique conservé pour expliquer les décisions de départ.
> Le pipeline SAM2 est désormais implémenté ; son état actuel et les tests
> CPU/GPU du 22 octobre sont décrits dans [le bilan de migration V2](docs/MIGRATION_V2.md).

Pour préparer la machine, voir les procédures actuelles de création de
[l'environnement Napari et de l'environnement de développement complet](docs/INSTALLATION.md#parcours-actuels--napari-et-développement-complet).

Objectif : repartir sur une base propre pour segmenter les **objets individuels
en 3D** dans une urne, mesurer SAM2 sans adaptation, puis évaluer l'intérêt de
LoRA et, éventuellement, de SANSA. Le détail de la V1 est conservé dans
[l'état des lieux](ETAT_DES_LIEUX_FUNERIA.md); ce document explique les décisions
à prendre pour la V2, leurs justifications et les expériences qui permettront
de les valider.

### Navigation

- [Données et annotations disponibles](#1-les-données-réellement-disponibles)
- [Méthodes V1 et code récupérable](#2-ce-que-faisait-la-v1-et-ce-qui-est-récupérable)
- [Diagnostic chiffré des mauvaises performances](#3-pourquoi-les-scores-sont-faibles--résultats-mesurés)
- [Chaîne TIFF → instances 3D avec SAM2](#4-comment-transformer-une-pile-tiff-en-instances-3d-avec-sam2)
- [Protocole avec une seule urne](#5-faire-une-expérience-crédible-avec-une-seule-urne)
- [LoRA](#6-lora-sur-sam2--ce-quil-faut-tester-et-pourquoi) et [SANSA](#7-sansa--intérêt-différence-avec-lora-et-limites)
- [Matériel et architecture](#8-contraintes-matérielles-et-architecture-pratique)
- [Métriques et analytics](#9-quelles-métriques-et-quelles-analytics-conserver-)
- [Feuille de route](#10-feuille-de-route-et-critères-de-passage)
- [Lectures argumentées](#11-lectures-prioritaires-et-questions-à-leur-poser)
- [Décisions restantes](#12-prochaines-décisions-à-confirmer)

## Synthèse des décisions proposées

1. **Conserver Hydra, le suivi MLflow et les bonnes briques TIFF**, mais remplacer
   le cœur d'inférence/entraînement par une intégration claire de SAM2 officiel.
2. **Préserver les identifiants des objets de bout en bout.** Tu as confirmé que
   chaque label du masque correspond à un objet individuel en 3D : les labels
   ne sont pas des classes de matériaux.
3. **Traiter la résolution et la découverte des objets avant le fine-tuning.**
   Changer de modèle ne récupère pas un objet supprimé par le prétraitement,
   et un objet non initialisé ne sera pas nécessairement découvert par un
   prédicteur de suivi.
4. Comparer séparément **automatique sans annotations au test** et
   **segmentation assistée par prompts**. Les deux peuvent utiliser des poids
   zéro-shot, mais n'ont pas le même coût d'annotation.
5. Commencer par **SAM2.1 image, en niveaux de gris répétés sur trois canaux**,
   puis tester le contexte 2.5D et la propagation inter-coupes. LoRA vient après
   une référence mesurée et un découpage de données fiable.
6. **SANSA n'est pas simplement un autre LoRA.** C'est un système few-shot à
   adaptateurs sémantiques sur SAM2 gelé. Son adéquation au suivi d'objets
   individuels d'une seule urne doit être démontrée, pas supposée.

### Travail effectivement réalisé pour cette mise à jour

- [x] Inventaire des données et lecture des en-têtes TIFF.
- [x] Comptage des labels sur **tout le masque original** et tout le masque réduit.
- [x] Confirmation par l'utilisateur de la signification des labels : instances 3D.
- [x] Recalcul des métriques binaires sur la segmentation V1 déjà enregistrée.
- [x] Diagnostic de couverture de la grille, des petits objets et du masque de ROI.
- [x] Lecture des sources officielles SAM2, LoRA et SANSA.
- [x] Propositions d'architecture, de protocole et de priorités ci-dessous.
- [ ] Validation visuelle de l'exhaustivité et de la qualité des annotations.
- [ ] Constitution des partitions d'apprentissage/validation/test.
- [ ] Implémentation et évaluation de SAM2.
- [ ] Apprentissage LoRA ou SANSA sur l'urne.

**Limites de l'étude :** aucun modèle n'a été réentraîné ni relancé en inférence.
Les calculs ont lu les fichiers existants, par mémoire mappée et tranche par
tranche. Les mauvaises performances ne peuvent pas être attribuées entièrement
à une cause sans les expériences d'ablation proposées. L'ensemble de données
actuel a servi à ce diagnostic exploratoire : il ne faut pas le présenter
ensuite comme un test externe resté entièrement inconnu.

---

## 1. Les données réellement disponibles

### 1.1 Un seul spécimen, plusieurs centaines d'objets

L'inventaire complet de [data/](../FUNERIA/data) ne révèle qu'un identifiant
d'urne, `SP141_US2187`.

| Fichier | Forme et type constatés | Rôle et conclusion |
|---|---|---|
| [SP141_US2187_dataset_initial.tif](../FUNERIA/data/SP141_US2187_dataset_initial.tif) | `(1707,1722,1816)`, `uint8` | Volume fourni à la résolution initiale; environ 4,97 Gio de pixels |
| [SP141_US2187_masks.tif](../FUNERIA/data/SP141_US2187_masks.tif) | Même forme, `uint16` | Fond 0, **394 labels positifs : 1 à 394**; environ 9,94 Gio de labels |
| [SP141_US2187_image_640.tif](../FUNERIA/data/SP141_US2187_image_640.tif) | `(640,640,640)`, `float32` | Version réduite du même spécimen, pas une deuxième donnée indépendante |
| [SP141_US2187_masks_640.tif](../FUNERIA/data/SP141_US2187_masks_640.tif) | Même forme, `float32` | Valeurs de labels entières, mais seulement **393 objets représentés** |
| [Métadonnées image](../FUNERIA/data/SP141_US2187_image_640.json) et [masque](../FUNERIA/data/SP141_US2187_masks_640.json) | JSON | Crop, padding, facteur et interpolation |
| [test.tif](../FUNERIA/data/test.tif) | `(128,128,128)`, `float32` | Toutes les valeurs sont nulles : fichier de test, pas une autre urne annotée |
| [sam_b.pt](../FUNERIA/data/sam_b.pt) | Poids | SAM historique, pas des données ni un checkpoint SAM2 |
| [emissions_zeroshot.csv](../FUNERIA/data/emissions_zeroshot.csv) | CSV | Mesures d'exécution, pas des annotations |

**Ce que signifie « peu de données » ici :**

- une seule acquisition et un seul contexte de matériau, bruit, contraste et
  reconstruction;
- 394 instances annotées potentiellement utiles pour superviser la segmentation;
- 1707 coupes très corrélées, **pas 1707 exemples indépendants de généralisation**;
- les crops, orientations et versions redimensionnées augmentent les vues,
  mais ne créent pas de nouveaux spécimens.

On peut étudier la généralisation à des régions/objets tenus à l'écart **dans
la même urne**. On ne peut pas démontrer la généralisation à une nouvelle urne
sans une acquisition indépendante.

### 1.2 Le masque est déjà une ressource pour l'instance 3D

La confirmation de l'utilisateur change la formulation du problème :

```text
Entrée : I[z,y,x] = intensité
Cible  : L[z,y,x] = 0 pour le fond, identifiant k pour l'objet k
Sortie : L_pred[z,y,x] avec un identifiant stable par objet prédit
```

Les identifiants prédits peuvent différer numériquement de ceux de la GT :
l'évaluation doit apparier les objets par recouvrement, pas exiger l'égalité
de leurs numéros. **Il ne faut pas entraîner une classification à 394 classes** :
« objet 47 » est un identifiant local, pas une catégorie sémantique généralisable.

Il reste à vérifier visuellement :

- si tous les objets d'intérêt sont annotés, et ce qui est volontairement exclu;
- la qualité des frontières, les objets en contact, les labels fragmentés;
- la fiabilité des très petits labels. Par exemple, l'objet 47 occupe seulement
  **9 voxels dans le volume initial** : vraie petite structure ou bruit
  d'annotation, cela ne peut pas être décidé par le seul comptage.

Les métriques ci-dessous considèrent tout voxel non annoté comme du fond.
Si l'annotation n'est pas exhaustive, une partie des « faux positifs » pourrait
être une structure réelle non annotée.

### 1.3 Axes, espacement et échelle physique

Un TIFF peut contenir une image 2D, une pile 3D ou d'autres dimensions :
l'extension seule ne garantit pas l'interprétation volumique.
Les TIFF initiaux sont décrits par ImageJ avec des axes **`TYX`**, 1707 « frames »,
alors qu'ils sont utilisés dans ce projet comme une pile spatiale **ZYX**.
Les TIFF réduits portent **`QYX`**, sans calibration physique explicite.

Les fichiers initiaux donnent une unité `micron` et une résolution XY qui
suggère environ **114,44 µm par pixel**. L'espacement Z n'est pas explicitement
renseigné dans les métadonnées examinées. Il faut confirmer la calibration
auprès de la source de l'acquisition avant d'employer des distances en mm.

**Décision :** définir explicitement axes, espacement connu/inconnu et
transformation dans un manifeste de données. Ne pas interpréter `T` comme
un temps réel, ni supposer des voxels isotropes parce que le volume final est
cubique. Les intensités fournies sont déjà en 8 bits : il n'est pas établi
qu'elles soient calibrées en unités Hounsfield.

---

## 2. Ce que faisait la V1, et ce qui est récupérable

### 2.1 Les méthodes réellement mises en œuvre

| Méthode V1 | Principe | Intérêt à conserver | Limite pour l'objectif V2 |
|---|---|---|---|
| Prétraitement cubique | Crop, padding centré, réduction commune des trois axes | Géométrie explicite, lecture/écriture par tranches | Perte de détails; calibration physique non résolue |
| SAM 2D / 2.5D | Une coupe répétée en RGB, ou voisins dans les canaux | Référence simple et ablation de contexte | Pas un modèle volumique; identité des objets non conservée |
| Prompts sur grille | Points filtrés par intensité `>60`, SAM, filtres d'aire, union | Inférence automatique sans annotations en entrée | Grille clairsemée et union de masques d'objets non distingués |
| CLAHE / seuil / YOLO | Contraste local et sélection des régions candidates | Pistes pour réduire le fond | Heuristiques non validées pour chaque acquisition |
| LoRA SAM historique | Adaptateurs sur les projections QKV de l'encodeur | Principe de gel des poids et adaptation parcimonieuse | API SAM1; pas de validation dédiée; cibles binaires fusionnées |
| Cohérence de couples | BCE + Dice, puis terme de Soft-IoU entre prédictions voisines pondéré par l'IoU GT | Exploitation de la continuité | Peut lisser des variations légitimes; ne doit pas fusionner les instances |
| Prédiction LoRA séquentielle | Boîte précédente, EMA et récupération par boîte élargie | Exemple de gestion de contexte inter-coupes | Ce n'est pas la mémoire SAM2; une boîte pour une union binaire |
| Multi-axes | Comparaisons Z/Y/X et prototypes de fusion | Tester la sensibilité à l'orientation | Prototype non fiabilisé; fusion binaire ≠ association d'instances |

Les implémentations principales sont
[sam_module.py](../FUNERIA/src/models/sam_module.py),
[one_urn_datamodule.py](../FUNERIA/src/data/one_urn_datamodule.py),
[train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py) et
[predict_volume_25d.py](../FUNERIA/src/predict_volume_25d.py).
Les autres variantes sont détaillées dans
[l'état des lieux](ETAT_DES_LIEUX_FUNERIA.md).

### 2.2 Garder les briques, pas recopier le pipeline en bloc

| Brique | Action proposée | Justification |
|---|---|---|
| [Configurations Hydra](../FUNERIA/configs) | **Conserver le principe et adapter les schémas** | Expériences reproductibles, paramètres versionnés, balayages contrôlés |
| [MLflow](../FUNERIA/configs/logger/mlflow.yaml) | **Conserver**, dans un espace V2 distinct | Comparaison des essais, provenance, figures, artefacts |
| [eval.py](../FUNERIA/src/eval.py) et [helpers](../FUNERIA/src/utils) | Reprendre orchestration/logging, découpler de SAM | Ne pas enfermer le nouveau modèle dans l'ancienne classe |
| [redim_urn.py](../FUNERIA/src/utils/redim_urn.py) et [tests associés](../FUNERIA/tests/test_redim_urn.py) | **Réutiliser** lecture, crop et traçabilité; faire évoluer la politique de résolution | Déjà adaptés aux volumes volumineux et aux masques |
| [save_on_disk.py](../FUNERIA/src/utils/imageproc/save_on_disk.py) | Reprendre le streaming, **changer le contrat de sortie** | Le `{0,255}` actuel détruirait les instances; écrire des IDs en `uint16` ou `uint32` |
| [image_25d.py](../FUNERIA/src/utils/imageproc/image_25d.py), [dataset_25d.py](../FUNERIA/src/dataset_25d.py) | Extraire les idées, construire un lecteur paresseux commun | Éviter de tripler tout le volume en RAM; contrôler axe, delta et split |
| [Métriques TIFF](../FUNERIA/src/compare_tiff_metrics.py) | Garder les formules, **réécrire les conventions et agrégations** | Binaire + instance, cas vides, poids des batches, labels explicites |
| [log_stacking.py](../FUNERIA/src/utils/log_stacking.py) | Reprendre les courbes, ajouter des tables par instance | Voir petits objets, objets manqués, fusions et fragmentations |
| [lora.py](../FUNERIA/src/lora.py) | Réutiliser la formulation après tests, pas les checkpoints SAM1 | Les couches Hiera de SAM2 ont d'autres dimensions et une autre organisation |
| [Notebooks](../FUNERIA/notebooks) | Garder comme documentation d'expériences | Éviter de reprendre leurs chemins codés en dur et fonctions dupliquées |
| [train.py](../FUNERIA/src/train.py) | Ne pas le considérer comme un entraînement prêt à l'emploi | Datamodule train/val et optimiseur SAM non implémentés dans la voie historique |

**Hydra oui; Lightning selon le besoin.** Le code officiel d'entraînement SAM2
utilise déjà Hydra [R3]. Il n'est pas nécessaire de réécrire tout son trainer
dans Lightning pour conserver le workflow d'expérimentation. Pour un petit
entraînement LoRA, une boucle PyTorch claire configurée par Hydra peut suffire.
Éviter deux gestionnaires Hydra concurrents et les dépendances directes du
modèle à l'API du logger.

---

## 3. Pourquoi les scores sont faibles : résultats mesurés

### 3.1 Recalcul de la segmentation enregistrée

Fichiers comparés :

- prédiction [du run 2026-10-10_16-12-45](../FUNERIA/logs/eval/runs/2026-10-10_16-12-45/sam_urn_segmentation.tiff);
- référence [masque 640³](../FUNERIA/data/SP141_US2187_masks_640.tif);
- [configuration enregistrée](../FUNERIA/logs/eval/runs/2026-10-10_16-12-45/.hydra/config.yaml) :
  SAM historique, entrée 2.5D, delta 1, grille de pas 32, filtre d'aire maximal 5 %.

Convention de ce recalcul : `GT = labels > 0`, `P = prediction > 0`, mêmes
coordonnées et même résolution. Il s'agit d'un **diagnostic binaire global** :
la sortie historique ne fournit plus d'identifiants d'instances.

| Mesure | Résultat |
|---|---:|
| Vrais positifs TP | 8 630 681 voxels |
| Faux positifs FP | 20 417 331 voxels |
| Faux négatifs FN | 8 666 631 voxels |
| Dice 3D : `2TP/(2TP+FP+FN)` | **0,372451** |
| IoU 3D : `TP/(TP+FP+FN)` | **0,228842** |
| Précision : `TP/(TP+FP)` | **0,297118** |
| Rappel : `TP/(TP+FN)` | **0,498961** |
| Moyenne IoU des 640 coupes, vide/vide = 1 | **0,253863** |
| Moyenne IoU des seules 557 coupes à GT non vide | **0,212697** |

Le calcul par coupe retrouve la valeur enregistrée dans MLflow à l'arrondi
près. La différence entre `0,253863` et `0,228842` est une différence
d'agrégation, pas une contradiction.

**Lecture :** environ 70,3 % des voxels prédits positifs ne sont pas annotés
comme objets; environ la moitié des voxels annotés sont manqués. Le problème
est donc à la fois la sélection du premier plan et le rappel, pas uniquement
la continuité visuelle.

### 3.2 Diagnostic par instance et par étape

| Constat vérifié | Conséquence raisonnable | Ce que cela ne prouve pas |
|---|---|---|
| La V1 convertit les labels en booléens et fusionne les propositions SAM | Elle ne résout pas la séparation des objets individuels | Un bon Dice binaire ne suffirait pas à valider le but 3D |
| Objet 47 : 9 voxels initialement, aucun après réduction | Perte irréversible pour une méthode recevant uniquement le 640³ | Ce seul objet perdu n'explique pas le faible Dice global |
| 29 objets réduits ont au plus 100 voxels; 118 au plus 1000 | Les petites instances nécessitent une évaluation spécifique et davantage de résolution | Tous ces labels ne sont pas nécessairement des annotations fiables |
| La grille de pas 32, centrée à 16, ne traverse **jamais 150/393 objets**, même avant filtrage ROI | Le budget et le placement des prompts doivent être étudiés; une grille identique partout ne suffit pas | Sans point interne, un objet peut parfois apparaître dans un masque; ce n'est pas une preuve de non-détection |
| **81/393 objets** n'ont aucun voxel couvert par la prédiction binaire | Des objets entiers sont réellement manqués dans ce résultat | La présence d'un recouvrement quelconque ne prouve pas une détection correcte |
| Moyenne des rappels voxel par objet : **0,252836** | Les grosses structures dominent les scores globaux; la couverture moyenne d'un objet est bien plus faible | Ce nombre n'est ni une AP d'instances ni un rappel de détection |
| Le masque `image > 60` exclut seulement **0,468 %** des voxels GT; aucun label n'est entièrement exclu | L'exclusion directe par ce seuil ne suffit pas à expliquer les quelque 50 % de FN | Le seuil peut encore affecter la sélection des points et certaines frontières |
| Seulement **19,49 %** des voxels de cette ROI sont dans les objets annotés | La ROI est permissive; elle n'est pas un masque exact des objets recherchés | Son resserrement améliorerait nécessairement le résultat : à tester |
| Aucun objet GT réduit n'a une section dépassant 5 % de l'image | Ne pas incriminer sans preuve la taille réelle des GT pour le filtre d'aire | Des propositions SAM valides ou composites peuvent quand même être rejetées |
| 44 coupes sont vides à la fois en GT et prédiction; 39 coupes sans GT ont des FP | Les coupes vides influencent les moyennes; il faut les rapporter séparément | Supprimer les coupes difficiles du test serait légitime |

### 3.3 Hypothèses qui demandent encore une expérience

- **Décalage de domaine :** SAM a appris sur des images différentes de ces
  coupes CT 8 bits; les frontières, textures et contrastes ne sont pas les
  mêmes. SAM2 peut aider, mais une adaptation de domaine n'est pas garantie.
- **Prétraitement et contexte :** min/max par coupe, CLAHE et pseudo-RGB 2.5D
  peuvent changer les indices d'intensité ou créer des « couleurs » absentes
  des images naturelles. Il faut comparer 2D et 2.5D au lieu de supposer que
  plus de contexte améliore toujours le résultat.
- **Prompts positifs et union :** SAM peut segmenter une structure voisine,
  un contenant ou plusieurs fragments à partir de points peu spécifiques.
  L'union conserve ensuite toutes ces erreurs. Sans inspection des masques
  avant/après filtrage, leur contribution exacte n'est pas mesurée.
- **Réduction globale :** le padding puis la réduction `640/1816 ≈ 0,3524`
  diminuent la taille linéaire et le nombre de voxels représentant un objet.
  Agrandir ensuite l'image à la résolution d'entrée de SAM2 ne recrée pas
  les détails perdus.
- **LoRA V1 :** la boîte issue de toute la GT binaire pendant l'entraînement
  diffère de la boîte prédite/propagée à l'inférence. L'absence de validation
  empêche de conclure à la généralisation; aucun gain LoRA n'a été établi
  par le présent diagnostic.

### 3.4 Corriger les mesures avant d'annoncer un progrès

Dans [sam_module.py](../FUNERIA/src/models/sam_module.py), `worst_*` utilise
`MaxMetric` sur des minima de batches : ce n'est pas le minimum global.
La moyenne des moyennes de batch devient biaisée si leurs tailles diffèrent.
La première IoU inter-coupes est fixée artificiellement à 1. Les autres
scripts n'ont pas tous la même convention pour les cas vides.

Dans [compare_tiff_metrics.py](../FUNERIA/src/compare_tiff_metrics.py), le
convertisseur d'entiers applique `>127` dès que le maximum dépasse 1.
Sur le masque original à IDs 1–394, cela éliminerait à tort les objets
numérotés 1–127. Il faut **conserver le volume de labels** et ne calculer son
union `>0` que pour les métriques binaires.

Ces erreurs doivent être corrigées, mais elles n'expliquent pas à elles
seules les TP/FP/FN recomptés directement ci-dessus.

---

## 4. Comment transformer une pile TIFF en instances 3D avec SAM2

### 4.1 Contrat de données V2

```text
TIFF intensité + TIFF labels + métadonnées d'acquisition
  -> lecture paresseuse en ZYX, contrôles de forme et d'axes
  -> région/crop défini sans la GT du test en voie automatique
  -> transformation géométrique traçable + normalisation fixe
  -> image 2D ou triplet 2.5D -> prétraitement officiel SAM2
  -> masques par objet et scores, dans les coordonnées de la coupe
  -> association / propagation inter-coupes
  -> arbitrage des recouvrements et identifiants 3D cohérents
  -> TIFF de labels + manifeste + métriques + figures MLflow
```

**SAM2 ne lit pas directement des « voxels TIFF » comme un réseau 3D natif.**
Il travaille sur des images et des séquences d'images [R1]. Une interface
volumique doit gérer axes, géométrie, identité et restitution.

Règles à respecter :

- ne pas convertir tout le volume en RGB à l'avance;
- utiliser des tableaux `(H,W,3)` avec l'échelle attendue par l'API, puis
  appliquer **une seule fois** les transformations SAM2;
- normalisation commune au volume/protocole, pas des seuils choisis après
  inspection de la GT de test; des statistiques non supervisées du volume
  peuvent être utilisées si cette règle est fixée à l'avance;
- labels par plus proche voisin, intensités par interpolation adaptée;
- coordonnées des prompts transformées exactement comme l'image;
- données 2.5D `(z-delta,z,z+delta)` avec bord et orientation explicites;
- pas d'EMA ni de morphologie par défaut dans la référence brute; les tester
  ensuite comme traitements séparés.

Le prétraitement officiel SAM2 redimensionne les images vers un carré et
normalise les canaux [R2]. Il diffère des helpers SAM1. Pour limiter la
déformation, préférer des crops carrés avec contexte, ou un padding 2D suivi
d'une restitution vérifiée. Il n'est pas nécessaire d'imposer un cube à tout
le volume pour que chaque coupe soit exploitable.

### 4.2 Première référence : SAM2 en image, coupe par coupe

**Pourquoi commencer ici :** coût et erreurs plus faciles à isoler; même
problème d'image que la V1; permet d'attribuer les changements au modèle,
au traitement des intensités, aux prompts ou à la résolution.

Deux évaluations complémentaires :

1. **Automatique** : grille/propositions basées uniquement sur l'image, avec
   séparation des masques et génération d'IDs 3D ensuite.
2. **Promptée/oracle** : un point ou une boîte par objet, généré depuis la GT
   selon une règle fixe, pour mesurer la segmentation lorsqu'un objet est
   déjà correctement localisé. C'est un diagnostic, pas un résultat automatique.

Si la voie promptée devient bonne mais l'automatique reste mauvaise,
le goulot d'étranglement est plutôt la découverte/sélection des objets.
Si les deux restent mauvaises, résolution, prétraitement ou adaptation
du modèle deviennent prioritaires.

Conserver les propositions d'instances, supprimer les doublons par
recouvrement et résoudre les conflits, puis associer les masques de coupes
voisines par recouvrement et proximité. Une simple correspondance un-à-un
peut fragmenter un objet dont une coupe contient plusieurs composantes :
prévoir une représentation en graphe et des tests de contacts/ramifications.
Ne pas fusionner aveuglément tous les nœuds qui se touchent.

### 4.3 Deuxième piste : utiliser la mémoire vidéo de SAM2

SAM2 possède une mémoire permettant de propager une instance à travers une
séquence [R1]. On peut expérimenter l'analogie :

```text
frame t d'une vidéo  <->  coupe z du volume
identifiant suivi    <->  identifiant de l'objet dans l'urne
```

**Pourquoi c'est prometteur :** les coupes voisines montrent souvent le même
objet avec une section légèrement différente. La mémoire peut exploiter
plus de contexte qu'un triplet RGB et conserver une identité.

**Pourquoi ce n'est pas automatique ni garanti :**

- une coupe CT n'est pas une image temporelle : les objets apparaissent,
  changent de section, se séparent en composantes et disparaissent;
- les coupes extrêmes du volume peuvent être vides : initialiser seulement
  la première coupe ne couvre pas les objets qui apparaissent plus loin;
- il faut **découvrir et initialiser de nouveaux objets**; la mémoire ne
  fournit pas à elle seule un inventaire complet de l'urne;
- une erreur propagée peut contaminer les coupes suivantes.

**Prototype conseillé :** initialiser un objet sur une coupe représentative,
propager dans les deux directions, conserver son ID, puis mesurer les erreurs
de frontière et d'identité. En mode assisté, comptabiliser les corrections.
En mode automatique, proposer des graines sur plusieurs coupes clés et
réconcilier les pistes qui représentent le même objet. Les deux modes doivent
rester dans des tableaux de résultats distincts.

Le loader vidéo officiel consulté accepte MP4 ou dossiers JPEG, pas directement
le TIFF [R2]. Une conversion JPEG/MP4 peut altérer le signal. Pour le pipeline
scientifique, prévoir un **adaptateur de lecture de tableaux TIFF** respectant
le contrat du prédicteur, ou mesurer explicitement l'effet de la conversion
lors d'un prototype jetable. Une telle interface reste à développer et tester.

### 4.4 Résolution : aperçu global + traitement local

Le 640³ est utile pour une référence rapide, mais les petites instances
justifient une deuxième branche :

1. aperçu à basse résolution pour le contexte et une ROI permissive;
2. crops/tuiles avec recouvrement dans l'image à résolution initiale;
3. inférence locale avec contexte autour des candidats;
4. remise dans les coordonnées globales et réconciliation des IDs sur les
   zones de recouvrement;
5. inspection/évaluation spécifique des objets petits ou coupés par les tuiles.

**Ne pas demander à un détecteur basse résolution de sélectionner seul les
tuiles :** les objets qu'il ne voit plus resteraient irrécupérables. Prévoir
une couverture systématique de la ROI ou une exploration complémentaire.

Le volume de labels final doit rester en `uint16` ou `uint32`, avec 0 pour le
fond. Le simple produit `masque * 255` de la V1 ne convient plus.
La segmentation du 640³ replacée à la résolution initiale et celle calculée
sur les images initiales doivent être évaluées comme deux expériences
différentes, sur une référence de même résolution.

---

## 5. Faire une expérience crédible avec une seule urne

### 5.1 Deux scénarios à ne pas mélanger

**Scénario A — généralisation intra-urne à de nouvelles régions/instances.**
Réserver des blocs spatiaux pour validation et test. Aucun voxel, crop,
contexte 2.5D, masque de support ou état mémoire issu de ces blocs ne doit
alimenter l'entraînement.

- Affecter les partitions **avant** de générer les crops et augmentations.
- Ajouter une zone de garde au moins suffisante pour le contexte utilisé.
- Vérifier aussi les IDs : un objet qui traverse la frontière ne devient pas
  deux exemples indépendants. Retirer/ignorer explicitement ces objets des
  partitions évaluées, ou revoir les frontières; ne pas les traiter comme
  du fond pendant l'apprentissage.
- Rejeter les crops d'apprentissage contenant des objets réservés; les
  augmentations et changements d'axes conservent l'appartenance au split.
- Réinitialiser la mémoire vidéo entre partitions.

Les objets réduits s'étendent sur un nombre de coupes allant de 2 à 232
(médiane 33). Un simple découpage aléatoire de coupes, voire de petits blocs,
risque donc fortement de faire passer le même objet d'un split à l'autre.
Le pourcentage exact train/val/test doit être choisi après inspection de
ces étendues, pas fixé arbitrairement à 80/10/10.

**Scénario B — annotation assistée de l'urne courante.**
Donner une ou plusieurs coupes annotées d'un objet pour le propager dans le
reste du volume est légitime. Mais c'est de la **complétion d'un objet déjà
vu**, pas de la généralisation à une nouvelle instance. Exclure les coupes
de support du score des coupes prédites et compter le budget d'annotation.

Si les objets traversants rendent le scénario A peu exploitable, le dire et
privilégier une étude d'annotation assistée ou un pilote sur régions disjointes,
plutôt que de publier une séparation artificiellement favorable.

### 5.2 Exploiter les annotations sans surapprentissage

- Échantillonner des **objets**, pas seulement des voxels ou des coupes :
  sinon quelques gros objets dominent l'apprentissage.
- Construire pour chaque cible `k` le masque `L == k`, et non l'union `L > 0`.
- Inclure fond difficile, objets proches et exemples négatifs; ne pas présenter
  uniquement des crops centrés sur un objet facile.
- Tester des budgets limités, par exemple 5/10/20/40 objets d'apprentissage,
  avec plusieurs tirages stratifiés en taille/région. Ce sont des budgets
  proposés, à adapter au nombre d'objets éligibles après split.
- Utiliser rotations et retournements cohérents image/masque/prompts, petites
  variations de contraste/bruit plausibles. Un changement de coupe voisin
  n'est pas une donnée indépendante.
- Sélectionner checkpoint, seuils et post-traitements sur validation seulement.
- Répéter les essais d'adaptation avec plusieurs graines. Les intervalles
  estimés par blocs/objets décrivent une variabilité **intra-urne**, pas
  une incertitude de généralisation à de nouveaux spécimens.

La meilleure donnée supplémentaire serait une **deuxième urne annotée
indépendante**, même partiellement avec un protocole clair. C'est plus
informatif pour la généralisation que multiplier les copies augmentées
du même scan.

---

## 6. LoRA sur SAM2 : ce qu'il faut tester, et pourquoi

LoRA apprend une correction de faible rang `W' = W + (alpha/r) BA`, avec les
poids de base gelés [R4]. Le code SAM2 Hiera contient bien des projections
QKV linéaires [R2], mais cela ne rend pas le script SAM1 compatible tel quel.

### Proposition initiale limitée

1. Partir de la référence SAM2.1 **sans adaptation**, avec les prompts et
   transforms qui ont été fixés sur validation.
2. Injecter LoRA sur un ensemble explicitement listé de projections QKV de
   l'encodeur; commencer par une portée limitée, par exemple les derniers
   blocs, puis étendre seulement si l'expérience le justifie.
3. Geler les autres poids et vérifier que les adaptateurs sont bien les seuls
   paramètres entraînés, qu'ils reçoivent des gradients et changent après
   un pas d'optimisation.
4. Comparer deux petits rangs, par exemple 4 et 8, avant une recherche large.
   Les valeurs sont des points de départ, pas des hyperparamètres prouvés.
5. Entraîner sur des masques **par instance**, avec BCE/Dice ou la loss adaptée
   au modèle. Les autres objets de la même coupe sont du fond pour la cible
   courante et peuvent fournir des prompts négatifs.
6. Utiliser un forward différentiable d'entraînement, pas un appel d'inférence
   qui désactive les gradients. Vérifier la sauvegarde/recharge sur une
   prédiction témoin.

**Pourquoi LoRA est raisonnable :** beaucoup moins de paramètres à estimer,
conservation du modèle préentraîné, checkpoints d'adaptation compacts.
**Pourquoi cela peut échouer :** les 394 instances partagent un seul domaine
d'acquisition; les adaptateurs peuvent surapprendre son contraste. LoRA ne
résout ni une grille qui manque les objets ni une sortie qui les fusionne.

Le coût d'annotation du train et celui des prompts au test sont deux axes
distincts. Des boîtes GT au train sont une supervision normale; les employer
au test doit être annoncé comme protocole prompté/oracle. Il faut aussi tester
des prompts bruités compatibles avec le générateur automatique ou l'usage
humain visé.

### Ablations utiles, pas toutes à lancer immédiatement

- SAM2 gelé vs **LoRA encodeur** à protocole identique.
- Une adaptation limitée du décodeur peut servir de contrôle : peut-on obtenir
  un gain sans modifier l'encodeur ? Compter ses paramètres, ne pas supposer
  qu'elle est moins coûteuse que toute configuration LoRA.
- Adaptation en image d'abord, puis courts clips si l'usage vidéo est retenu.
- Ajouter une contrainte inter-coupes **par instance et conditionnée par
  l'évolution réelle de la GT**, seulement après la loss de base.
  Maximiser aveuglément l'IoU de voisins favoriserait des objets artificiellement
  constants ou des fusions.
- Si l'encodeur est entraîné par LoRA, ses embeddings changent : ne pas réutiliser
  indéfiniment un cache d'embeddings calculés avant entraînement.

---

## 7. SANSA : intérêt, différence avec LoRA et limites

La méthode identifiée est **SANSA — Semantically AligNed Segment Anything 2**,
de Cuttano et al., *Unleashing the Hidden Semantics in SAM2 for Few-Shot
Segmentation* [R5].

### Ce qu'elle fait réellement

- Elle réutilise SAM2 et sa mémoire pour segmenter des images requêtes à partir
  d'images de support annotées.
- Elle cherche des correspondances **sémantiques**, et pas seulement le suivi
  de l'apparence de la même instance.
- Le SAM2 de base reste gelé; des adaptateurs de type **AdaptFormer**
  (projection descendante, non-linéarité, projection remontante) sont appris
  dans les derniers stages de l'encodeur.
- L'apprentissage est épisodique support/requêtes. Le code de référence propose
  des adaptateurs préentraînés et un modèle « Universal » promptable.
- « Pas de fine-tuning des poids SAM2 » ne signifie pas « aucun apprentissage » :
  les adaptateurs ont été entraînés sur des données externes.

**Ce n'est donc pas une correction de matrice QKV identique à LoRA.**
Le dépôt de référence décrit notamment un SAM2-Large gelé; comparer son
checkpoint Universal à un SAM2.1-Small serait une comparaison de systèmes
différents, pas une mesure isolée du seul effet « SANSA ».

### Intérêt possible pour FUNERIA

Avec peu de coupes annotées, un système qui transfère l'information d'un
support aux requêtes pourrait réduire l'effort humain. Un pilote few-shot
avec 1 puis 5 supports serait informatif, en mesurant les requêtes seules.

### Pourquoi ce n'est pas la première priorité

Les labels de l'urne sont des **instances**, pas des classes sémantiques.
Une méthode qui segmente « tous les objets ressemblant au support » peut
justement fusionner plusieurs fragments, alors que l'on souhaite les distinguer.
Les benchmarks du papier concernent des catégories et parties d'objets dans
d'autres distributions d'images; leurs gains ne prédisent pas un gain en CT.

**Ordre recommandé :**

1. tester d'abord SAM2 vidéo sur la propagation d'une **même instance**;
2. essayer SANSA préentraîné comme piste distincte de segmentation assistée;
3. vérifier visuellement s'il préserve la cible ou sélectionne plusieurs
   fragments semblables;
4. n'envisager un entraînement des adaptateurs sur l'urne qu'après définition
   d'épisodes pertinents et d'une évaluation sans fuite;
5. appeler une adaptation qui change le protocole « variante inspirée de SANSA »,
   pas reproduction des résultats few-shot du papier.

Si l'on souhaite réellement segmenter une **catégorie** (os, céramique, etc.),
il faudra d'abord une correspondance instance → catégorie. Elle n'est pas
présente dans les informations disponibles.

---

## 8. Contraintes matérielles et architecture pratique

Machine observée pendant l'étude : **RTX 3080, 10 Gio de VRAM**, environ
**15,5 Gio de RAM totale**. Ce constat ne préjuge pas de l'accès futur à un
autre GPU.

Quelques ordres de grandeur :

- image initiale + labels initiaux : environ **14,9 Gio**, avant toute conversion;
- 640 images RGB 1024² en `float32` : **7,5 Gio**;
- 1707 images RGB 1024² en `float32` : **20,0 Gio**;
- cartes `float32` de 394 objets pour tout un 640³ : environ **384,8 Gio**.

Même une mémoire temporelle de taille limitée ne signifie donc pas que le
loader, l'état d'inférence ou les sorties occupent une mémoire constante.
Le loader vidéo officiel possède notamment un chemin qui préalloue les
images normalisées [R2].

### Conséquences

- Démarrer les essais avec SAM2.1 Tiny/Small, puis mesurer avant de monter
  en taille. **Aucune promesse que tel entraînement tienne en 10 Gio.**
- Lire TIFF/crops à la demande et écrire les résultats progressivement.
- Limiter les objets actifs et les clips; conserver des IDs globaux pour
  réconcilier les blocs avec recouvrement.
- Ne pas stocker une carte dense de tout le volume par objet. Conserver
  masques locaux, boîtes englobantes et sortie de labels, ou scores par bloc
  lorsqu'ils sont nécessaires à la fusion.
- Batch d'apprentissage petit, précision mixte validée, accumulation de
  gradients si utile. LoRA diminue les états optimisés, **pas tous les coûts
  d'activation**.
- Évaluer le besoin de checkpointing de gradients après mesure, plutôt que
  réduire arbitrairement la résolution jusqu'à perdre les objets.

Le tutoriel officiel de fine-tuning vidéo SAM2 prend pour exemple des A100
80 Go [R3]. Ce n'est ni une configuration à recopier sur cette machine, ni
la preuve qu'un petit pilote LoRA nécessite 80 Go.

### Schéma d'architecture proposé, non créé à ce stade

```text
configuration Hydra
  data : source, axes, espacement, split, lecture/crops
  model : SAM2/checkpoint/version/adaptation
  input : normalisation, 2D ou 2.5D
  prompts : automatique, humain simulé, oracle, supports
  inference : image ou séquence, chunks, fusion d'instances
  evaluation : binaire, objets 3D, coût, protocole
       |
       v
fonctions métier indépendantes de MLflow/Lightning
       |
       v
runner -> logs MLflow + TIFF labels + manifestes + tables CSV/JSON
```

Le builder SAM2 doit gérer ses configurations de modèle sans réinitialisation
incontrôlée du contexte Hydra du projet. Il faut tester cette composition
avant d'ajouter les balayages.

---

## 9. Quelles métriques et quelles analytics conserver ?

### 9.1 Un tableau binaire ne suffit plus

Conserver Dice/IoU volumétriques de l'union et précision/rappel pour comparer
à la V1, puis ajouter :

1. **Appariement des instances 3D** par IoU et association un-à-un; les IDs
   numériques peuvent être permutés.
2. Précision/rappel/F1 de détection à un seuil d'IoU déclaré, par exemple 0,5;
   éventuellement une courbe selon le seuil. Ne pas confondre ces valeurs
   avec le rappel voxel par label calculé dans le diagnostic.
3. Dice/IoU des objets appariés **avec comptabilisation des objets manqués**.
   Une moyenne limitée aux succès cacherait les échecs.
4. Sous-segmentation/fusions, sur-segmentation/fragmentations, nombre d'objets
   et erreur de comptage.
5. Résultats par taille, notamment petites instances. Fixer les catégories
   sur le protocole/validation, pas a posteriori pour embellir les résultats.
6. Continuité et stabilité d'identité, sans pénaliser toute variation
   légitime de section.
7. Métriques de surface (ex. HD95/Surface Dice) uniquement après fixation de
   l'espacement et des tolérances; sinon annoncer des unités voxel.

La connected-componentisation d'un masque binaire historique peut fournir un
**baseline dérivé**, mais pas reconstruire les identités perdues de deux objets
en contact. Il ne faut pas présenter ses composantes comme les instances
initialement produites par SAM.

### 9.2 Ce qu'un run MLflow doit enregistrer

- version du code, configuration **résolue**, versions SAM2/PyTorch/CUDA;
- identité/version des données, axes, calibration, transformations, split;
- poids de base et adaptateurs, couches ciblées et nombre de paramètres entraînés;
- protocole de prompts : provenance, nombre de points/boîtes/supports,
  corrections humaines, graines;
- métriques globales, tables par instance/région, cas vides et échecs;
- temps avec/sans I/O et prétraitement, RAM et pic de VRAM, nombre d'appels;
- CodeCarbon en complément si souhaité, avec durée/matériel pour interpréter;
- captures de coupes et vues 3D montrant faux positifs, objets manqués,
  fusions et fragmentation;
- statut complet/partiel/échec : un TIFF interrompu ne doit pas être évalué
  comme un volume complet.

Les tableaux « automatique », « prompts oracle/humains » et « few-shot avec
supports » restent distincts. Une méthode recevant davantage d'annotations
ne doit pas être annoncée supérieure sans préciser ce budget.

---

## 10. Feuille de route et critères de passage

Toutes les lignes d'implémentation suivantes sont **à faire**. La priorité
indique l'ordre recommandé, pas une date ni une garantie de gain.

| Étape | Expérience/livrable | Pourquoi maintenant | Critère avant de poursuivre |
|---|---|---|---|
| E0 | Manifeste, contrôle des labels, split, tests de coordonnées et métriques | Sans cela tout score est ambigu | IDs conservés, cas vides testés, aucun contexte/ID interdit entre partitions |
| E1 | Baseline simple seuillage/CC et watershed à marqueurs sur sous-volumes | Mesurer ce qu'apporte le modèle à un signal volumique déjà structuré, sans données externes [R7] | Évaluation 3D identique, limites de séparation documentées |
| E2 | SAM2.1 gelé en image 2D, protocole prompté fixe + voie automatique séparée | Isoler segmentation et découverte d'objets | Scores par instance, échecs visualisés, budget mémoire mesuré |
| E3 | Ablations résolution locale, grille/prompts, 2.5D | Répondre aux pertes/objets manqués effectivement mesurés | Gain sur validation à budget de prompts/coût comparable, sans sélection sur le test |
| E4 | SAM2 séquentiel : une instance, puis plusieurs; propagation avant/arrière | Tester la mémoire pour une véritable identité inter-coupes | Pas de mélange d'IDs aux blocs, objets nouveaux gérés, coût d'initialisation déclaré |
| E5 | SAM2 + LoRA sur petit budget d'instances | Tester l'adaptation de domaine après avoir stabilisé les entrées | Gradients et reload vérifiés, comparaison gelé/adapté à prompts identiques, plusieurs graines |
| E6 | Pilote SANSA avec supports séparés des requêtes | Évaluer le bénéfice few-shot et son adéquation à l'instance CT | Comparateur SAM2 recevant un budget similaire; mêmes variantes de base si conclusion sur l'adaptation |
| E7 | Optionnel : fusion multi-axes ou loss 3D locale | Traiter les échecs restants d'orientation/cohérence | Gain sur les objets, pas uniquement sur la cohérence ou la moyenne des grosses structures |

**Garde-fou pour le watershed :** un marqueur par objet extrait de GT constitue
une version oracle, pas un baseline automatique. Des maxima de distance ou
marqueurs issus de l'image donnent une version automatique distincte.

**Garde-fou multi-axes :** fusionner trois masques binaires par vote ne
résout pas l'identité. Apparier les instances entre orientations avant de
combiner leurs masques; le coût d'inférence est également multiplié.

**Règle d'arrêt scientifique :** si LoRA ou SANSA n'améliore pas la validation
à protocole comparable, ne pas complexifier pour obtenir un chiffre meilleur
sur le test. Un résultat négatif documenté identifie une limite réelle et
peut orienter vers davantage de données ou un meilleur générateur de prompts.

---

## 11. Lectures prioritaires et questions à leur poser

Sources consultées le 10 octobre 2026. Les performances de leurs benchmarks
ne sont **pas** des performances attendues sur FUNERIA.

### R1 — SAM2 : capacités et limites de la mémoire

- [Ravi et al., SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714)
- [Dépôt officiel SAM2](https://github.com/facebookresearch/sam2)

À lire pour : différence image/vidéo, prompts multi-objets, mémoire,
corrections et introduction de nouvelles instances.
**Question FUNERIA :** que se passe-t-il lorsqu'une section disparaît ou
se divise, et combien de prompts sont nécessaires pour chaque objet ?

### R2 — Interfaces et architecture réelles, pas seulement le papier

- [Transforms SAM2](https://github.com/facebookresearch/sam2/blob/main/sam2/utils/transforms.py)
- [Loaders vidéo](https://github.com/facebookresearch/sam2/blob/main/sam2/utils/misc.py)
- [Encodeur Hiera / projections QKV](https://github.com/facebookresearch/sam2/blob/main/sam2/modeling/backbones/hieradet.py)

À lire pour : échelle RGB, transformation des points/boîtes, absence de lecteur
TIFF natif dans le chemin vidéo consulté, préallocation des frames et couches
sur lesquelles LoRA pourrait être appliqué.
Épingler une révision et son checkpoint avant implémentation.

### R3 — Fine-tuning officiel SAM2

- [Guide d'entraînement](https://github.com/facebookresearch/sam2/blob/main/training/README.md)

À lire pour : configuration Hydra, entraînement image/vidéo, simulation des
prompts et forward différentiable. Adapter au budget matériel, ne pas recopier
le lancement multi-GPU du tutoriel.

### R4 — LoRA

- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Implémentation Microsoft](https://github.com/microsoft/LoRA)

À lire pour : rang, facteur d'échelle, gel des poids, initialisation,
stockage/recharge. La publication de départ porte sur d'autres tâches :
le bénéfice en segmentation CT reste à tester.

### R5 — SANSA

- [Cuttano et al., SANSA: Unleashing the Hidden Semantics in SAM2 for Few-Shot Segmentation](https://arxiv.org/abs/2505.21795)
- [Dépôt officiel](https://github.com/ClaudiaCuttano/SANSA)
- [Module AdaptFormer utilisé](https://github.com/ClaudiaCuttano/SANSA/blob/main/models/sansa/adapter.py)

À lire en priorité : sections 3.1–3.3, distinction strict few-shot/in-context,
supports et requêtes, derniers stages adaptés, poids gelés et variantes
préentraînées. **Question centrale :** veut-on propager la même instance ou
retrouver une catégorie de structures semblables ?

### R6 — µSAM : organisation de l'annotation volumique

- [Documentation Segment Anything for Microscopy](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html)

Intérêt : stratégies d'annotation interactive, données 2D/3D, Napari, prompts
et correction. C'est une source de méthodes et d'ergonomie, **pas la preuve
qu'un modèle de microscopie est adapté aux urnes**, ni que toutes les voies
SAM2 y sont déjà disponibles.

### R7 — Watershed et séparation d'objets

- [Exemple officiel scikit-image](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html)

Intérêt : baseline sans entraînement et post-traitement possible avec
marqueurs. Étudier bruit, objets en contact et choix des marqueurs en 3D;
une séparation géométrique n'est pas nécessairement une séparation physique.

---

## 12. Prochaines décisions à confirmer

- **Confirmé :** les labels sont des objets individuels 3D.
- **À vérifier :** annotations exhaustives ou partielles; structures incluses
  et exclues; fiabilité des très petites instances.
- **À obtenir :** espacement Z et convention de calibration.
- **À choisir pour le livrable :** automatique uniquement ou annotation assistée
  acceptable; budget de clics/boîtes/coupes annotées.
- **À définir après inspection spatiale :** partitions et objets exclus aux
  frontières, test interne de pilote et éventuel futur test externe.
- **À mesurer :** mémoire d'un petit pilote SAM2, avant choix définitif du modèle
  et de la longueur des séquences.

**Conclusion :** il existe assez d'annotations pour étudier sérieusement
l'adaptation et la segmentation assistée **intra-urne**, mais pas pour conclure
à une généralisation inter-urnes. Le progrès le plus important par rapport
à la V1 est d'aligner la chaîne entière sur l'instance 3D : labels conservés,
résolution utile, découverte des objets, identité entre coupes, protocole
d'annotation et métriques adaptées. SAM2, LoRA et SANSA deviennent ensuite
des hypothèses comparables plutôt que trois noms de modèles à essayer.
