# Comprendre et reprendre le code de FUNERIA

**État des lieux du 10 octobre 2026 — avant la migration vers SAM2.**

**Complément :** [l'avancement et les orientations V2](AVANCEMENT_PROJET.md)
ajoutent l'audit des labels d'instances, le recalcul des résultats existants
et les propositions argumentées SAM2/LoRA/SANSA.

Ce document décrit le contenu actuel du dossier [FUNERIA](../FUNERIA), pour
savoir ce qui a été développé, où retrouver les briques utiles et ce qu'il faut
fiabiliser avant de comparer SAM2 en zéro-shot et après adaptation LoRA ou SanSa.
Il ne modifie pas le code historique et ne réalise pas la migration.

**Périmètre de vérification :** lecture des sources, configurations, documentation,
tests et cellules des notebooks; consultation des métadonnées TIFF et de MLflow
en lecture seule; vérifications synthétiques de deux scripts de métriques.
Aucun entraînement, aucune inférence GPU et aucune suite de tests complète n'ont
été lancés pour cette synthèse. Les résultats enregistrés sont distingués des
résultats recalculés. Le dossier comprend des exécutions datées de 2026 :
sans historique de versions, on ne peut pas attribuer chaque fichier à l'année
précédente.

## Sommaire

1. [L'essentiel à retenir](#1-lessentiel-à-retenir)
2. [Organisation et vocabulaire](#2-organisation-et-vocabulaire)
3. [Données et prétraitement](#3-données-et-prétraitement)
4. [Pipeline A : SAM zéro-shot avec Hydra/Lightning](#4-pipeline-a--sam-zéro-shot-avec-hydralightning)
5. [Pipeline B : fine-tuning SAM-LoRA 2.5D](#5-pipeline-b--fine-tuning-sam-lora-25d)
6. [Expérimentations et notebooks](#6-expérimentations-et-notebooks)
7. [Métriques et résultats déjà présents](#7-métriques-et-résultats-déjà-présents)
8. [Environnements, tests et commandes](#8-environnements-tests-et-commandes)
9. [Ce qui doit être amélioré](#9-ce-qui-doit-être-amélioré)
10. [Quoi reprendre pour Funeria_V2 et SAM2](#10-quoi-reprendre-pour-funeria_v2-et-sam2)

## 1. L'essentiel à retenir

Le projet segmente des volumes de tomographie d'urnes funéraires en utilisant
principalement **SAM comme modèle 2D**, appliqué tranche par tranche.
L'entrée dite **2.5D** ajoute les coupes voisines dans les trois canaux de
l'image; ce n'est pas un encodeur volumétrique 3D.

| Voie | Ce qui existe | Limite à garder en tête |
|---|---|---|
| SAM zéro-shot | Pipeline Hydra/Lightning, données TIFF, prompts automatiques, sortie TIFF, IoU et MLflow | Inférence par coupe; heuristiques de région d'intérêt et d'aire; métriques à fiabiliser |
| SAM + LoRA | Dataset de couples de coupes, adaptateurs QKV, boucle d'entraînement, checkpoints et prédiction | Scripts séparés du pipeline Hydra; pas de validation ni de sélection du meilleur modèle |
| SAM2 | Une référence à `sam2.1_b.pt` dans [experiments.py](../FUNERIA/scripts/experiments.py) | Essai via Ultralytics, pas une migration complète ni une preuve d'exécution réussie |
| SanSa | Aucune implémentation identifiée dans les sources/configurations examinées | La méthode exacte et sa référence restent à préciser |

**Attention aux noms :**

- [train.py](../FUNERIA/src/train.py) est une infrastructure générique
  d'entraînement, mais le couple modèle/datamodule actuellement configuré ne
  permet pas d'entraîner l'urne par cette voie.
- Le véritable code d'optimisation des poids LoRA est dans
  [train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py).
- La classe `SupervisedTrainer` de
  [experiments.py](../FUNERIA/scripts/experiments.py) cherche des
  **hyperparamètres d'inférence**; elle n'entraîne pas les poids de SAM.
- [segment_volume.py](../FUNERIA/scripts/segment_volume.py), également fourni
  en pièce jointe, utilise `sam_b.pt`, **pas SAM2.1**, et comporte des appels
  devenus incompatibles avec le datamodule actuel.

## 2. Organisation et vocabulaire

### 2.1 Carte du dossier

| Emplacement | Rôle |
|---|---|
| [src/](../FUNERIA/src) | Pipeline principal, scripts LoRA, traitements et métriques |
| [configs/](../FUNERIA/configs) | Configuration Hydra : données, modèle, trainer, loggers, callbacks |
| [scripts/](../FUNERIA/scripts) | Expériences autonomes, pas toutes synchronisées avec le pipeline principal |
| [notebooks/](../FUNERIA/notebooks) | Exploration interactive, visualisations, variantes de prompts et d'empilement |
| [tests/](../FUNERIA/tests) | Tests de transformations, TIFF, configuration et fragments de pipeline |
| [docs/](../FUNERIA/docs) | Documentation de travail; utile mais parfois en décalage avec le code |
| [data/](../FUNERIA/data) | Volumes, masques, checkpoint SAM et métadonnées de transformation |
| [logs/](../FUNERIA/logs), [mlruns/](../FUNERIA/mlruns), [mlflow.db](../FUNERIA/mlflow.db) | Configurations d'exécution, segmentations et suivi des expériences |
| [ssim_results/](../FUNERIA/ssim_results) | Résultats d'analyse des images : PNG, CSV, NPY, pas des scripts |
| [site/](../FUNERIA/site) | Site de documentation généré; privilégier les sources de documentation pour les modifications |

Les environnements locaux et caches ne sont pas des contributions métier à
recopier dans la V2.

### 2.2 Trois masques à ne pas confondre

1. **Vérité terrain / GT** : annotation de référence, utilisée pour superviser
   l'entraînement ou mesurer la qualité.
2. **Masque de région d'intérêt / `urna_mask`** : heuristique de localisation
   issue d'un seuil d'intensité, servant à limiter les prompts ou les masques.
   Ce n'est pas la vérité terrain.
3. **Prédiction** : masque produit par SAM après filtrage et fusion.

Les pipelines principaux produisent un **masque binaire de premier plan**.
La voie zéro-shot fusionne les propositions SAM par union : les identifiants
des objets sont perdus. Le résultat n'est donc ni une classification des
matériaux ni un suivi d'instances distinctes dans le volume.

Un **prompt** est un point, une boîte ou un masque qui guide SAM. « Zéro-shot »
signifie ici « sans adaptation des poids sur ces données », pas « sans prompt ».
Des prompts peuvent être générés automatiquement à partir de l'image.

## 3. Données et prétraitement

### 3.1 Données actuellement configurées

[urn.yaml](../FUNERIA/configs/data/urn.yaml) référence :

- [SP141_US2187_image_640.tif](../FUNERIA/data/SP141_US2187_image_640.tif);
- [SP141_US2187_masks_640.tif](../FUNERIA/data/SP141_US2187_masks_640.tif).

La lecture des en-têtes confirme deux volumes `(640, 640, 640)` en `float32`.
Le type flottant du second fichier ne prouve pas que ce sont des probabilités :
c'est aussi le type de sortie du prétraitement.

Les [métadonnées image](../FUNERIA/data/SP141_US2187_image_640.json) et les
[métadonnées masque](../FUNERIA/data/SP141_US2187_masks_640.json) décrivent :

- dimensions originales `(Z, Y, X) = (1707, 1722, 1816)`;
- conservation du champ complet pour ces deux fichiers;
- padding centré jusqu'à un cube de côté 1816;
- réduction à 640, avec facteur commun d'environ `0,3524`;
- interpolation d'ordre 1 pour l'image et d'ordre 0 pour le masque.

La transformation est cohérente entre les deux fichiers au niveau des
métadonnées. Cela ne remplace pas une vérification visuelle de l'annotation.

### 3.2 Prétraitement géométrique à privilégier

[redim_urn.py](../FUNERIA/src/utils/redim_urn.py) effectue :

```text
TIFF (Z,Y,X)
  -> crop aux bornes demandées [début, fin[
  -> padding centré jusqu'à un cube
  -> redimensionnement avec le même facteur sur les trois axes
  -> TIFF + JSON de transformation optionnel
```

Ses fonctions réutilisables comprennent `crop_geometry`, `read_tiff_crop`,
`pad_to_cube_center` et `stream_tiff_cube`.
Le mode `--stream` évite de charger le cube complet : les plans source sont
lus à la demande et le résultat est écrit tranche par tranche. Il accepte
les ordres 0 et 1, avec memory mapping lorsque le TIFF le permet ou lecture
des pages pour les piles compressées compatibles.

**Limites :** la réduction supprime des détails, notamment les petits objets.
Un facteur identique dans les trois directions préserve les proportions en
indices de voxels, mais ne corrige pas un éventuel espacement physique
anisotrope à l'acquisition. Les JSON ne suffisent pas pour des distances en
millimètres. La transformation inverse permettrait de replacer une prédiction,
pas de retrouver les détails perdus; elle n'est pas un pipeline de restitution
implémenté ici.

### 3.3 Autres chemins de traitement

- [crop_subvolume.py](../FUNERIA/src/crop_subvolume.py) : extraction simple d'un
  sous-volume, sans padding ni réduction. Lecture complète en RAM; l'inférence
  automatique des axes pour les données 4D est à remplacer par un contrat
  explicite avant réutilisation.
- [resize.py](../FUNERIA/src/utils/imageproc/resize.py) : `open_and_resize`
  est utilisé par le datamodule. Avec `slice_image_size: null`, il charge le
  volume et vérifie que les coupes sont carrées. Sinon, il redimensionne les
  deux axes de coupe et crée un TIFF en cache.
  Ce second chemin n'est pas équivalent au prétraitement cubique : interpolation
  linéaire, et binarisation optionnelle au seuil `127,5`.
- [image_25d.py](../FUNERIA/src/utils/imageproc/image_25d.py) : empilement
  `(z-delta, z, z+delta)`, répétition de la coupe de bord si nécessaire,
  normalisation optionnelle et variante CLAHE (amélioration locale du contraste).

**Conseil de reprise :** préparer l'image et le masque avec la même géométrie
via le premier chemin, puis garder `slice_image_size: null`, comme dans la
configuration actuelle. Employer le plus proche voisin pour les labels.

## 4. Pipeline A : SAM zéro-shot avec Hydra/Lightning

### 4.1 Chaîne d'appels

```text
src/eval.py : main -> evaluate
  -> Hydra instancie données, modèle, callbacks, logger et Trainer
  -> Trainer.test
     -> OneUrnDataModule.prepare_data / setup / test_dataloader
     -> SAM3DModuleLinear.test_step -> model_step -> forward
        -> infer_one_slice -> SAM Ultralytics.predict
     -> métriques et callbacks d'export
```

**Hydra** compose les paramètres YAML et les surcharges de ligne de commande.
**Lightning** organise les étapes et les callbacks; cela ne signifie pas que
le modèle est entraîné. **MLflow** conserve les paramètres, métriques et figures.
**CodeCarbon** estime l'énergie et les émissions de l'exécution.

### 4.2 Chargement et format des entrées

Dans [one_urn_datamodule.py](../FUNERIA/src/data/one_urn_datamodule.py) :

- `OneUrnDataset` lit une image et un masque pour une seule urne;
- le volume RGB est construit à l'avance, par duplication ou empilement 2.5D;
- chaque item fournit `(x, y, urna)` :
  - `x` : `(3,H,W)`, `float32`, normalisé entre 0 et 1 par min/max de l'item;
  - `y` : `(H,W)`, converti en booléen;
  - `urna` : `(H,W)`, masque calculé sur les intensités brutes avec `> 60`;
- le DataLoader produit `(B,3,H,W)` pour les entrées et `(B,H,W)` pour les
  deux masques, dans l'ordre des tranches, sans mélange.

`slice_batch_size` est le nombre de **coupes par batch**, tandis que
`points_batch_size` est le nombre de **prompts par appel SAM**. Les deux réglages
répondent à des besoins mémoire différents.

Le paramètre `train_val_test_split` est enregistré, mais **aucun découpage
train/validation/test n'est réalisé** : seul le jeu de test est rempli.
`UrnDataset`, une autre classe du même fichier, reste un squelette
multi-volumes sans chargement réel des annotations.

### 4.3 Inférence et filtrage

[sam_module.py](../FUNERIA/src/models/sam_module.py) contient
`SAM3DModuleLinear`. Le wrapper `DetachedSAM` conserve le modèle Ultralytics
en dehors des sous-modules PyTorch enregistrés par Lightning, pour éviter que
Lightning ne lui impose le mode entraînement.

Pour chaque coupe :

1. Générer une grille de points en coordonnées `(x,y)`.
2. Retirer les points en dehors du masque d'intensité de l'urne.
3. Interroger SAM par paquets de points.
4. Convertir les propositions en masques binaires.
5. Les recouper avec la région d'intérêt, puis filtrer leur aire.
6. Prendre leur union et la stocker dans le volume de sortie.

`infer_one_slice` accepte `grid`, `points` et `auto`.
**Nuance importante :** `forward` ne transmet pas de liste de points; basculer
uniquement la configuration sur `mode: points` n'est donc pas suffisant.
Le mode `auto` fusionne les masques retournés avant le filtrage d'aire, alors
que la voie à points filtre les propositions avant leur union. Ces modes ne
diffèrent donc pas seulement par les prompts.

La configuration [sam.yaml](../FUNERIA/configs/model/sam.yaml) utilise :

| Paramètre | Valeur actuelle | Sens |
|---|---:|---|
| Checkpoint | `sam_b.pt` | SAM historique via Ultralytics |
| `sam_overrides.conf` | 0,75 | Seuil transmis au wrapper |
| `infer.mode` | `grid` | Prompts automatiques sur grille |
| `infer.grid_stride` | 32 | Espacement des points |
| `points_batch_size` | 25 | Points traités par appel |
| `infer.min_area` | 0 | Pas d'exclusion par aire minimale |
| `infer.max_area_ratio` | 0,05 | Exclusion au-delà de 5 % de l'aire de coupe |
| `infer.imgsz` | `null` | Taille déduite de la coupe |

La configuration de données utilise l'entrée 2.5D, `slice_jump: 1`,
20 coupes par batch et l'axe Z par défaut du constructeur.
Le paramètre historique `points_stride` du constructeur n'est pas celui lu
par `forward` pour la grille : utiliser `infer.grid_stride`.

### 4.4 Sorties et suivi

- [SaveSegmentOnTheFly](../FUNERIA/src/utils/imageproc/save_on_disk.py) écrit
  les masques par tranche dans un BigTIFF `uint8` en `{0,255}`; le writer est
  aussi fermé en cas d'exception.
- [MetricStackOverBatchAxis](../FUNERIA/src/utils/log_stacking.py) concatène
  les métriques par batch et envoie des courbes à MLflow.
- [types.py](../FUNERIA/src/models/types.py) formalise les dictionnaires
  `preds`, `loss`, `ground_truth_iou` et `pairwise_iou`.
- [eval.py](../FUNERIA/src/eval.py) démarre et arrête CodeCarbon autour du
  traitement.

La segmentation et la configuration Hydra sont placées sous
[logs/eval](../FUNERIA/logs/eval), dans un répertoire daté.
Le logger configuré par [mlflow.yaml](../FUNERIA/configs/logger/mlflow.yaml)
utilise `sqlite:///mlflow.db`, avec les artefacts dans l'espace MLflow.
Les données d'énergie sont configurées dans
[extras/default.yaml](../FUNERIA/configs/extras/default.yaml).

**Limite d'intégration :** le modèle et le callback appellent directement l'API
MLflow. Malgré les configurations d'autres loggers, remplacer MLflow par CSV
ou désactiver le logger n'est pas transparent pour ce pipeline.

## 5. Pipeline B : fine-tuning SAM-LoRA 2.5D

### 5.1 Une autre implémentation de SAM

Cette voie utilise **`segment_anything`**, pas le wrapper Ultralytics.
Elle possède son propre Dataset, sa boucle PyTorch et son prétraitement.
Les formats des checkpoints et les conventions de prétraitement ne doivent
pas être supposés interchangeables avec le pipeline A.

```text
dataset_25d.py : Urn25DPairs
  -> couples de coupes + masques
train_sam_lora_25d.py
  -> chargement SAM et gel des poids
  -> lora.py : injection d'adaptateurs QKV
  -> sam_utils.py : prétraitement + boîte GT + forward différentiable
  -> BCE + Dice + cohérence -> backward -> AdamW
  -> checkpoint des adaptateurs à chaque époque
predict_volume_25d.py
  -> recharge SAM + LoRA -> inférence séquentielle -> TIFF
```

### 5.2 Dataset et supervision

[Urn25DPairs](../FUNERIA/src/dataset_25d.py) lit image et annotation par
`tifffile.memmap`. Pour un volume de profondeur D, il construit D-1 couples :

```text
x_z   = [image(z-1), image(z),   image(z+1)] -> cible = masque(z)
x_z+1 = [image(z),   image(z+1), image(z+2)] -> cible = masque(z+1)
```

Les indices sont bornés aux extrémités. Les masques sont binarisés par `> 0`.
La normalisation est fondée sur les percentiles 1 et 99 estimés sur au plus
32 coupes du volume, puis les intensités sont bornées à `[0,1]`.
Un crop aléatoire commun au couple conserve l'alignement spatial.
L'espacement 2.5D est ici fixé à 1 : ce Dataset ne reprend pas le paramètre
`slice_jump` de Hydra.

[sam_utils.py](../FUNERIA/src/sam_utils.py) redimensionne l'image pour SAM,
normalise les intensités et prépare une cible basse résolution `(1,1,256,256)`.
`mask_to_box` calcule une boîte autour de la GT avec une extension aléatoire
(`jitter`); en cas de masque vide, la boîte couvre l'image.

**L'entraînement est donc guidé par une boîte issue de l'annotation.**
L'absence de clic humain ne signifie pas absence de prompt ni absence
d'information privilégiée.

### 5.3 Ce que LoRA entraîne réellement

[LoRALinear](../FUNERIA/src/lora.py) conserve une projection linéaire gelée
et ajoute une correction :

```text
W_effectif = W_initial + (alpha / r) * B * A
```

Les matrices A et B ont un rang limité `r`. A est initialisée aléatoirement
et B à zéro, donc la correction est nulle au départ.
`inject_lora_qkv` remplace les couches linéaires dont le nom finit par
`attn.qkv` dans l'encodeur d'image. Il adapte la projection QKV combinée.
L'encodeur de prompts, le décodeur et les autres poids initiaux restent gelés.

Valeurs par défaut de
[train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py) :
ViT-B, `r=8`, `alpha=16`, `dropout=0`, 10 époques, batch 2, crop 640,
AdamW avec `lr=1e-4`, `weight_decay=0.01`, `lambda_cons=0.1`.
L'AMP est optionnelle. La boucle itère sur les éléments du batch pour les
appels à SAM, plutôt que de vectoriser tout le forward.

### 5.4 Loss réellement codée

Avec `p_z` la probabilité prédite et `y_z` la cible :

```text
L_sup = 0.5 * [
    BCE(logits_z, y_z)     + DiceLoss(logits_z, y_z)
  + BCE(logits_z+1, y_z+1) + DiceLoss(logits_z+1, y_z+1)
]
L_cons = moyenne[(1 - SoftIoU(p_z, p_z+1)) * IoU(y_z, y_z+1)]
L = L_sup + lambda_cons * L_cons
```

L'idée est de favoriser la continuité lorsque les GT de deux tranches sont
similaires, et de moins la contraindre si elles changent.

**Écart avec [train.md](../FUNERIA/docs/train.md) :** la loss du code n'est pas
une L1 pondérée par les contours. La supervision comprend BCE **et** Dice;
le poids de cohérence reste constant, sans warm-up implémenté.
La page donne aussi un exemple à 20 époques/crop 512, différent des valeurs
par défaut du script.

### 5.5 Checkpoints et inférence

Chaque checkpoint contient `epoch`, `lora` (matrices A/B) et `args`.
Ce n'est pas un modèle SAM complet. Il ne contient pas l'état de l'optimiseur,
du scaler ou des générateurs aléatoires pour reprendre exactement un entraînement.
Il n'y a pas de boucle de validation, d'early stopping ni de « meilleur »
checkpoint sélectionné automatiquement.

[predict_volume_25d.py](../FUNERIA/src/predict_volume_25d.py) :

1. Recharge SAM et injecte puis recharge LoRA.
2. Place l'axe de parcours en première dimension.
3. Utilise une boîte pleine image au démarrage.
4. Prédit une carte de probabilités, avec moyenne mobile inter-coupes
   optionnelle (`ema=0.8` par défaut).
5. Actualise la boîte depuis la prédiction, et réessaie avec des boîtes élargies
   ou pleine image si l'aire est trop faible.
6. Applique éventuellement une fermeture morphologique et écrit un TIFF
   compressé `{0,255}`, avec retour à l'orientation de départ.

`--stride > 1` copie le masque calculé dans les coupes intermédiaires :
ce n'est pas une inférence de chaque coupe. `--z_max` limite la portion traitée.
Le script exige un checkpoint LoRA; il ne fournit pas un mode zéro-shot
directement comparable à cette même chaîne de prédiction.

**Conséquence pour les comparaisons :** les effets de LoRA, de la boîte
propagée, du lissage et du post-traitement sont entremêlés. Il faudra les
évaluer séparément, pas attribuer tout gain éventuel à LoRA.

## 6. Expérimentations et notebooks

### 6.1 Scripts autonomes

| Fichier | Objet | Ce qu'on peut en reprendre / prudence |
|---|---|---|
| [experiments.py](../FUNERIA/scripts/experiments.py) | Recherche aléatoire de pas de grille et confiance, comparaison à la GT par Dice; défaut `sam2.1_b.pt` | Idée d'un balayage de paramètres, mais chaque candidat est essayé sur une coupe aléatoire différente; réglage et évaluation utilisent le même volume |
| [axes_experiments.py](../FUNERIA/scripts/axes_experiments.py) | Comparaison des Dice sur plusieurs coupes selon Z/Y/X | Organisation des évaluations par orientation; chemins, CUDA et heuristiques d'axes à revoir |
| [segment_volume.py](../FUNERIA/scripts/segment_volume.py) | Segmentation binaire séquentielle avec masque d'intensité, export TIFF | Ne pas prendre comme point d'entrée fiable : `prepare_data()` absent et décomposition en 2 valeurs alors que les batches en contiennent 3 |
| [multi_axes.py](../FUNERIA/scripts/multi_axes.py) | Fusion majoritaire, pondérée, par consensus ou confiance locale | Prototype signalé comme problématique en mémoire; appel à `infer_one_projection`, absent du module actuel; pas une fonctionnalité validée |
| [schedule.sh](../FUNERIA/scripts/schedule.sh) | Deux lancements de l'entraînement Hydra | Héritage du squelette; ne débloque pas les méthodes d'entraînement non implémentées |

Le sous-dossier [metrics_experiments](../FUNERIA/scripts/metrics_experiments)
regroupe :

- [exp_grid_vs_boxes.py](../FUNERIA/scripts/metrics_experiments/exp_grid_vs_boxes.py) :
  prompts en grille de points contre boîtes;
- [exp_yolo.py](../FUNERIA/scripts/metrics_experiments/exp_yolo.py) :
  localisation par YOLO et/ou seuillage;
- [exp_25d.py](../FUNERIA/scripts/metrics_experiments/exp_25d.py) :
  2D contre 2.5D, variation du delta, comparaison à une coupe de référence;
- [exp_iou_comparison.py](../FUNERIA/scripts/metrics_experiments/exp_iou_comparison.py) :
  comparaison des méthodes et export de résumés;
- [sam_inference.py](../FUNERIA/scripts/metrics_experiments/sam_inference.py),
  [utils.py](../FUNERIA/scripts/metrics_experiments/utils.py) et
  [config.py](../FUNERIA/scripts/metrics_experiments/config.py) :
  versions locales des helpers et paramètres.

Leurs IoU sont surtout des comparaisons **entre masques de coupes**, pas
entre prédiction et annotation. `match_masks_between_slices` fusionne chaque
ensemble avant comparaison : malgré son nom, il ne fait pas d'appariement
d'instances. Certaines expériences comparent des voisins, d'autres une
coupe fixe aux suivantes; leurs courbes ne mesurent pas exactement la même chose.
Le YOLO préentraîné sert d'heuristique de localisation; le code ne prouve pas
qu'il est un détecteur spécialisé d'urnes.

### 6.2 Carnets d'exploration

Les cellules ont été consultées sans exécuter les notebooks :

| Notebook | Utilité pour la reprise |
|---|---|
| [Base_notebook.ipynb](../FUNERIA/notebooks/Base_notebook.ipynb) | Parcours introductif : données, seuillage, CLAHE, grille, SAM, visualisation et CodeCarbon |
| [Draft_base_notebook.ipynb](../FUNERIA/notebooks/Draft_base_notebook.ipynb) | Inférence par paquets de points/boîtes, déduplication, IoU inter-coupes et SSIM |
| [test_stacking.ipynb](../FUNERIA/notebooks/test_stacking.ipynb) | Exploration la plus large : YOLO, 2.5D, espacements, fusions moyenne/max/médiane, orientations |
| [test.ipynb](../FUNERIA/notebooks/test.ipynb) | Petit essai d'extraction de masques binaires |

Ce sont de bonnes sources d'idées et de figures, pas des pipelines
reproductibles garantis. Par exemple, la cellule « Expérience entraînement »
du carnet d'empilement importe `run_all_experiments` et `compute_metrics`
depuis un module `experiments`, alors que le script actuel de ce nom ne fournit
pas ces fonctions. Les titres des cellules ne suffisent donc pas à prouver
qu'un entraînement est présent ou qu'une exécution complète fonctionne.

## 7. Métriques et résultats déjà présents

### 7.1 Trois questions différentes

| Question | Outils | Interprétation |
|---|---|---|
| Les images voisines se ressemblent-elles ? | [analyze_dataset_metrics.py](../FUNERIA/src/analyze_dataset_metrics.py), [compute_ssim_all_slices.py](../FUNERIA/src/compute_ssim_all_slices.py), [explore_ssim.py](../FUNERIA/notebooks/explore_ssim.py) | SSIM, corrélations, erreurs d'intensité; utiles pour choisir les deltas, pas pour valider une segmentation |
| La prédiction ressemble-t-elle à la GT ? | [compare_tiff_metrics.py](../FUNERIA/src/compare_tiff_metrics.py), IoU GT du module SAM | Qualité de segmentation |
| La prédiction est-elle régulière entre coupes ? | [metrics_interslice_coherence.py](../FUNERIA/src/metrics_interslice_coherence.py), IoU pairwise du module SAM | Continuité; pas une preuve de justesse |

Pour deux masques P et G :

```text
IoU       = intersection(P,G) / union(P,G)
Dice      = 2*TP / (2*TP + FP + FN)
Précision = TP / (TP + FP)
Rappel    = TP / (TP + FN)
```

`compare_tiff_metrics` calcule les compteurs TP/FP/FN sur le volume entier et
peut exporter Dice/IoU par tranche. Le module Hydra agrège des **IoU de coupes** :
ce n'est pas une IoU volumétrique. Une moyenne de ratios n'est pas le ratio
des sommes.

Le SSIM « pairwise » peut comparer toutes les paires de coupes : son coût
croît quadratiquement avec leur nombre. Les artefacts existants dans
[ssim_results](../FUNERIA/ssim_results) ne sont pas des scores de segmentation.

### 7.2 Résultat local retrouvé, non recalculé

La base [mlflow.db](../FUNERIA/mlflow.db), consultée en lecture seule, contient
un run terminé `d83f551b302147089b25e569db7404e3`, associé à l'évaluation des
volumes 640³. Les valeurs enregistrées sont :

| Clé MLflow | Valeur enregistrée | Lecture correcte |
|---|---:|---|
| `test/gt_iou` | 0,253863 | Agrégation des IoU par coupe selon le code actuel; pas une IoU 3D globale |
| `test/pw_iou` | 0,655957 | Cohérence des prédictions voisines, avec la convention du pipeline |
| `test/worst_gt_iou` | 1,000000 | Ne pas interpréter comme le minimum : l'agrégateur est incorrect, voir section 9 |

Le dossier [2026-10-10_16-12-45](../FUNERIA/logs/eval/runs/2026-10-10_16-12-45)
contient la [configuration](../FUNERIA/logs/eval/runs/2026-10-10_16-12-45/.hydra/config.yaml),
le [journal](../FUNERIA/logs/eval/runs/2026-10-10_16-12-45/eval.log) et une
[segmentation TIFF](../FUNERIA/logs/eval/runs/2026-10-10_16-12-45/sam_urn_segmentation.tiff)
dont l'en-tête indique `(640,640,640)` en `uint8`.
La configuration utilise SAM historique, la grille de pas 32 et l'entrée 2.5D.

Un autre run terminé utilise le **même fichier de test comme image et GT** et
enregistre des scores de 1. Il ne constitue pas une preuve de qualité sur
l'urne. Des runs en échec sont aussi présents : un dossier de sortie seul ne
prouve pas la réussite d'une expérience.

**Conclusion :** une trace d'évaluation SAM existe, mais pas une comparaison
SAM/SAM2/LoRA/SanSa validée par cet état des lieux. La mention d'un checkpoint
LoRA à 20 époques dans la documentation n'est pas une preuve de ses performances.

### 7.3 Deux divergences vérifiées sur de petites entrées

Les fonctions existantes ont été appelées sur des tableaux synthétiques :

| Entrée | Comparaison prédiction/GT | Cohérence inter-coupes |
|---|---|---|
| Tableau `uint8` contenant `[0,1,2,3]` | Binarisation : `[0,0,0,0]` | Binarisation : `[False,True,True,True]` |
| Deux masques vides | Dice et IoU = 1 | Dice et IoU = 0 |

Dans le premier cas, le script de comparaison applique `>127` aux entiers
lorsque leur maximum dépasse 1, supposant un encodage 0/255. Il ne peut pas être
appliqué tel quel à tous les masques multi-labels. Cela ne prouve pas que les
TIFF actuels ont ce problème, mais c'est un piège concret pour réutiliser le code.
Les conventions de cas vide doivent aussi être harmonisées avant comparaison.

## 8. Environnements, tests et commandes

### 8.1 Environnement

[pixi.toml](../FUNERIA/pixi.toml) décrit un environnement principal Python 3.10,
PyTorch, Lightning, Hydra, Ultralytics, TIFF, MLflow et CodeCarbon, avec
[pixi.lock](../FUNERIA/pixi.lock) pour verrouiller les résolutions.
Des environnements distincts existent pour le développement, la documentation
et Napari. [requirements.txt](../FUNERIA/requirements.txt),
[environment.yaml](../FUNERIA/environment.yaml) et
[napari-env.yml](../FUNERIA/napari-env.yml) proposent d'autres installations.

Ces déclarations ne sont pas parfaitement équivalentes : versions et index
CUDA diffèrent. `segment_anything`, importé par les scripts LoRA, n'est pas
déclaré explicitement dans les manifestes principaux examinés.
Le [setup.py](../FUNERIA/setup.py) garde des métadonnées de template et une
liste de dépendances minimale.

Lors de cette synthèse, l'interpréteur sélectionné par l'éditeur ne disposait
pas de NumPy; les vérifications numériques ont été réalisées avec l'environnement
Pixi déjà présent, sans installation. Bien sélectionner le noyau Python/Pixi
évite donc de confondre problème d'environnement et problème du projet.

### 8.2 Tests présents, pas certification du pipeline

- [test_redim_urn.py](../FUNERIA/tests/test_redim_urn.py) contient des tests
  pertinents sur crop, métadonnées, lecture compressée, conservation des labels
  et équivalence streaming/padding-redimensionnement.
- [test_custom_transforms.py](../FUNERIA/tests/test_custom_transforms.py),
  [test_resizing.py](../FUNERIA/tests/test_resizing.py),
  [test_datamodules.py](../FUNERIA/tests/test_datamodules.py) et
  [test_imwrite_callback.py](../FUNERIA/tests/test_imwrite_callback.py) couvrent
  des briques de traitement et d'export.
- [test_linear3DSAM_inference.py](../FUNERIA/tests/test_linear3DSAM_inference.py)
  vérifie forme/type de sortie sur des entrées aléatoires, mais dépend de CUDA
  et d'un checkpoint, chargé au niveau du module.
- [test_train.py](../FUNERIA/tests/test_train.py),
  [test_eval.py](../FUNERIA/tests/test_eval.py) et
  [test_sweeps.py](../FUNERIA/tests/test_sweeps.py) gardent des attentes du
  template (entraînement et métriques telles que `test/acc`) qui ne
  correspondent pas au pipeline urne actuel.

Ces tests ont été lus, pas exécutés pour ce document. Il n'a pas été trouvé de
suite dédiée couvrant bout en bout l'entraînement/rechargement LoRA.

### 8.3 Repères d'utilisation

Les commandes suivantes sont des **repères**, non des exécutions réalisées pour
cette synthèse. Elles supposent un environnement installé et activé, et un
terminal placé dans [FUNERIA](../FUNERIA).

```bash
# Evaluation SAM historique avec la configuration actuelle
python src/eval.py trainer=gpu

# Variante 2D : même coupe répétée dans les trois canaux
python src/eval.py trainer=gpu data.use_25d_image=False

# Balayage des espacements du contexte 2.5D
python src/eval.py -m trainer=gpu data.use_25d_image=True data.slice_jump=1,3,5

# Consulter la base configuree actuellement, depuis ce meme dossier
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Le trainer par défaut demande déjà un GPU. Pour une machine sans GPU,
`trainer=cpu` est prévu, avec un coût potentiellement important.
Un essai avec `trainer.limit_test_batches=1` ne produit qu'une segmentation
**partielle** et des métriques partielles : ne pas l'évaluer comme un volume complet.

Pour le fine-tuning, le point d'entrée est
[train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py), avec `--data_dir`,
`--vol`, `--mask`, `--ckpt`, `--out` et les paramètres LoRA.
Il faut d'abord fournir un checkpoint **compatible avec `segment_anything`**,
vérifier les imports et définir un protocole de validation.
Ne pas simplement substituer un fichier SAM2 au checkpoint SAM de ce script.

Après production d'une prédiction complète, de même orientation/forme et avec
une convention de labels vérifiée :

```bash
# Remplacer le chemin de prediction par le TIFF produit
python src/compare_tiff_metrics.py \
  --pred /chemin/vers/prediction.tiff \
  --gt data/SP141_US2187_masks_640.tif \
  --per_slice --axis 0 --save_csv results/metrics_par_coupe.csv

python src/metrics_interslice_coherence.py \
  --pred /chemin/vers/prediction.tiff \
  --axis 0 --save_csv results/coherence.csv
```

Ne pas employer [train.py](../FUNERIA/src/train.py) ou
[segment_volume.py](../FUNERIA/scripts/segment_volume.py) comme raccourcis
opérationnels sans traiter leurs limites décrites ici.

## 9. Ce qui doit être amélioré

Les points suivants sont des **recommandations**, pas des corrections déjà
appliquées. Priorité : d'abord la validité des données et mesures, ensuite
l'apprentissage, puis l'optimisation des performances.

### 9.1 Corrections concrètes avant de comparer les méthodes

| Priorité | Constat dans le code | Impact et correction attendue |
|---|---|---|
| Haute | [sam_module.py](../FUNERIA/src/models/sam_module.py) utilise `MaxMetric` pour agréger les minima de batch nommés `worst_*` | Calcule le maximum des minima, pas le minimum global. Employer un minimum et le tester sur plusieurs batches |
| Haute | Même module : `MeanMetric` reçoit la moyenne de chaque batch | Pondère les batches également, même si le dernier est plus petit. Agréger les valeurs individuelles ou pondérer par le nombre de coupes; distinguer moyenne par coupe et IoU 3D |
| Haute | Même module : première IoU pairwise fixée à 1 | Ajoute une comparaison fictive. Calculer les D-1 vraies paires et garder une convention explicite pour les coupes vides |
| Haute | [compare_tiff_metrics.py](../FUNERIA/src/compare_tiff_metrics.py), [metrics_interslice_coherence.py](../FUNERIA/src/metrics_interslice_coherence.py) et les autres chemins n'ont pas une binarisation unique | Définir les labels d'intérêt, les seuils et le cas vide; partager les fonctions et les tester sur booléens, 0/1, 0/255 et multi-labels |
| Haute | [one_urn_datamodule.py](../FUNERIA/src/data/one_urn_datamodule.py) ne construit aucun jeu train/val; méthodes correspondantes non implémentées | Le squelette Hydra ne permet pas le fine-tuning. Implémenter une voie dédiée seulement si l'on choisit d'y intégrer LoRA |
| Haute | [sam_module.py](../FUNERIA/src/models/sam_module.py) fait une inférence non différentiable, retourne une IoU dans `training_step`, sans optimiseur ni validation effective | Remplir seulement le DataLoader ne suffirait pas : il faut un vrai forward différentiable et une loss minimisable |
| Haute | [train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py) charge les poids avec `strict=False`, en affichant seulement les nombres de clés incompatibles | Un chargement partiel peut passer inaperçu. Vérifier architecture, clés et couverture des poids; refuser une base incompatible |
| Moyenne | [one_urn_datamodule.py](../FUNERIA/src/data/one_urn_datamodule.py) construit le contexte 2.5D le long de l'axe 0, même si l'on extrait ensuite selon X/Y | Le contexte n'est alors pas celui des coupes voisines de l'axe choisi. Réorienter avant l'empilement et tester les trois axes |
| Moyenne | [save_on_disk.py](../FUNERIA/src/utils/imageproc/save_on_disk.py) écrit dans l'ordre de parcours | Pour X/Y, ce n'est plus nécessairement l'ordre ZYX initial. Restaurer l'orientation ou écrire des métadonnées explicites |
| Moyenne | Prétraitement du masque de [sam_utils.py](../FUNERIA/src/sam_utils.py) passe d'abord par le redimensionneur d'image avant le nearest final; ordre padding/normalisation différent dans [predict_volume_25d.py](../FUNERIA/src/predict_volume_25d.py) | Unifier les transformations; utiliser une interpolation de labels à toutes les étapes. La différence de padding concerne surtout les entrées rectangulaires |
| Moyenne | [predict_volume_25d.py](../FUNERIA/src/predict_volume_25d.py) ne restaure pas automatiquement `r`, `alpha`, etc. depuis les `args` sauvegardés | Une valeur d'alpha différente change les prédictions sans nécessairement changer la forme des poids. Valider la configuration contre le checkpoint |
| Moyenne | [train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py) affiche les sommes de loss divisées par `n=1` | L'affichage n'est pas une moyenne, ce qui fausse la lecture des courbes. Compter les batches/exemples correctement |

Les problèmes d'agrégation dépendent du découpage en batches. Par exemple,
640 coupes en batches de 20 n'ont pas de dernier batch plus petit, mais cela
ne corrige ni le mauvais minimum ni la première paire fictive.

### 9.2 Protocole expérimental : le plus important pour la V2

1. **Définir la tâche.** Segmenter quels objets ou matériaux ? Binaire,
   multi-classe ou instances ? Les masques doivent avoir un sens stable entre
   toutes les méthodes; l'union actuelle ne permet pas le comptage d'objets.
2. **Séparer les spécimens.** Idéalement train/validation/test par urne, pas
   un tirage aléatoire de coupes voisines d'une même urne. En 2.5D, des voisins
   peuvent partager directement des canaux. Avec une seule urne, employer des
   blocs espacés et annoncer clairement qu'on ne mesure pas la généralisation
   à d'autres spécimens.
3. **Fixer un protocole de prompts.** Séparer prompts automatiques basés sur
   l'image, prompts humains et boîtes issues de GT. Une évaluation avec boîtes
   GT peut être une référence « oracle », pas une performance automatique.
4. **Réserver la validation au réglage.** Chercher les seuils, aires, EMA ou
   hyperparamètres sur la validation et ne pas les adapter au test.
   Les essais de [experiments.py](../FUNERIA/scripts/experiments.py) ne
   remplissent pas cette condition.
5. **Valider le fine-tuning.** Mesurer Dice/IoU sur validation après chaque
   époque, choisir le checkpoint, ajouter un arrêt anticipé et sauvegarder
   l'état nécessaire à la reprise.
6. **Faire des ablations.** Séparer les gains des poids adaptés, du contexte
   2.5D, des prompts, du lissage et de la morphologie. Garder les mêmes données
   et le même budget de prompts.
7. **Rapporter plusieurs dimensions.** Dice/IoU 3D, métriques par urne/coupe,
   précision/rappel, cas vides, petits objets, continuité, temps et pic mémoire.
   Des métriques de surface seraient utiles avec un espacement physique fiable.
8. **Mesurer la variabilité.** Fixer les graines et répéter les essais
   d'apprentissage; sauvegarder versions, configuration résolue, identité des
   données, poids de base et adaptateurs. Une seule moyenne ne suffit pas.

### 9.3 Mémoire, performance et maintenance

- **Chargement paresseux :** le datamodule Hydra charge les volumes puis crée
  trois canaux pour tout le volume. À 640³ en `float32`, l'image seule occupe
  environ 0,98 Gio et sa version trois canaux environ 2,93 Gio, hors GT,
  temporaires et tenseurs. Former le triplet 2.5D à la demande réduirait ce coût.
- **CLAHE :** le code reconvertit le volume entier en `uint8` à chaque
  itération. Normaliser/convertir les seules coupes nécessaires et ne pas
  tronquer implicitement des intensités 16 bits ou flottantes.
- **TIFF :** prévoir un repli explicite pour les TIFF non mappables du Dataset
  LoRA, et des contrôles complets de forme/orientation, pas seulement de
  profondeur ou de côté de coupe.
- **Région d'intérêt :** rendre le seuil 60 configurable et justifié par
  l'échelle d'intensité. Un seuil brut ne garantit pas le contour de l'urne et
  peut exclure des éléments peu contrastés. Valider aussi le filtre de 5 %
  d'aire, qui peut supprimer des structures légitimes.
- **Réutilisation des embeddings :** mesurer si les appels par paquets de
  prompts ou les tentatives de récupération réencodent la même image; conserver
  l'embedding lorsque l'API le permet. Éviter les allers-retours CPU/GPU
  superflus et profiler avant de vectoriser.
- **Partage des helpers :** centraliser normalisation, axes, génération de
  prompts, binarisation, métriques et export, aujourd'hui recopiés entre
  scripts/notebooks. Préserver les variantes expérimentales comme options.
- **Erreurs explicites :** fermer CodeCarbon dans un `finally`; marquer les
  sorties partielles comme telles; ne pas remplacer silencieusement une
  erreur d'inférence par une coupe vide.
- **Nettoyage ciblé :** archiver les prototypes obsolètes plutôt que les
  présenter comme des commandes prêtes à l'emploi, synchroniser les noms des
  scripts dans la documentation, remplacer les tests hérités inadaptés et
  ajouter des tests CPU indépendants des poids/GPU.

## 10. Quoi reprendre pour Funeria_V2 et SAM2

### 10.1 Carte de réutilisation

| Besoin dans la V2 | Point de départ | Niveau de reprise conseillé |
|---|---|---|
| Géométrie image/masque et TIFF volumineux | [redim_urn.py](../FUNERIA/src/utils/redim_urn.py) + [ses tests](../FUNERIA/tests/test_redim_urn.py) | Réutiliser la logique en conservant les tests et la traçabilité |
| Contexte 2.5D | [image_25d.py](../FUNERIA/src/utils/imageproc/image_25d.py), [dataset_25d.py](../FUNERIA/src/dataset_25d.py) | Mutualiser, rendre l'axe/delta explicites, former les canaux à la demande |
| Prompts en grille et masques de ROI | [sam_module.py](../FUNERIA/src/models/sam_module.py) | Extraire les helpers indépendants du modèle; rendre les heuristiques configurables |
| Adaptateurs de bas rang | [lora.py](../FUNERIA/src/lora.py) | Reprendre le principe; vérifier les couches ciblées et les gradients pour le nouveau modèle |
| Entraînement sur couples de coupes | [train_sam_lora_25d.py](../FUNERIA/src/train_sam_lora_25d.py) | Reprendre la structure de supervision/cohérence, pas ses lacunes de validation |
| Inférence avec contexte inter-coupes | [predict_volume_25d.py](../FUNERIA/src/predict_volume_25d.py) | Conserver comme expérience de propagation de boîte; pas comme référence SAM2 vidéo |
| Évaluation | [compare_tiff_metrics.py](../FUNERIA/src/compare_tiff_metrics.py), [metrics_interslice_coherence.py](../FUNERIA/src/metrics_interslice_coherence.py) | Unifier conventions et tests avant d'utiliser les chiffres |
| Export et suivi | [save_on_disk.py](../FUNERIA/src/utils/imageproc/save_on_disk.py), [eval.py](../FUNERIA/src/eval.py), [configs/](../FUNERIA/configs) | Garder les bonnes pratiques; découpler modèle, évaluation et logger |
| Idées d'ablations et de figures | [notebooks/](../FUNERIA/notebooks), [metrics_experiments/](../FUNERIA/scripts/metrics_experiments) | Extraire des expériences déterministes, sans recopier tout le code |

### 10.2 Passage à SAM2 : ordre de travail recommandé

1. **Figer une référence SAM historique fiable** : même jeu de test,
   orientation/labels contrôlés, métriques corrigées et prompts documentés.
2. **Ajouter SAM2 en inférence image, sans adaptation**, derrière une interface
   commune d'entrée/sortie. Ne pas confondre prise en charge d'un checkpoint
   par Ultralytics et compatibilité avec les scripts `segment_anything`.
3. **Comparer séparément 2D et 2.5D**, puis éventuellement une voie séquentielle
   utilisant le prédicteur vidéo/mémoire de SAM2. Traiter des coupes comme des
   frames est une hypothèse expérimentale à tester, pas une équivalence
   garantie entre volume CT et vidéo.
4. **Adapter les poids avec LoRA** seulement après cette référence :
   identifier les projections du nouvel encodeur, vérifier les paramètres
   réellement entraînables et les gradients, puis valider sauvegarde et recharge.
   Les anciens adaptateurs SAM ViT-B ne sont pas supposés transférables à SAM2.
5. **Introduire SanSa après identification précise de la méthode** et de son
   implémentation de référence; comparer avec les mêmes données, prompts,
   budgets et métriques.

Ces étapes sont une proposition de reprise, **pas des fonctionnalités ajoutées**.
Le principal acquis de FUNERIA est un ensemble de briques utiles de préparation,
prompting, segmentation 2.5D et suivi d'expériences. La priorité n'est pas de
tout réécrire : c'est de conserver ces briques en séparant clairement
**données → modèle/prompts → prédiction → évaluation**, pour que les futures
différences de scores soient réellement attribuables à la méthode comparée.
