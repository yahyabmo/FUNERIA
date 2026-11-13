# FUNERIA V2 — segmentation guidée et découverte automatique

FUNERIA V2 est un projet Python de segmentation de volumes TIFF d'urnes, destiné à
expérimenter la segmentation de fragments osseux avec **SAM2** et **SAM3-PVS**.
La version du paquet est **0.1.0**.

Le principe du parcours guidé est de définir une région et de fournir des indications
(points, boîtes ou masques 2D) sur une coupe d'ancrage. Le moteur propage ensuite
la segmentation dans les deux directions de l'axe Z. Si des annotations sont
disponibles, les prédictions peuvent être évaluées avec Dice, IoU, précision et rappel.
Ce n'est pas une détection automatique de tous les fragments de l'urne.

Un mode distinct **SAM2 automatique par coupe** recherche des régions avec une
grille de points issue de l'image, sans prompts d'annotation ni ancrage :
`python -m funeria.automatic`. Il produit une union binaire sans suivi
d'identités 3D ; la découverte exhaustive et la qualité ne sont pas garanties.

**Pour installer et lancer le projet pas à pas : [Guide de lancement](LANCEMENT.md).**

## Lancer une run

Depuis la racine du dépôt, avec l'environnement installé :

```bash
.venv/bin/python -m src.funeria.experiment --list         # Choisir un profil
.venv/bin/python -m src.funeria.experiment guided_masks   # Calcul + rapport HTML
```

Ajouter `--plan` pour vérifier sans calcul. Remplacer `guided_masks` par
`guided_sweep`, `cubes_pilot`, `cubes_half_urn`, `rapid` ou `automatic`.
**Le contrôle `guided_masks` n'utilise pas de cubes : il suit des masques GT.**
La console indique la sortie et le rapport. [Options et variantes YAML](docs/EXPERIMENTS.md).

Pour ouvrir une run déjà calculée dans Napari, avec ses supports/cubes réels :

```bash
.venv-napari/bin/python -m src.funeria.visualize runs/guided_client_20261106 --overlays --z 80
```

**Environnements Napari et développement complet (toutes les bibliothèques) :
[procédures d'installation](docs/INSTALLATION.md#parcours-actuels--napari-et-développement-complet).**

## Fonctionnalités

- [Protocoles zero-shot E0–E5](docs/PROPAGATION.md) : initialisations multi-Z,
  corrections à budget fixé, directions et cycles, baseline XY et diagnostics d'instances.
- [Rapport visuel des résultats](docs/PROPAGATION.md#après-la-campagne--ouvrir-le-rapport-visuel) :
  `python -m funeria.analytics runs/propagation --latest --report`, avec métriques
  expliquées, courbes et aperçus des erreurs, sans relancer SAM.
- Lecture de volumes TIFF, sélection d'un crop et gestion explicite des coordonnées.
- Prétraitement des intensités et conversion des coupes en RGB8 pour les modèles.
- Backends interchangeables : `toy` pour les tests CPU, `sam2` et `sam3_pvs`.
- SAM2 image automatique via une CLI séparée : grille sur chaque coupe,
  filtres explicites et union NumPy/TIFF ; aucun état vidéo accumulé.
- Lanceur d'expériences : sélection de région et d'objets, préparation des prompts,
  exécution d'un cas ou d'une campagne de variantes.
- [Proposeur U-Net + SAM2](LANCEMENT.md#pré-segmenter-avec-un-u-net-tous-les-p-plans-puis-sam2) :
  un U-Net segmente un plan sur P, chaque fragment devient une boîte SAM2 propagée,
  puis les doublons sont fusionnés sous un seul ID ; visualisation Napari dédiée et
  [rapport du 13 novembre](docs/presentations/rapport_unet_sam2_FUNERIA.pdf).
- Export des masques et instances en NumPy/TIFF, métriques globales et par coupe.
- Traçabilité locale des paramètres, versions, ressources et erreurs ; MLflow facultatif.
- Briques LoRA disponibles, sans chaîne complète d'entraînement SAM.

## Prérequis

Le cœur nécessite **Python 3.10 ou supérieur**. Il fonctionne sans GPU ni PyTorch
avec le backend `toy`. Les modèles SAM nécessitent leurs dépendances et checkpoints
officiels ; SAM3 demande notamment un environnement Python plus récent et l'adaptateur
actuel est limité à CUDA:0. Voir [Installation](docs/INSTALLATION.md).

Les données réelles et les poids doivent être fournis séparément : leur présence
sur une machine de travail ne garantit pas qu'ils accompagnent une copie du projet.

## Démarrage sans GPU

Depuis la racine du projet, avec des dossiers de sortie encore inexistants :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m funeria.demo --output examples/demo_quickstart
python -m funeria.predict --config configs/demo.yaml \
  --manifest examples/demo_quickstart/manifest.yaml --output runs/demo_quickstart
python -m pytest -q
```

Sous PowerShell, l'activation est `.venv\Scripts\Activate.ps1`.
Le cœur peut être testé sans PyTorch. Les tests LoRA/adaptateurs nécessitant PyTorch sont alors sautés.
Le backend `toy` est un seuil avec association de composantes connexes : **ce n'est pas SAM**.
La démo sert uniquement à vérifier lecture, coordonnées, propagation bidirectionnelle,
écriture et métriques. Son score ne doit pas être utilisé comme résultat sur FUNERIA.
Les dossiers de démo et de résultats doivent être neufs ; aucune sortie existante n'est écrasée.

## Architecture

```text
configs/                  Configurations YAML : demo, sam2, sam3, experiment
data/                     Volumes et annotations locaux
checkpoints/              Poids des modèles à fournir séparément
external/                 Dépôts SAM installés localement
examples/                 Exemples de manifeste et prompts à adapter
runs/                     Résultats des inférences et campagnes
src/funeria/
  contracts.py            Objets échangés et protocole d'un backend
  geometry.py             Crop et conversion des coordonnées
  preprocessing.py        Fenêtrage fixe par épisode ; gris -> RGB8
  prompts.py              Points, boîtes et supports 2D autorisés
  labels.py               Labels discrets et zone de validité
  metrics.py              TP/FP/FN/TN, Dice, IoU, précision, rappel
  evaluation.py           Métriques des prédictions enregistrées
  runner.py               Orchestration, sans détails des modèles
  predict.py              CLI YAML
  automatic.py            CLI SAM2 image : découverte indépendante par coupe
  visualize.py            CLI Napari : image, prédictions et désaccord facultatif
  experiment.py           CLI commune aux expériences et campagnes de tous les moteurs
  experiments/            Régions, sélection, préparation, exécution, synthèse
  hydra_app.py            Même moteur, configuration Hydra
  hydra_experiment.py     Campagnes via Hydra, facultatif
  inventory.py            Inventaire des séries TIFF
  demo.py                 Générateur synthétique de test
  analytics.py            Aire/cohérence par coupe, graphique facultatif
  io/                     TIFF, manifeste, JSON, stockage, export
  backends/               toy, SAM2, SAM3-PVS et cache de tenseurs
  tracking/               Provenance, ressources, MLflow facultatif
  training/               LoRA, sauvegarde et perte masquée ; pas de trainer SAM
  conf/                   Configurations Hydra installées avec le paquet
tests/                   Tests unitaires, de chaîne et d'intégration opt-in
docs/                    Contrats, installation, limites, sources et avancement
```

Ordre de lecture suggéré : `runner.py` → `contracts.py` → `geometry.py` →
`io/tiff.py` → un fichier de `backends/` → `evaluation.py`.
Les tests imposent une limite de 220 lignes par module source.
Les variables et noms de fonctions sont en anglais ; les commentaires et la documentation sont en français.

## Passer à vos données

```bash
python -m funeria.inventory /chemin/FUNERIA/data --output inventory.json
```

Créer ensuite votre manifeste, en adaptant `examples/manifest.example.yaml` et
`examples/prompts.example.json`. **Toutes les dimensions et coordonnées de ces exemples sont fictives.**
Le manifeste ne peut pas être rempli automatiquement : la signification des labels,
l'identité des urnes et la validité des annotations nécessitent une confirmation humaine.

Les chemins du manifeste sont relatifs à celui-ci. Les chemins de la configuration d'exécution
(manifeste, checkpoint, sortie) sont relatifs au répertoire de lancement.
Commencer par un seul petit crop, un axe Z et un seul fragment. Vérifier visuellement
image et annotation avant d'interpréter des métriques.

## Modèles SAM

Installer les dépendances et les checkpoints officiels selon [INSTALLATION](docs/INSTALLATION.md).
Aucun checkpoint, code tiers complet, jeton ou fichier d'urne n'est inclus dans cette archive.
Éditer `configs/sam2.yaml` ou `configs/sam3.yaml`, puis :

```bash
python -m funeria.predict --config configs/sam2.yaml --output runs/sam2_first
python -m funeria.predict --config configs/sam3.yaml --output runs/sam3_first
```

Les deux utilisent le même lecteur, les mêmes prompts et le même évaluateur.
Pour choisir le matériel sans éditer le YAML, ajouter `--device cpu` ou
`--device cuda` à la commande SAM2. Le CPU utilise `precision: float32`.
SAM3-PVS reste limité au GPU dans cet adaptateur. Le
[guide de lancement](LANCEMENT.md) détaille les installations PyTorch CPU/CUDA
et les trois fichiers `requirements*.txt`.
Les configurations initiales diffèrent en précision numérique (`float32` pour SAM2,
`bfloat16` pour SAM3) : ce sont des points de départ d'intégration. Fixer et annoncer
une politique de précision commune avant une comparaison contrôlée.
SAM3 signifie ici **SAM3-PVS**, pas la détection par texte PCS et pas SAM3.1.
L'adaptateur SAM3 actuel est limité à CUDA:0. Un échec d'import ou de checkpoint provoque
une erreur : il n'est jamais remplacé silencieusement par le backend de test.
Le TIFF n'est pas encodé en JPEG/MP4 ; le passage du gris vers RGB8 est néanmoins une
quantification explicite. Les transformations de modèle restent propres à chaque famille.

## Découverte SAM2 automatique, comparable au parcours SAM V1

Après installation de SAM2, depuis la racine V2 avec les données réduites
640³ du dossier historique voisin :

```bash
# Contrôle de trois coupes ; fin exclusive, sortie neuve.
python -m funeria.automatic --config configs/sam2_automatic_640.yaml \
  --z 319 322 --output runs/comparison_640/sam2_automatic_preview

# Urne entière, à lancer séparément une fois le contrôle relu.
python -m funeria.automatic --config configs/sam2_automatic_640.yaml \
  --output runs/comparison_640/sam2_automatic_full
```

Adapter [la configuration](configs/sam2_automatic_640.yaml) et le
[manifeste](examples/manifest_SP141_US2187_640.yaml) pour d'autres données.
Ce parcours ne lit ni prompts ni annotation. Il ne passe pas par le runner
vidéo, Hydra ou le lanceur `experiment`. Même grille/ROI/filtres d'aire que
SAM V1, mais prétraitements et modèles différents : pas de garantie de gain.
Les propositions ne sont pas des identités anatomiques ; seules leurs unions
sont enregistrées. Les métriques sont explicitement non évaluées.
Voir le [comparatif et la visualisation Napari](docs/MIGRATION_V2.md).

## Exploration par cubes avec mémoire des objets — expérimental

Un nouveau parcours séparé combine découverte automatique, propagation SAM2
selon plusieurs axes et registre global d'identifiants entre cubes chevauchants.
Les identités reposent sur des preuves de recouvrement, pas sur une ressemblance
entre régions disjointes. Les cas ambigus sont enregistrés sans fusion automatique.

```bash
python -m funeria.cube_discovery --config configs/sam2_cubes_640.yaml --check-only
python -m funeria.cube_discovery --config configs/sam2_cubes_640.yaml \
  --output runs/cubes_first
```

La configuration commence sur deux petits cubes, pas sur l'urne entière.
Lire [le fonctionnement, les limites et la visualisation](docs/DECOUVERTE_CUBES.md)
avant d'agrandir la région. Ce mode ne remplace pas la comparaison automatique
SAM1/SAM2 existante et ne revendique pas une validation anatomique.

## Visualiser et comparer avec Napari

Dans un environnement Napari fonctionnel où le paquet est installé
(`python -m pip install -e ".[visualization]"` pour installer aussi Napari/Qt) :

```bash
python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" ../FUNERIA/logs/eval/runs/presentation_sam_640/sam_urn_segmentation.tiff \
  --prediction "SAM2 automatique" runs/comparison_640/sam2_automatic_full \
  --z 320 --disagreement
```

Répéter `--prediction NOM CHEMIN` pour choisir les résultats ; un run V2 ouvre
son union, un fichier TIFF/NPY ouvre directement ses labels. Au lieu du
manifeste, `--image CHEMIN --axes ZYX` déclare une image source.
Les TIFF doivent être mappables, les NPY scalaires 3D, les labels entiers
non négatifs. Les axes des prédictions sont ZYX.
Les crops V2 sont alignés via leurs métadonnées ; seule la région commune
est affichée et les coordonnées restent globales en voxels.
Sans sidecar, un fichier doit couvrir toute la grille source ; son origine
physique n'est pas vérifiable automatiquement.

Ajouter `--check-only` pour contrôler les entrées sans interface graphique.
`--disagreement` exige deux prédictions et compare leur premier plan, pas
leurs identités ni leur qualité. La première prédiction est visible au
démarrage ; activer les autres dans le panneau des couches.
La commande installée `funeria-visualize` est équivalente après réinstallation
editable du paquet. Voir [le guide](LANCEMENT.md) pour l'environnement séparé.

## Lanceur d'expériences

Pour travailler sur les données réelles, l'entrée recommandée est
`python -m funeria.experiment`, après installation du paquet.
Elle utilise par défaut [configs/experiment.yaml](configs/experiment.yaml).
Depuis la racine du projet, vérifier d'abord le manifeste, le masque source et
la configuration du moteur dans ce fichier.

```bash
# Vérifier la géométrie et estimer le stockage, sans lire les pixels ni lancer SAM.
python -m funeria.experiment --plan --set region.depth=4 objects.count=4

# Préparer les entrées et les prompts, sans lancer SAM.
python -m funeria.experiment --prepare-only --set region.depth=4 objects.count=4

# Exécuter une première petite expérience.
python -m funeria.experiment --set region.depth=4 objects.count=4

# Exécuter six variantes séquentiellement.
python -m funeria.experiment --sweep region.depth=4,12,80 objects.count=4,12
```

Les modes `gt_points` et `gt_boxes` construisent les indications depuis le masque
sur la coupe d'ancrage : il s'agit de segmentation guidée par la vérité terrain.
`objects.count` limite les labels admissibles présents sur cette coupe, pas tous
les objets du volume. Chaque campagne produit une synthèse et des dossiers de run
dans `runs/experiments/`. Aucune sortie existante n'est écrasée.

Voir le [guide de lancement](LANCEMENT.md) pour les étapes complètes et
le [guide des expériences](docs/EXPERIMENTS.md) pour tous les paramètres.

## Workflow Hydra

```bash
python -m pip install -e ".[workflow]"
python -m funeria.hydra_app backend=toy
```

Pour SAM2, cette configuration principale ajoute le package SAM2 au chemin de recherche Hydra :

```bash
python -m funeria.hydra_app --config-name sam2_predict \
  manifest=metadata/my_episode.yaml \
  backend.checkpoint=/chemin/sam2.1_hiera_base_plus.pt \
  preprocessing.mode=percentile +preprocessing.percentiles=[1,99]
```

Pour SAM3 :

```bash
python -m funeria.hydra_app backend=sam3 \
  manifest=metadata/my_episode.yaml backend.checkpoint=/chemin/sam3.pt \
  preprocessing.mode=percentile +preprocessing.percentiles=[1,99]
```

Choisir un prétraitement explicite : celui du quickstart est un réglage de démo, pas un réglage
validé pour les urnes. Le runner ne réinitialise pas l'état global Hydra.
Le CLI YAML reste disponible pour déboguer indépendamment du framework.

MLflow est désactivé par défaut. Pour l'activer : installer `.[tracking]`, régler `tracking.enabled`
et `tracking.uri`. Seuls paramètres, métriques et petits artefacts locaux sont journalisés,
pas les volumes/checkpoints/masques de support automatiquement.

## Sorties

```text
run_status.json           running / completed / failed
config_resolved.yaml      Paramètres effectivement utilisés
manifest_snapshot.json    Description de l'épisode
prompts_snapshot.json     Indications autorisées et leur origine
preprocessing.json        Fenêtrage réellement appliqué
backend.json              Famille, checkpoint, options et précision
provenance.json           Versions, empreintes, sources externes installées
resources.json            RSS échantillonnée, mémoire CUDA, temps par phase
metrics_3d.json           Comptes globaux ; résultats query/support/all séparés
metrics_slices.csv        Résultats par index Z GLOBAL et par objet
predictions/
  object_masks.npy        [objet, Z, Y, X], uint8 0/1
  union.npy / union.tif   [Z, Y, X], uint8 0/1
  instances.npy / .tif    [Z, Y, X], uint32, identifiants d'objet
  logits.npy             Facultatif ; activé par prediction.save_logits
  metadata.json          Crop, identités, seuil, chevauchements, complétude
  geometry.json          Métadonnées pour replacer les TIFF
```

Les voxels hors crop **n'ont pas été prédits**. `restore_to_source_grid` dans `io/export.py`
peut replacer le crop sur la grille canonique ZYX du TIFF source ; il écrit aussi un volume de couverture.
Ce n'est pas une inversion de transformations inconnues antérieures au TIFF fourni.

Recalcul indépendant des métriques et analytics :

```bash
python -m funeria.evaluate --manifest examples/demo_quickstart/manifest.yaml \
  --predictions runs/demo_quickstart/predictions --output runs/demo_quickstart_reevaluation
python -m funeria.analytics runs/demo_quickstart --output runs/demo_quickstart_analytics
# Ajouter --plot après installation de l'extra plots.
```

## Limites à connaître avant une expérience

La v0.1 traite un épisode explicitement délimité, sans resampling spatial, avec un crop XY fixe.
Dans le parcours vidéo guidé, tous les objets sont indiqués sur la même coupe
d'ancrage et propagés dans deux états indépendants.
Les supports peuvent être des points, des boîtes ou des masques 2D. Pas d'ajout interactif
après propagation, ni de découverte de nouveaux fragments dans ce parcours,
ni de fusion multi-axes ou de blocs. Le mode image automatique distinct recherche
des régions sur chaque coupe mais ne garantit pas une découverte exhaustive.

La mémoire **des images** est bornée par un petit cache ; celle **des états SAM** ne l'est pas.
La limite `prediction.max_frames=128` est un garde-fou modifiable, pas une garantie anti-OOM.
La séparation train/dev/test est déclarative : ce paquet ne crée pas de split automatique.
Avec une seule urne, des tests sur d'autres régions ne démontrent pas le transfert à une nouvelle urne.

Les briques `training/` permettent de préparer LoRA mais ne réalisent pas l'entraînement SAM.
Ne pas appeler un prédicteur sous `inference_mode/no_grad` pour apprendre l'encodeur.
Voir [EXTENSIONS](docs/EXTENSIONS.md) pour raccorder un vrai forward différentiable puis Lightning.

Lire [CONTRATS](docs/CONTRATS.md) avant de changer les coordonnées ou les métriques,
et [VALIDATION](docs/VALIDATION.md) pour distinguer exactement les contrôles exécutés des essais restants.

## Documentation

| Document | Contenu |
|---|---|
| [Lancement](LANCEMENT.md) | Installation, premier run CPU, données réelles et dépannage |
| [Migration V2 et SAM2](docs/MIGRATION_V2.md) | Évolution depuis la V1, travail intégré et validation CPU/GPU |
| [Installation](docs/INSTALLATION.md) | Dépendances SAM, checkpoints, tests d'intégration |
| [Expériences](docs/EXPERIMENTS.md) | Paramètres du lanceur, sélection des cibles et campagnes |
| [Contrats](docs/CONTRATS.md) | Formats, coordonnées et règles d'évaluation |
| [Validation](docs/VALIDATION.md) | Contrôles et limites de la validation initiale |
| [Validation des expériences](docs/EXPERIMENTS_VALIDATION.md) | Contrôles du lanceur d'expériences |
| [Extensions](docs/EXTENSIONS.md) | Pistes d'intégration et briques d'entraînement |
| [Sources](docs/SOURCES.md) | Références des interfaces externes |
# Funeria_explore
# Funeria_explore
