# FUNERIA V2 — première implémentation modulaire

Version **0.1.0**, 11 octobre 2026. Paquet autonome à intégrer dans une branche V2,
sans écraser les fichiers V1. Il contient une chaîne exécutable, pas uniquement des classes vides.

**Ce qui a été exécuté ici :** tests CPU, démo synthétique de bout en bout, validation des adaptateurs
avec des doubles de test, tests de la brique LoRA sur de petits réseaux.
**Ce qui n'a pas été exécuté ici :** réseaux SAM avec checkpoints, essais sur vos urnes,
Hydra et service MLflow. Les tests optionnels signalent explicitement leurs prérequis absents.
Les interfaces SAM ont été consultées dans les dépôts officiels ; voir [SOURCES](docs/SOURCES.md).

## Démarrage sans GPU

Depuis la racine décompressée :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m funeria.demo --output examples/demo
python -m funeria.predict --config configs/demo.yaml --output runs/demo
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
configs/                  Configurations YAML simples : demo, sam2, sam3
examples/                 Exemples de manifeste et prompts à adapter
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
  hydra_app.py            Même moteur, configuration Hydra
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
Les configurations initiales diffèrent en précision numérique (`float32` pour SAM2,
`bfloat16` pour SAM3) : ce sont des points de départ d'intégration. Fixer et annoncer
une politique de précision commune avant une comparaison contrôlée.
SAM3 signifie ici **SAM3-PVS**, pas la détection par texte PCS et pas SAM3.1.
L'adaptateur SAM3 actuel est limité à CUDA:0. Un échec d'import ou de checkpoint provoque
une erreur : il n'est jamais remplacé silencieusement par le backend de test.
Le TIFF n'est pas encodé en JPEG/MP4 ; le passage du gris vers RGB8 est néanmoins une
quantification explicite. Les transformations de modèle restent propres à chaque famille.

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
python -m funeria.evaluate --manifest examples/demo/manifest.yaml \
  --predictions runs/demo/predictions --output runs/demo_reevaluation
python -m funeria.analytics runs/demo --output runs/demo_analytics
# Ajouter --plot après installation de l'extra plots.
```

## Limites à connaître avant une expérience

La v0.1 traite un épisode explicitement délimité, sans resampling spatial, avec un crop XY fixe.
Tous les objets sont indiqués sur la même coupe d'ancrage et propagés dans deux états indépendants.
Les supports peuvent être des points, des boîtes ou des masques 2D. Pas d'ajout interactif
après propagation, ni de découverte exhaustive des fragments, ni de fusion multi-axes ou de blocs.

La mémoire **des images** est bornée par un petit cache ; celle **des états SAM** ne l'est pas.
La limite `prediction.max_frames=128` est un garde-fou modifiable, pas une garantie anti-OOM.
La séparation train/dev/test est déclarative : ce paquet ne crée pas de split automatique.
Avec une seule urne, des tests sur d'autres régions ne démontrent pas le transfert à une nouvelle urne.

Les briques `training/` permettent de préparer LoRA mais ne réalisent pas l'entraînement SAM.
Ne pas appeler un prédicteur sous `inference_mode/no_grad` pour apprendre l'encodeur.
Voir [EXTENSIONS](docs/EXTENSIONS.md) pour raccorder un vrai forward différentiable puis Lightning.

Lire [CONTRATS](docs/CONTRATS.md) avant de changer les coordonnées ou les métriques,
et [VALIDATION](docs/VALIDATION.md) pour distinguer exactement les contrôles exécutés des essais restants.
# Funeria_explore
