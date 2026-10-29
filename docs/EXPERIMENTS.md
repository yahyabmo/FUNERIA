# FUNERIA — un lanceur pour les expériences

Pour les initialisations multi-Z, corrections à budget fixé, propagation
directionnelle, cycles et diagnostics d'instances, voir les
[protocoles zero-shot E0–E5](PROPAGATION.md) et leur
[configuration commune](../configs/propagation.yaml).

Cette extension remplace le workflow fondé sur des préparateurs spécifiques à chaque exemple.
Elle s'ajoute au paquet V2 livré précédemment. Elle ne remplace ni les backends SAM,
ni le lecteur TIFF, ni le runner, ni vos configurations de modèles, ni le manifeste source.

## Installation unique

Décompresser le contenu de l'archive **à la racine de Funeria_V2**, avec fusion des dossiers.
L'archive est une extension, pas un projet autonome. `src/funeria/runner.py` doit déjà exister.
Tous les chemins de l'archive sont nouveaux par rapport à la livraison initiale.
Ne pas remplacer votre dépôt par ce dossier. Conserver votre `.venv`, `external/`, checkpoints et données.

Depuis la racine, utiliser votre environnement fonctionnel. L'entrée principale n'a pas de nouvelle
bibliothèque obligatoire : elle utilise celles du cœur V2 (NumPy, PyYAML, SciPy, tifffile…).

```bash
source .venv/bin/activate
python -m src.funeria.experiment --help
```

`python -m funeria.experiment` est équivalent lorsque le paquet a été installé en editable.
Les imports internes sont relatifs ; l'inférence enfant utilise le même espace de noms et le même Python.

## Configuration : à renseigner une fois

Le fichier `configs/experiment.yaml` contient les valeurs communes. Vérifier au début :

```yaml
source:
  manifest: examples/manifest_SP141_US2187_inference.yaml
  mask: data/SP141_US2187_masks.tif
engine_config: configs/sam2.yaml
```

Le manifeste source reste la référence pour l'identité de l'urne, ses dimensions, ses axes,
les annotations et leur validité. Le launcher remplace **dans une copie générée** le crop, l'ancrage,
les prompts et les cibles de l'épisode. Ne pas modifier le manifeste source pour chaque run.
Les chemins de cette configuration sont relatifs au répertoire de lancement. Les chemins internes
au manifeste conservent la convention existante : relatifs au manifeste source.

Le `engine_config` est votre fichier modèle **déjà fonctionnel**, avec vos chemins de poids et device.
Ce lanceur ne réinstalle ni SAM, ni Hydra, ni PyTorch et ne télécharge pas de checkpoint.

## Un run

```bash
python -m src.funeria.experiment --set region.depth=80 objects.count=12
```

Cela utilise `configs/experiment.yaml` (configuration par défaut), sélectionne 80 coupes consécutives
centrées sur `region.center_z`, et au plus 12 labels admissibles sur la coupe d'ancrage.
Avec `y: null` et `x: null`, chaque coupe est entière : aucun crop XY implicite.

Exemples de modifications du même point d'entrée :

```bash
python -m src.funeria.experiment --set region.depth=4 objects.count=4
python -m src.funeria.experiment --set region.depth=12 region.center_z=800 objects.count=6
python -m src.funeria.experiment --set region.depth=80 'region.y=[200,1500]' 'region.x=[100,1700]'
```

Ce sont des variations de configuration ; aucun fichier Python ou manifeste supplémentaire à écrire.
`objects.count=null` signifie tous les labels **admissibles sur l'ancrage**, pas tous les os de l'urne.
La limite d'aire s'applique encore : choisir `objects.min_area=1` pour ne pas filtrer par taille.
Si moins de N labels sont admissibles, le nombre effectif est enregistré ; `require_count=true` impose N.
Les voxels hors région ne sont pas des prédictions de fond.

## Plusieurs expériences, une commande

```bash
python -m src.funeria.experiment \
  --sweep region.depth=4,12,80 objects.count=4,12
```

Cela construit six configurations : 4/4, 4/12, 12/4, 12/12, 80/4, 80/12 (coupes/objets demandés).
L'exécution est séquentielle. Chaque inférence utilise un processus neuf : pas de mémoire SAM partagée,
pas de réutilisation accidentelle de l'état Hydra. Le coût de rechargement du modèle existe à chaque run.
Les paramètres `--set` constituent les valeurs communes ; `--sweep` varie les axes désignés.
En cas de `--set` et `--sweep` sur la même clé, le sweep détermine les valeurs de cette clé.

Le même balayage peut être enregistré dans le fichier YAML :

```yaml
sweep:
  region.depth: [4, 12, 80]
  objects.count: [4, 12]
cases: []
```

Puis `python -m src.funeria.experiment` suffit. Ne pas laisser un sweep non vide pour lancer ensuite
un run unique sans l'avoir retiré du YAML : la configuration enregistrée reste appliquée.

Pour des structures précises, non cartésiennes, utiliser `cases` **à la place** de `sweep` :

```yaml
sweep: {}
cases:
  - name: rapide
    overrides:
      region.depth: 4
      objects.count: 4
  - name: intermediaire
    overrides:
      region.depth: 12
      objects.count: 6
  - name: large
    overrides:
      region.depth: 80
      objects.count: 12
```

Les overrides d'un cas utilisent des clés pointées. Les `--set` explicites ont priorité sur ces cas.
Les sorties `output` sont communes à toute une campagne ; changer la région ou le backend ne change pas
silencieusement le dossier de campagne.

## Géométrie et ancrage

- `region.mode=centered` : intervalle `[center_z - depth//2, début + depth[`, ancrage au centre.
- `region.mode=bounds` et `region.z_bounds=[a,b]` : intervalle explicite, ancrage au milieu par défaut.
- `region.mode=full` : toute la profondeur Z ; Y et X restent configurables.
- `region.anchor_z` : ancrage explicite, sinon règle ci-dessus. Pour centered, `center_z=null` hérite du manifeste.

Aucune troncature automatique aux bords. Une région hors volume provoque une erreur claire.
Le nombre de frames autorisé par le runner est synchronisé avec le crop : inutile d'éditer en parallèle
`prediction.max_frames` du modèle. `limits.max_frames` est un plafond supplémentaire facultatif.
`full` ne réalise PAS de découpage, ni de fusion de blocs et ne garantit pas la faisabilité mémoire.

## Stratégies de prompts

`objects.mode` choisit une brique :

| Mode | Comportement |
|---|---|
| `gt_points` | Un point intérieur par label sélectionné, depuis le masque à l'ancrage |
| `gt_boxes` | Une boîte 2D par label sélectionné, depuis le masque à l'ancrage |
| `existing` | Conserver le fichier de prompts du manifeste, sans sélection automatique |

En `existing`, `count`, `min_area`, `selection` et `ids` ne modifient pas le fichier : tous les prompts
sont conservés. Changer la région ou l'ancrage doit rester compatible avec leurs coordonnées.
Les supports en masques 2D existants restent possibles via ce mode.

Pour les modes GT, `objects.selection` vaut `spatial`, `largest`, `random` ou `ids`.
La méthode spatiale commence par la plus grande région, puis choisit les centres les plus éloignés
normalisés par hauteur/largeur. Les points SAM sont ensuite pris **dans** les objets via une transformée
de distance au fond ; ils ne sont pas placés naïvement au centroïde.

```bash
python -m src.funeria.experiment --set objects.selection=ids 'objects.ids=[20,110,221]' objects.count=null
```

Avec les mêmes ancrage, crop XY, paramètres et seed, une sélection de 4 objets est le préfixe
de celle de 12 objets pour spatial/largest/random. Changer seulement la profondeur ne change pas ces prompts.
Le masque sur les autres coupes n'est pas utilisé pour choisir les objets ou leurs coordonnées.
La signature des prompts est enregistrée, pour vérifier les comparaisons.

**Protocole scientifique :** les modes `gt_points`/`gt_boxes` utilisent une localisation fournie par la
vérité terrain. C'est une segmentation guidée avec modèle gelé, pas une détection autonome des os.
Les identifiants sont des valeurs du masque, pas une validation anatomique des fragments.
Les objects absents de l'ancrage ne sont pas des cibles automatiques de ce run.

## Évaluation

`evaluation.mode=inherit` évalue seulement si le manifeste contient une annotation.
`none` désactive l'évaluation, `prompted` l'exige et échoue si l'annotation n'est pas déclarée.
Aucun changement automatique de `exhaustive` ou de `validity` n'est effectué.
Une référence partielle conserve son volume de validité. Les supports sont sélectionnés dans la région valide.

`objects.label_policy=positive` reprend la convention de vos exemples : 0=fond, valeurs positives=os,
et ignore explicite hérité. Cela doit être une convention validée par l'équipe.
Ce mode actualise la liste des valeurs présentes dans le crop pour le schéma d'évaluation.
Le scan des coupes query a lieu **après** avoir fixé les prompts et ne sert qu'à ce schéma.
`declared` utilise exclusivement le schéma du manifeste ; une valeur inconnue fait échouer la préparation.

`task=prompted` compare les prédictions aux seules cibles sélectionnées. Les autres objets ne sont pas
retirés de la zone valide : un débordement sur eux reste une erreur. La coupe d'ancrage est séparée
des coupes query par l'évaluateur existant. On ne moyenne pas automatiquement les Dice de régions ou
ensembles de cibles différents pour proclamer un "meilleur modèle".

## Vérifier sans lancer de modèle

```bash
python -m src.funeria.experiment --plan --set region.depth=80 objects.count=12
python -m src.funeria.experiment --prepare-only --set region.depth=80 objects.count=12
```

`--plan` lit les déclarations du manifeste, calcule les dimensions et l'estimation de stockage, mais ne lit
pas les pixels des TIFF, ne compte pas les objets effectifs et n'importe pas SAM.
`--prepare-only` lit les supports, crée et valide les entrées, mais n'appelle pas le modèle.
Ces options ont priorité sur les variantes : elles ne se transforment pas en run par erreur.
Une relance normale crée une nouvelle campagne ; il n'y a pas encore de reprise d'une préparation
existante (le calcul déterministe est refait).

## Modèles, prétraitement et ressources

```bash
python -m src.funeria.experiment --set engine_config=configs/sam3.yaml
python -m src.funeria.experiment --set engine_overrides.backend.device=cpu
```

Le second exemple concerne un backend prenant en charge CPU. Il ne change pas les capacités de SAM3.
Le champ `backend.model_config` reste le chemin de configuration interne de SAM, jamais transformé en
chemin vers un YAML utilisateur. Les chemins de checkpoints sont résolus depuis le répertoire de lancement.
Ni les modes de précision, ni les paramètres de prétraitement du moteur ne sont harmonisés implicitement.

`limits.max_output_gb` borne l'estimation des fichiers de sortie denses avant la création des prédictions.
L'estimation inclut les masques par objet, l'union, les instances, les logits facultatifs et les exports TIFF.
Elle n'inclut pas la mémoire de SAM, les en-têtes, les journaux ou les artefacts facultatifs.
`null` désactive cette garde. Augmenter les limites n'ajoute aucune optimisation mémoire.

## Sorties et erreurs

```text
runs/experiments/<campagne unique>/
  campaign.yaml
  campaign_status.json
  summary.csv
  summary.json
  000_case_000/
    experiment.yaml
    plan.json
    selection.json
    experiment_status.json
    inputs/
      manifest.yaml
      prompts.json
      predict.yaml
    inference.log
    run/
      metrics_3d.json
      metrics_slices.csv
      resources.json
      predictions/instances.tif
  001_case_001/
    ...
```

Le tableau de synthèse relie les scores query à la région et aux IDs effectivement testés.
Aucun ancien run n'est écrasé. `output.name` fixe un nom seulement s'il est encore disponible.
Une erreur est enregistrée dans `error.txt` et la synthèse ; aucun fallback de SAM vers toy.
`continue_on_error=true` poursuit les autres cas et conserve un code de sortie final non nul en cas d'erreur.
La console et `inference.log` reçoivent les sorties du runner. Les anciens scripts de préparation
ne sont plus nécessaires dans ce workflow et ne sont pas importés.

## Entrée Hydra facultative

Cette interface utilise la même préparation et le même moteur, sans changer le Python de l'inférence.
Conserver Hydra 1.3.2/OmegaConf 2.3.0 de votre environnement corrigé. Depuis la racine du dépôt :

```bash
python -m src.funeria.hydra_experiment -m region.depth=4,12,80 objects.count=4,12
```

Dans ce mode, laisser `sweep: {}` et `cases: []` dans le YAML : c'est Hydra qui distribue les combinaisons.
Les dossiers sont ceux de `hydra.run.dir`/`hydra.sweep.dir`. Cette entrée cible l'usage depuis le dépôt
ou une installation editable, pas un wheel autonome dépourvu du dossier configs de projet.
L'entrée facultative Hydra n'a pas été exécutée dans l'environnement de livraison ; son test explicite
est sauté faute de bibliothèque. L'entrée CLI principale et ses sous-processus ont été exécutés.

Sources de l'interface Hydra :
https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/
https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/

## Organisation du code

`experiment.py` ne traite que les arguments. `experiments/config.py` contrôle les paramètres,
`variants.py` construit les variantes, `regions.py` la géométrie, `source.py` résout les chemins,
`mask_data.py` lit les labels/validités, `selection.py` sélectionne les cibles,
`supports.py` construit les prompts, `annotation.py` prépare l'évaluation,
`preparation.py` assemble les entrées, `engine.py` adapte la configuration du runner,
`execution.py` isole les inférences, `campaign.py` orchestre, et `reporting.py` produit la synthèse.
Tous les fichiers sources restent courts et importables séparément.
