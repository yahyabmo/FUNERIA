# Lancer FUNERIA V2

Ce guide distingue deux parcours :

1. **Vérifier le fonctionnement sur CPU**, avec des données synthétiques et sans SAM.
2. **Lancer une expérience sur un volume réel**, avec SAM2 ou SAM3-PVS.

Le projet se lance en ligne de commande ; il n'y a pas de serveur web à démarrer.
Toutes les commandes ci-dessous sont à exécuter depuis la racine `Funeria_V2`.
Les exemples multilignes utilisent la syntaxe Bash, adaptée à Linux et WSL.

**Environnement déjà installé ?** Utiliser directement
`.venv/bin/python -m src.funeria.experiment --list`, puis
`.venv/bin/python -m src.funeria.experiment guided_masks` (ou un autre profil).
Cela prépare, calcule et génère le HTML. Ajouter `--plan` pour vérifier sans calcul.
Le [guide court des expériences](docs/EXPERIMENTS.md) remplace les enchaînements
manuels pour l'usage courant ; les commandes élémentaires restent compatibles.

**Pilote os avec masque GT et découverte périodique :**
suivre le [parcours dédié](docs/PROPAGATION.md#pilote-gt--propagation-xyz--découverte-périodique).
La CLI `python -m funeria.cube_discovery` expose le crop, le plan/labels GT,
la période D, les seuils SAM2 et la grille ; `--report` génère le visualiseur
HTML avec points de découverte et repères de masques activables séparément.
Le profil `cubes_gt_pilot` utilise les TIFF natifs locaux, pas les anciens
exemples 640³. L'initialisation GT est signalée comme **oracle**.

## 1. Préparer l'environnement Python

Pour créer **l'environnement Napari séparé** ou **l'environnement de développement
complet avec tous les extras**, suivre les
[procédures détaillées d'installation](docs/INSTALLATION.md#parcours-actuels--napari-et-développement-complet)
(prérequis système, Qt, choix PyTorch, SAM2 et contrôles).
Le parcours ci-dessous est volontairement plus léger.

Le cœur du projet demande Python **3.10 ou supérieur**.
Pour SAM3, prévoir Python **3.12 ou supérieur** et vérifier les exigences du dépôt officiel.

```bash
cd /chemin/vers/Funeria_V2
python --version
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Remplacer `/chemin/vers/Funeria_V2` par le chemin du projet.
Si seul `python3` est disponible, l'utiliser pour créer l'environnement ;
après activation, utiliser `python`.
Si un environnement `.venv` fonctionnel existe déjà, l'activer sans le recréer.

Sous Windows PowerShell, remplacer l'activation par :

```powershell
.\.venv\Scripts\Activate.ps1
```

L'installation editable (`-e`) rend le paquet `funeria` accessible tout en
conservant les modifications du code source. Dans VS Code, sélectionner
l'interpréteur de cet environnement.

### Quel fichier requirements utiliser ?

| Fichier | Installation |
|---|---|
| [requirements.txt](requirements.txt) | Cœur et backend `toy`, sans PyTorch |
| [requirements-dev.txt](requirements-dev.txt) | Cœur, pytest et Hydra |
| [requirements-sam2.txt](requirements-sam2.txt) | Cœur et dépôt SAM2 local, après installation de PyTorch |

Les fichiers réutilisent [pyproject.toml](pyproject.toml) et les dépendances du
paquet SAM2 plutôt que dupliquer leurs listes. Ce ne sont pas des lockfiles :
les versions minimales ne figent pas toutes les versions transitives.
Les extras `plots`, `tracking`, `lora` et `proposer` restent facultatifs.

## 2. Premier lancement sans GPU

Ce parcours ne nécessite ni PyTorch, ni checkpoint, ni données réelles.

```bash
# Générer un petit volume synthétique, ses annotations et ses prompts.
python -m funeria.demo --output examples/demo_quickstart

# Lancer la chaîne de prédiction avec le backend de test toy.
python -m funeria.predict --config configs/demo.yaml \
  --manifest examples/demo_quickstart/manifest.yaml \
  --output runs/demo_quickstart
```

**Les dossiers `examples/demo_quickstart` et `runs/demo_quickstart` doivent être
inexistants avant ces commandes.** Si la démo a déjà été générée, réutiliser son
manifeste sans relancer le générateur et choisir une nouvelle sortie, par exemple
`--output runs/demo_quickstart_02`.

Le backend `toy` repose sur un seuil et une association de composantes connexes.
Il vérifie la chaîne logicielle ; **ce n'est pas SAM et ses scores ne valident
pas les performances sur les urnes réelles**.

### Vérifier le résultat

Dans `runs/demo_quickstart/`, vérifier notamment :

| Fichier | Utilité |
|---|---|
| `run_status.json` | État du run ; `completed` indique qu'il est terminé |
| `config_resolved.yaml` | Configuration effectivement utilisée |
| `metrics_3d.json` | Métriques globales, avec séparation query/support |
| `metrics_slices.csv` | Métriques par coupe et par objet |
| `resources.json` | Temps et ressources mesurés |
| `predictions/union.tif` | Union binaire des objets prédits |
| `predictions/instances.tif` | Volume d'instances |
| `predictions/object_masks.npy` | Masques séparés par objet |

Les volumes exportés correspondent au **crop**, pas nécessairement au volume
source entier. Les voxels hors crop n'ont pas été prédits.

### Tests et analyses complémentaires

```bash
python -m pytest -q

python -m funeria.evaluate \
  --manifest examples/demo_quickstart/manifest.yaml \
  --predictions runs/demo_quickstart/predictions \
  --output runs/demo_quickstart_reevaluation

python -m funeria.analytics runs/demo_quickstart \
  --output runs/demo_quickstart_analytics
```

Certains tests sont sautés si PyTorch, les dépendances optionnelles ou les
checkpoints requis sont absents. Un succès des tests CPU ne valide pas une
inférence réelle SAM sur GPU.

Pour les graphiques, installer `python -m pip install -e ".[plots]"`, puis ajouter
`--plot` à la commande d'analytics avec un nouveau dossier de sortie.

## 3. Préparer les données réelles

### Inventorier et décrire le volume

```bash
python -m funeria.inventory /chemin/vers/les/tiff \
  --output inventory_local.json
```

L'inventaire aide à examiner les TIFF, mais ne remplace pas la création ni la
validation humaine d'un manifeste.
Adapter [examples/manifest.example.yaml](examples/manifest.example.yaml) et
[examples/prompts.example.json](examples/prompts.example.json), ou vérifier
le manifeste local déjà utilisé.

Le manifeste décrit l'image, les axes, les dimensions, le crop, la coupe d'ancrage,
les prompts et, si disponible, l'annotation et sa zone de validité.
Vérifier visuellement l'alignement image/masque et confirmer la signification des
valeurs de labels avant d'interpréter les métriques.

**Règles de chemins :**

- Les chemins d'image, d'annotation et de prompts à l'intérieur du manifeste
  sont relatifs au manifeste.
- Les chemins des configurations d'exécution, dont le manifeste et le checkpoint,
  sont relatifs au répertoire depuis lequel la commande est lancée.
- `backend.model_config` de SAM2 désigne une configuration interne au paquet SAM2,
  pas un chemin de configuration FUNERIA à remplacer arbitrairement.

### Installer le modèle choisi

Installer d'abord **PyTorch et torchvision adaptés au matériel et au pilote**,
selon les instructions officielles. L'installation du cœur FUNERIA ne les
installe pas implicitement.

Pour SAM2, si le dépôt n'est pas déjà présent :

```bash
mkdir -p external checkpoints
git clone https://github.com/facebookresearch/sam2.git external/sam2
# Révision utilisée pour les tests CPU et CUDA du 22 octobre 2026.
git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
```

Ne pas changer la révision d'un dépôt local contenant des modifications sans
les sauvegarder. Les commandes suivantes concernent un environnement neuf ;
ne pas remplacer un PyTorch déjà fonctionnel sans nécessité.

**Installation CPU uniquement (pas de GPU nécessaire) :**

```bash
python -m pip install "torch>=2.5.1" "torchvision>=0.20.1" \
  --index-url https://download.pytorch.org/whl/cpu
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-sam2.txt
```

`SAM2_BUILD_CUDA=0` désactive la compilation de l'extension CUDA facultative du
dépôt SAM2. Le mode `--no-build-isolation` permet de réutiliser PyTorch déjà
installé lors de la construction. Le moteur livré désactive le post-traitement
SAM2 nécessitant cette extension (`apply_postprocessing: false`).

**Installation GPU NVIDIA :**

Choisir la commande PyTorch/torchvision correspondant au pilote avec le
[sélecteur officiel PyTorch](https://pytorch.org/get-started/locally/), puis :

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-sam2.txt
```

`torch.cuda.is_available()` doit afficher `True` pour lancer SAM2 sur CUDA.
Cette installation sans extension CUDA conserve l'inférence GPU ; elle évite
de demander un compilateur CUDA pour un post-traitement désactivé.
Ne pas mélanger les index CPU/CUDA au hasard : dans le doute, créer deux
environnements virtuels distincts. Une installation PyTorch CUDA fonctionnelle
peut aussi exécuter SAM2 sur CPU avec `--device cpu`.

Sous PowerShell, définir `$env:SAM2_BUILD_CUDA = "0"` puis lancer la commande
`python -m pip install --no-build-isolation -r requirements-sam2.txt`.

Télécharger le checkpoint depuis une source officielle et adapter
[configs/sam2.yaml](configs/sam2.yaml) :

```yaml
backend:
  name: sam2
  checkpoint: checkpoints/sam2.1_hiera_base_plus.pt
  model_config: configs/sam2.1/sam2.1_hiera_b+.yaml
  device: cuda
  precision: float32
```

Cet extrait montre uniquement les champs à vérifier : conserver les autres
sections et options du fichier. Le checkpoint et la configuration interne SAM2
doivent correspondre à la même variante de modèle.

Pour SAM3, suivre [docs/INSTALLATION.md](docs/INSTALLATION.md), installer le
dépôt officiel `https://github.com/facebookresearch/sam3` et placer les poids
autorisés localement. Adapter ensuite [configs/sam3.yaml](configs/sam3.yaml).
L'adaptateur est **SAM3-PVS**, pas la segmentation par texte, et nécessite
actuellement **CUDA:0**. Aucun checkpoint n'est téléchargé automatiquement.
Ne jamais enregistrer de jeton d'accès dans les configurations.

### Choisir CPU ou GPU pour SAM2

Pour le même manifeste et le même checkpoint :

```bash
# Sans GPU : vraie inférence SAM2, plus lente que sur CUDA.
python -m funeria.predict --config configs/sam2.yaml \
  --manifest examples/demo_quickstart/manifest.yaml \
  --device cpu --output runs/sam2_cpu

# Avec GPU NVIDIA.
python -m funeria.predict --config configs/sam2.yaml \
  --manifest examples/demo_quickstart/manifest.yaml \
  --device cuda --output runs/sam2_cuda
```

Ces exemples utilisent le volume synthétique généré à l'étape 2 pour vérifier
l'installation du **vrai modèle SAM2**. Remplacer le manifeste pour travailler
sur une urne. Les sorties doivent être neuves.

`--device` remplace uniquement `backend.device` ; sans cette option, le YAML
reste la référence. Conserver `precision: float32` sur CPU ; `bfloat16` n'est
pris en charge ici qu'avec un GPU compatible. Pas de repli automatique de CUDA
vers CPU ou de SAM vers `toy` : une erreur reste explicite.

| Backend | Sans GPU | Avec GPU NVIDIA |
|---|---|---|
| `toy` | Oui, sans PyTorch | Reste sur CPU |
| `sam2` | Oui, `cpu` et `float32` | Oui, `cuda` |
| `sam2_automatic` (CLI séparée `funeria.automatic`) | Oui, `cpu` et `float32` | Oui, `cuda` |
| `sam3_pvs` | Non dans cet adaptateur | Oui, CUDA:0 uniquement |

## 4. Lancer une expérience sur les données réelles

### Choisir : découverte automatique ou suivi guidé

Pour rechercher de nouvelles régions sur **chaque coupe**, comme dans le
parcours SAM V1, utiliser le prédicteur image SAM2 après installation :

```bash
python -m funeria.automatic --config configs/sam2_automatic_640.yaml \
  --z 319 322 --output runs/comparison_640/sam2_automatic_preview

# À lancer manuellement après relecture du contrôle court, Napari fermé.
python -m funeria.automatic --config configs/sam2_automatic_640.yaml \
  --output runs/comparison_640/sam2_automatic_full
```

Le premier appel traite `[319, 322[`, soit trois coupes, le second toutes les
coupes du manifeste. Les dossiers de sortie doivent être inexistants.
La [configuration fournie](configs/sam2_automatic_640.yaml) référence les TIFF
640³ du projet historique voisin ; adapter le manifeste et les poids si besoin.
`--device cpu|cuda` est disponible ; le CPU nécessite `precision: float32`.
Les chemins du YAML sont relatifs au répertoire de lancement.

Ce mode ne lit **aucun prompt ni masque d'annotation**. La grille à pas 32
est filtrée par l'image brute >60, les masques par un score prédit >0,75 et
une aire maximale de 5 % d'une coupe après restriction à cette ROI.
Ces valeurs sont propres à cette comparaison, pas universelles.
Un seul masque est demandé par point ; aucun filtre de stabilité supplémentaire.
Le fenêtrage reste celui du crop complet, même pour le contrôle court.

Sorties : union NumPy/TIFF, `discovery_slices.csv`, configuration, provenance,
ressources et statut. **Pas d'instances suivies, de métriques scientifiques ni
de limite de quatre objets**. Les caractéristiques de chaque image sont
libérées après sa prédiction ; il n'y a pas d'état vidéo global.
La recherche automatique peut encore manquer des régions ou en segmenter de
fausses. La [migration](docs/MIGRATION_V2.md) donne la comparaison Napari.

Pour **suivre des objets désignés** dans les deux directions Z, conserver
le parcours vidéo guidé ci-dessous (`funeria.experiment` / `funeria.predict`).
Les configurations des deux modes ne sont pas interchangeables.

### Comparer les résultats avec le script Napari

La [procédure Napari complète](docs/INSTALLATION.md#2-environnement-napari-indépendant)
précise le choix de Python, les bibliothèques Qt système et les tests d'ouverture.

Pour isoler les dépendances graphiques de celles de SAM, utiliser votre
environnement Napari existant ou en créer un distinct :

```bash
python -m venv .venv-napari
.venv-napari/bin/python -m pip install -e ".[visualization]"
```

Si cet environnement existe déjà, ne pas le recréer. Depuis la racine V2 :

```bash
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" ../FUNERIA/logs/eval/runs/presentation_sam_640/sam_urn_segmentation.tiff \
  --prediction "SAM2 automatique" runs/comparison_640/sam2_automatic_full \
  --z 320 --disagreement
```

Sous Windows, utiliser `.venv-napari\Scripts\python.exe` et adapter les
continuations de ligne. Napari demande une session graphique Qt/OpenGL.
Aucun modèle n'est chargé et aucune prédiction n'est recalculée.

Paramètres utiles :

| Option | Fonction |
|---|---|
| `--manifest CHEMIN` | Image, axes, identité et région source depuis un manifeste. |
| `--image CHEMIN --axes ZYX` | Alternative sans manifeste ; axes de l'image déclarés explicitement (ZYX par défaut). |
| `--prediction NOM CHEMIN` | Répétable : run V2, dossier de prédictions, TIFF ou NPY. Un dossier ouvre l'union ; un fichier peut ouvrir les instances. |
| `--z N` | Coupe globale initiale ; milieu de la région commune par défaut. |
| `--disagreement` | Pour exactement deux prédictions : 1 = première seule, 2 = seconde seule, 0 = même présence/absence. |
| `--check-only` | Vérifications sans Napari ni allocation de la carte de désaccord. |
| `--help` | Aide de la commande. |

Le chemin du résultat SAM2 peut être remplacé par celui du contrôle court :
l'image et SAM1 seront automatiquement découpés sur l'intersection spatiale
des résultats, indiquée dans le terminal, sans redimensionnement ni recalage.
Les TIFF/NPY 3D sont ouverts en lecture seule par mémoire mappée ; un TIFF
compressé non mappable est refusé avec une erreur explicite. Les labels
doivent être entiers non négatifs. Les fichiers sans métadonnées doivent
être en ZYX sur toute la grille source ; même forme ne prouve pas même origine.

L'image et la première prédiction sont visibles au départ. Basculer la
visibilité des couches pour comparer les contours ; n'activer qu'une
prédiction à la fois. Les couleurs des labels ne sont pas des scores et la
carte de désaccord n'est pas une vérité terrain. Pour 640³, elle ajoute
environ 262 Mo de RAM ; commencer en 2D.

### Tester des prompts SAM2 à la main (Napari)

Cliquer soi-même des points positifs/négatifs ou tracer des boîtes, puis
segmenter la coupe ou propager en Z avec SAM2.1 (mêmes poids et réglages
que les campagnes `zeroshot640`). Contrairement à `funeria.visualize`, il
faut ici SAM2 **et** Napari dans le même environnement (`.venv` + extra
`visualization`) :

```bash
.venv/bin/funeria-sam2-napari --region R2 --resolution 640
.venv/bin/funeria-sam2-napari --region R2 --resolution full   # scanner d'origine
.venv/bin/funeria-sam2-napari --crop 64:192,192:512,64:384    # crop en coordonnées 640
```

- `--resolution full` lit `data/SP141_US2187_dataset_initial.tif` et le GT
  d'origine ; la région 640 est convertie (padding Z 54 / Y 47, pas ≈ 2,84).
  R2 devient alors 363 × 908 × 908 voxels (≈ 1,5 Go de RAM avec le GT).
- Dans le panneau « SAM2 manuel » : choisir un n° d'objet, ajouter des points
  dans « Points positifs » / « Points négatifs » et/ou un rectangle dans
  « Boîtes », sur la coupe affichée. Un n° = un os ; plusieurs os possibles.
- « Segmenter la coupe » : coupe seule. « Propager Z− / Z+ » : nombre de
  coupes choisi de chaque côté. Seuls les prompts de la coupe affichée sont
  utilisés.
- Le Dice affiché compare chaque objet au label GT situé sous son premier
  point positif (sinon le label majoritaire dans la boîte), sur les seules
  coupes segmentées. C'est un repère, pas le score holdout des campagnes.
- La barre d'état Napari donne le Z global ; le curseur affiche l'indice
  dans la région.

### Pré-segmenter avec un U-Net tous les P plans, puis SAM2

Le U-Net repère bien les os mais les **sur-segmente** (un os en plusieurs
fragments). Ce parcours l'utilise pour générer les prompts : un plan sur `P`
(paramétrable), chaque fragment devient une boîte SAM2, propagée de `P` plans de
part et d'autre ; les fragments qui décrivent le même os sont ensuite fusionnés
sous **un seul ID**.

Prérequis : l'environnement complet `.venv` avec PyTorch, SAM2 et le checkpoint
SAM2.1 Base+, plus les extras `proposer` (scikit-image) et `plots` (figures) ; voir
[l'installation complète](docs/INSTALLATION.md#3-environnement-de-développement-complet).

Les poids du U-Net ne sont pas distribués (`runs/` est ignoré par git) : les
entraîner une fois (≈ 50 min sur RTX 3060 ; R1-R3 et une marge de 16 voxels
sont exclues de l'entraînement, elles servent d'évaluation) :

```bash
.venv/bin/python -m funeria.proposer.unet --steps 12000 --batch 12
```

Puis, depuis la racine V2 (≈ 15 à 25 min par région sur RTX 3060, l'essentiel
pour SAM2) :

```bash
.venv/bin/python -m funeria.proposer.run_stride --region R2 --step 8
.venv/bin/python -m funeria.proposer.run_stride --crop 64:192,192:512,64:384 --step 16  # sans GT
```

| Option | Défaut | Fonction |
|---|---|---|
| `--step P` | 8 | Le U-Net segmente 1 plan sur P ; plus petit = plus de prompts, chacun propagé moins loin. |
| `--prompt` | `box` | `box`, `box_point`, `mask` ou `point` (un point seul donne des masques géants : à éviter). |
| `--reach` | P | Plans propagés de part et d'autre de chaque plan clé. |
| `--core-threshold` | 0,4 | Seuil du canal « cœur » du U-Net : plus bas = plus d'os trouvés mais plus de fragments. |
| `--merge-contact` | 0,15 | Seuil de fusion par contact (ci-dessous) ; au-dessus de 1, désactivé. |
| `--merge-iou`, `--merge-contain` | 0,5 ; 0,8 | Seuils de fusion par recouvrement (ci-dessous) ; au-dessus de 1, désactivés. |
| `--no-eval`, `--no-figure` | | Sautent l'évaluation GT (R1-R3 uniquement) ou les figures. |

Deux critères de fusion s'ajoutent (union transitive, le plus petit ID est gardé) :

1. **Contact** : deux fragments voisins sur un même plan clé, dont le cœur U-Net
   moyen sur la frontière commune est ≥ `--merge-contact`. Le cœur s'effondre
   entre deux os distincts qui se touchent ; il reste élevé quand le U-Net coupe
   un os en deux. Les masques SAM2 posés sur des boîtes serrées ne se recouvrent
   pas, ce critère est donc le seul à relier des fragments d'un même plan.
2. **Recouvrement** : deux objets suivis depuis des plans clés voisins dont les
   masques SAM2 se recouvrent (IoU ≥ `--merge-iou`) ou dont le plus petit est
   inclus dans l'autre (≥ `--merge-contain`), sur les plans couverts par les deux.

Sorties dans `runs/proposer640/<région>/` : `unet_p<P>_<prompt>/` (fusionné :
`labels.npy`, `result.json`, `fusion.json` = candidats, groupes et contacts),
`..._sans_fusion/` (un ID par fragment), `unet3d_reference/` (U-Net seul, sur
tous les plans, sans SAM2), puis deux figures dans `runs/proposer640/figures/` :
la comparaison classique et la planche `<région>_<config>_pipeline.png` (prompts,
liens de contact et groupes sur un plan clé ; comparaison sur un plan sans prompt).
Le Dice et le décompte des os GT portent sur toute la région, plans clés compris
(1 plan sur P) ; `result.json` contient aussi le Dice des seuls plans sans prompt
(`holdout_slices`), quasi identique. La planche se régénère sans recalcul :
`python -m funeria.proposer.figures_stride --region R2 --step 8 --z-key 132 --z-other 136`.

Pour parcourir ces sorties dans Napari, sans recharger aucun modèle (l'environnement
`.venv-napari` suffit) :

```bash
.venv-napari/bin/python -m funeria.proposer.napari_view --region R2
.venv-napari/bin/python -m funeria.proposer.napari_view --region R2 --config unet_p8_mask --z 136
```

Couches : scanner, GT, U-Net seul, U-Net + SAM2 sans fusion et fusionné, carte
d'erreurs face au GT (rouge = os manqué, jaune = faux positif) et, sur les plans
clés, les détections U-Net (boîtes) et leurs points intérieurs, annotés par groupe
de fusion. Le bandeau indique si le plan affiché est un plan clé ou propagé.
`--region` accepte R1-R3, `FULL640` ou un dossier `crop_...` ; `--no-errors` évite
de calculer la carte d'erreurs (RAM, notamment sur `FULL640`) ; `--check-only`
affiche le résumé des runs sans ouvrir de fenêtre.

#### Résultats (P = 8, `box`, seuils par défaut)

`python -m funeria.proposer.resultats --region R2` (idem R1, R3) tabule toutes les
sorties d'une région ; `run_stride` l'affiche aussi en fin de run. « Os retrouvé » :
IoU ≥ 0,5 avec un os GT de plus de 1000 voxels. « GT plein » : le même GT dont chaque
os est fermé puis débouché (rayon 3, coupe par coupe).

| Région | Sortie | Objets | Os retrouvés | Os retrouvés (GT plein) | Dice | Dice (GT plein) |
|---|---|---|---|---|---|---|
| R1 | U-Net 3D seul (toutes les coupes) | 789 | 19/67 | 18/69 | 0,771 | 0,553 |
| R1 | pipeline sans fusion | 841 | 3/67 | 5/69 | 0,478 | 0,438 |
| R1 | **pipeline + fusion** | 215 | 6/67 | 8/69 | 0,478 | 0,438 |
| R2 | U-Net 3D seul | 426 | 17/63 | 13/65 | 0,686 | 0,559 |
| R2 | pipeline sans fusion | 525 | 3/63 | 3/65 | 0,575 | 0,573 |
| R2 | **pipeline + fusion** | 94 | 11/63 | 15/65 | 0,575 | 0,573 |
| R3 | U-Net 3D seul | 463 | 16/39 | 13/42 | 0,753 | 0,569 |
| R3 | pipeline sans fusion | 528 | 5/39 | 8/42 | 0,531 | 0,543 |
| R3 | **pipeline + fusion** | 127 | 9/39 | 12/42 | 0,531 | 0,543 |

- La fusion fait ce qui est demandé : 4 à 6 fois moins d'objets qu'avec un ID par
  fragment, et 1,5 à 5 fois plus d'os retrouvés.
- Contre le GT, le pipeline ne bat pas encore le U-Net 3D seul. Une part de l'écart
  tient au GT : celui des os trabéculaires est ajouré (le combler double presque ses
  voxels : ×1,7 sur R2, ×2,0 sur R3), le U-Net en imite la texture, SAM2 rend des
  masques pleins. Contre le GT plein, le pipeline rejoint le U-Net sur R2 (15 contre 13)
  et R3 (12 contre 13), mais pas sur R1 (8 contre 18), la région la plus dense (41 à 73
  fragments par plan clé).
- Le Dice de SAM2 ne dépend pas de la distance au plan clé (R2 : 0,577 sur un plan clé,
  0,573 à 4 plans) : la propagation n'est pas en cause, le masque posé sur la boîte
  est moins fidèle que celui du U-Net. Un prompt `mask` (le masque U-Net lui-même) ne
  fait pas mieux (R2 : 8/63 et 10/65 contre 11/63 et 15/65).
- Limites : seuils réglés sur R2 ; des os, surtout les gros os trabéculaires, restent
  coupés en plusieurs ID (cf. planches) ; seul P = 8 a été essayé (n/P plans clés
  propagés chacun sur 2P plans : le coût SAM2 devrait varier peu avec P, non mesuré).

#### Passage au volume entier 640³

```bash
.venv/bin/python -m funeria.proposer.run_stride --full --step 8 --prompt box --unet-batch 2
```

Le calcul utilise les **640 plans entiers de 640 × 640 pixels**, sans tuilage XY :
80 plans U-Net, propagation SAM2 bornée à ±8 plans, puis fusion transitive des
identifiants sur tout Z (pas de renumérotation indépendante par fenêtre).
`--unet-batch 2` limite la mémoire de l'inférence U-Net ; `--group-size 24`
borne le nombre d'objets simultanément suivis par SAM2. Les pistes rognées
s'accumulent néanmoins en RAM avant la fusion : ce n'est pas un streaming à
mémoire constante, ni une validation de la résolution native.

Les sorties sont dans `runs/proposer640/FULL640/unet_p8_box/`, avec les mêmes
étiquettes fusionnées et l'ablation voisine `unet_p8_box_sans_fusion/`.
Chaque lancement (région, crop ou volume entier) enregistre en plus :

- `parameters.json` : paramètres exacts ;
- `run_status.json` : PID, état `running`, `completed` ou `failed` et erreur éventuelle ;
- `progress.json` : phase courante ; pendant SAM2, groupes terminés/total,
  temps écoulé, estimation indicative du temps restant, RSS et pics CUDA ;
- `resources.json` : temps mural total, pic RSS échantillonné et pics de mémoire
  CUDA allouée/réservée par PyTorch (pas la VRAM totale de la machine).

Le journal reste `runs/proposer640/stride.log`. Les étiquettes ne sont écrites
qu'après la propagation et la fusion ; une interruption ne permet pas de reprendre
au dernier groupe. Ne pas relancer simultanément la même configuration : elle
réutilise le même dossier.

À la fin de `--full`, `scale_report.json` mesure les étendues des ID en Z, les
trous internes et les objets dépassant une fenêtre de propagation. Cela vérifie
une continuité **structurelle**, sans garantir qu'un ID correspond à un seul os.
La qualité (GT brut et plein, Dice sur plans sans prompt et selon leur distance
au plan clé) est évaluée uniquement sur **R1-R3**, exclues de l'entraînement.
Le reste du volume a servi à entraîner le U-Net : son score ne constituerait pas
un test indépendant. `--no-eval` conserve le bilan structurel sans GT.
Le bilan se recalcule sans modèles :

```bash
.venv/bin/python -m funeria.proposer.scale_report runs/proposer640/FULL640/unet_p8_box
```

Contrôle préalable mesuré sur RTX 3060 (P = 8, `box`, batch U-Net = 2) :
sur Z `[128,144)`, en largeur complète 640 × 640, les 245 candidats deviennent
92 ID après fusion ; 35 groupes relient les deux plans clés. Les masques avant/après
fusion couvrent exactement le même avant-plan. Temps total : **274,6 s**, pic RAM
**2,06 Gio**, pic CUDA alloué **0,94 Gio** (réservé **1,36 Gio**).
Ce contrôle valide le calcul en largeur complète et un raccord entre fenêtres,
pas encore la continuité sur les 640 plans. Le prétest U-Net du volume entier
produit 5 414 candidats sur 80 plans clés, soit 258 groupes SAM2.

### Renseigner la configuration commune du parcours guidé

Vérifier [configs/experiment.yaml](configs/experiment.yaml). Les valeurs fournies
font référence à l'exemple local `SP141_US2187` ; les adapter à ses propres données :

```yaml
source:
  manifest: examples/manifest_SP141_US2187_inference.yaml
  mask: data/SP141_US2187_masks.tif
engine_config: configs/sam2.yaml
```

Conserver les autres sections du fichier. Vérifier aussi :

- `region.center_z` : coupe centrale, dans les limites du volume ;
- `region.depth` : nombre de coupes consécutives ;
- `region.y` et `region.x` : `null` signifie toute la largeur/hauteur ;
- `objects.mode` : `gt_points`, `gt_boxes` ou `existing` ;
- `objects.count` et `objects.min_area` : sélection sur l'ancrage ;
- `evaluation.mode` : `inherit`, `none` ou `prompted` ;
- `output.root` : dossier parent des campagnes.

Les modes `gt_points` et `gt_boxes` utilisent le masque pour localiser les
objets sur l'ancrage. Le masque seul ne déclare pas une référence d'évaluation :
le manifeste doit aussi contenir une annotation valide pour calculer les scores.
Le mode `existing` conserve les prompts du manifeste sans sélection automatique.

### Planifier, préparer, puis exécuter

```bash
# Pas de lecture des pixels ni d'appel au modèle.
python -m funeria.experiment --plan --set region.depth=4 objects.count=4

# Lecture des supports et génération des entrées, sans modèle.
python -m funeria.experiment --prepare-only --set region.depth=4 objects.count=4

# Inférence réelle : nécessite les données, dépendances et poids du moteur.
python -m funeria.experiment --set region.depth=4 objects.count=4
```

Choisir le périphérique du moteur SAM2 sans modifier le fichier YAML :

```bash
python -m funeria.experiment --set region.depth=4 objects.count=4 \
  engine_overrides.backend.device=cpu engine_overrides.backend.precision=float32

python -m funeria.experiment --set region.depth=4 objects.count=4 \
  engine_overrides.backend.device=cuda
```

Hydra utilise le même champ : `backend.device=cpu` ou `backend.device=cuda`.
Le CLI de campagnes utilise `--set` ; l'option `--device` appartient au CLI
de prédiction directe.

Commencer petit. Sans crop XY, quatre coupes peuvent encore être volumineuses.
Le plan estime le stockage, **pas la mémoire GPU**.
La préparation et l'exécution créent des campagnes distinctes : le lancement
normal refait la préparation, il ne reprend pas le dossier précédent.

Pour varier le protocole :

```bash
# Une région plus profonde et davantage de cibles.
python -m funeria.experiment --set region.depth=80 objects.count=12

# Six variantes exécutées séquentiellement dans des processus distincts.
python -m funeria.experiment --sweep region.depth=4,12,80 objects.count=4,12

# Changer de moteur, après installation et configuration de SAM3.
python -m funeria.experiment --set engine_config=configs/sam3.yaml
```

Les champs `sweep` et `cases` du YAML s'appliquent aussi aux commandes :
les laisser respectivement à `{}` et `[]` pour un run unique.
Voir [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) pour les crops XY, les IDs
explicites, les règles de sélection et les limites de ressources.

### Retrouver les résultats

Par défaut, chaque campagne a un dossier unique dans `runs/experiments/` :

```text
<campagne>/
  campaign_status.json
  summary.csv
  summary.json
  000_case_000/
    plan.json
    selection.json
    inputs/
    inference.log
    run/
      run_status.json
      metrics_3d.json
      predictions/
```

La présence des fichiers dépend de l'étape atteinte et de l'activation de
l'évaluation. Commencer par la synthèse, puis consulter le journal du cas.
Les métriques query excluent les coupes support ; elles ne doivent pas être
confondues avec les scores sur les coupes ayant reçu des indications.

## 5. Inférence directe et outils facultatifs

Pour un épisode déjà préparé, le CLI simple évite le lanceur de campagnes :

```bash
python -m funeria.predict --config configs/sam2.yaml \
  --manifest metadata/my_episode.yaml --output runs/sam2_first
```

Remplacer le manifeste d'exemple par un fichier existant et utiliser une sortie
neuve. Les chemins par défaut de `configs/sam2.yaml` et `configs/sam3.yaml`
doivent être adaptés avant une exécution directe.

Hydra et MLflow sont facultatifs :

```bash
python -m pip install -e ".[workflow]"
python -m funeria.hydra_app backend=toy \
  manifest=examples/demo_quickstart/manifest.yaml
```

Pour MLflow, installer `.[tracking]`, puis configurer `tracking.enabled` et
`tracking.uri`. Les sorties locales fonctionnent sans service MLflow.
Voir le [README](README.md) et [l'installation détaillée](docs/INSTALLATION.md).

## 6. Dépannage rapide

| Problème | Vérification |
|---|---|
| `No module named funeria` | Activer le bon environnement et lancer `python -m pip install -e ".[dev]"` à la racine. |
| Dossier déjà existant | Choisir une nouvelle sortie ; ne pas supprimer un ancien résultat utile. |
| TIFF, manifeste ou checkpoint introuvable | Vérifier le fichier et les règles de chemins de la section 3. |
| Import SAM2/SAM3 impossible | Installer le dépôt du modèle dans le même environnement Python que FUNERIA. |
| CUDA indisponible | Vérifier PyTorch, le pilote et le matériel ; SAM2 peut être configuré sur CPU, pas l'adaptateur SAM3 actuel. |
| Mémoire GPU insuffisante | Réduire la profondeur, le crop XY ou le nombre d'objets ; relever un plafond n'optimise pas la mémoire. |
| Aucun objet admissible | Vérifier la coupe d'ancrage, le masque, `objects.min_area` et la convention des labels. |
| Région hors volume | Corriger le centre ou les bornes ; le lanceur ne tronque pas automatiquement la région. |
| Métriques absentes | Vérifier la déclaration d'annotation, `evaluation.mode` et l'état du run. |
| Échec d'un cas | Consulter `campaign_status.json`, la synthèse, `error.txt` et `inference.log` lorsqu'ils ont été créés. |

Un échec SAM n'est jamais remplacé silencieusement par `toy`.
Pour les limites scientifiques et techniques, consulter
[docs/CONTRATS.md](docs/CONTRATS.md) et [docs/VALIDATION.md](docs/VALIDATION.md).
