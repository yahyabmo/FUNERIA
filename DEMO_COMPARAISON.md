# Démo du 23 octobre — repartir des données et recalculer SAM1 / SAM2

**Ordre :** préparer les entrées → SAM1 → SAM2 automatique → Napari.
Commandes Bash pour cette machine, à exécuter dans **le même terminal**.
Attendre la fin sans erreur de chaque étape. Fermer Napari pendant les calculs.
Les résultats précédents ne sont pas écrasés. Ne pas lancer les deux modèles
en même temps ; aucune durée complète n'est garantie.

## Entraînement : faut-il en faire un ?

**Non, pas pour cette comparaison sans adaptation sur les urnes.**

| SAM1 du projet original | SAM2 automatique |
|---|---|
| SAM ViT-B préentraîné, `sam_b.pt`, chargé via Ultralytics. | SAM2.1 Hiera Base+ préentraîné, checkpoint officiel `sam2.1_hiera_base_plus.pt`. |
| Pas de LoRA chargé ici ; `trainer.test`, pas `trainer.fit`. | Pas de LoRA ni de fine-tuning ici ; inférence uniquement. |

**Les deux ont déjà été entraînés en amont.** « Natif » signifie ici
« poids préentraînés sans adaptation supplémentaire », pas « jamais entraîné ».
La V1 contient un entraînement LoRA séparé ; la V2 ne dispose pas encore
d'un trainer SAM2 complet. Il n'y a donc pas de commande d'entraînement SAM2
à lancer pour cette démo. Comparer les deux après adaptation demanderait
un autre protocole, avec données train/validation/test.

Les deux recherchent des régions par grille sur chaque coupe. Les entrées
2.5D de SAM1 et RGB8 de SAM2 restent différentes : c'est une comparaison
de pipelines. **SAM2 automatique n'est pas le suivi vidéo à quatre points.**

## 1. Définir les chemins et des sorties neuves

```bash
PROJET="/home/farnoud/Bureau/Projet_semestriel"
V1="$PROJET/FUNERIA"
V2="$PROJET/Funeria_explore"
DONNEES="/home/farnoud/Téléchargements/transfer_13849287_files_48c5c206"
DEMO_ID="$(date +%Y%m%d_%H%M%S)"
SAM1_RUN="$V1/logs/eval/runs/demo_${DEMO_ID}_sam1_640"
SAM2_RUN="$V2/runs/comparison_640/demo_${DEMO_ID}_sam2_automatic_640"
printf 'SAM1 : %s\nSAM2 : %s\n' "$SAM1_RUN" "$SAM2_RUN"
```

Les deux TIFF bruts sont dans `$DONNEES`. Les TIFF 640³ ont été générés dans
`$V1/data` avec le mode streaming. Si des environnements manquent, exécuter
l'annexe A, fournir les checkpoints SAM1 et SAM2 dans les emplacements
indiqués, puis suivre les étapes 2 à 7. Les données et les poids ne sont pas
créés par l'installation du code.

Avant l'étape 2, Pixi doit être installé. S'il n'est pas reconnu dans le
terminal, suivre [son guide d'installation officiel](https://pixi.prefix.dev/latest/installation/).
Sur Linux, la commande d'installation officielle (sans télémétrie) est :

```bash
curl -fsSL https://pixi.sh/install.sh | PIXI_NO_TELEMETRY=1 bash
```

Fermer puis rouvrir le terminal, vérifier `pixi --version`, puis redéfinir
les variables de l'étape 1 avant de créer l'environnement SAM1 (depuis la
racine du dépôt `FUNERIA`) :

```bash
cd "$V1"
pixi install --locked
```

Les commandes ci-dessous utilisent `pixi run python` pour exécuter le Python
de cet environnement.

## 2. Préparer les TIFF 640³ si nécessaire

Les deux modèles doivent utiliser **la même image réduite**. Les fichiers
640³ existants sont conservés. Si absents, les commandes les reconstruisent
depuis les TIFF natifs locaux, avec le même crop/padding et un ordre 0 pour
préserver les labels.

**Utiliser `--stream` sur cette machine (30 Gio de RAM).** Ce mode lit les
coupes nécessaires et écrit le TIFF de sortie progressivement, sans créer
le volume ni le cube complet en RAM. Le crop, le padding centré et les
interpolations sont conservés : ordre 1 pour l'image, ordre 0 pour les labels.
Les ordres supérieurs ne sont pas pris en charge en streaming.
Sur les deux volumes réels, les pics de mémoire résidente mesurés sont
d'environ **208 Mio pour l'image** et **117 Mio pour le masque**, au lieu
de plusieurs dizaines de Gio avec le mode historique. Chaque sortie 640³
en `float32` occupe environ 1 Gio sur disque. Un fichier temporaire est
renommé vers la sortie finale seulement quand l'écriture a réussi.

```bash
cd "$V1"

if [ ! -f data/SP141_US2187_image_640.tif ]; then
  pixi run python src/utils/redim_urn.py \
    --input "$DONNEES/SP141_US2187_dataset_initial.tif" \
    --output data/SP141_US2187_image_640.tif \
    --z 0 1707 --y 0 1722 --x 0 1816 --out_size 640 --stream \
    --meta data/SP141_US2187_image_640.json
fi

if [ ! -f data/SP141_US2187_masks_640.tif ]; then
  pixi run python src/utils/redim_urn.py \
    --input "$DONNEES/SP141_US2187_masks.tif" \
    --output data/SP141_US2187_masks_640.tif \
    --z 0 1707 --y 0 1722 --x 0 1816 --out_size 640 --stream --order 0 \
    --meta data/SP141_US2187_masks_640.json
fi
```

Le masque est nécessaire au datamodule historique SAM1. Il ne sert pas
d'entrée au nouveau mode SAM2 automatique.

## 3. Contrôler le GPU, les fichiers et les dépendances

```bash
nvidia-smi
cd "$V1"
pixi run python -c \
  'from pathlib import Path; import torch, tifffile, hydra, ultralytics; assert torch.cuda.is_available(), "CUDA indisponible"; assert Path("data/sam_b.pt").is_file(), "Poids SAM1 absents"; assert all(tifffile.TiffFile(p).series[0].shape == (640,640,640) for p in ("data/SP141_US2187_image_640.tif", "data/SP141_US2187_masks_640.tif")); print("SAM1 : fichiers 640³ et CUDA OK")'

cd "$V2"
.venv/bin/python -c \
  'from pathlib import Path; import torch, sam2, funeria; assert torch.cuda.is_available(), "CUDA indisponible"; assert Path("checkpoints/sam2.1_hiera_base_plus.pt").is_file(), "Poids SAM2 absents"; print("SAM2 : dépendances, poids et CUDA OK")'
.venv-napari/bin/python -c 'import napari, funeria.visualize; print("Napari : imports OK")'
```

## 4. Recalculer SAM1 sur les 640 coupes

```bash
cd "$V1"
(
  if [ -e "$SAM1_RUN" ]; then
    echo "Sortie SAM1 déjà présente : redéfinir DEMO_ID et les sorties." >&2
    exit 1
  fi
  pixi run python src/eval.py \
    data.filename="$V1/data/SP141_US2187_image_640.tif" \
    data.ground_truth_filename="$V1/data/SP141_US2187_masks_640.tif" \
    trainer=gpu data.slice_batch_size=1 data.slice_image_size=null \
    +data.slicing_axis=z data.use_25d_image=true data.slice_jump=1 \
    callbacks=tiff_writing \
    hydra.run.dir="$SAM1_RUN" \
    logger.mlflow.tracking_uri=sqlite:///mlflow_presentation.db \
    extras.enforce_tags=false extras.print_config=false \
    extras.codecarbon.output_file="emissions_demo_${DEMO_ID}.csv"
)
```

Attendre la fin complète. Le TIFF produit est
`$SAM1_RUN/sam_urn_segmentation.tiff`. Le lot de taille 1 réduit la mémoire
GPU, **pas** le nombre de coupes traitées.

Les deux chemins `data.filename` et `data.ground_truth_filename` remplacent
explicitement les noms génériques `urne_640.tif` et `urne_truth_640.tif` de
la configuration historique. Après un échec ayant déjà créé le dossier de
sortie, redéfinir `DEMO_ID` et `SAM1_RUN` avant de relancer ; conserver le
dossier précédent pour consulter ses logs.

## 5. Recalculer SAM2 automatique sur les 640 coupes

```bash
cd "$V2"
.vœenv/bin/python -m funeria.automatic \
  --config configs/sam2_automatic_640.yaml \
  --output "$SAM2_RUN" --device cuda
```

Ne pas ajouter `--z` : sans cette restriction, toute la profondeur est traitée.
Le résultat est `$SAM2_RUN/predictions/union.tif` et son équivalent NumPy.
Il n'y a ni limite de quatre objets ni suivi d'identités 3D.

## 6. Vérifier les deux nouveaux résultats

```bash
cd "$V2"
.venv/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" "$SAM1_RUN/sam_urn_segmentation.tiff" \
  --prediction "SAM2 automatique" "$SAM2_RUN" \
  --z 320 --disagreement --check-only
```

La région commune doit avoir la forme **`(640, 640, 640)`**.
Le script refuse un run V2 incomplet ou des dimensions incompatibles.

## 7. Ouvrir Napari sur ces nouveaux résultats

```bash
cd "$V2"
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" "$SAM1_RUN/sam_urn_segmentation.tiff" \
  --prediction "SAM2 automatique" "$SAM2_RUN" \
  --z 320 --disagreement
```

L'image et **SAM1** sont visibles au départ. Masquer SAM1 et activer
**SAM2 automatique** sur la même coupe, puis parcourir Z en vue 2D.
**Désaccord : 1 = SAM1 seul, 2 = SAM2 seul** ; ce n'est pas une vérité terrain.
Plus de pixels segmentés ne signifie pas automatiquement un meilleur résultat.

## Annexe A — Installation, uniquement si les environnements sont absents

**Ne pas réinstaller les environnements fonctionnels juste avant la démo.**
Ces étapes nécessitent Internet et Pixi ; l'exemple SAM2 nécessite Python 3.12.
Elles ne téléchargent pas les données privées. Le téléchargement du checkpoint
SAM1 est fourni ci-dessous ; le checkpoint SAM2 doit être fourni séparément.
Python 3.12 n'a pas été trouvé lors du contrôle de cette machine (Python système :
3.14) : ne pas lancer les commandes SAM2 avant de disposer d'un Python
compatible avec les versions PyTorch indiquées. Napari utilise ci-dessous le
Python 3.10 déjà installé par Pixi pour SAM1, dans un environnement séparé.

### SAM1 — environnement historique Pixi

```bash
cd "$V1"
pixi install --locked

# Checkpoint officiel Ultralytics (~358 Mio), si absent.
if [ ! -f data/sam_b.pt ]; then
  curl -fL --retry 3 \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/sam_b.pt \
    -o data/sam_b.pt.part &&
    mv data/sam_b.pt.part data/sam_b.pt
fi
```

### SAM2 — environnement neuf

```bash
cd "$V2"
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip "setuptools>=68" wheel

# Exemple CUDA 12.4 pour la RTX 3060 avec pilote compatible.
# Ne pas exécuter ces installations pour remplacer un PyTorch déjà fonctionnel.
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

if [ ! -d external/sam2 ]; then
  mkdir -p external
  git clone https://github.com/facebookresearch/sam2.git external/sam2 &&
    git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
fi

SAM2_BUILD_CUDA=0 .venv/bin/python -m pip install --no-build-isolation \
  -r requirements-sam2.txt
```

Le couple PyTorch de l'annexe est un exemple d'installation neuve compatible
avec les minima SAM2, **pas l'environnement exact testé ce soir**.
Pour un autre pilote, suivre [l'installation du projet](LANCEMENT.md).
Ne pas changer la révision d'un dépôt SAM2 local modifié.

### Napari — environnement graphique séparé

Ces commandes ne dépendent pas des variables définies à l'étape 1. Elles
créent un environnement isolé avec le Python 3.10 de Pixi, sans modifier les
paquets de SAM1. Ne pas supprimer l'environnement Pixi : il fournit le Python
de base de cet environnement virtuel. Napari n'a pas besoin des checkpoints
SAM1/SAM2 ni de PyTorch pour afficher des TIFF déjà calculés.

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore
../FUNERIA/.pixi/envs/default/bin/python -m venv .venv-napari
.venv-napari/bin/python -m pip install --upgrade pip setuptools wheel
.venv-napari/bin/python -m pip install -e ".[visualization]"
```

Attendre la fin sans erreur de chaque commande, puis contrôler les imports :

```bash
.venv-napari/bin/python -c \
  'import sys, napari, funeria.visualize; from qtpy import API_NAME; print(sys.executable); print("Napari", napari.__version__, "| Qt", API_NAME)'
```

Tester ensuite l'ouverture d'une fenêtre vide, puis la fermer pour reprendre
la démo :

```bash
.venv-napari/bin/python -m napari
```

Si Qt signale `Could not load the Qt platform plugin "xcb"`, ne pas
réinstaller Napari. Le contrôle des dépendances du plugin sur cette machine
a identifié sept bibliothèques système manquantes. Les installer avec :

```bash
sudo apt-get update
sudo apt-get install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 \
  libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-xkb1
```

Puis relancer `.venv-napari/bin/python -m napari` depuis la racine de
`Funeria_explore`. Ces paquets sont des dépendances système de Qt, pas des
paquets Python à installer avec pip.

L'activation avec `source .venv-napari/bin/activate` est facultative : les
commandes utilisent explicitement le Python du bon environnement.

Vérifier ensuite que les poids de confiance sont placés dans
`FUNERIA/data/sam_b.pt` et
`Funeria_explore/checkpoints/sam2.1_hiera_base_plus.pt`, puis reprendre à l'étape 2.

## Annexe B — Repli si les anciens résultats sont disponibles

Si le recalcul n'est pas terminé, cette commande affiche les anciens résultats
complets sans aucun nouveau calcul SAM, à condition qu'ils aient été copiés dans
les chemins ci-dessous :

```bash
cd "$V2"
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" "$V1/logs/eval/runs/presentation_sam_640/sam_urn_segmentation.tiff" \
  --prediction "SAM2 automatique" runs/comparison_640/sam2_automatic_full \
  --z 320 --disagreement
```

## Annexe C — Exploration par cubes avec mémoire, expérimental

Ce parcours est distinct de la comparaison précédente : découverte sur plusieurs
coupes, propagation SAM2 selon Z/Y/X et registre global d'objets entre cubes
chevauchants. Il ne réutilise ni n'écrase `SAM1_RUN` ou `SAM2_RUN`.
Les associations ambiguës sont journalisées et non fusionnées. Il ne reconnaît
pas un même os entre des cubes disjoints sans preuve de recouvrement.

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore
.venv/bin/python -m funeria.cube_discovery \
  --config configs/sam2_cubes_640.yaml --check-only

CUBES_RUN="$PWD/runs/cubes_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -m funeria.cube_discovery \
  --config configs/sam2_cubes_640.yaml --output "$CUBES_RUN" --device cuda
```

La configuration commence sur deux cubes de 24³ dans une petite région de
l'urne réduite. Attendre la fin, puis afficher leurs identifiants :

```bash
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM2 cubes - instances" "$CUBES_RUN/predictions/instances.npy" \
  --z 320
```

Lire [le guide du code et des limites](docs/DECOUVERTE_CUBES.md) avant de
changer les dimensions ou de viser l'urne entière.

**Validation de la fiche :** conversions streaming des deux volumes bruts en
640³ exécutées sur cette machine, avec mesure du pic de RAM. Des tests couvrent
la comparaison au redimensionnement historique, les labels, les TIFF compressés,
les métadonnées, le nettoyage après erreur et une limite mémoire synthétique.
La composition Hydra et les inférences complètes ne sont pas validées ici.
Les anciens résultats nécessaires au repli ne sont pas présents dans le dépôt.
