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
PROJET="/home/florian/3A/Projet_Funeria"
DEMO_ID="$(date +%Y%m%d_%H%M%S)"
SAM1_RUN="$PROJET/FUNERIA/logs/eval/runs/demo_${DEMO_ID}_sam1_640"
SAM2_RUN="$PROJET/Funeria_V2/runs/comparison_640/demo_${DEMO_ID}_sam2_automatic_640"
printf 'SAM1 : %s\nSAM2 : %s\n' "$SAM1_RUN" "$SAM2_RUN"
```

Les environnements, les TIFF et les poids sont déjà présents sur cette
machine. **Si l'on part d'environnements neufs, exécuter d'abord l'annexe A**.
Les données d'urne et les poids doivent être fournis séparément ; ils ne
sont pas créés par l'installation du code.

## 2. Préparer les TIFF 640³ si nécessaire

Les deux modèles doivent utiliser **la même image réduite**. Les fichiers
640³ existants sont conservés. Si absents, les commandes les reconstruisent
depuis les TIFF natifs locaux, avec le même crop/padding et un ordre 0 pour
préserver les labels.

```bash
cd "$PROJET/FUNERIA"

if [ ! -f data/SP141_US2187_image_640.tif ]; then
  .pixi/envs/default/bin/python src/utils/redim_urn.py \
    --input "$PROJET/Funeria_V2/data/SP141_US2187_dataset_initial.tif" \
    --output data/SP141_US2187_image_640.tif \
    --z 0 1707 --y 0 1722 --x 0 1816 --out_size 640 --stream \
    --meta data/SP141_US2187_image_640.json
fi

if [ ! -f data/SP141_US2187_masks_640.tif ]; then
  .pixi/envs/default/bin/python src/utils/redim_urn.py \
    --input "$PROJET/Funeria_V2/data/SP141_US2187_masks.tif" \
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
cd "$PROJET/FUNERIA"
.pixi/envs/default/bin/python -c \
  'from pathlib import Path; import torch, tifffile, hydra, ultralytics; assert torch.cuda.is_available(), "CUDA indisponible"; assert Path("data/sam_b.pt").is_file(), "Poids SAM1 absents"; assert all(tifffile.TiffFile(p).series[0].shape == (640,640,640) for p in ("data/SP141_US2187_image_640.tif", "data/SP141_US2187_masks_640.tif")); print("SAM1 : fichiers 640³ et CUDA OK")'

cd "$PROJET/Funeria_V2"
.venv/bin/python -c \
  'from pathlib import Path; import torch, sam2, funeria; assert torch.cuda.is_available(), "CUDA indisponible"; assert Path("checkpoints/sam2.1_hiera_base_plus.pt").is_file(), "Poids SAM2 absents"; print("SAM2 : dépendances, poids et CUDA OK")'
.venv-napari/bin/python -c 'import napari, funeria.visualize; print("Napari : imports OK")'
```

## 4. Recalculer SAM1 sur les 640 coupes

```bash
cd "$PROJET/FUNERIA"
(
  if [ -e "$SAM1_RUN" ]; then
    echo "Sortie SAM1 déjà présente : redéfinir DEMO_ID et les sorties." >&2
    exit 1
  fi
  .pixi/envs/default/bin/python src/eval.py \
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

## 5. Recalculer SAM2 automatique sur les 640 coupes

```bash
cd "$PROJET/Funeria_V2"
.venv/bin/python -m funeria.automatic \
  --config configs/sam2_automatic_640.yaml \
  --output "$SAM2_RUN" --device cuda
```

Ne pas ajouter `--z` : sans cette restriction, toute la profondeur est traitée.
Le résultat est `$SAM2_RUN/predictions/union.tif` et son équivalent NumPy.
Il n'y a ni limite de quatre objets ni suivi d'identités 3D.

## 6. Vérifier les deux nouveaux résultats

```bash
cd "$PROJET/Funeria_V2"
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
Ces étapes nécessitent Internet, Pixi et Python 3.12 déjà installés.
Elles ne téléchargent ni les données privées ni les checkpoints.

### SAM1 — environnement historique Pixi

```bash
cd "$PROJET/FUNERIA"
pixi install --locked
```

### SAM2 — environnement neuf

```bash
cd "$PROJET/Funeria_V2"
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip "setuptools>=68" wheel

# Exemple CUDA 12.4 pour la RTX 3080 avec pilote compatible.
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

```bash
cd "$PROJET/Funeria_V2"
python3.12 -m venv .venv-napari
.venv-napari/bin/python -m pip install -e ".[visualization]"
```

Vérifier ensuite que les poids de confiance sont placés dans
`FUNERIA/data/sam_b.pt` et
`Funeria_V2/checkpoints/sam2.1_hiera_base_plus.pt`, puis reprendre à l'étape 2.

## Annexe B — Repli immédiat avec les résultats déjà calculés ce soir

Si le recalcul n'est pas terminé, cette commande affiche les anciens résultats
complets sans aucun nouveau calcul SAM :

```bash
cd "$PROJET/Funeria_V2"
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" ../FUNERIA/logs/eval/runs/presentation_sam_640/sam_urn_segmentation.tiff \
  --prediction "SAM2 automatique" runs/comparison_640/sam2_automatic_full \
  --z 320 --disagreement
```

**Validation de la fiche :** syntaxe Bash et composition Hydra contrôlées ;
les inférences complètes et les installations ne sont pas relancées lors de
sa rédaction. Le repli utilise les résultats existants vérifiés.
