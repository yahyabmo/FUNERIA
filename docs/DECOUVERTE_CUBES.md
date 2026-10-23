# Découverte par cubes avec mémoire des objets — expérimental

Ce mode est **séparé** de `funeria.automatic` et de `funeria.predict`. Il ne
modifie pas leurs configurations ni leurs sorties. Il utilise les mêmes poids
SAM2.1, sans entraînement supplémentaire.

L'objectif est d'explorer l'urne par sous-volumes, prolonger les objets dans
plusieurs directions et conserver leurs identifiants entre les visites.
**La qualité anatomique de ces identités n'est pas validée.**

## Ce que signifie « mémoire »

Deux mécanismes différents sont utilisés :

1. **Dans un cube :** la mémoire vidéo de SAM2 propage un masque entre les
   coupes. Les séquences sont parcourues dans les deux sens depuis l'ancrage,
   séparément selon Z, Y et X. Une majorité stricte des axes sélectionnés
   conserve les voxels. Avec deux axes, les deux doivent être d'accord.
2. **Entre cubes :** un registre géométrique global conserve les masques
   acceptés, leurs identifiants et leurs coordonnées dans le TIFF source.
   Lorsqu'un cube recoupe un objet connu, une coupe de sa portion connue
   fournit un prompt masque à une nouvelle propagation SAM2.

L'état d'attention SAM2 est réinitialisé à chaque propagation : on **ne
transporte pas des caractéristiques latentes entre des crops arbitraires**.
Le registre, lui, reste disponible pendant tout le parcours, même après
l'exploration d'une autre région. Il est sauvegardé sur disque.

Un cube disjoint sans recouvrement observé ne fournit pas de preuve d'identité :
une région ressemblante y reçoit un nouvel identifiant provisoire. Aucun lien
anatomique à distance n'est inventé. Le numéro d'un objet dépend de l'ordre de
découverte ; ce n'est pas un label anatomique.

## Essayer sans toucher aux résultats précédents

Depuis la racine de `Funeria_explore`, avec l'environnement SAM2 déjà installé :

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore

# Vérifie le TIFF, la région et le nombre de cubes. Aucun modèle chargé.
.venv/bin/python -m funeria.cube_discovery \
  --config configs/sam2_cubes_640.yaml --check-only

# Réserver une sortie différente des runs SAM1/SAM2 actuels.
CUBES_RUN="$PWD/runs/cubes_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -m funeria.cube_discovery \
  --config configs/sam2_cubes_640.yaml \
  --output "$CUBES_RUN" --device cuda
```

La configuration commence sur **deux cubes de 24³ voxels**, dans une région
de 24 × 24 × 32 voxels du TIFF réduit à 640³. Ce n'est pas l'urne entière.
Un changement de région est possible avec
`--crop Z0 Z1 Y0 Y1 X0 X1` (bornes globales, fins exclusives), à l'intérieur
du crop du manifeste. Les chemins de configuration restent relatifs au
répertoire de lancement, comme pour les commandes existantes.

Ne pas lancer les modèles SAM en parallèle. Une sortie existante est refusée ;
un run échoué n'est pas repris automatiquement. Choisir une sortie neuve.

### Voir les identifiants dans Napari

Après le calcul, dans le même terminal :

```bash
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM2 cubes - instances" "$CUBES_RUN/predictions/instances.npy" \
  --z 320
```

Ouvrir `instances.npy` permet de distinguer les objets par couleur. Passer
le dossier du run à `--prediction` ouvre son union binaire, comme auparavant.
Le sidecar place le petit résultat au bon endroit dans l'urne : aucun recalage
ni redimensionnement n'est ajouté par la visualisation.

## Algorithme, dans l'ordre du code

```text
TIFF source + région d'exploration
    │
    ├── Fenêtrage d'intensité commun à toute la région
    └── Cubes chevauchants, parcours déterministe Z puis Y puis X
          │
          ├── Lire seulement les plans nécessaires au cube
          ├── Retrouver les objets connus qui intersectent ce cube
          │     └── Meilleure coupe connue → propagation multi-axe
          ├── Chercher de nouveaux objets sur plusieurs coupes de chaque axe
          │     └── Grille → masques distincts → dédoublonnage
          │           └── Propagation multi-axe de chaque candidat
          └── Associer le candidat au registre global, ou signaler un doute
                └── Sauvegarder les identités et la couverture du cube
```

La découverte emploie les propositions individuelles du moteur automatique
existant, **avant leur union**. Des points de la grille situés sur un pixel
d'intensité brute supérieure au seuil génèrent des masques. Les filtres
de score prédit et d'aire sont ceux du moteur image, avec les valeurs
spécifiques à cette nouvelle configuration. Le score SAM n'est pas une
précision mesurée contre une vérité terrain.

Les ancrages comprennent le début, le milieu, la fin, les coupes espacées
de `anchor_stride` et les meilleures coupes des objets hérités du registre.
Cette dernière découverte permet de compléter un prompt masque partiel au bord
d'un cube, plutôt que de figer son contour incomplet.
Plusieurs propositions très similaires sur une même
coupe sont dédoublonnées. Une proposition n'est ignorée comme « déjà connue »
que si tous ses pixels portent déjà le même identifiant ; quelques pixels
inconnus peuvent être un prolongement utile à une frontière.

Pour un candidat, chaque propagation utilise **un seul objet**. Les passes
avant/arrière ont des états indépendants. Les autres axes sont réancrés sur
la plus grande section du masque issu du premier axe, puis leurs votes sont
fusionnés. Les prompts masques fixent leur coupe d'ancrage ; les prédictions
sont restreintes au premier plan défini par le seuil d'intensité.

Le fenêtrage RGB est commun à la région entière, pas recalculé dans chaque
cube. Aucune annotation ni aucun fichier de prompts n'est lu pour découvrir
ou associer les objets.

### Règle d'association : une preuve locale, pas une ressemblance

Dans le cube courant :

- `P` est le masque candidat ;
- `K` est le masque d'un objet connu ;
- `D` est le domaine déjà exploré, complété par les voxels déjà étiquetés.

On calcule `intersection(P, K)` et
`IoU_recouvrement = |P ∩ K| / |(P ∩ D) ∪ K|`.
La partie encore inexplorée du candidat ne pénalise donc pas une extension.
Les portions des objets situées hors du cube ne participent pas au score.

| Situation | Décision |
|---|---|
| Aucun objet connu intersecté, candidat non issu d'un objet connu | Nouvel identifiant |
| Un seul objet intersecté, assez de voxels communs et IoU suffisante | Même identifiant, extension du masque |
| Plusieurs identifiants intersectés | Association ambiguë, candidat non écrit |
| Recouvrement trop faible ou ancrage connu perdu | Candidat non écrit, décision enregistrée |

Les labels existants ne sont jamais écrasés par un autre identifiant.
Les cas ambigus ne sont pas fusionnés automatiquement. Cette prudence évite
des fusions silencieuses, mais peut laisser des trous ou plusieurs identités
pour un même fragment. `completed` signifie « parcours terminé », **pas**
« tous les os correctement segmentés ».

## Réglages et ressources

Voir [la configuration](../configs/sam2_cubes_640.yaml).

| Réglage | Rôle |
|---|---|
| `size`, `overlap` | Dimensions ZYX et recouvrement minimal entre cubes ; le dernier peut recouvrir davantage |
| `axes` | Axes utilisés pour la découverte et le vote, par défaut les trois |
| `anchor_stride` | Espacement des coupes de découverte, en voxels |
| `max_candidates_per_cube` | Limite des candidats propagés, reprises incluses, et du tampon de propositions en attente |
| `max_cubes` | Garde-fou contre un parcours volumineux lancé par erreur |
| `match_iou`, `min_overlap_voxels` | Preuves minimales pour conserver une identité |
| `duplicate_overlap` | Intersection rapportée à la plus petite aire pour dédoublonner les propositions 2D |

Les deux limites `max_*` provoquent une **erreur explicite** si elles sont
dépassées : aucune troncature silencieuse des objets ou de la région.
Les côtés sont limités à 128 voxels pour borner la longueur des séquences.
Ce n'est pas une garantie de VRAM constante : SAM2 redimensionne les images
à sa résolution interne et conserve un état vidéo par séquence.

Un seul modèle est partagé entre les prédicteurs image et vidéo. Les états
sont libérés après chaque propagation ; le cache d'images est limité et
l'état vidéo peut être déporté sur CPU (`offload_state`).
Les tableaux de la région entière sont mappés sur disque. Les buffers de
travail portent sur un cube et un candidat, pas sur tous les objets du volume.
Les pages des fichiers mappés restent gérées par le système d'exploitation.

Prévoir environ **12 octets par voxel exploré** pour les tableaux, les exports
et une marge, hors journaux. Avec un TIFF natif volumineux, adapter le manifeste
et commencer par un petit crop ; aucun volume natif n'est chargé intégralement.
Un cube est défini en voxels, pas en millimètres ; un espacement anisotrope
n'est pas corrigé implicitement.

## Où lire le code

| Fichier | Responsabilité |
|---|---|
| [cube_discovery.py](../src/funeria/cube_discovery.py) | Configuration, lancement, statut du run et provenance |
| [cubes/geometry.py](../src/funeria/cubes/geometry.py) | Pavage, ancrages et permutations des axes |
| [cubes/sam2.py](../src/funeria/cubes/sam2.py) | Partage du modèle image/vidéo |
| [cubes/explorer.py](../src/funeria/cubes/explorer.py) | Découverte et propagation multi-axe d'un cube |
| [cubes/memory.py](../src/funeria/cubes/memory.py) | Association des identités et stockage global |

Les modules restent sous la limite de 220 lignes imposée par le projet.

## Sorties et limites de validation

- `predictions/instances.npy` / `.tif` : identifiants provisoires globaux ;
- `predictions/union.npy` / `.tif` : leur union binaire ;
- `predictions/coverage.npy` : domaine effectivement parcouru ;
- `predictions/objects.json` : boîtes globales ZYX, nombres de voxels et cubes
  ayant observé chaque objet ;
- `predictions/observations.jsonl` : décisions `new`, `matched`,
  `ambiguous_multiple_objects`, `insufficient_overlap`, `lost_seed` ou
  `empty_prediction`, avec leurs preuves ;
- `cube_plan.json`, `config_resolved.yaml`, `resources.json` : parcours,
  réglages exacts et ressources mesurées.

Les masques rejetés ne sont pas conservés en volume dense ; leurs décisions
et leurs ancrages sont journalisés. Le registre sauvegardé permet l'inspection,
mais cette première version ne sait pas reprendre un run interrompu.

Les tests synthétiques couvrent notamment le retour sur un objet après une
visite ailleurs, le refus de fusionner deux objets et les transformations XYZ.
Un test opt-in utilise le vrai checkpoint et exerce la mémoire vidéo sur les
trois axes. Les tests réels des anciens modes SAM2 guidé et automatique passent
également. Sur l'urne réelle, la configuration fournie (deux cubes de 24³ dans
une région de 24 × 24 × 32) a terminé en environ 5 min 17 s : quatre identifiants
provisoires, une association entre cubes et six observations rejetées pour
recouvrement insuffisant. Pics mesurés sur la RTX 3060 : **1,66 Gio de RSS
échantillonnée et 0,90 Gio de VRAM allouée** (1,19 Gio réservée).
**Ces mesures ne prédisent pas le coût de cubes plus grands et ne valident pas
l'anatomie.** Le modèle réencode les images pour les différentes propagations :
le coût augmente avec le nombre de candidats, d'axes et de cubes.

Des objets peuvent rester manqués entre les ancrages ou entre les points de
la grille. Le suivi peut dériver, et le vote peut supprimer de fines structures.
Il faut comparer des régions annotées, les faux raccordements, les ruptures
et les frontières selon les trois axes avant de conclure à un gain.
