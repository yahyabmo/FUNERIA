# Découverte par cubes avec mémoire des objets — expérimental

Ce mode est **séparé** de `funeria.automatic` et de `funeria.predict`. Il ne
modifie pas leurs configurations ni leurs sorties. Il utilise les mêmes poids
SAM2.1, sans entraînement supplémentaire.

L'objectif est d'explorer l'urne par sous-volumes, prolonger les objets dans
plusieurs directions et conserver leurs identifiants entre les visites.
**La qualité anatomique de ces identités n'est pas validée.**

Pour une nouvelle expérience, utiliser le [lanceur commun](EXPERIMENTS.md#point-dentrée-commun)
et le [profil du pilote](../configs/experiments/cubes_pilot.yaml) :

```bash
.venv/bin/python -m src.funeria.experiment --config configs/experiments/cubes_pilot.yaml --plan
.venv/bin/python -m src.funeria.experiment --config configs/experiments/cubes_pilot.yaml
```

Le second appel génère aussi le rapport HTML. Le moteur et ses paramètres sont
les mêmes ; les commandes élémentaires ci-dessous restent compatibles.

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

### Pilote : première coupe, suivi et nouvelles découvertes avec HTML

[La configuration pilote](../configs/sam2_cubes_pilot.yaml) parcourt trois cubes
de 24³, successifs selon Z : `[316,340[`, `[332,356[` et `[348,372[`.
La région XY reste `[284,308[` × `[280,304[`, soit une région totale de 56 × 24 × 24.
La première couche du **pilote** est donc Z=316, pas Z=0 de l'urne.
Cette région de développement a été choisie en inspectant les annotations pour
contenir un objet au départ et d'autres plus loin ; ce n'est pas un benchmark aveugle.
Le moteur ne lit ni ces annotations ni les prompts du manifeste.
Un premier essai à Z=300 n'a retenu aucun objet initial ; ce résultat négatif a été
conservé. Le départ Z=316 a été choisi après observation d'une proposition initiale,
sans changer les seuils, pour pouvoir exercer le suivi. Cette sélection de
développement ne doit pas être présentée comme une évaluation indépendante.

`cubes.initialization=first_z` limite les **propositions de découverte du premier cube**
à sa première coupe Z. Les masques retenus sont ensuite propagés selon les axes
configurés. Dans les cubes suivants, les objets connus sont repris et la découverte
multi-coupes/multi-axes reste active. Les votes et propagations arrière peuvent
affiner la première coupe : ce protocole n'est pas un traitement strictement causal.
La valeur par défaut `all_anchors` conserve le comportement historique.

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore &&
source .venv/bin/activate &&
CUBES_RUN="runs/cubes_pilot_$(date +%Y%m%d_%H%M%S)" &&
python -m src.funeria.cube_discovery \
  --config configs/sam2_cubes_pilot.yaml --check-only &&
python -m src.funeria.cube_discovery \
  --config configs/sam2_cubes_pilot.yaml --output "$CUBES_RUN" &&
python -m src.funeria.analytics "$CUBES_RUN" \
  --report --slices 12 --output "$CUBES_RUN/rapport_html" &&
xdg-open "$CUBES_RUN/rapport_html/index.html"
```

Le rapport HTML des cubes montre :

- les identifiants découverts dans le premier cube, puis dans les suivants ;
- les réobservations entre cubes et les observations rejetées ;
- l'ancrage et les cubes associés à chaque identifiant ;
- les aires prédites par identifiant sur toutes les coupes, pour repérer les ruptures du suivi ;
- la première coupe et des coupes réparties dans le pilote, avec image, union et instances colorées ;
- une commande Napari pour parcourir toutes les coupes.

Les nouveaux identifiants ne prouvent pas de nouveaux os : une fragmentation peut
créer plusieurs IDs pour un même objet. Les comptes du registre ne remplacent pas
un Dice, un rappel des os ni une validation des identités. Le rapport n'invente pas
ces métriques ; il ne relance pas SAM et ne modifie pas les prédictions.
`--metrics-only` garde les tableaux et graphiques sans ouvrir les volumes.
Le pilote active le pré-encodage CUDA borné, sans réduction de précision FP32.

### Toute la largeur, depuis la première couche utilisable jusqu'au milieu

**Pour une démonstration à échéance courte**, voir le
[protocole rapide sur grandes coupes et l'étude des pavages](DEMO_RAPIDE.md).
Il évite le pavage exhaustif, mais change volontairement le protocole
(Z uniquement, découverte espacée, plafonds d'objets). Ce n'est pas une
accélération à résultats identiques des cubes décrits ci-dessous.

[La configuration demi-urne](../configs/sam2_cubes_half_urn.yaml) couvre
**Z=[52,320[, Y=[0,640[, X=[0,640[** : 268 coupes complètes du TIFF 640³,
sans nouveau redimensionnement. Z=52 est le départ précédemment choisi :
la première coupe contenant une annotation d'au moins 50 pixels. Ce choix
ne garantit pas une détection automatique ; le moteur ne lit pas les annotations.
Z=0 est vide. Le milieu désigne ici Z=320 dans la grille, pas une distance
anatomique calibrée ni une orientation certifiée par des métadonnées.

Le mode **`first_z_layer`** ajoute un passage initial sur toutes les tuiles XY :

1. 49 visites de cubes 128³, recouvrement de 32 voxels ; seules les propositions
   de Z=52 sont utilisées pour initialiser, puis propagées en Z/Y/X.
2. 147 visites d'exploration, sur trois étages Z : `[52,180[`, `[148,276[`,
   `[192,320[`. Le premier étage est **revisité**, sinon les objets apparus
   après Z=52 mais avant le deuxième étage seraient manqués.

Les sources des observations portent `phase=initialization` ou `exploration`.
Le rapport distingue les cohortes à partir de cette phase, pas du seul premier cube.
Une revisite du même cube ne compte pas, à elle seule, comme réobservation dans
plusieurs régions spatiales. `first_z` et `all_anchors` conservent leur protocole.
Ce n'est pas un suivi causal : les propagations arrière affinent les coupes précédentes.

**Coût : ne pas prévoir seulement 1–2 h.** Sur RTX 3060, un sondage réel en FP32
avec cette configuration a mesuré environ **140 s pour un candidat multi-axe
dans un cube 128³**, et 16, 24, 18 propositions distinctes sur trois plans Z
d'un cube dense (avant prise en compte des objets connus). Ce n'est ni une
mesure d'un cube complet ni une estimation fiable du nombre final de candidats.
Avec 196 visites, le calcul peut durer **plusieurs jours**. À titre de scénario,
10 candidats par visite représenteraient déjà environ 76 h de propagation ;
le dédoublonnage, les régions vides et les reprises rendent la charge variable.
La limite de 2 048 candidats par visite est un garde-fou d'échec explicite,
pas un quota tronquant les résultats ni une limite de temps. Il n'y a pas
de reprise automatique après interruption. Ne pas lancer ce profil si le GPU
doit être libéré après 2 h.

Les seuils, la grille, les trois axes et la précision du pilote sont conservés ;
le champ, le pavage, le passage initial et le fenêtrage percentile de la nouvelle
région changent. Les résultats ne sont donc pas censés être identiques au petit pilote.
Le seuil d'aire maximale reste relatif à la tuile ; un objet proposé peut être
de la paroi ou du sédiment, pas nécessairement un os.

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore &&
CUBES_RUN="$PWD/runs/cubes_demi_urne_$(date +%Y%m%d_%H%M%S)" &&
.venv/bin/python -m src.funeria.cube_discovery \
  --config configs/sam2_cubes_half_urn.yaml --check-only &&
(
  set -o pipefail
  .venv/bin/python -u -m src.funeria.cube_discovery \
    --config configs/sam2_cubes_half_urn.yaml --output "$CUBES_RUN" \
    2>&1 | tee "$CUBES_RUN.log"
) &&
.venv/bin/python -m src.funeria.analytics "$CUBES_RUN" \
  --report --slices 12 --output "$CUBES_RUN/rapport_html" &&
xdg-open "$CUBES_RUN/rapport_html/index.html"
```

Le HTML inclut désormais un **visualiseur local de toutes les coupes** :
curseur Z, lecture/pause, opacité, couleurs par ID ou par cohorte initiale/nouvelle.
La coupe complète est affichée à gauche ; le cadre cyan situe la région explorée,
dont les prédictions sont affichées à droite. Les pixels hors région ne sont
pas présentés comme un résultat négatif. Les PNG restent sur la grille native.
Les couleurs d'ID se répètent après 20 ; les numéros visibles sont affichés.
Le graphique d'aires affiche au maximum 12 IDs et précise ce nombre.

Le rapport est disponible **après** une inférence réussie, pas en direct.
Le journal affiche la progression entre visites ; un candidat peut prendre
plusieurs minutes. Les images du visualiseur augmentent la taille du rapport.
Pour le partager, conserver **tout** le dossier `rapport_html`, notamment
`viewer.html` et `viewer_assets/` : aucune connexion réseau ni serveur requis.
On peut aussi régénérer le nouveau visualiseur pour un ancien run de cubes,
dans une sortie neuve, sans relancer SAM2.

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
