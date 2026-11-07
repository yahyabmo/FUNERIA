# Protocoles zero-shot SAM2.1 : E0–E5

Cette extension utilise le **même runner**, les lecteurs TIFF, le fenêtrage,
le stockage des masques, l'évaluateur, les campagnes et MLflow existants.
Elle s'active avec `protocol.enabled: true`. Sans cette option, les anciens
épisodes à ancrage unique conservent leur comportement.

## 1. Ce qui est déclaré, et ce qui est réellement vérifiable

- Le stockage conserve `object_masks.npy` `[objet,Z,Y,X]` avant arbitrage,
  `instances.npy` avec IDs uint32 et `union.npy` binaire. Ces IDs ne prouvent
  pas que les annotations sont des identités anatomiques persistantes.
- `protocol.persistent_instances: true` est une **déclaration explicite de
  l'utilisateur** : une valeur foreground représente un objet suivi en 3D.
  Un masque 0/1 représentant plusieurs os ne satisfait pas ce contrat.
  Aucune composante connexe n'est transformée implicitement en instance.
- Le SAM2 installé à la révision
  `2b90b9f5ceec907a1c18123530e92e794ad901a4` autorise les nouveaux objets après
  le début du suivi. La nouvelle API de session est testée avec ce checkpoint
  et cette révision ; une autre version amont doit être revalidée.
- Les coordonnées des prompts sont globales dans le TIFF, puis converties
  une seule fois vers le crop. Les logits restent à la résolution native.
  Aucun redimensionnement ni recalage spatial n'est ajouté au volume.
- L'alignement physique image/annotation doit être confirmé par l'opérateur :
  les contrats vérifient les axes, dimensions et bornes, pas une affine absente.

Les [contrats généraux](CONTRATS.md) et le
[guide d'installation](INSTALLATION.md) restent applicables.

### Pilote GT → propagation XYZ → découverte périodique

Le [profil cubes_gt_pilot](../configs/sam2_cubes_gt_pilot.yaml) utilise la
**grille native 1707 × 1722 × 1816**, pas l'ancienne grille 640³.
Le [manifeste du pilote](../examples/manifest_SP141_native_pilot.yaml) limite
le calcul à Z=[316,372[, Y=[320,368[, X=[850,898[.
Les axes ZYX et l'alignement image/GT doivent être confirmés sur vos données.
Le label 22 a été confirmé comme cible pour ce pilote ; ce choix n'est pas
une règle générale de classification anatomique.

```bash
# Sans modèle ni création de run ; vérifie aussi la présence du support.
.venv/bin/python -m funeria.cube_discovery \
  --config configs/sam2_cubes_gt_pilot.yaml --check-only

# Choisir une sortie encore inexistante.
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m funeria.cube_discovery \
  --config configs/sam2_cubes_gt_pilot.yaml \
  --output runs/mon_pilote_gt --report \
  --crop 316 372 320 368 850 898 \
  --gt-mask data/SP141_US2187_masks.tif --gt-labels 22 --anchor-z 320 \
  --discovery-period 16 --foreground-threshold 60 \
  --pred-iou-thresh 0.75 --grid-stride 8 --points-per-batch 4 \
  --min-area 16 --max-area-ratio 0.5
```

Le lanceur commun accepte aussi ce profil :

```bash
.venv/bin/python -m funeria.experiment cubes_gt_pilot --plan
.venv/bin/python -m funeria.experiment cubes_gt_pilot \
  --set engine_overrides.cubes.discovery_period=16
```

- **Support oracle** : seule la coupe GT Z=320 dans le crop est lue.
  Un masque distinct par label sélectionné est propagé ; aucun balayage de
  GT en profondeur et aucune transformation implicite des composantes en os.
  Les pixels du masque fourni sont conservés exactement sur le plan support.
  Les IDs exportés restent géométriques et provisoires, pas des identités
  anatomiques validées.
- **Découverte** : uniquement sur les plans Z=320+kD dans la région, avec
  k entier non nul. Ici : Z=336,352,368. Les cubes chevauchants peuvent
  revisiter un même Z avec un contexte différent. Aucun ancrage local
  supplémentaire (milieu, bord, objet connu) n'est ajouté dans ce mode.
  `discovery_period: null` conserve le parcours de découverte historique.
- **Propagation** : vote XYZ et parcours avant/arrière conservés, donc
  résultat non causal. Les cubes transmettent des masques globaux par
  recouvrement, pas la mémoire d'attention SAM2 entre cubes.
- **Coût borné** : trois cubes [24,48,48], maximum 32 candidats/cube ;
  les limites provoquent une erreur explicite, pas une troncature silencieuse.
  Un nouveau crop doit rester dans le manifeste ; pour élargir la région,
  adapter aussi celui-ci. Le support doit être dans le premier étage de cubes.
- **Seuils** : `foreground_threshold` porte sur les intensités brutes du TIFF,
  `pred_iou_thresh` sur le score prédit par SAM2, `min_area` sur l'aire 2D
  après filtrage d'intensité, `max_area_ratio` sur la fraction du plan du cube.
  Ce sont des choix de comportement : les changer peut modifier les résultats.
  La découverte limitée à Z est également un compromis de recherche, **pas**
  une optimisation garantissant les mêmes candidats que la découverte XYZ.

`--report` affiche l'URL du visualiseur HTML local. Deux cases indépendantes,
désactivées par défaut, affichent les **vrais points SAM2 de découverte**
(magenta, y compris ceux dont les propositions sont rejetées) et les
**repères des masques de propagation** (croix cyan). Une croix est un pixel
intérieur du masque transmis, **pas un prompt point**. Les repères sont
positionnés sur leur Z global, y compris pour les masques sur les axes Y/X,
et ne sont pas filtrés par ID.

Sorties supplémentaires :

- `gt_support.json` et `initial_masks.npy` : origine oracle, labels, plan et
  masques 2D réellement utilisés ;
- `cube_prompts.json` : types, axes, cubes et coordonnées globales ZYX ;
- `performance.json` : temps par cube, candidats, appels de suivi, plans de
  découverte et coupes-objets propagées/s. Le débit inclut la découverte
  et la propagation dans les cubes, pas le chargement du modèle ni le HTML.
  Une coupe-objet n'est ni un cube ni une découverte et peut être revisitée.
- `backend.json` : encodages et hits du cache SAM2 ;
- `resources.json` : temps mural total, RAM et mémoire CUDA.

Les RGB8 et le filtre d'intensité sont réutilisés à l'intérieur de chaque
cube sans modification numérique ; les RGB mis en cache sont immuables.
Pour la découverte, seul le plan de labels nécessaire est copié depuis
le registre, au lieu de recopier tout le cube pour chaque proposition.
Le cache de features SAM2 existant reste actif. Float32, résolution native,
seuils et vote sont inchangés : aucune bascule automatique vers bfloat16,
sous-échantillonnage, réduction de grille ou arrêt anticipé.
Les tests vérifient l'égalité des masques et du journal de décisions avec
et sans cache RGB/copie limitée aux plans sur les doubles synthétiques.
Un test opt-in vérifie aussi l'égalité exacte des logits SAM2 float32
avec et sans cache RGB sur XYZ, dans les deux directions.

#### Débit mesuré et précision (pilote, RTX 3080, 3 cubes)

Profil GPU de référence : ~56 % du temps dans l'attention mémoire SAM2
(fp32, tête de dimension 256, noyau `mem-efficient` lent), ~35 % dans
l'encodeur d'image (120 coupes 1024² par cube, déjà encodées une seule fois).
`backend.memory_attention_kernel: math` (actif dans ce profil, `default` ailleurs)
remplace ce seul noyau par une attention fp32 par blocs de 1024 requêtes
(cuBLAS + softmax, sans TF32/bf16, mémoire bornée).

| Variante | Temps cubes | Coupes-objets/s | Voxels différents vs référence | Dice obj.1 / GT 22 |
|---|---|---|---|---|
| fp32, noyau par défaut (référence) | 210 s | 3,43 | 0 | 0,237 |
| fp32, `memory_attention_kernel: math` | 169 s | 4,26 (×1,24) | **0** (décisions et scores identiques) | 0,237 |
| `--precision bfloat16` (étude seulement) | 67 s | 10,7 (×3,1) | 741 (Dice 0,997) | 0,237 |

bf16 modifie aussi un score de découverte proche du seuil (0,757 → 0,781) :
il peut donc changer des décisions. Il n'est jamais activé par défaut.
`offload_state: false` a été mesuré sans gain. Les autres leviers forts
(TF32, réduction de résolution, de grille, d'axes ou de chevauchement) changent
les résultats et restent des choix explicites.

Évaluer un run contre la GT 3D (diagnostic ; une GT incomplète compte les os
non annotés comme faux positifs) :

```bash
.venv/bin/python -m funeria.cube_eval runs/mon_pilote_gt --gt data/SP141_US2187_masks.tif
```

Sur le pilote : rappel 0,995 mais précision 0,135 pour l'objet issu du label 22
(Dice 0,219 hors plan support) ; l'objet est maintenu par SAM2 au-delà de la fin
de l'os et couvre ~85 % de chaque coupe. Les labels 109 et 357 présents dans la
région ne sont pas découverts. Le seuil d'intensité 60 conserve 91 % des voxels
de cette région : il ne sépare pas os et matrice ici.

## 2. Démarrage synthétique, sans GPU

Depuis la racine, avec une démo encore inexistante :

```bash
.venv/bin/python -m funeria.demo --output examples/demo_propagation
.venv/bin/python -m funeria.experiment --config configs/propagation.yaml --plan
.venv/bin/python -m funeria.experiment --config configs/propagation.yaml
```

La [configuration livrée](../configs/propagation.yaml) lance **13 cas E0–E5**,
dont trois graines aléatoires, avec le backend **toy**. Ce contrôle vérifie
le logiciel, **pas la qualité ni les performances de SAM2**.
Les résultats sont dans une nouvelle campagne sous `runs/propagation`.
Ne pas régénérer une démo déjà présente ; ne pas écraser une campagne.

### Après la campagne : ouvrir le rapport visuel

```bash
.venv/bin/python -m funeria.analytics runs/propagation --latest --report
```

La commande affiche le chemin d'un **rapport HTML local** et son URL `file:///…`.
Ouvrir cette URL dans un navigateur, ou sous Linux lancer `xdg-open` suivi du
chemin affiché. Aucun serveur, CUDA ou Napari n'est requis. Aucun modèle n'est
relancé. Matplotlib est requis : s'il manque, installer l'extra existant avec
`.venv/bin/python -m pip install -e ".[plots]"`.

`--latest` sélectionne la campagne/run dont le fichier de statut a été modifié
le plus récemment dans le dossier donné. Cela peut être une campagne échouée
ou seulement préparée : le rapport le signale, sans afficher de faux scores.
Pour choisir exactement une campagne ou une run :

```bash
.venv/bin/python -m funeria.analytics runs/propagation/MA_CAMPAGNE --report
.venv/bin/python -m funeria.analytics runs/propagation/MA_CAMPAGNE/000_MON_CAS/run \
  --report --slices 4
```

Remplacer les noms en majuscules par les dossiers réels. Le lanceur affiche
désormais la commande de rapport exacte en fin de campagne.
Chaque rapport va dans un nouveau dossier `report_<date>/`. `--output` permet
de choisir un autre dossier, qui doit être inexistant.

**Ordre de lecture recommandé :**

1. Vérifier le **backend**, le statut et l'indication **oracle**. La configuration
   de démonstration utilise toy : ses bons scores ne valident pas SAM2.
2. Dans le tableau, lire le **Dice/IoU primaire**, puis ouvrir le nom d'une run.
   Le holdout est prioritaire lorsqu'il existe. Ne pas confondre `query`,
   `support` et `all`, ni comparer aveuglément les groupes différents.
3. Regarder les courbes par Z et les **coupes les moins bonnes**. Les aperçus
   montrent l'image, l'union prédite et les erreurs : vert = vrai positif,
   rouge = faux positif, bleu = région manquée, gris = zone non évaluable.
4. Vérifier le **rappel des objets**, les identités, l'ASSD et la persistance
   après la dernière présence annotée. Une union correcte peut cacher des
   changements d'ID. Une commande Napari permet d'ouvrir les instances.
5. Examiner les cycles et les coûts séparément : cohérence n'est pas justesse,
   et nombre de demandes n'est pas temps humain d'annotation.

`--slices` limite les aperçus à 1–12 coupes par run (3 par défaut). La sélection
privilégie les pires Dice du sous-ensemble primaire, hors cas vides des deux
côtés et zones sans validité. À défaut, des coupes réparties dans le crop sont
affichées, sans prétendre qu'elles sont les pires.
Les aperçus respectent la tâche `foreground`/`prompted`, la validité et le
fenêtrage sauvegardés ; les comptes TP/FP/FN/TN sont contrôlés sur les coupes
affichées. Une image modifiée, des grilles incompatibles ou des annotations
qui ne reproduisent plus ces comptes provoquent une erreur explicite.

Si les TIFF/masques ne sont plus disponibles, utiliser **`--metrics-only`** :
le rapport conserve les métriques archivées et les graphiques, mais n'ouvre
pas les volumes et ne vérifie pas leurs pixels. Aucune qualité n'est inventée
en l'absence d'annotations. Les rapports restent locaux et peuvent contenir
des données privées : ne pas les publier sans autorisation.

Pour utiliser SAM2.1 Base+ sur la même démo après installation des poids :

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m funeria.experiment \
  --config configs/propagation.yaml \
  --set engine_config=configs/sam2.yaml engine_overrides.backend.device=cpu
```

Le CPU convient aux contrôles courts, mais **13 cas et leurs cycles peuvent
prendre longtemps**. Sur une installation CUDA fonctionnelle, utiliser
`engine_overrides.backend.device=cuda`. Ne pas confondre la version CPU de
PyTorch avec un environnement CUDA.

Pour des urnes, remplacer `source.manifest`, la région, les coupes holdout et
les options de sélection dans une copie du YAML. Les données sources ne sont
jamais modifiées. Commencer par `--plan`, puis `--prepare-only`, puis un petit cas.

## 3. Expériences et paramètres

| Expérience | Configuration | Définition |
|---|---|---|
| E0 première coupe | `initialization: first` | Première coupe contenant un objet admissible du pool ; seuls les objets visibles sur cette coupe sont initialisés. **Oracle**, car la pertinence est déterminée par GT. |
| E0 représentative | `initialization: representative` | Coupe maximisant la somme des aires du pool d'objets ; seuls ceux qui y sont visibles sont initialisés. **Oracle**. |
| E0 non-oracle | `initialization: existing`, `objects.mode: existing`, `oracle: false` | L'opérateur fournit les prompts sur la première coupe pertinente, sans balayage de GT par le logiciel. |
| E1 | `initialization: per_object_max` | Un ancrage par objet à son aire maximale admissible, hors holdout ; égalités départagées par le plus petit Z. **Oracle**. |
| E2 périodique | `corrections: periodic`, `period: k`, `budget: B` | Demandes aux distances multiples de k de chaque initialisation, dans les directions couvertes. Les B premières par `(Z,ID)` sont retenues. |
| E2 aléatoire | `corrections: random`, `budget: B`, `seed: s` | Tirage sans remplacement de B couples `(objet,Z)` admissibles. |
| E3 | `direction: forward / backward / bidirectional` | États indépendants par direction. `cycle_distance: k` active aussi le diagnostic aller-retour. |
| E4 | `method: copy` | SAM décode chaque prompt dans un état neuf ; ensuite ses logits/masques sont copiés dans le repère XY aligné jusqu'au prompt suivant. Pas de mémoire vidéo entre coupes. |
| E5 aire | `corrections: adaptive_area` | Une passe pilote sans correction, puis demandes aux B plus grandes variations relatives d'aire. |
| E5 cycle | `corrections: adaptive_cycle` | Une passe pilote, puis demandes aux B plus fortes incohérences aller-retour parmi les couples examinés. |

Les autres paramètres importants :

- `objects.min_area`, `selection`, `count`, `ids` et `seed` restent ceux du
  lanceur. Pour les nouvelles initialisations oracle, le pool est sélectionné
  d'après le maximum d'aire de chaque label sur les coupes admissibles.
  `count`/`require_count` portent sur le **pool**, pas sur le nombre finalement
  visible dans E0. Les critères spatiaux utilisent la position au maximum d'aire.
- `gt_points` et `gt_boxes` réutilisent les constructeurs existants.
  Une boîte initiale dégénérée est refusée ; utiliser un point pour un objet fin.
- Les initialisations oracle et les réponses oracle exigent une annotation
  exhaustive et des plans entièrement valides. Pas de box inventée à partir
  d'une annotation partielle. Les métriques existantes acceptent toujours la validité partielle.
- `holdout_z` contient des **indices Z globaux**, communs à toutes les variantes
  comparées. Ils sont exclus des initialisations et des demandes de correction.
  Si tous les maxima d'un objet sont dans le holdout, E1 utilise le maximum
  parmi les coupes autorisées : ce n'est plus le maximum absolu du volume.
- `cycle_stride` sous-échantillonne les Z locaux candidats au diagnostic.
  `cycle_max_pairs` plafonne le nombre de couples examinés, avec un tirage
  reproductible par `seed` si nécessaire. Le nombre effectif est enregistré.
- `instance_iou` fixe le seuil d'appariement volumique, `small_z` la limite de
  nombre de coupes visibles pour le sous-groupe des petits objets.

### Directions et apparitions/disparitions

Un objet est enregistré dans chaque état seulement lorsque sa coupe
d'initialisation est atteinte. Les futurs prompts ne sont pas préchargés.
Les corrections ne créent jamais un ID. Les IDs ne sont pas supprimés lorsque
le masque devient vide : ils peuvent réapparaître sous la même identité.

En avant, un objet n'est couvert qu'à partir de son ancrage ; en arrière,
jusqu'à cet ancrage. La zone non initialisée est exportée vide mais enregistrée
comme **non couverte**, pas comme absence observée. Les métriques sur toute la
région peuvent donc pénaliser aussi cette différence de couverture.

En bidirectionnel, les logits avant sont retenus à partir de l'ancrage propre à
chaque objet, les logits arrière strictement avant. Il n'y a ni maximum oracle
entre les directions ni moyenne implicite. Chaque coupe/objet est écrite une fois.
La version amont ignore une propagation inverse démarrant exactement à zéro :
la session rejoue dans ce cas le segment terminal 1→0 et ne conserve que 0.

## 4. Budgets, oracle et correction adaptative

**Une unité de budget = une demande pour un objet sur une coupe**, pas une
boîte effectivement obtenue. Une réponse « non visible » ou « boîte dégénérée »
consomme aussi une unité et ne modifie pas l'état du modèle. Elle ne supprime
pas l'objet et n'injecte pas un masque vide oracle.

Les candidats sont déterminés par les initialisations, les directions et le
holdout, **jamais par la présence de GT sur la coupe demandée**. Budget
irréalisable = erreur explicite, pas réduction silencieuse. Le périodique est
un calendrier plafonné, tronqué chronologiquement ; il ne répartit pas
automatiquement B demandes uniformément sur toute l'urne.

Avec `oracle: true`, les réponses de l'annotateur sont simulées depuis la GT
**après** la sélection des demandes. Ces expériences sont une segmentation
assistée oracle, pas une détection automatique. Le sélecteur adaptatif reste
fondé sur les prédictions, mais ses corrections utilisent l'oracle.

E5 est **hors ligne, en un seul tour** : pilote → sélection → nouvelles réponses
→ replay indépendant depuis les prompts initiaux. Il peut examiner les
prédictions de toute la région ; il n'est pas présenté comme un système
causal en ligne. Il ne relance pas une boucle active jusqu'à satisfaction.

Le score d'aire est `abs(Az-Avoisin)/max(Az,Avoisin,1)`, avec le voisin vers
l'ancrage. L'absence de masque n'est pas interprétée comme disparition réelle.
Un cycle avec source ou extrémité vide reçoit une priorité de demande maximale,
mais **pas** un Dice de cohérence égal à 1. Les égalités utilisent `(Z,ID)`.
Comparer les E2/E5 avec **les mêmes initialisations, holdout et B**, sur plusieurs
graines pour les politiques aléatoires. Ne pas assimiler une graine à une urne indépendante.

### Réponses humaines et événements multi-Z

Un fichier de prompts `schema_version: 2` conserve la liste `objects` et ajoute
`action: initialize` ou `action: correct`. Les IDs peuvent se répéter uniquement
pour les corrections ; une seule initialisation par ID et un seul événement
par `(ID,Z)`. Le repère reste `input_tiff_pixels_xy`. Exemple :

```json
{
  "schema_version": 2,
  "coordinates": "input_tiff_pixels_xy",
  "objects": [
    {"object_id": 7, "z": 10, "origin": "manual", "action": "initialize",
     "points": [[120, 80]], "labels": [1]},
    {"object_id": 23, "z": 18, "origin": "manual", "action": "initialize",
     "box": [200, 90, 220, 115]},
    {"object_id": 7, "z": 20, "origin": "manual", "action": "correct",
     "box": [118, 79, 138, 101]}
  ]
}
```

Ces corrections explicites sont utilisées avec `corrections: none` et comptées
séparément ; ne pas les mélanger au budget généré.

Pour un calendrier généré sans GT, utiliser `oracle: false` et `responses`
vers un JSON d'annotations humaines :

```json
{
  "schema_version": 1,
  "coordinates": "input_tiff_pixels_xy",
  "responses": [
    {"object_id": 7, "z": 12, "status": "box", "box": [118, 79, 138, 101]},
    {"object_id": 23, "z": 19, "status": "not_visible"}
  ]
}
```

Les réponses ne sont consultées qu'après le choix des demandes. Toute réponse
requise manquante provoque une erreur. Ce parcours suppose un fichier déjà
annoté ; il n'intègre pas une interface d'annotation interactive Napari.
Les demandes sont sauvegardées avant la lecture des réponses : en cas d'échec,
compléter le fichier humain à partir de `annotation_requests.json`, puis relancer
avec les mêmes paramètres et un **nouveau** dossier de sortie.

## 5. Cycle consistency sans fuite

Pour chaque `(ID,Z)` sélectionné :

1. Prendre le masque prédit à Z comme support d'une **nouvelle session**.
2. Propager jusqu'à `Z+k`, sans corrections intermédiaires ni annotations GT.
3. Fermer cet état, ouvrir un **autre état indépendant**.
4. Injecter seulement le masque prédit à `Z+k`, puis propager vers Z.
5. Comparer le masque initial et le masque de retour avec Dice/IoU.

Le masque initial n'est **jamais** fourni à l'état inverse. Les cycles sont
des diagnostics du backend SAM/toy démarrant sur les prédictions finales
(ou pilotes pour E5), y compris lorsque les prédictions principales viennent
de la baseline copy. Ce ne sont ni la détection de cycle de Floyd, ni une preuve
de justesse. Un mauvais masque stable peut être parfaitement cohérent.

## 6. Sorties, métriques et coûts

Les fichiers usuels restent compatibles avec le
[visualiseur Napari](../LANCEMENT.md#comparer-les-résultats-avec-le-script-napari).
Ouvrir `predictions/instances.npy` pour inspecter les identités ; un dossier de
run ouvre l'union et peut masquer les confusions.

| Sortie supplémentaire | Usage |
|---|---|
| `protocol_summary.json` | Protocole résolu, couverture, supports, signature initiale, demandes et temps |
| `annotation_requests.json` | Demandes, origine des réponses, non-visibilités et boîtes globales |
| `geometry_slices.csv`, `pilot_geometry.csv` | Aire, variation, déplacement des centroïdes XY, IoU adjacent par objet |
| `cycle_consistency.csv`, `pilot_cycles.csv` | Couples Z/Z+k, aires, Dice/IoU, cas vides non mesurables |
| `instance_slices.csv` | Dice/IoU et ASSD 2D par objet, présence connue, label dominant |
| `instance_metrics.json` | Rappel d'objets, faux positifs, identité, petites extensions Z, persistance et ASSD 3D |
| `summary.csv`, `summary.json` | Une ligne par cas, métriques primaires et coûts |
| `aggregates.json` | Moyennes/écarts-types descriptifs par configuration comparable et graines |

**Évaluation primaire :** Dice/IoU volumétriques par cumul des comptes sur le
holdout fixe lorsqu'il est fourni. Les anciens sous-ensembles `all`, `query`
et `support` restent disponibles. `query` seul n'est pas comparable directement
entre deux calendriers qui excluent des coupes de support différentes.
Pour comparer E0/E1 malgré des ensembles d'objets initialisés différents,
`evaluation.mode: foreground` mesure l'union face à **tous** les labels foreground.
Les scores par objet restent à correspondance explicite.

L'évaluation d'instances inclut tous les labels GT foreground présents dans
la région, pas seulement les objets initialisés. Appariement un-à-un par IoU
volumique avec seuil déclaré : rappel, tracks prédits non appariés, rappel
des objets visibles sur au plus `small_z` coupes. Les métriques d'identité
comparent le label dominant à la correspondance déclarée, indépendamment de
ce réappariement. Les chevauchements multi-GT/multi-prédictions sont des
diagnostics de fusion/fragmentation possibles, pas des verdicts anatomiques.

Les mesures d'instances volumétriques portent sur **tous les voxels valides,
supports inclus** : elles sont descriptives, distinctes du score primaire
holdout. Les apparitions, trous et dernières présences sont mesurés **dans le
crop**. Une sortie du crop n'est pas une disparition physique. Une absence
GT n'est comptée comme connue que sur un plan entièrement valide.
Une validité partielle censure les extensions Z : le rappel du sous-groupe
des petits objets devient `null`, au lieu de classer comme petits les objets
dont seules quelques coupes sont annotées. Une égalité de chevauchement entre
plusieurs labels GT est signalée comme ambiguë, pas résolue artificiellement
en identité certaine.

ASSD = moyenne des distances minimales entre les deux ensembles de surfaces
discrètes (connectivité 1), pondérée par leur nombre de points. Elle utilise
l'espacement déclaré, sinon les unités voxel/pixel. Un seul masque vide,
une validité partielle ou le dépassement de `assd_max_voxels` produit `null`
avec une raison explicite. Il n'existait pas d'ASSD dans le cœur précédent.
La 3D porte sur le crop complet, pas sur un empilement artificiel des seules
coupes holdout. Une limite explicite évite de matérialiser des distances
volumiques gigantesques.

Les temps de pilote, replay, réponses simulées et cycles sont séparés ;
le chargement modèle, temps mural et RSS restent dans `resources.json`.
Les compteurs de points, boîtes, masques et demandes sont enregistrés.
**Le temps humain d'annotation n'est pas mesuré** : ni le nombre de boîtes
ni le temps de lecture de la GT ne le remplacent.

MLflow conserve les nouveaux JSON/CSV comme artefacts et les métriques
scalaires lorsque le tracking existant est activé. Aucun service distant
n'est requis.

## 7. Balayages, Hydra et précautions statistiques

Le lanceur existant accepte `cases` OU `sweep`, jamais les deux. Pour une grille
E2/E5, remplacer `cases` par `[]` et définir par exemple :

```yaml
protocol:
  # Conserver les autres champs communs, dont initialization et holdout_z.
  corrections: random
  budget: 4
sweep:
  protocol.corrections: [periodic, random, adaptive_area]
  protocol.seed: [0, 1, 2]
```

Les clés `source.manifest`, `region.z_bounds`, `protocol.budget` et
`protocol.seed` sont également balayables. Chaque volume doit fournir une
région et un holdout cohérents. Les configurations et signatures sont archivées.

Même moteur avec Hydra, en neutralisant les cas prédéfinis :

```bash
.venv/bin/python -m funeria.hydra_experiment --config-name propagation -m \
  'cases=[]' protocol.corrections=periodic,random,adaptive_area \
  protocol.budget=4 protocol.seed=0,1,2
```

Hydra crée un dossier par job ; l'agrégat multi-cas est produit par la CLI
`funeria.experiment`. Les agrégats ne mélangent pas volumes, crops, prétraitements,
poids, annotations, supports initiaux ou budgets incompatibles. Il n'y a pas
de test statistique de supériorité, bootstrap inter-urnes, ou tuning automatique
sur le holdout. Un score élevé sur une urne ne démontre pas une généralisation.

## 8. Limites et décisions scientifiques

- Choisir/confirmer la sémantique d'instance, l'exhaustivité et l'alignement GT.
- Fixer le pool d'objets, les crops, le holdout et les budgets avant l'analyse.
- Comparer plusieurs seuils d'IoU/tailles Z de manière annoncée, pas après
  sélection du meilleur résultat sur les mêmes données.
- Les méthodes n'effectuent pas une découverte autonome d'objets inconnus :
  une nouvelle identité provient d'un prompt humain ou d'un protocole oracle.
- La baseline copy maintient volontairement les masques, même après la
  disparition de l'objet ; cela doit apparaître dans ses faux positifs.
- E5 est un pilote exploratoire à un tour, pas une interface active en ligne.
- Les graines sont archivées ; cela ne garantit pas le déterminisme bit-à-bit
  des kernels CUDA sur tous les matériels.
- L'état vidéo SAM2 n'est pas borné en mémoire par le cache TIFF. Les scores
  temporaires sont mappés sur disque et nettoyés ; le coût croît avec objets ×
  profondeur × surface. Réduire les régions avant une campagne réelle.

Les tests synthétiques et les tests opt-in avec checkpoint vérifient les
contrats et l'exécution ; ils ne valident pas les hypothèses scientifiques
sur les ossements.

## 9. Vérifications effectuées le 28 octobre 2026

Environnement : Python 3.12.3, PyTorch 2.5.1+cpu, checkpoint officiel
SAM2.1 Hiera Base+, révision SAM2 indiquée en section 1.

- Suite complète : **250 réussis, 6 tests d'intégration opt-in sautés** lorsque
  leurs variables de checkpoint ne sont pas définies.
- Exécution séparée avec le vrai checkpoint CPU :
  `test_real_sam2_interactive_late_object_and_correction` réussi (59,52 s),
  puis `test_real_sam2_temporal_runner` réussi (121,20 s). Ce dernier couvre
  les ancrages multi-Z, une correction, les exports, le holdout et le diagnostic
  de cycle dans le nouveau runner. Ces temps sont des contrôles logiciels,
  pas un benchmark comparatif.
- Configuration livrée : **13 cas toy exécutés**, E0–E5 et trois graines
  aléatoires ; tableaux et agrégats produits.
- Hydra : deux jobs supplémentaires, périodique et aléatoire, exécutés.
- MLflow : métriques holdout, paramètres et artefacts vérifiés dans un
  stockage SQLite local temporaire, sans service distant.
- Lecture des sorties par le lecteur du viewer testée ; aucune validation
  visuelle manuelle dans une fenêtre Napari pendant ces contrôles.
- `pip check` et `git diff --check` réussis. Les avertissements Pydantic de
  dépréciation sont non bloquants.

Commandes de tests :

```bash
.venv/bin/python -m pytest -q
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
FUNERIA_SAM2_CHECKPOINT="$PWD/checkpoints/sam2.1_hiera_base_plus.pt" \
FUNERIA_SAM2_DEVICE=cpu \
.venv/bin/python -m pytest tests/test_sam_integration.py \
  -k 'interactive or temporal_runner' -v
```

**Non exécutés pour cette extension :** campagne sur TIFF d'urne réelle,
inférence CUDA, campagne E0–E5 complète avec SAM2 réel, SAM3, mesures du
temps humain et validation anatomique des identités.
