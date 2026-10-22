# FUNERIA → FUNERIA V2 : ce qui change et ce qu'il reste à démontrer

**Support de présentation équipe / client — 23 octobre 2026**

**État du code examiné : 22 octobre 2026 — paquet V2 0.1.0.**

## 1. Le message à retenir

> Nous passons d'un ensemble de pipelines SAM travaillant principalement coupe
> par coupe à une chaîne commune de segmentation guidée, où SAM2.1 propage des
> objets identifiés dans le volume. La V2 rend les expériences plus explicites,
> traçables et comparables. Son fonctionnement logiciel a été testé ; son gain
> de qualité sur les urnes réelles reste à mesurer.

**Ajout pour la comparaison du 23 octobre :** un second mode SAM2 cherche
automatiquement des régions sur **chaque coupe**, comme le parcours SAM V1.
Il ne lit aucune annotation et n'est pas limité aux quatre objets d'un ancrage.
Il produit une union binaire, **sans suivi d'identités 3D**. La découverte
automatique ne garantit ni l'exhaustivité ni la justesse anatomique.

L'objectif métier ne change pas : aider à segmenter les fragments osseux dans
les images de tomographie d'urnes funéraires.

**Ce qui est livré aujourd'hui :** une base d'expérimentation, des adaptateurs
de modèles, un protocole d'évaluation et des sorties exploitables. **Ce qui
n'est pas encore démontré :** une meilleure segmentation que la V1 sur les
urnes, un gain de temps d'annotation ou une segmentation exhaustive autonome.

### Trame orale proposée — 12 à 15 minutes

| Temps | Sujet | Message à faire passer |
|---|---|---|
| 2 min | Point de départ et synthèse (§1–2) | L'objectif reste le même ; la méthode et le cadre expérimental changent. |
| 4 min | Avant / après (§3–4) | Propagation entre coupes, objets distincts, données et évaluation explicites. |
| 3 min | Parcours d'une expérience (§5) | Montrer les entrées, les contrôles et les résultats enregistrés. |
| 2 min | Niveau de validation (§6) | Distinguer tests logiciels et résultats scientifiques. |
| 2–4 min | Suite et décisions (§7) | Choisir ensemble un premier protocole réel et ses critères de réussite. |

## 2. Avant / après : synthèse pour l'équipe et le client

Dans ce document, **V1** désigne le dossier [FUNERIA](../../FUNERIA) et **V2**
le dossier [Funeria_V2](..), tels qu'ils sont présents au 22 octobre.
Il s'agit d'une comparaison des états disponibles, pas d'une reconstitution
de chaque étape historique de développement. La V1 comprend aussi des
évolutions locales récentes : tout son contenu n'est pas nécessairement le
code d'origine remis au début du projet.

| Sujet | FUNERIA — état initial de référence | FUNERIA V2 — état actuel | Conséquence concrète |
|---|---|---|---|
| Organisation | Pipeline Hydra/Lightning, scripts autonomes et notebooks ; voie LoRA séparée. | Paquet `funeria` avec lecteur, orchestrateur, adaptateurs, évaluateur et lanceur d'expériences. | Les modèles partagent les mêmes briques de données et de mesure. |
| Modèle principal | SAM via Ultralytics ; voie SAM original + LoRA 2.5D distincte. Une référence SAM2 existe dans les expériences. | Prédicteur vidéo officiel **SAM2.1** intégré à la chaîne ; adaptateur **SAM3-PVS** également disponible. | La migration SAM2 ne se limite pas à changer le nom d'un checkpoint. |
| Utilisation des coupes | Inférence SAM par coupe ; contexte voisin possible en 2.5D. | Mode vidéo bidirectionnel, ou nouveau mode automatique par coupe indépendante. | Choisir entre suivi guidé et recherche de nouvelles régions sur chaque coupe. |
| Intervention / prompts | Grille de points filtrée par une région d'intérêt, mode automatique ou points ; scripts LoRA visant une inférence automatique. | Mode vidéo : objets indiqués sur un ancrage. Mode automatique : grille issue de l'image sur chaque coupe, sans annotation. | La comparaison de découverte utilise les deux modes automatiques, pas quatre points contre toute une grille. |
| Résultat | Principalement un masque binaire, obtenu par union des propositions. | Mode vidéo : masques par objet, union et instances. Mode automatique : union seulement. | Ne pas attribuer des identités 3D aux propositions automatiques indépendantes. |
| Données / géométrie | Prétraitement en cube et redimensionnement documentés ; chargement des volumes dans le datamodule. | Manifeste explicite, crop non nécessairement carré, conversions global/local, lecture TIFF partielle. | Le calcul peut être limité à une région sans imposer de cube préalable. |
| Intensités | Normalisation et variantes gris/RGB ou 2.5D/CLAHE selon le parcours. | Fenêtrage fixe ou par percentiles, commun à l'épisode, puis conversion RGB8. | La transformation d'entrée est enregistrée et doit être fixée pour les comparaisons. |
| Évaluation | IoU par coupe et cohérence entre coupes dans le pipeline principal ; autres métriques dans des scripts séparés. | Dice, IoU, précision, rappel et comptes de confusion ; scores volumiques et par coupe, par objet et union. | La mesure devient commune aux moteurs et réutilisable après inférence. |
| Annotations | Conversion binaire dans le parcours principal. | Labels de premier plan, fond, ignorés et zones valides explicités. | Une annotation partielle n'est pas assimilée automatiquement à un fond certain. |
| Expériences | Hydra, MLflow et scripts d'exploration déjà présents. | CLI simple, Hydra facultatif, campagnes de variantes et synthèses CSV/JSON. | On prépare et compare des cas sans modifier le code ni le manifeste source. |
| Traçabilité | Configurations et métriques déjà enregistrées via Hydra/MLflow. | Ajout de snapshots des prompts/manifeste, provenance, ressources, statuts et protection des sorties. | On peut retrouver ce qui a réellement été demandé et distinguer un run terminé d'un échec. |
| Adaptation des poids | Boucle d'entraînement SAM-LoRA 2.5D existante. | Briques LoRA, perte masquée et checkpoints, **sans trainer SAM complet**. | La V2 ne remplace pas encore le parcours d'entraînement de la V1. |

**Ce qui est conservé dans l'intention :** volumes TIFF, segmentation assistée
par SAM, indications par prompts, exports de masques et suivi d'expériences.
Hydra et MLflow ne sont donc pas des nouveautés de la V2 ; c'est leur place
dans une chaîne commune et leur caractère facultatif qui changent.

## 3. Le changement central : d'une coupe isolée à la propagation d'objets

### V1 : deux parcours principaux

```text
TIFF + annotation
  → prétraitement / représentation gris ou 2.5D
  → SAM sur chaque coupe + prompts / filtres
  → union binaire des masques
  → TIFF, IoU et suivi MLflow

Parcours séparé : SAM original + entraînement LoRA 2.5D
  → checkpoint LoRA → prédiction binaire du volume
```

Une image **2.5D** place des coupes voisines dans les canaux d'une image
2D. Cela apporte du contexte local, mais ce n'est ni un réseau volumétrique
3D ni la mémoire de suivi du prédicteur vidéo SAM2.

### V2 : une chaîne commune, plusieurs moteurs

```text
TIFF + manifeste + région + prompts sur l'ancrage
  → lecture à la demande + fenêtrage commun + RGB8
  → SAM2.1 (ou autre backend compatible)
      ├─ état indépendant : ancrage → Z supérieurs
      └─ état indépendant : ancrage → Z inférieurs
  → masques par objet + union + instances
  → évaluation après inférence + exports + traces
```

Les coupes **spatiales** sont utilisées comme les images d'une vidéo.
L'ancrage n'est enregistré qu'une fois. Les identifiants d'objets sont
conservés entre les coupes ; les chevauchements restent disponibles dans
les masques par objet. Pour le volume d'instances, le plus grand logit
détermine l'objet retenu ; à égalité, le plus petit identifiant gagne.

**Bénéfice attendu du mode vidéo :** mieux suivre un fragment dans la profondeur
et faciliter l'analyse par objet. **Limites de ce mode :**

- SAM2 n'est pas devenu un modèle entraîné en 3D sur les urnes.
- Un objet absent de l'ancrage n'est pas automatiquement découvert.
- Les corrections sur d'autres coupes et la fusion de blocs ne sont pas implémentées.
- L'identité propagée peut être incorrecte ; elle doit être contrôlée visuellement.
- La V2 ne propose pas encore une interface graphique d'annotation complète.

Le mode **automatique par coupe**, lancé avec `funeria.automatic`, est
distinct : grille de points sur l'image → prédicteur image officiel SAM2 →
filtrage → union binaire. Il découvre des régions absentes des coupes
précédentes, mais n'utilise pas la mémoire vidéo. Les compteurs de masques
retenus peuvent inclure plusieurs propositions du même objet ; ce ne sont
pas des nombres de fragments anatomiques.

SAM3 désigne ici **SAM3-PVS**, pas la détection par texte PCS ni SAM3.1.
Son adaptateur actuel est limité à **CUDA:0** et n'a pas le même niveau
de validation réelle que SAM2.

## 4. Ce qui rend les expériences plus fiables

### 4.1 Données, coordonnées et mémoire

Un **épisode** correspond à un volume, une région, un ancrage et des objets
désignés. Le manifeste déclare les axes, dimensions, chemins et annotations ;
les bornes de crop sont de type `[début inclus, fin exclue]`.

Les points et boîtes sont décrits dans la grille du TIFF source, puis
convertis vers le crop et le modèle. Le paquet n'impose ni cube ni isotropie
et ne devine pas une calibration physique.

La V1 dispose déjà d'un prétraitement TIFF partiel/en streaming : il ne faut
pas présenter toute lecture partielle comme une invention de la V2. La
différence est son intégration au parcours d'inférence V2 : plans lus à la
demande, cache borné et sorties NumPy mappées sur disque.

**Cela ne garantit pas une mémoire GPU bornée** : les états de suivi SAM
peuvent grandir avec l'épisode. Le garde-fou du lanceur estime le **stockage
disque**, pas la mémoire GPU ni le temps de calcul.

Le TIFF n'est pas converti en JPEG ou MP4. En revanche, le passage du gris
à RGB8 est une quantification, suivie des transformations propres au modèle :
ce n'est pas une chaîne « sans perte ».

### 4.2 Évaluer sans confondre indication et résultat

| Notion | Règle V2 | Pourquoi c'est important |
|---|---|---|
| Support | Coupe ayant reçu les prompts. | Elle a fourni une information au modèle. |
| Query | Autres coupes ; **résultat principal** de l'évaluation. | On mesure la propagation hors de la coupe assistée. |
| Vérité terrain | Ouverte par l'évaluateur après sauvegarde des prédictions ; non transmise au backend comme volume de prompts. | Les réponses des coupes query ne servent pas d'entrée directe à l'inférence. |
| Prompts issus des labels | Préparés uniquement depuis l'ancrage, avec origine enregistrée. | C'est une expérience assistée par annotation, pas une segmentation sans intervention. |
| Labels et validité | Premier plan, fond et labels ignorés déclarés ; masque de validité requis si l'annotation est non exhaustive. | Une zone non annotée ne doit pas être pénalisée comme un fond certain. |
| Score volumique | Comptes TP/FP/FN/TN additionnés sur les voxels valides, puis calcul du score. | Une moyenne des scores par coupe n'est pas le même indicateur. |
| Correspondance objet / GT | Mapping explicite entre objets désignés et labels de référence. | Les scores par objet ne constituent pas un benchmark d'instances à appariement automatique. |

La cohérence entre deux coupes reste un diagnostic : deux mauvaises
segmentations peuvent être cohérentes. Elle ne remplace pas une comparaison
aux annotations. Les partitions train/validation/test doivent encore être
définies par l'équipe ; un champ de manifeste ne prévient pas à lui seul
toutes les fuites de données.

### 4.3 Traces et échecs

Chaque run conserve notamment la configuration résolue, les prompts et le
manifeste utilisés, la description du moteur, la provenance, les ressources
et un statut explicite. Une erreur d'import ou de checkpoint n'entraîne
**aucun remplacement silencieux par le moteur de test**. Les résultats
existants sont protégés contre l'écrasement.

Les campagnes exécutent leurs variantes séquentiellement dans des
sous-processus et produisent une synthèse par cas. Elles ne calculent pas
une moyenne trompeuse entre régions ou ensembles d'objets différents.

## 5. Exemple concret à montrer pendant la présentation

### Parcours sur une urne réelle

1. **Confirmer les entrées** : identité de l'urne, image/labels sur la même
   grille, sens des labels, exhaustivité ou validité des annotations.
2. **Choisir une petite région** : bornes XY/Z, profondeur, ancrage et objets
   visibles sur cette coupe. Ne pas commencer par l'urne entière.
3. **Préparer les indications** : points, boîtes ou prompts existants ;
   annoncer s'ils proviennent d'une annotation.
4. **Vérifier visuellement** image, crop et prompts, puis lancer SAM2.
5. **Examiner** masques par objet, union, instances et coupes query.
6. **Lire ensemble** scores, configuration et ressources ; conserver aussi
   les cas d'échec et les fragments manqués.

Le lanceur recommandé est décrit dans [EXPERIMENTS.md](EXPERIMENTS.md).
Après installation et adaptation des chemins de
[configs/experiment.yaml](../configs/experiment.yaml), depuis la racine V2 :

```bash
# Vérifier la géométrie et estimer le stockage, sans lire les pixels ni lancer SAM.
python -m funeria.experiment --plan --set region.depth=4 objects.count=4

# Préparer les entrées et les prompts, sans lancer le modèle.
python -m funeria.experiment --prepare-only --set region.depth=4 objects.count=4

# Lancer un petit cas réel, une fois les entrées vérifiées et les poids installés.
python -m funeria.experiment --set region.depth=4 objects.count=4
```

`objects.count=4` demande **au plus** quatre labels admissibles par défaut,
pas la garantie de trouver quatre fragments. La politique exploratoire
`label_policy: positive` du fichier fourni doit être confirmée sur les
annotations réelles. Les exemples ne constituent pas un protocole validé.

### Test de A à Z : comprendre les sorties, pas comparer SAM et SAM2

**Cette démonstration n'est pas un comparatif V1/V2.** Le premier moteur
est `toy`, pas SAM de la V1 ; le second essai proposé utilise SAM2 de la
V2. Aucun résultat SAM V1 n'est produit par les commandes ci-dessous.
Une ressemblance des images finales ne démontre donc ni une équivalence
SAM/SAM2 ni une absence d'intérêt de la migration.

Ce parcours permet de montrer la chaîne sans données réelles, sans poids
SAM et sans GPU de calcul. Napari nécessite toutefois une session graphique
fonctionnelle (Qt/OpenGL). Il sert ici de **visualiseur externe**, pas
d'interface d'annotation intégrée à FUNERIA.

#### Étape 1 — Installer le cœur et préparer Napari

Depuis la racine V2, dans l'environnement Python du projet :

```bash
python -m pip install -r requirements.txt
```

Pour ne pas modifier l'environnement de calcul SAM, préparer un environnement
de visualisation séparé, également depuis la racine V2 :

```bash
python -m venv .venv-napari
.venv-napari/bin/python -m pip install -e ".[visualization]"
```

Ces commandes sont pour Linux. Sous Windows, utiliser
`.venv-napari\Scripts\python.exe` à la place de `.venv-napari/bin/python`
et adapter la continuation des lignes à PowerShell.
Un environnement Napari déjà fonctionnel peut être réutilisé, à condition
d'y installer le paquet V2 avec `python -m pip install -e .`.

#### Étape 2 — Générer les données et lancer la prédiction

Avec le Python du projet, utiliser des dossiers de sortie encore inexistants :

```bash
python -m funeria.demo --output examples/demo_presentation
python -m funeria.predict --config configs/demo.yaml \
  --manifest examples/demo_presentation/manifest.yaml \
  --output runs/demo_presentation
```

Cette démo utilise **toy**, un seuil avec association de composantes connexes :
**ce n'est pas SAM et son score n'est pas un résultat sur les urnes**.

#### Ce que représentent les images

Le volume généré contient **deux ellipsoïdes artificiels clairs dans un fond
sombre bruité**. Ce ne sont ni des os ni une urne. En 2D, on voit des sections
de ces volumes : des disques ou ovales dont la taille et la position changent
avec Z. En 3D, on voit les deux volumes complets dans la région traitée.

| Élément affiché | Ce qu'il représente | Ce qu'il ne faut pas en déduire |
|---|---|---|
| Image grise | Donnée d'entrée ; les deux formes sont déjà très faciles à distinguer. | Ce n'est pas une segmentation produite par le modèle. |
| Annotation de référence | Formes exactes connues, créées avec les données synthétiques. | Ce n'est pas une seconde prédiction. |
| Instances prédites | Pixels attribués aux deux objets, chacun avec son identifiant. | Une couleur différente ne signifie pas un matériau différent. |
| Union prédite | Tous les pixels prédits, sans distinction entre les deux objets. | Ce n'est pas le résultat SAM de la V1 ; c'est une autre représentation du même run. |
| Curseur Z | Navigation entre les coupes d'un volume déjà calculé. | Déplacer le curseur ne relance pas SAM et n'affiche pas l'apprentissage en direct. |
| Vue 3D | Rendu de la pile de masques 2D. | Elle ne prouve pas l'utilisation d'un modèle entraîné en 3D. |

Deux points sont fournis à **Z global 8**, un par objet. Le pipeline prédit
ensuite les coupes de part et d'autre. Pour comprendre le résultat, commencer
sur cette coupe, afficher l'image seule, puis les instances par-dessus et
enfin se déplacer vers les coupes voisines.

Sur ces données, une simple séparation des intensités suffit déjà :
le fond est entre 0 et 59, les objets à 800 et 920. Avec le fenêtrage de la
démo `[0, 1000]`, `toy` les retrouve sans réseau neuronal. **Un score parfait
est ici un contrôle technique, pas une démonstration de difficulté résolue.**

#### Étape 3 — Ouvrir le résultat superposé dans Napari

Depuis la racine V2, utiliser le script paramétrable
[visualize.py](../src/funeria/visualize.py). Il extrait la **région commune**
aux couches et ouvre les prédictions en couches **Labels**, pas en images
continues. Aucun redimensionnement ni recalage implicite n'est effectué.

```bash
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/demo_presentation/manifest.yaml \
  --prediction "Instances prédites" runs/demo_presentation/predictions/instances.npy \
  --prediction "Union prédite" runs/demo_presentation/predictions/union.npy \
  --prediction "Annotation de référence" examples/demo_presentation/labels.tif \
  --z 8
```

Les tableaux sont ouverts en lecture seule par mémoire mappée. Napari peut
néanmoins allouer de la RAM/VRAM pour le rendu : commencer en 2D. Les couches
sont translatées vers leurs coordonnées **globales en voxels**, sans inventer
d'échelle physique. L'image et la première prédiction sont visibles ; activer
les autres couches dans le panneau de gauche pour les comparer.

#### Étape 4 — Vérifier le résultat pendant la démonstration

1. La fenêtre s'ouvre sur l'ancrage : **Z global 8**.
   Le crop synthétique a la forme **`(13, 56, 84)`**, en Z/Y/X.
2. Faire défiler Z en vue 2D : deux objets sont visibles près de l'ancrage,
   avec les identifiants prédits **7 et 9**. Ils disparaissent naturellement
   aux extrémités ; il n'y a pas forcément deux objets sur chaque coupe.
3. Masquer/afficher « Instances prédites », puis « Annotation de référence »
   pour contrôler les contours sur l'image. Dans cette démo, les labels GT
   sont **1 et 2**, correspondant respectivement aux objets **7 et 9** :
   les couleurs peuvent donc différer sans indiquer une erreur.
4. Activer « Union prédite » seule pour expliquer la différence entre un
   masque binaire et les objets distincts. Le volume d'instances arbitre
   les chevauchements ; les masques par objet restent conservés séparément.
5. Passer en vue 3D avec le bouton **2D/3D** de Napari pour montrer la forme
   des objets, puis revenir en 2D pour contrôler les limites des masques.
   Cette vue ne prouve pas une calibration physique ou une qualité scientifique.
6. Dans `metrics_3d.json`, vérifier le statut `evaluated`, le sous-ensemble principal
   `query` et le **Dice query de l'union égal à 1** attendu pour cette démo
   volontairement simple. Ne pas le présenter comme un score SAM.

Les métriques sont dans `metrics_3d.json` et `metrics_slices.csv` ;
la configuration et le statut sont dans `config_resolved.yaml` et
`run_status.json`. Fermer Napari termine le script sans modifier les résultats.

#### Étape 5 — Vérifier l'intégration SAM2, sans en faire un comparatif

Après installation des dépendances SAM2 et du checkpoint local, remplacer
la commande de prédiction de l'étape 2 par :

```bash
python -m funeria.predict --config configs/sam2.yaml \
  --manifest examples/demo_presentation/manifest.yaml \
  --output runs/sam2_presentation --device cuda
```

Vérifier au préalable le chemin du checkpoint dans
[configs/sam2.yaml](../configs/sam2.yaml). Pour calculer sur CPU, utiliser
`--device cpu` avec `precision: float32`. Dans la commande de visualisation,
remplacer les chemins de prédictions `runs/demo_presentation` par
`runs/sam2_presentation`, en gardant le manifeste de démonstration.
**Le Dice parfait du moteur toy n'est pas une attente imposée à SAM2.**

Le fichier SAM2 utilise par défaut un fenêtrage par percentiles, alors que
la démo `toy` utilise des bornes fixes : ces commandes ne constituent pas
non plus une comparaison à prétraitement identique.

**Si les deux résultats se ressemblent, c'est normal sur ce cas facile.**
SAM2 peut retrouver les mêmes objets qu'un seuil. L'intérêt de cet essai est
de vérifier que les poids se chargent, que les prompts sont acceptés et que
les sorties peuvent être affichées, pas de rendre un avantage visible à
tout prix. La mémoire entre coupes est une différence de fonctionnement ;
elle ne garantit pas un meilleur masque pour chaque image.

Pour les données réelles de la première partie, remplacer plutôt ce chemin
par le sous-dossier **`run/` du cas** produit par `funeria.experiment`, celui
qui contient `config_resolved.yaml` et `predictions/`, pas la racine de la
campagne. Le visualiseur utilisera alors le crop et l'ancrage de ce cas.
Les annotations partielles doivent être interprétées avec leur masque de
validité ; leur simple affichage ne signifie pas que tout le volume est annoté.

**Vérification de ce parcours le 22 octobre :** génération synthétique et
prédiction `toy` exécutées dans un dossier temporaire, puis lecture des
couches image/instances/union/annotation. Forme du
crop, ancrage local, identifiants et Dice query égal à 1 vérifiés.
Le nouveau script remplace le bloc Python à copier. Prévoir un essai graphique
avant la présentation ; les contrôles des tableaux et de la géométrie ne
remplacent pas l'examen visuel ni les tests d'intégration SAM2 ci-dessous.

### Démo réelle préparée : SAM V1 et SAM2 sur l'urne entière en 640³

**Objectif :** comparer visuellement les deux pipelines actuels sur la
**même grille**, pas isoler l'effet du seul modèle. **Pour la comparaison
de découverte, utiliser SAM2 automatique ci-dessous**, pas l'ancien run
guidé limité à quatre objets. L'urne entière n'a pas été relancée ; le nouveau
mode a été vérifié sur trois coupes réelles.

#### A — Périmètre et limites de la comparaison

Les deux méthodes liront
[SP141_US2187_image_640.tif](../../FUNERIA/data/SP141_US2187_image_640.tif) :
**640 coupes de 640 × 640**, champ complet réduit, pas la résolution native.
Le TIFF porte un axe générique `QYX` ; l'interprétation spatiale `ZYX`
est reprise du prétraitement historique et déclarée dans le manifeste V2.

| SAM V1 | SAM2 automatique — recommandé | SAM2 vidéo guidé — autre usage |
|---|---|---|
| `sam_b.pt`, Ultralytics. | `sam2.1_hiera_base_plus.pt`, prédicteur image officiel. | Même checkpoint SAM2, prédicteur vidéo. |
| Grille à pas 32, points limités à l'image brute >60, sur chaque coupe. | Même grille, même seuil >60, sur chaque coupe ; un masque par point et lots de 25. | Quatre points positifs sur Z=320, puis propagation. |
| Score prédit >0,75 ; union après restriction aux intensités >60 et aire ≤5 % d'une coupe. | Mêmes seuils ; aucun filtre de stabilité ou NMS supplémentaire. | Pas de recherche automatique de nouveaux objets. |
| Entrée 2.5D, normalisation par coupe. | Coupe grise RGB8, fenêtrage par percentiles commun au volume. | Coupe grise RGB8, même famille de prétraitement V2. |
| Union binaire. | Union binaire, sans identités 3D. | Union et instances des quatre cibles. |

Ces seuils reproduisent des réglages historiques, **pas des constantes
scientifiquement validées**. La ROI d'intensité n'est pas une annotation.
Un petit objet sans point de grille peut être manqué par les deux modes
automatiques. Il n'y a aucun plafond de quatre masques dans le nouveau mode.
Les architectures, résolutions internes et entrées 2.5D/RGB8 restent différentes :
on compare des pipelines, pas uniquement les poids de deux modèles.

**Contrôle court du nouveau mode**, depuis la racine V2 :

```bash
.venv/bin/python -m funeria.automatic \
  --config configs/sam2_automatic_640.yaml --z 319 322 \
  --output runs/comparison_640/sam2_automatic_preview
```

`--z 319 322` traite trois coupes, bornes de fin exclusives. Le fenêtrage est
estimé sur le crop complet du manifeste, même pour ce contrôle court, pour
conserver les mêmes intensités qu'au lancement complet.

**Validation réelle exécutée le 22 octobre**, avec les réglages livrés :

| Z | Points testés | Masques retenus avant union | Pixels de l'union |
|---|---:|---:|---:|
| 319 | 193 | 49 | 50 656 |
| 320 | 193 | 47 | 40 508 |
| 321 | 186 | 42 | 55 090 |

Ce contrôle a pris environ **6,9 s**, chargement et exports inclus, sur la
RTX 3080 ; pic CUDA alloué environ **1,34 Go**, réservé **2,10 Go**.
Il démontre la découverte de nombreuses propositions, **pas leur qualité**.
Ne pas extrapoler linéairement cette durée à toute l'urne. Le run de contrôle
est `runs/comparison_640/sam2_automatic_grid_smoke_20261022`.

**Lancement complet à effectuer manuellement, Napari fermé :**

```bash
.venv/bin/python -m funeria.automatic \
  --config configs/sam2_automatic_640.yaml \
  --output runs/comparison_640/sam2_automatic_full
```

La [configuration automatique](../configs/sam2_automatic_640.yaml) utilise
le même manifeste 640³, mais **ne lit ni son fichier de prompts ni les
annotations**. Pas d'étape `experiment --prepare-only` nécessaire.
L'export est `predictions/union.tif` et `union.npy` ; aucun fichier
d'instances n'est produit. `discovery_slices.csv` conserve points, propositions,
masques retenus, pixels et durée par coupe. Une coupe sans point admissible
donne une union vide et un compteur nul, pas un repli vers `toy`.
Les métriques sont explicitement `not_evaluated` tant qu'une référence
valide pour cette tâche exhaustive n'a pas été confirmée.
La sortie doit être inexistante ; ne pas écraser le run guidé déjà obtenu.

#### Variante guidée — à ne pas confondre avec le nouveau mode automatique

Les points V2 fournis sont dans les labels **246, 45, 46 et 57** de
l'annotation réduite, à Z=320. Ils sont enregistrés dans
[prompts_SP141_US2187_640_z320.json](../examples/prompts_SP141_US2187_640_z320.json).
Ils ont été choisis spatialement parmi les labels d'au moins 50 pixels,
puis placés à l'intérieur de chaque label. Ce sont des **indications
simulées depuis l'annotation**, pas une découverte autonome.

**Toute l'urne est parcourue, mais tous ses fragments ne sont pas ciblés
par SAM2.** Un masque V1 plus étendu n'est donc pas automatiquement meilleur,
et un masque V2 plus petit n'est pas automatiquement une erreur.
Les identifiants peuvent regrouper plusieurs régions ; ils ne prouvent
pas que chacun désigne un fragment anatomique unique.

Le masque réduit est stocké en `float32`, alors que le préparateur de labels
V2 attend un type entier. Pour cette démonstration, les points déjà vérifiés
sur l'ancrage sont réutilisés en mode `existing`, sans conversion silencieuse
du volume d'annotation. Modifier `objects.count` ne changera pas ces quatre
points : il faut modifier le fichier de prompts si l'on veut d'autres cibles.
Les métriques V2 sont désactivées jusqu'à confirmation de la validité des
annotations. Les scores internes V1 ne seront pas un comparatif chiffré V1/V2.

#### B — Ressources et contrôles sans inférence

Le nouveau mode automatique libère les caractéristiques de l'image après
chaque coupe et n'accumule pas d'état vidéo. Pour 640³, ses sorties denses
NumPy + TIFF représentent environ **0,52 Go**, hors en-têtes et traces.

Les remarques et les étapes de préparation ci-dessous concernent
**uniquement la variante vidéo guidée** :
RTX 3080 **10 Go**, environ **16 Go de RAM totale**.
La faisabilité d'un état SAM2 sur 640 coupes n'est pas garantie. Le lecteur
partiel et `offload_state: true` ne bornent pas les états du modèle ; le
déport vers le CPU peut saturer la RAM. Aucune durée fiable n'est disponible.

Prévoir environ **3,67 Go** de sorties denses V2 pour quatre objets, sans
logits, avec exports TIFF, plus environ **0,26 Go** de masque V1 et les traces.
Ces estimations excluent RAM, VRAM, fichiers d'entrée et caches.
Lancer les deux inférences **séquentiellement**, Napari fermé, hors de la
présentation si possible. En cas de manque mémoire, conserver l'erreur :
ne pas présenter un volume incomplet comme le résultat sur toute l'urne.
Réduire la profondeur serait un autre protocole, à annoncer explicitement.

Dans un terminal depuis la racine **Funeria_V2**, contrôler puis préparer :

```bash
.venv/bin/python -m funeria.experiment \
  --config configs/experiment_full_640.yaml --plan \
  --set output.name=presentation_sam2_640_plan

.venv/bin/python -m funeria.experiment \
  --config configs/experiment_full_640.yaml --prepare-only \
  --set output.name=presentation_sam2_640_prepare
```

Les dossiers nommés doivent être inexistants ; pour recommencer, choisir
un nouveau nom et adapter les chemins suivants. Inspecter le plan et
les prompts dans le sous-dossier `comparison_640` de [runs/](../runs)
après préparation. Le fichier moteur généré est
`presentation_sam2_640_prepare/000_case_000/inputs/predict.yaml`.
Il contient **`max_frames: 640`** ; le YAML SAM2 générique seul limite à 128.

#### C — Commande SAM V1, à exécuter manuellement

Depuis la racine **FUNERIA**, utiliser l'environnement Pixi existant.
Le virtualenv `.venv` historique examiné n'a pas Hydra ; il ne convient
pas tel quel. Ne pas mélanger cet environnement avec celui de SAM2.

```bash
(
  if [ -e logs/eval/runs/presentation_sam_640 ]; then
    echo "Sortie V1 déjà présente : choisir un nouveau nom." >&2
    exit 1
  fi
  .pixi/envs/default/bin/python src/eval.py \
    trainer=gpu data.slice_batch_size=1 data.slice_image_size=null \
    +data.slicing_axis=z data.use_25d_image=true data.slice_jump=1 \
    callbacks=tiff_writing \
    hydra.run.dir=logs/eval/runs/presentation_sam_640 \
    logger.mlflow.tracking_uri=sqlite:///mlflow_presentation.db \
    extras.enforce_tags=false extras.print_config=false \
    extras.codecarbon.output_file=emissions_presentation_640.csv
)
```

`slice_batch_size=1` réduit la taille du lot GPU, pas le nombre de coupes :
les 640 restent parcourues. La V1 charge néanmoins le volume et sa
représentation 2.5D en RAM. MLflow est conservé car le modèle V1 utilise
son logger ; la base de démonstration est séparée de la base historique.

Attendre une fin sans erreur et vérifier la présence des **640 pages**
du TIFF de sortie. Un TIFF partiel peut exister même après un échec V1.
Pour vérifier uniquement la composition Hydra avant lancement, ajouter
`--cfg job --resolve` à la commande Python : aucun modèle n'est alors exécuté.

#### D — Ancienne commande SAM2 vidéo guidé, facultative

Depuis la racine **Funeria_V2**, après l'étape B :

```bash
.venv/bin/python -m funeria.predict \
  --config runs/comparison_640/presentation_sam2_640_prepare/000_case_000/inputs/predict.yaml \
  --output runs/comparison_640/sam2_full --device cuda
```

La configuration dédiée est
[experiment_full_640.yaml](../configs/experiment_full_640.yaml) ; elle réutilise
[sam2.yaml](../configs/sam2.yaml) et le
[manifeste 640³](../examples/manifest_SP141_US2187_640.yaml).
Les résultats attendus sont dans `runs/comparison_640/sam2_full/`.
Le statut doit être `completed` et les métadonnées de prédiction `complete`.

#### E — Une fenêtre Napari pour comparer les deux sorties

Une fois les deux inférences terminées, depuis la racine **Funeria_V2**,
avec l'environnement Napari préparé plus haut :

```bash
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/manifest_SP141_US2187_640.yaml \
  --prediction "SAM1" ../FUNERIA/logs/eval/runs/presentation_sam_640/sam_urn_segmentation.tiff \
  --prediction "SAM2 automatique" runs/comparison_640/sam2_automatic_full \
  --z 320 --disagreement
```

En vue 2D, désactiver SAM V1 et activer SAM2, puis faire l'inverse sur
**les mêmes coupes** : commencer par Z=320, puis 300, 340 et des coupes
plus éloignées lorsque le volume complet sera disponible.
Pour le test court, remplacer uniquement le dossier SAM2 par
`runs/comparison_640/sam2_automatic_grid_smoke_20261022`. L'image et SAM1
sont découpés sur la région commune Z=319–321 ; les coordonnées affichées
restent globales.
Il n'y a plus quatre points jaunes : la grille est générée sur chaque coupe.
L'image complète contient aussi le padding ajouté lors de la réduction
historique : ne pas confondre ce bord artificiel avec une zone anatomique.

Les deux unions sont des couches binaires ; leur couleur n'est pas un score.
La carte de désaccord montre **où les sorties diffèrent**, pas qui a raison.
Les deux moteurs recherchent désormais des régions sur toute l'image ; comparer
les contours, les régions manquées et les débordements, sans considérer une
plus grande surface prédite comme une amélioration automatique. Aucun suivi
vidéo ni identité 3D n'est revendiqué par cette comparaison.

Rester en 2D pour la première comparaison. La carte de désaccord consomme
environ 262 Mo de RAM ; une vue 3D de toutes les couches peut utiliser
beaucoup plus de RAM/VRAM. N'activer qu'une prédiction à la fois.
Cette démo ne comporte pas de recalage automatique : la même grille est
assurée par les fichiers d'entrée et l'absence de redimensionnement ajouté.
Le TIFF SAM1 n'a pas de sidecar d'identité : le script vérifie sa forme,
mais l'utilisateur reste responsable de confirmer qu'il vient de cette image.

**Choisir ce que l'on visualise :**

- `--prediction NOM CHEMIN` est répétable : un ou plusieurs résultats.
  Un dossier de run V2 charge son union ; un fichier TIFF/NPY peut désigner
  explicitement une union, des instances ou une annotation entière.
- `--manifest CHEMIN` fournit l'image, les axes et la région source.
  Sinon utiliser `--image CHEMIN` ; `--axes ZYX` déclare ses axes par défaut.
- Un fichier sans sidecar est supposé en **ZYX sur toute la grille source**.
  Un crop doit conserver ses métadonnées V2 ; les grilles incompatibles,
  runs V2 incomplets et régions sans intersection sont refusés.
- `--z N` choisit la coupe globale initiale, sinon le milieu de la région.
- `--disagreement` exige exactement deux prédictions : 1 = première seule,
  2 = seconde seule, 0 = accord sur leur présence/absence. Ce n'est pas un
  score de qualité ni une comparaison d'identifiants d'instances.
- Ajouter `--check-only` vérifie les entrées sans ouvrir Napari ni allouer
  la carte de désaccord. `--help` affiche toutes les options.
- TIFF mappables non compressés et NPY scalaires 3D uniquement ; labels
  entiers non négatifs. Pas de chargement intégral caché d'un TIFF compressé.

**Contrôles de préparation :** dimensions et types TIFF lus, présence des
poids vérifiée, composition Hydra V1 contrôlée sans exécution du modèle,
plan et préparation SAM2 contrôlés sans chargement du réseau. Le
nouveau mode automatique a aussi été exécuté sur trois coupes réelles, avec
lecture des exports et contrôle de géométrie. Aucune nouvelle inférence sur
l'urne entière n'a été lancée lors de cet ajout.

**Script de visualisation ajouté ensuite :** commande `--check-only` vérifiée
sur les résultats complets SAM1 et SAM2 automatique disponibles ; ouverture
Napari vérifiée sur la région Z=319–321 avec quatre couches (image, deux
prédictions et désaccord), origine globale Z=319 et coupe initiale Z=320.
La fenêtre de test a été refermée. Le rendu doit encore être relu visuellement
sur la session utilisée pendant la présentation.

### Pour conclure scientifiquement sur la différence V1 / V2

Il faut un **second exercice sur une même petite région réelle**, avec
une sortie SAM V1 et une sortie SAM2 V2. La V2 n'expose pas actuellement
de backend SAM V1 : changer `--device`, afficher l'union à la place des
instances ou passer de `demo.yaml` à `sam2.yaml` ne réalise pas cette
comparaison.

Préparer le comparatif ainsi :

1. Choisir une région représentative avec le client, par exemple un fragment
   dont les contours sont peu contrastés ou proche d'un autre fragment.
   Ne pas sélectionner uniquement un cas qui favorise SAM2.
2. Figer la grille, la région, les coupes évaluées et les annotations valides.
   Déclarer les prompts et leur coût humain : comparer les grilles des deux
   modes automatiques, ou annoncer explicitement la différence si l'on choisit
   l'ancrage du mode vidéo guidé V2.
3. Exécuter le pipeline historique SAM V1 et le pipeline SAM2 V2, puis
   remettre leurs résultats dans **exactement le même repère**. Une V1
   redimensionnée en cube ne se superpose pas directement à un crop natif V2.
4. Dans Napari, afficher **la même image source**, la **référence**, l'**union
   SAM V1** et l'**union SAM2 V2**, une prédiction à la fois. Comparer les unions
   pour ne pas confondre un changement de représentation et un gain de qualité.
   Montrer les instances V2 séparément pour illustrer cette fonctionnalité.
5. Parcourir les mêmes coupes query et relever les contours manqués, les
   débordements, les pertes d'objet et les variations entre coupes ; compléter
   avec les métriques et les ressources sur ce périmètre commun.

**Ce qu'on peut annoncer avant cette comparaison :** la V2 ajoute un état de
propagation et des identités d'objets, avec une évaluation plus explicite.
**Ce qu'on ne peut pas annoncer :** qu'elle segmente mieux dans tous les cas.
Si les masques V1 et V2 sont proches, c'est un résultat à rapporter, pas une
raison de fabriquer un exemple artificiellement favorable.

Pour la présentation, séparer donc clairement :
**« voici comment on utilise la chaîne »** (démo synthétique ci-dessus) et
**« voici ce qu'elle améliore sur les urnes »** (comparaison réelle encore
à exécuter et à analyser).

## 6. Ce qui est validé — et ce qui ne l'est pas

**Ajout du mode automatique :** 43 tests ciblés réussis (découverte, grille,
filtrage, stockage, CLI, structure et non-régression guidée), plus un test
d'intégration SAM2 image réel réussi sur volume synthétique avec CUDA.
Le contrôle de trois coupes réelles et ses exports sont détaillés en §5.
Le chargement des tableaux du bloc Napari comparatif a été vérifié sur ces
sorties, **pas le rendu de sa fenêtre graphique**. Aucun gain scientifique
ni exécution automatique de l'urne entière n'est revendiqué.

Les résultats du tableau suivant sont les **contrôles antérieurs rapportés
dans la documentation**, notamment [AVANCEMENT.md](AVANCEMENT.md), avant cet
ajout. Ils ne constituent pas une nouvelle suite complète du mode automatique.

| Contrôle rapporté au 22 octobre 2026 | Résultat | Ce que l'on peut en conclure |
|---|---|---|
| Tests ciblés CLI, adaptateurs, chaîne et structure | 17 réussis | Contrôles logiciels ciblés. |
| Suite complète par défaut | 123 réussis, 2 intégrations opt-in ignorées | Les tests activés passent ; pas tous les réseaux réels. |
| SAM2 réel, CPU, volume synthétique | 1 réussi, environ 67 s pour le test pytest | Le checkpoint a été utilisé avec calcul sur CPU. |
| SAM2 réel, CUDA, RTX 3080, même test synthétique | 1 réussi, environ 10 s pour le test pytest | L'intégration GPU a fonctionné dans cet environnement. |
| Résolution des requirements développement et SAM2 | `pip install --dry-run` vérifié | La résolution a été contrôlée, pas toutes les installations possibles. |

Environnement modèle rapporté : Python **3.12.3**, PyTorch **2.14.1+cu130**,
torchvision **0.29.1**, SAM2 au commit
`2b90b9f5ceec907a1c18123530e92e794ad901a4`, checkpoint
`sam2.1_hiera_base_plus.pt`. Il s'agit de l'environnement testé, pas de
minima imposés. Le test CPU utilisait quatre threads OpenMP/MKL et la
distribution CUDA de PyTorch, pas une installation CPU seule.

**Les durées incluent le chargement et les opérations du test : elles ne
prouvent ni un facteur d'accélération reproductible ni un débit sur l'urne.**

Les rapports du 11 octobre dans [VALIDATION.md](VALIDATION.md),
[EXPERIMENTS_VALIDATION.md](EXPERIMENTS_VALIDATION.md) et
[validation/](../validation) décrivent des étapes antérieures. Leurs nombres
de tests ne doivent pas être additionnés ni présentés comme une nouvelle
mesure du 22 octobre.

### Points non démontrés à ce stade

- Gain de Dice/IoU de la V2 par rapport à la V1 sur un protocole réel commun.
- Qualité, alignement et exhaustivité des annotations des urnes.
- Réduction du temps de travail humain et robustesse sur plusieurs urnes.
- SAM3 avec un checkpoint réel, et fonctionnement du service MLflow.
- Traitement de l'urne entière, fusion de blocs ou découverte de nouveaux objets.
- Entraînement SAM2-LoRA complet, apprentissage SANSA ou gain après adaptation.

Le code d'initialisation SAM2 utilise des structures internes du prédicteur
officiel : toute mise à jour amont doit être accompagnée de tests d'intégration.

## 7. Prochaine étape : démontrer la valeur sur les données réelles

### Protocole proposé à valider en réunion

1. **Sécuriser la référence** : faire confirmer les labels, les zones valides
   et l'alignement image/annotation par les personnes connaissant les données.
2. **Figer un petit jeu de comparaison** : mêmes volumes, régions, objets,
   résolution et coupes query pour la V1 et la V2 ; annoncer le budget de
   prompts et les différences nécessaires entre les méthodes.
3. **Comparer d'abord sans adaptation des poids** : SAM V1 et SAM2.1 V2 ;
   conserver les checkpoints, prétraitements et précisions numériques.
4. **Mesurer la qualité et le coût** : Dice/IoU query, précision/rappel,
   erreurs visuelles par fragment, temps de calcul, RAM/VRAM et intervention
   humaine. Ne pas confondre objets désignés et couverture exhaustive.
5. **Étendre ensuite** : davantage de régions et d'urnes indépendantes,
   puis SAM3 ou adaptation LoRA si le diagnostic le justifie.

**Pas de seuil de succès inventé dans ce support :** les objectifs chiffrés
doivent être convenus avec le client avant de conclure à un gain.

### Décisions attendues

| Décision | À clarifier avec l'équipe / le client |
|---|---|
| Usage prioritaire | Suivre quelques fragments désignés ou viser, à terme, une segmentation exhaustive ? |
| Référence d'évaluation | Quelle urne/région et quelles annotations peut-on considérer comme fiables ? |
| Critère d'acceptation | Quel compromis entre précision, fragments manqués, temps humain et calcul ? |
| Organisation | Qui valide les annotations, qui exécute la comparaison, qui relit les résultats ? |
| Ressources | Quel GPU et quelle fenêtre de calcul pour les premières expériences ? |

**Conclusion à présenter :** la V2 apporte une chaîne plus structurée pour
tester la segmentation guidée et la propagation d'objets. La prochaine
preuve attendue est une comparaison contrôlée sur les urnes, pas seulement
un test logiciel réussi.

## Annexe — repères techniques pour l'équipe

### Où retrouver les changements dans le code

| Fonction | V1 | V2 |
|---|---|---|
| Lecture / données | [one_urn_datamodule.py](../../FUNERIA/src/data/one_urn_datamodule.py), [redim_urn.py](../../FUNERIA/src/utils/redim_urn.py) | [io/tiff.py](../src/funeria/io/tiff.py), [io/manifest.py](../src/funeria/io/manifest.py), [geometry.py](../src/funeria/geometry.py) |
| Inférence | [sam_module.py](../../FUNERIA/src/models/sam_module.py), [eval.py](../../FUNERIA/src/eval.py) | [runner.py](../src/funeria/runner.py), [sam2_backend.py](../src/funeria/backends/sam2_backend.py), [sam3_backend.py](../src/funeria/backends/sam3_backend.py) |
| Découverte automatique par coupe | [sam_module.py](../../FUNERIA/src/models/sam_module.py) — mode grille | [automatic.py](../src/funeria/automatic.py), [sam2_automatic.py](../src/funeria/backends/sam2_automatic.py), [stockage union](../src/funeria/io/automatic.py) |
| Prompts / sorties | [sam_module.py](../../FUNERIA/src/models/sam_module.py) | [prompts.py](../src/funeria/prompts.py), [predictions.py](../src/funeria/io/predictions.py), [export.py](../src/funeria/io/export.py) |
| Mesures | [sam_module.py](../../FUNERIA/src/models/sam_module.py), [compare_tiff_metrics.py](../../FUNERIA/src/compare_tiff_metrics.py) | [metrics.py](../src/funeria/metrics.py), [evaluation.py](../src/funeria/evaluation.py) |
| Expériences / suivi | [configs/](../../FUNERIA/configs), [scripts/](../../FUNERIA/scripts) | [experiment.py](../src/funeria/experiment.py), [experiments/](../src/funeria/experiments), [tracking/](../src/funeria/tracking) |
| LoRA | [train_sam_lora_25d.py](../../FUNERIA/src/train_sam_lora_25d.py), [predict_volume_25d.py](../../FUNERIA/src/predict_volume_25d.py) | [training/](../src/funeria/training) — briques uniquement, pas de trainer équivalent |

### Installation et reproduction

- Cœur : **Python ≥ 3.10**, sans PyTorch pour `toy`. Les moteurs SAM ont
  leurs propres contraintes ; voir [INSTALLATION.md](INSTALLATION.md).
- Dépendances : [requirements.txt](../requirements.txt) pour le cœur,
  [requirements-dev.txt](../requirements-dev.txt) pour tests/Hydra,
  [requirements-sam2.txt](../requirements-sam2.txt) pour SAM2 local.
  Ces fichiers ne sont pas un gel complet d'environnement.
- Poids et données réelles à fournir séparément ; aucun téléchargement
  implicite de checkpoint.
- Choix SAM2 CPU/CUDA avec `funeria.predict --device cpu|cuda` ;
  sans cette option, le YAML reste la référence. Le CPU utilise `float32`.
  L'option est refusée pour `toy`, déjà sur CPU ; SAM3-PVS reste sur GPU.
- Commandes détaillées dans [LANCEMENT.md](../LANCEMENT.md).

Après installation, depuis la racine V2 :

```bash
python -m pytest -q

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
FUNERIA_SAM2_CHECKPOINT="$PWD/checkpoints/sam2.1_hiera_base_plus.pt" \
FUNERIA_SAM2_DEVICE=cpu \
python -m pytest tests/test_sam_integration.py -k sam2 -v

FUNERIA_SAM2_CHECKPOINT="$PWD/checkpoints/sam2.1_hiera_base_plus.pt" \
FUNERIA_SAM2_DEVICE=cuda \
python -m pytest tests/test_sam_integration.py -k sam2 -v
```

Pour approfondir : [contrats et limites](CONTRATS.md),
[état des lieux historique V1](../ETAT_DES_LIEUX_FUNERIA.md) et
[orientations initiales](../AVANCEMENT_PROJET.md).
