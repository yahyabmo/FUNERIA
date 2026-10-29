# Contrats et décisions locales de la v0.1

Ce document décrit des choix d'implémentation FUNERIA, pas des propriétés universelles des modèles.

## Données et coordonnées

Le manifeste décrit un épisode. `image.axes` doit être une permutation explicite de ZYX pour un TIFF
scalaire exactement 3D. Les axes Q, T, C et les TIFF 4D ne sont pas devinés. Une permutation peut être
lue sans matérialisation globale lorsque le fichier est mappable. La voie compressée accepte des
pages 2D rangées selon Z. Autres organisations : convertir explicitement plutôt que charger tout
silencieusement. Comparer les annotations au même repère n'est pas garanti par la seule égalité des formes.

Les bornes de crop sont [début inclus, fin exclue]. Les points et les coins des boîtes sont des
centres de pixels XY de la grille canonique du TIFF d'entrée : 0 <= x <= W-1 et 0 <= y <= H-1.
Une boîte doit avoir une largeur et une hauteur strictement positives. Les coordonnées sont
converties une seule fois vers le crop, puis par l'adaptateur vers le repère du modèle.
L'indice z du JSON est global dans le TIFF d'entrée ; l'indice échangé avec un backend est local au crop.

Le paquet n'impose pas de cube ni d'isotropie. Aucun espacement physique n'est deviné. Les champs
spacing_zyx/unit sont conservés dans les sidecars, pas convertis en une distance physique non documentée.
Il n'existe pas d'orientation mondiale ou d'affine récupérée magiquement depuis des métadonnées absentes.

## Fenêtrage

Mode fixed : bornes numériques fournies. Mode percentile : échantillonnage déterministe d'un nombre
borné de pixels de coupes du crop, sans labels. Les mêmes bornes sont ensuite appliquées à toutes
les images de l'épisode. Un fenêtrage dégénéré ou des NaN/Inf provoquent une erreur explicite.
La sortie commune est RGB uint8 ; cela quantifie le TIFF initial et doit faire partie du protocole.
Aucun CLAHE, entrée 2,5D ou réglage automatique sur le Dice test n'est activé.

## Prompts et frontière d'inférence

Un fichier `prompts.json` doit déclarer son repère et l'origine des indications. Pour la v0.1,
tous les objets reçoivent leurs prompts sur la même coupe anchor_z, avant propagation.
Un objet peut recevoir des points positifs/négatifs, une boîte avec ou sans points, ou un masque
2D de support seul. Ce masque doit être 0/1 et avoir la forme XY du TIFF source.
Aucun volume complet d'annotation n'est chargé comme prompt.

Le backend reçoit RGBFrames, une liste de Prompt, l'ancrage local et la direction. Il ne reçoit ni
Episode, ni chemin d'annotation, ni mapping des labels GT. Les annotations ne sont ouvertes par
l'évaluateur qu'après écriture des prédictions. Deux sessions indépendantes couvrent respectivement
z >= anchor_z et z < anchor_z ; la coupe d'ancrage est conservée une seule fois.
Le parcours optionnel `protocol.enabled` accepte les événements multi-Z du
schéma de prompts 2 : initialisations distinctes et corrections d'IDs existants.
Il utilise une session indépendante par direction et introduit chaque événement
à sa coupe, sans précharger les futurs prompts. Voir les
[protocoles E0–E5](PROPAGATION.md) pour la fusion directionnelle, le holdout fixe
et la distinction entre non-initialisation et absence.
La découverte autonome d'objets reste un parcours différent.

## Sortie d'un backend

`PredictionFrame(index, object_ids, logits)` : logits float32 finis, forme [N, H, W], résolution du crop.
Une sortie booléenne/probabiliste doit être convertie explicitement par un futur adaptateur ; pas de
détection heuristique du type de score. Tous les objets sont présents dans chaque sortie, avec un
masque vide si besoin. Un indice manquant/dupliqué ou une forme erronée bloque la finalisation.

Le seuil par défaut est `logits > 0`, pas `> 0.5`. Les masques par objet sont enregistrés avant
arbitrage. L'union est un OR ; les identifiants d'instances résultent du plus grand logit, les égalités
étant départagées par le plus petit identifiant. Cette convention est une règle de rendu,
pas une preuve de séparation correcte des fragments. Le volume `object_masks.npy` conserve les chevauchements.

## Labels et évaluation

Les groupes `foreground`, `background`, `ignore` contiennent des entiers disjoints. Ils sont requis
explicitement : [0, 1], [0, 255] et [0, 1, 2] n'ont pas une interprétation automatique.
Des labels inconnus dans une zone valide provoquent une erreur. Les labels hors validité sont ignorés.
Un volume `validity` est toujours 0/1 ; exhaustive=false requiert ce volume.

`annotation.task=prompted` compare l'union aux objets désignés, selon `object_labels`.
`annotation.task=foreground` compare à toute la classe foreground ; cela peut pénaliser les objets
non indiqués, ce qui n'est pertinent que si cette tâche exhaustive est voulue. Les métriques par
objet sont des comparaisons à correspondance GT explicitement connue, **pas** un mAP/PQ d'instances
avec appariement automatique. Un masque sémantique unique ne permet pas d'inventer des identités GT.

TP/FP/FN/TN sont additionnés sur tous les voxels évalués pour chaque sous-ensemble.
Deux masques vides dans une région connue : Dice/IoU=1. Un seul masque vide : 0.
Aucune région valide : métriques null et effectif 0. Précision/rappel sans dénominateur : null.
Les cas vides sont comptés séparément. Le résultat principal est `query`, hors coupe de support,
y compris pour un prompt ponctuel ; `all` et `support` restent disponibles.

La continuité des prédictions est un diagnostic séparé et ne remplace pas la vérité terrain.
Le package ne choisit pas les partitions, ne fait pas de bootstrap et ne calcule pas encore HD95/PQ.
Le champ split est une trace déclarative, pas un mécanisme de prévention automatique des fuites.

## Parcours distinct : SAM2 automatique par coupe

`funeria.automatic` utilise `Sam2AutomaticBackend`, séparé du protocole
vidéo `Backend.propagate` : aucun objet à propager ni prompt de support à
charger. Seule l'image est lue. Les champs de prompts/annotations du manifeste
ne sont pas utilisés comme entrées du modèle.

Sur chaque coupe native : grille XY à demi-pas, filtrage des points par
`raw > foreground_threshold`, prédiction d'un masque par point en lots,
filtrage par score prédit strictement supérieur à `pred_iou_thresh`, restriction
à la même ROI d'intensité, puis filtre d'aire inclusif et union.
Les points sont des requêtes indépendantes, pas un ensemble de clics du même objet.
Pas de filtre de stabilité ni NMS ajouté ; les propositions peuvent se recouvrir.
Une aire nulle est toujours rejetée. Une grille sans point produit une union
vide avec un compteur nul sans appeler le réseau.

Le fenêtrage est estimé sur le crop du manifeste, indépendamment d'une
restriction de calcul `--z`. Les bornes `--z` sont globales et doivent être
incluses dans ce crop. Aucune identité n'est conservée d'une coupe à l'autre.
La sortie est `union.npy` uint8 0/1 et son export TIFF ; pas d'instances ni
de scores query/support, puisqu'il n'y a pas de support annoté.
Les compteurs de masques ne sont pas des nombres de fragments anatomiques.
`metrics_3d.json` signale explicitement `not_evaluated`.

L'écriture est incrémentale. Les métadonnées `complete` ne sont produites
qu'après toutes les coupes et l'export TIFF ; la sortie entière doit être neuve.
Un échec est enregistré et propagé, sans remplacement par `toy`. La mémoire
des caractéristiques d'image est libérée après chaque coupe ; les images
ne constituent pas un état vidéo croissant avec la profondeur.
Ce mode n'implémente pas encore MLflow, Hydra, campagnes ou évaluation GT.

## Mémoire, traces et échecs

Les plans RGB sont lus à la demande ; les plans normalisés ont un cache LRU borné. Cela ne borne
pas les états de suivi ni les activations de SAM. Les sorties sont écrites dans des fichiers NumPy
mappés sur disque ; prévois aussi l'espace pour les TIFF finaux et pour les logits facultatifs.
La RSS est échantillonnée, pas mesurée de manière instantanée parfaite. Aucune dépense énergétique
n'est estimée dans cette version.

Les sorties existantes ne sont pas écrasées. Un échec produit run_status=failed. Un fichier NPY
partiellement écrit ne devient pas une prédiction complète ; il n'a pas de metadata complete valide.
Les logs MLflow sont facultatifs. Le vrai dossier FUNERIA/data et ses résultats ne font pas partie
de cette livraison.
