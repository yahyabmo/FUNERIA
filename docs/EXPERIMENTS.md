# Lancer une expérience

## Point d'entrée commun

Depuis la racine du dépôt, avec l'environnement déjà installé :

```bash
.venv/bin/python -m src.funeria.experiment --list          # Voir les expériences
.venv/bin/python -m src.funeria.experiment guided_masks --plan  # Vérifier sans calcul
.venv/bin/python -m src.funeria.experiment guided_masks    # Calcul + rapport HTML
```

Remplacer `guided_masks` par le nom voulu :

| Profil | Ce qui est réellement calculé |
|---|---|
| [guided_masks](../configs/experiments/guided_masks.yaml) | Masques GT à Z=52 et Z=80, puis suivi Z jusqu'à 319. **Pas de cubes ni de découverte autonome.** |
| [guided_sweep](../configs/experiments/guided_sweep.yaml) | Six cas guidés : 4/12/80 coupes × 4/12 objets demandés |
| [cubes_pilot](../configs/experiments/cubes_pilot.yaml) | Trois cubes de 24³, vote multi-axes et raccordement des IDs |
| [cubes_half_urn](../configs/experiments/cubes_half_urn.yaml) | Demi-volume, 196 visites : **potentiellement très long** |
| [rapid](../configs/experiments/rapid.yaml) | Découverte espacée, suivi Z partagé et nombre d'objets plafonné |
| [automatic](../configs/experiments/automatic.yaml) | Union indépendante par coupe, sans suivi d'identités |

Ces profils sont des YAML, pas des scripts à modifier. Ils réutilisent les
configurations des moteurs : poids, précision, prétraitement et algorithmes
ne changent pas implicitement. Les identités proposées ne sont pas des os validés.

## Retrouver les résultats

La console affiche le dossier de campagne et le lien du rapport.
Chaque lancement crée une sortie neuve dans `runs/experiments` :

```text
<workflow>_<date>_<identifiant>/
  summary.csv, summary.json       Tableau de tous les cas
  campaign.yaml                  Configuration résolue
  000_case_000/
    inputs/                      Paramètres, manifeste et supports générés
    inference.log                Sortie du moteur
    run/                         Prédictions, scores et provenance
  report/index.html              Rapport à ouvrir
```

Les noms historiques du parcours guidé restent inchangés. Les campagnes sont
séquentielles, avec un processus neuf par inférence. Aucun ancien résultat ni
fichier source n'est écrasé ou déplacé.

| Option | Effet |
|---|---|
| `--plan` | Lit les déclarations, pas les pixels ; ne charge aucun modèle |
| `--prepare-only` | Vérifie les TIFF et prépare les supports ; sans inférence |
| `--no-report` | Ne produit pas de HTML |
| `--report` | Active le HTML pour une configuration qui le désactive |
| `--interactive` | Active le rapport guidé avec navigation par ID |

Un plan ou une préparation n'est pas repris automatiquement : le lancement
normal crée sa propre campagne. Les cubes et le suivi rapide ont déjà leur
visualiseur ; l'automatique indépendant n'a que des aperçus sans IDs.
Si seul le rendu échoue, ne pas relancer SAM :

```bash
.venv/bin/python -m src.funeria.analytics CHEMIN_CAMPAGNE --report
```

## Voir les supports et cubes dans Napari

Le chemin de la run suffit pour retrouver l'image et ses coordonnées :

```bash
.venv-napari/bin/python -m src.funeria.visualize runs/guided_client_20261106 \
  --overlays --z 80
```

Un chemin vers `predictions/instances.npy` fonctionne aussi. Ajouter `--check-only`
pour vérifier sans ouvrir de fenêtre. Les couches se masquent avec leur icône
d'œil dans Napari :

- **Supports GT / manuels** : masques réellement fournis, seulement à leur Z.
- **Prompts positif / négatif** et **boîtes** : indications archivées, si présentes.
- **Cubes actifs (coupe Z)** : contours du pavage archivé, mis à jour en parcourant Z.

Le contrôle client est en pleine largeur : **aucun cube à afficher**. Ses supports
GT sont à Z=52 et Z=80 ; à Z=104, les contours prédits ne sont plus des indications
fournies au modèle. Aucune grille fictive ou liste de points automatiques non
archivés n'est affichée implicitement. Le visualiseur ne relance ni ne corrige la segmentation.
Conserver les fichiers de supports référencés par l'archive.
Pour comparer plusieurs sources, l'ancienne syntaxe `--manifest/--image` avec
plusieurs `--prediction NOM CHEMIN` reste disponible, ainsi que `--disagreement`.

### Examiner la grille de découverte d'une run de cubes

```bash
.venv-napari/bin/python -m src.funeria.visualize \
  runs/experiments/cubes_grille32_20261106_140926/000_case_000/run --grid --z 244
```

`--grid` implique les contours `--overlays` et ajoute deux couches indépendantes,
activables avec l'œil :

- **Grille XY (repere, toutes coupes)** : positions régulières à la coupe courante.
  Cyan = intensité brute au-dessus du seuil ; rouge = position exclue par ce seuil.
  **Ce repère ne signifie pas que SAM a reçu un prompt à chaque coupe.**
- **Points soumis (reconstitues, plans Z)** : points admissibles uniquement sur
  les plans de découverte retrouvés depuis la configuration et les observations.
  Le vert ne signifie ni « os » ni « masque accepté par les autres filtres ».

La grille réutilise le générateur du prédicteur, avec le décalage de chaque cube,
sans chargement de SAM. En Z seul, les ancrages mémoire archivés permettent aussi
de retrouver les plans de redécouverte supplémentaires. Les positions communes
à plusieurs cubes ne sont dessinées qu'une fois ; le repère suit Z sans changer
le choix de visibilité des couches.
Pour une run multi-axes, seule la grille des coupes Z est affichée et la console
signale que certains plans ajoutés par la mémoire peuvent ne pas être documentés.
Cette reconstruction ne remplace pas un journal historique point-par-point :
les scores et masques de toutes les propositions rejetées n'ont pas été archivés.
Elle est refusée pour une run guidée sans cubes. Aucun résultat n'est réécrit.

## Modifier une expérience

Pour un essai ponctuel :

```bash
.venv/bin/python -m src.funeria.experiment rapid --plan \
  --set 'region.z_bounds=[52,96]' 'engine_overrides.schedule.anchors=[52,80]'
```

Pour enregistrer cette variante, créer un YAML à côté du profil de référence :

```yaml
extends: rapid.yaml
region:
  z_bounds: [52, 96]
engine_overrides:
  schedule:
    anchors: [52, 80]
```

Puis `python -m src.funeria.experiment --config CHEMIN_YAML`.
`extends` désigne un seul parent, relatif au YAML ; mappings fusionnés, listes
remplacées, cycles et clés inconnues refusés. Les autres chemins de configuration
sont relatifs au répertoire de lancement ; ceux d'un manifeste restent relatifs
au manifeste. Un nom `output.name` explicite doit être encore disponible.

Pour un balayage, utiliser `--sweep cle=v1,v2` ou un mapping YAML `sweep`.
Pour des cas non cartésiens, utiliser `cases: [{name: ..., overrides: {...}}]`
avec des clés pointées. `cases` et `sweep` sont exclusifs ; `--set` prime sur les
cas nommés, tandis qu'un sweep prime sur `--set` pour son axe.
`output` et `report` doivent être communs à tous les cas.

## Réglages avancés et limites

- **Région** : bornes globales `[début, fin[`, jamais tronquées silencieusement.
  Les moteurs natifs héritent par défaut de leur crop (`mode: inherit`).
  `centered` utilise `center_z` et `depth` ; `bounds` utilise `z_bounds` ;
  `full` prend tout Z. Dans ces trois derniers modes, XY est complet si nul.
  Modifier le crop peut modifier le fenêtrage : c'est une autre expérience.
- **Guidé historique** (`workflow: guided`) : `objects.mode` choisit `gt_points`,
  `gt_boxes` ou `existing` ; sélection `spatial`, `largest`, `random` ou `ids`.
  `count: null` garde tous les labels admissibles sur l'ancrage, pas tous les os.
  `existing` conserve les indications sans appliquer les options de sélection.
- **Masques GT** (`guided_masks`) : `mask_supports` fixe les plans et plafonds.
  Trop d'objets provoque une erreur, pas un tronquage. Protocole oracle, avant
  seulement, sans corrections. Les masques XY restent sur la grille native.
- **Moteurs natifs** : utiliser `engine_overrides`, pas les options `objects`,
  `evaluation` ou `protocol` du préparateur guidé. Les ancrages de découverte
  doivent être adaptés explicitement quand Z change.
- **Évaluation guidée** : `inherit` reprend l'annotation, `none` désactive les
  scores, `prompted` exige la référence. Validité et exhaustivité sont héritées,
  jamais inventées. `label_policy: positive` suppose 0=fond et labels positifs
  cibles ; `declared` respecte les labels déclarés. La qualité reste distincte
  de la cohérence du suivi. Ne pas moyenner des tâches/cibles incompatibles.
- **Ressources** : plafonds natifs conservés. `limits.max_output_gb` est une
  estimation disque, pas RAM/VRAM/temps ; indisponible pour cubes/rapid, donc null.
  Aucun repli silencieux vers CPU ou toy. Les échecs restent dans les statuts
  et logs ; `continue_on_error` conserve un code final non nul en cas d'erreur.

Pour rejouer des indications déjà préparées : `workflow: prediction` et
`engine_config: CHEMIN/config_resolved.yaml`, en conservant ses fichiers référencés.
L'entrée Hydra facultative garde sa propre composition (pas `extends`) et ses
balayages `-m`. Les anciens modules CLI restent des entrées compatibles.
Les initialisations multi-Z, corrections et cycles sont documentés dans
[PROPAGATION.md](PROPAGATION.md) ; les réglages du guidé dans
[experiment.yaml](../configs/experiment.yaml).

### Accélération SAM2 sans réduction de précision

`backend.prefetch_features=true` pré-encode une coupe à la fois sur CUDA, dans
un cache de deux entrées et un flux réutilisé. Aucun passage à bfloat16/TF32 ni
encodage par lots. L'option est inactive sur CPU.
Le contrôle RTX 3060 sur 588 coupes est passé de 242,75 à 225,71 s pour la
propagation et le stockage, avec masques et métriques identiques ; ce gain de
7 % n'est pas garanti sur d'autres tâches. Désactiver par
`--set engine_overrides.backend.prefetch_features=false`.

Les profils de **cubes** activent aussi `backend.shared_feature_cache_mb=4096`
(Mio, soit 4 Gio). Dans chaque cube, les encodages vidéo sont réutilisés entre
candidats et sens de propagation, avec des sources distinctes par axe. Les
états de suivi, l'ordre des candidats, les prompts et les filtres restent inchangés.
Le cache est libéré en fin de cube, y compris sur erreur. Il ne partage ni la
mémoire temporelle entre objets ni les encodages image de la découverte : son
prétraitement diffère de celui de la vidéo.

Ce plafond porte sur les tenseurs conservés, **pas sur toute la VRAM** : modèle,
états de suivi, calculs temporaires et préchargement s'ajoutent. Une fois rempli,
le cache conserve ses entrées et recalcule les autres images sans supprimer de
candidats. Il est inactif sur CPU et hors d'une portée de réutilisation de cubes.
Les positions ne sont mutualisées qu'après comparaison exacte des tenseurs.
Le fichier `run/backend.json` archive les hits, encodages et octets retenus.
Pour revenir au comportement précédent ou réduire le budget :

```bash
--set engine_overrides.backend.shared_feature_cache_mb=0
```

Mesures RTX 3060 / SAM2.1 Base+ FP32, préchargement activé dans les deux cas :

| Contrôle sur le TIFF de l'urne | Sans cache partagé | Avec cache partagé |
|---|---:|---:|
| Trois candidats, cube 128³, deux répétitions par mode | 143,57 s | 108,61 s (**−24 %**) |
| Exploration complète Z=[244,256[, XY=[256,384[², deux sous-volumes 8×128×128 | 29,84 s | 15,07 s (**−49 %**) |

Le premier contrôle réutilise trois masques automatiques fixes aux Z locaux
0, 64 et 96 : 390 appels d'encodage deviennent 128, avec égalité exacte des
386 sorties de logits. Il chronomètre la propagation, pas le chargement du
modèle ni la découverte des supports. Le second inclut découverte et exports :
6 IDs, 10 observations ; instances, union, couverture, registre et décisions
strictement identiques. Aucun de ces contrôles ne lit les annotations.
Ils ne remplacent pas une mesure complète de l'ancienne run de 37 minutes.
Sur le contrôle 128³, le pic CUDA alloué passe d'environ 1,03 à 4,38 Gio
(jusqu'à 6,68 Gio réservés par PyTorch). Le gain dépend du nombre de candidats
qui réutilisent les images ; un seul candidat ou un cache trop petit peut peu
bénéficier du partage. Aucun gain de qualité de segmentation n'est attendu.

La gestion des statuts, ressources, provenance et nettoyage des trois moteurs
de découverte est mutualisée ; leurs calculs restent distincts.
La GUI de sélection visuelle des zones reste une étape séparée.
