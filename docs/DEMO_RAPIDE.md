# Démonstration rapide : grandes coupes, découverte espacée, suivi Z

## Lancement unifié

Le [lanceur commun](EXPERIMENTS.md#point-dentrée-commun) remplace l'enchaînement
manuel des préparateurs, de l'inférence et du rendu :

```bash
.venv/bin/python -m src.funeria.experiment --config configs/experiments/guided_masks.yaml --plan
.venv/bin/python -m src.funeria.experiment --config configs/experiments/guided_masks.yaml
```

Le [profil guidé](../configs/experiments/guided_masks.yaml) reproduit le contrôle
décrit ci-dessous, avec son visualiseur. Le [profil rapide](../configs/experiments/rapid.yaml)
reprend le moteur automatique et ses paramètres, sans le présenter comme équivalent
au contrôle guidé. Les anciennes commandes détaillées ci-dessous restent valides.
Les nouveaux résultats sont regroupés dans `runs/experiments/<campagne>`,
avec un rapport d'ensemble dans `report/index.html`.

## Choix retenu pour la présentation : contrôle guidé

Après inspection de la calibration automatique, le calcul long automatique a
été arrêté à la demande de l'utilisateur. Ses 6 IDs initiaux recouvraient seulement
6 pixels des annotations sur Z=52 ; plusieurs masques représentaient visiblement
la paroi ou du sédiment. Ce résultat ne peut pas être présenté comme six os détectés.
La calibration terminée est conservée, le run interrompu est marqué `cancelled`.

Le contrôle prioritaire fournit à SAM2 les **masques annotés** sur deux plans :
le label 3 à Z=52, puis 13 autres labels admissibles à Z=80. Il suit ainsi
14 régions sur Z=[52,320[, en pleine largeur 640×640. Il n'y a pas de correction
ultérieure ni de découverte automatique. Les supports sont explicitement
`simulated_from_gt`, avec `protocol.oracle=true`, `direction=forward`.
Les déclarations de validité/exhaustivité de la référence sont héritées du
manifeste source, pas certifiées par ce préparateur.

La sélection ne consulte que les deux plans de support (aire ≥50 pixels).
Les autres annotations servent au schéma d'évaluation et à l'évaluation après
inférence, pas aux masques transmis à SAM2. Les scores principaux portent sur
des coupes holdout à partir de Z=96, tous les 8 plans : les supports sont exclus.
Ce contrôle mesure **la propagation depuis des contours fournis**, pas la
capacité à découvrir des os.

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore &&
GUIDED_RUN="$PWD/runs/controle_guide_$(date +%Y%m%d_%H%M%S)" &&
.venv/bin/python -m src.funeria.guided_demo \
  --output "${GUIDED_RUN}_inputs" \
  --z 52 320 --supports 52 80 --min-area 50 --max-objects 16 &&
.venv/bin/python -m src.funeria.predict \
  --config "${GUIDED_RUN}_inputs/config.yaml" --output "$GUIDED_RUN" &&
.venv/bin/python -m src.funeria.analytics "$GUIDED_RUN" \
  --report --interactive --slices 12 --output "$GUIDED_RUN/rapport_html" &&
xdg-open "$GUIDED_RUN/rapport_html/index.html"
```

`--interactive` ajoute la navigation sur toutes les coupes et le filtre par ID
aux rapports guidés ; le comportement statique historique reste inchangé sans
ce drapeau. Le visualiseur signale l'origine oracle des supports. Vert = IDs du
premier support, orange = IDs introduits ensuite **depuis les annotations**.
Le filtre permet d'isoler une région malgré les couleurs répétées.
Le zoom d'affichage 1×/2×/4×/8× centre le détail sur l'ID filtré et conserve
la coupe complète à gauche. Il ne change ni les prédictions ni la résolution
d'inférence ; les pixels sont affichés sans lissage.
Il ne faut pas utiliser « nouveaux os détectés » pour décrire ces introductions.

Le préparateur ne charge pas SAM2, ne modifie pas les sources, conserve les
masques sur la grille native et refuse de tronquer silencieusement les objets
si le plafond est dépassé. Ses fichiers permettent de relancer le contrôle.

L'étude des pavages peut être liée à ce contrôle terminé :

```bash
.venv/bin/python -m src.funeria.paving_study \
  --config configs/sam2_rapid_demo.yaml \
  --demo "$GUIDED_RUN" \
  --calibration runs/rapid_calibration_20261106_110655 \
  --output "runs/etude_pavages_$(date +%Y%m%d_%H%M%S)"
```

La configuration rapide fournit ici uniquement la région et les paramètres
comparés dans l'étude ; elle ne transforme pas le contrôle guidé en découverte
automatique. Omettre `--calibration` si ce résultat local n'est pas disponible.

### Mesures obtenues pour le contrôle client

Le contrôle de 14 régions a terminé en **848,05 s** (14 min 08 s), dont
821,08 s de propagation et stockage. Le Dice de l'union sur les 28 plans holdout
est **0,265** : ce n'est pas une segmentation suffisamment fiable pour annoncer
une reconstruction exhaustive des os. Des cas particuliers fonctionnent mieux
(ID 107 : Dice 0,761 ; ID 6 : 0,720), tandis que l'ID 3 est perdu sur ces plans.
L'ID 393, vide dans la référence et dans la prédiction holdout, n'est pas utilisé
comme exemple de réussite malgré son score conventionnel de 1.

Sur 169 échantillons `nvidia-smi`, l'activité moyenne de l'appareil était de
94,24 % (médiane 100 %), avec 3 166 MiB de VRAM utilisée au maximum.
Cette mesure inclut les applications du bureau et ne mesure pas l'occupation
des unités de calcul. Le pic alloué par PyTorch pour le contrôle était de
1 183 430 144 octets. Remplir davantage la VRAM n'est donc pas, à lui seul,
une solution démontrée au problème.

Un test supplémentaire a isolé **le même label 3**, avec le même masque initial
Z=52, les mêmes poids FP32, la même fenêtre d'intensité et les mêmes plans
d'évaluation. Les fenêtres XY sont centrées sur le masque initial, sans utiliser
la trajectoire GT future pour choisir leur position :

| Champ d'entrée XY | Temps complet | Dice sur le même ROI commun 128² | Cible GT couverte sur les plans évalués |
|---|---:|---:|---:|
| 128² | 105,51 s | 0,053 | 80,49 % |
| 256² | 103,87 s | 0,060 | 100 % |
| 640² | 110,03 s | 0,000 | 100 % |

Ce sont des **champs XY avec suivi Z**, pas trois exécutions du moteur de cubes
multi-axes. La durée est proche car le modèle encode à taille interne fixe.
Sur cette cible, changer uniquement le champ n'a pas résolu la dérive ou la perte
du masque. Ce test exploratoire sur une seule cible ne permet pas de généraliser
la qualité aux autres os. Les configurations et sorties sont conservées dans
`runs/guided_roi_study_20261106/`, avec comparaison visuelle sur les mêmes voxels.
Chaque configuration peut être relancée avec `src.funeria.predict --config`
et un `--output` neuf ; les rapports n'altèrent jamais les prédictions.

## Alternative automatique conservée pour l'étude

Ce protocole est **distinct des cubes XYZ**. Il vise une démonstration qualitative
concrète dans un budget raisonnable, pas une segmentation exhaustive ou une
accélération à résultats identiques du moteur cubes.

## Protocole choisi

[La configuration](../configs/sam2_rapid_demo.yaml) conserve les poids SAM2.1
base-plus, le backend FP32 et la grille source du TIFF réduit à 640³.

- Région : Z=[52,320[, Y=[0,640[, X=[0,640[ ; 268 coupes complètes.
- Découverte automatique sur Z=52, 80, 144, 208 et 272.
- Au plus 6 nouveaux IDs par plan et 30 au total, classés par score SAM décroissant.
- Une seule session vidéo SAM2, partagée entre tous les objets ; propagation
  **vers Z croissant uniquement**, sans vote entre les axes.
- Les objets connus sont prédits sur le prochain plan de découverte avant de
  rechercher de nouveaux objets sur ce plan.
- Une proposition recouvrant les prédictions connues sur au moins 25 % de son aire
  est rejetée. Les propositions restantes sont dédoublonnées avec le même helper
  que le moteur cubes, puis soumises aux plafonds.
- Les supports automatiques retenus sont sauvegardés, avec les scores et les
  couches de naissance. Aucune annotation ni aucun prompt GT n'est lu.

Le fenêtrage est fixé pour toute la région. La découverte utilise une grille de
8 pixels, des lots de 4 points, un seuil brut de 60, une aire minimale de 50 pixels
et une aire maximale de 2,5 % de la coupe. Cette aire maximale filtre uniquement
les **propositions initiales**, pas la croissance ultérieure des prédictions.
Le fond sous le seuil brut est exclu pendant le suivi. Ces filtres ne constituent
pas un classifieur « os / paroi / sédiment ».

## Compromis à expliquer au client

1. **Toutes les images sont parcourues, mais pas tous les os recherchés.**
   Les cinq plans de découverte représentent 1,87 % des 268 plans Z. Entre eux,
   seuls les IDs déjà initialisés sont suivis. Un objet bref peut être manqué.
2. **Les plafonds sont des omissions volontaires, jamais cachées.**
   Le journal et le rapport affichent les propositions omises par le budget,
   séparément des doublons et des recouvrements avec des objets connus.
3. **Un nouvel ID ne prouve pas un nouvel os.** Des fragments de paroi ou du
   sédiment peuvent être proposés. Une disparition/réapparition peut créer
   plusieurs identités ; il n'y a pas de réidentification anatomique distante.
4. **Le suivi peut dériver.** Un masque peut grossir et absorber d'autres régions.
   Un score SAM élevé n'est pas une précision mesurée sur des annotations.
5. **Les sorties nulles avant la naissance d'un ID ne prouvent pas son absence.**
   Les dates d'initialisation sont conservées dans les métadonnées.
6. **Le grand champ change l'échelle interne.** SAM2 encode les images à taille
   interne fixe ; un petit fragment occupe moins de pixels internes dans une coupe
   complète que dans un petit crop. L'effet sur la qualité n'a pas été validé.

La calibration sur 44 coupes complètes Z=[52,96[, avec découverte à Z=52 et Z=80,
a retenu 6 IDs initiaux puis 6 nouveaux en **117,85 s** sur RTX 3060.
Un hook sur l'encodeur a mesuré **46 appels** : 44 images vidéo et deux images
de découverte, malgré le suivi de plusieurs objets. Le résultat et les supports
sont conservés dans
`runs/rapid_calibration_20261106_110655/`.
Le prétraitement de cette calibration utilise la fenêtre fixe mesurée sur la
région finale ; sa durée ne garantit pas celle du parcours complet.

## Lancer et afficher

```bash
cd /home/farnoud/Bureau/Projet_semestriel/Funeria_explore &&
DEMO_RUN="$PWD/runs/demo_client_$(date +%Y%m%d_%H%M%S)" &&
.venv/bin/python -m src.funeria.rapid_discovery \
  --config configs/sam2_rapid_demo.yaml --check-only &&
.venv/bin/python -u -m src.funeria.rapid_discovery \
  --config configs/sam2_rapid_demo.yaml --output "$DEMO_RUN" &&
.venv/bin/python -m src.funeria.analytics "$DEMO_RUN" \
  --report --slices 12 --output "$DEMO_RUN/rapport_html" &&
xdg-open "$DEMO_RUN/rapport_html/index.html"
```

Le visualiseur parcourt **toutes** les coupes, même si les aperçus statiques sont
limités à 12. Il propose lecture/pause, opacité, image seule, couleurs par ID ou
par cohorte initiale/nouvelle. Le HTML est local et ne relance pas SAM2.
Partager le dossier de rapport entier, pas seulement son fichier d'entrée.

Une interruption marque le run en échec ; pas de reprise automatique.
Le plafond d'objets borne le travail, pas le temps mural exact. Garder une marge
pour la génération et la vérification du rapport.

## Formaliser et comparer les pavages

Pour un axe de longueur `L`, côté `s`, recouvrement `o`, le pas est `s-o`.
Avec des cubes entiers et le dernier cube réaligné sur la borne finale :

```text
n = 1                              si L <= s
n = ceil((L-s)/(s-o)) + 1           sinon
N_cubes = nZ * nY * nX
N_visites = N_cubes + nY*nX         pour first_z_layer
```

Le recouvrement effectif du dernier cube peut dépasser `o`. Exemple :
sur Z=[52,320[, des cubes de 256 donnent `[52,308[` et `[64,320[` :
**244 coupes de recouvrement**, et non les 64 demandées.
Des pavés tronqués en bordure donneraient `[52,308[` puis `[244,320[`,
mais ce parcours n'est pas implémenté dans le moteur cubes actuel.

L'étude HTML compare :

- cubes de 64 ou 128, avec différents recouvrements ;
- pavés anisotropes 32Z × 128Y × 128X ;
- cubes de 256, **théoriques** : la limite du moteur existant reste 128 ;
- bordures tronquées, **théoriques** ;
- exclusion des tuiles sans aucune intensité au-dessus du seuil, **théorique** ;
- une colonne locale, dont la couverture manquante est explicitement chiffrée.

Le filtrage du fond est calculé sur le vrai TIFF, sans annotation. Il ne suffit
pas d'éviter les coins noirs pour éviter tout le coût d'une urne dense.
Une exploration adaptative autour des IDs connus nécessiterait aussi un
balayage indépendant pour découvrir les objets éloignés de ces IDs.

```bash
.venv/bin/python -m src.funeria.paving_study \
  --config configs/sam2_rapid_demo.yaml \
  --demo "$DEMO_RUN" \
  --calibration runs/rapid_calibration_20261106_110655 \
  --output "runs/etude_pavages_$(date +%Y%m%d_%H%M%S)"
```

`--demo` et `--calibration` sont optionnels et doivent désigner des runs terminés.
L'étude ne charge pas SAM2. La redondance des passages voxel n'est pas une
estimation de temps : le nombre de candidats et les propagations dominent le coût.
Une VRAM partiellement utilisée n'implique pas un GPU inactif ; une activité GPU
de 100 % n'établit pas non plus une occupation optimale de toutes ses unités.
Le changement de précision et la suppression de l'offload demandent une
validation dédiée des masques et du pic mémoire, pas seulement un chronométrage.
