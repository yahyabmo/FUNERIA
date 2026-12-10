# Suite du projet (à partir du 10/12/2026)

Ce dépôt reprend le code de l'équipe (malghor/Funeria_explore, dernier commit du 13/11,
historique conservé) et y ajoute la suite du travail. Calculs sur deepeirb (GPU).

## Point de départ, reproduit le 10/12

Pipeline : U-Net 2.5D sur une coupe sur 8, instances par watershed sur les cœurs, une boîte par
instance pour SAM2.1 (propagation ±8 coupes), puis fusion des morceaux en os 3D.

| R2, P = 8, boîtes | Rapport du 13/11 | Relance du 10/12 |
| --- | --- | --- |
| U-Net, Dice de validation | ≈ 0,82 | 0,824 |
| Pipeline fusionné : objets / os retrouvés / Dice | 94 / 11 sur 63 / 0,575 | 87 / 12 sur 63 / 0,582 |
| Sans fusion : os retrouvés | | 3 sur 63 (475 objets) |
| U-Net 3D seul : os retrouvés / Dice | 17 sur 63 / 0,686 | 14 sur 63 / 0,690 |
| Objets qui mélangent au moins 2 os | | 6 |
| Durée du pipeline | 876 s (RTX 3060) | 219 s (deepeirb) |

« Os retrouvé » : os GT d'au moins 1000 voxels recouvert à IoU ≥ 0,5 par un seul objet prédit.

## Protocole d'évaluation

- Le U-Net ne voit jamais les annotations de R1, R2, R3 (exclues de la perte avec une marge de
  16 voxels, `common.train_mask_2d`). Sa validation se fait sur des blocs de Z hors régions.
- Biais restant : les seuils du pipeline ont été réglés en regardant les régions de test.
- Règle à partir de maintenant : **on règle sur R1 et R2, R3 est mis de côté** et ne sert qu'une
  fois, à la fin, avec des réglages figés, pour le chiffre du rapport.

## Plan

| Option | Problème visé | Idée |
| --- | --- | --- |
| A. Fusion avec interdictions (cannot-link) | La fusion transitive réunit des os différents | Deux instances séparées par le U-Net sur une même coupe clé ne peuvent pas finir dans le même objet ; liens traités du plus sûr au moins sûr |
| B. U-Net à encodeur pré-entraîné | Os poreux ou fins mal vus, cœurs mal placés | Encodeur ResNet/VGG pré-entraîné (ImageNet), entrée 3 canaux z-1, z, z+1 |
| C. U-Net auto-supervisé | Peu de données annotées | Pré-entraînement sans annotation (reconstruction de zones masquées), puis affinage |
| D. LoRA sur SAM2 | Contours SAM2 moins bons que ceux du U-Net | Adaptateurs de rang faible dans l'attention de SAM2, entraînés sur nos coupes |

Ordre : protocole, puis A, B, C, D. Chaque option est mesurée contre la même référence.

## Journal

- 10/12 : reproduction (tableau ci-dessus), protocole fixé.
- 10/12 : diagnostic de la fusion sur R2 (`python -m funeria.proposer.diag_fusion --region R2`).
  - Fusion actuelle 12/63 os, sans fusion 3/63, **fusion oracle 23/63** : une fusion parfaite
    doublerait le score ; les 40 os restants dépendent de la qualité des morceaux (options B, D).
  - Liens de contact : 160 justes pour 3 faux, la règle actuelle est bonne.
  - Paires éloignées d'une même coupe clé : 461 sont le même os (os courbés, os poreux coupés en
    plusieurs instances) contre 6289 os différents. Une interdiction stricte bloquerait ces 461
    recollages justes, et l'écart en pixels ne les sépare pas nettement. L'interdiction sera donc
    souple (réglable), avec des liens traités du plus sûr au moins sûr.
- 10/12 : option A codée (`--cannot-gap`, `--save-tracks`, `refusion`), grille de 45 réglages
  sur R1 + R2 dans [resultats/option_A_refusion.md](resultats/option_A_refusion.md).
  - Référence (sans interdiction, 0,5 / 0,8) : 8/67 + 12/63 = **20 os**.
  - Retenu : écart interdit 20 px, IoU 0,5, inclusion 0,6 : 10/67 + 15/63 = **25 os** ;
    presque tous les réglages à 20 ou 40 px donnent 23 à 25, le gain n'est pas un hasard de grille.
  - Oracle : 22/67 + 23/63 = 45 os. Il reste donc 20 os à gagner par la fusion seule.
  - Audit des unions contre le GT : environ 95 % sont justes (R2 : 303 justes, 18 fausses).
    Les quelques fausses coûtent cher (deux os entiers perdus), d'où le gain des interdictions.
    Le reste de l'écart vient d'unions manquantes et de morceaux SAM2 impurs (15 à 20 % des
    morceaux n'ont pas d'os majoritaire), donc de la qualité de segmentation : options B et D.
  - Le nombre d'objets qui mélangent au moins 2 os monte un peu (11 à 15), mais ils sont bien
    plus petits : la part du volume prédit prise dans un mélange passe de 54 % à 11 % (R1) et
    de 54 % à 27 % (R2). Les grosses chaînes d'os collés sont cassées.
  - Figure : [resultats/option_A.png](resultats/option_A.png)
    (`python -m funeria.proposer.figures_option_a`).
- 10/12 : option B, premier essai (12 000 pas, même protocole). Pipeline avec la fusion A
  (écart 20, IoU 0,5, inclusion 0,6), os retrouvés R1 + R2 :

  | U-Net | Dice val. | Pipeline R1 / R2 / total | Meilleur réglage de fusion | U-Net 3D seul R1 + R2 |
  | --- | --- | --- | --- | --- |
  | D'origine (de zéro) | 0,824 | 10 / 15 / 25 | 25 | 19 + 14 = 33 |
  | ResNet34 ImageNet | 0,821 | 8 / 17 / 25 | 26 | 19 + 17 = 36 |
  | ResNet34 de zéro (témoin) | 0,816 | 12 / 15 / 27 | 30 | 18 + 14 = 32 |

  - Le pré-entraînement ImageNet n'apporte rien de net ; les écarts (2 à 5 os) sont de l'ordre
    de ce qu'une autre graine d'entraînement pourrait donner. Répliques à la graine 1 lancées
    (`seeds.sh`) pour mesurer ce bruit avant de conclure.
  - Constat à garder : le U-Net seul (toutes les coupes, sans SAM2) retrouve plus d'os que le
    pipeline avec SAM2 (32 à 36 contre 25 à 27), mais avec beaucoup d'objets parasites
    (500 à 800 objets, dont la majorité sans os).
- 10/12 : répliques à la graine 1 (même protocole, fusion A écart 20 / 0,5 / 0,6) :

  | U-Net | Graine 0 (R1 + R2) | Graine 1 (R1 + R2) | U-Net 3D seul, graines 0 / 1 |
  | --- | --- | --- | --- |
  | D'origine (de zéro) | 10 + 15 = 25 | 10 + 14 = 24 | 33 / 36 |
  | ResNet34 de zéro | 12 + 15 = 27 | 13 + 16 = 29 | 32 / 34 |
  | ResNet34 ImageNet | 8 + 17 = 25 | (non refait) | 36 / - |

  - Conclusion B : **le pré-entraînement ImageNet n'aide pas** (25, comme l'original).
    **Le réseau ResNet34 lui-même aide un peu**, de façon stable : 27 et 29 contre 25 et 24,
    les deux graines au-dessus des deux graines de l'original. Nouveau U-Net retenu :
    `unet_resnet34_none` (graine 0).
  - Les images ImageNet ne ressemblent pas à nos scanners : c'est un argument pour l'option C
    (pré-entraînement sur nos propres volumes, sans annotation).
