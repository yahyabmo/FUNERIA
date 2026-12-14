# Brique 3 : apprentissage de SAM2 avec LoRA

*14/12/2026. Mesures sur R1 + R2 contre le GT plein (134 gros os), avec le pipeline de la version 7 (petit U-Net plein, pré-fusion, fusion, séparation 3D). R3 n'a pas été touchée.*

## Résultat

**LoRA n'est pas retenu : on garde le SAM2 d'origine.**

LoRA améliore SAM2 coupe par coupe, mais ce gain ne se retrouve pas dans le pipeline 3D :

| SAM2 dans le pipeline v7 | Os trouvés /134 | Coupés | Mélangés | Dice plein |
|---|---|---|---|---|
| **SAM2 d'origine** | **75** | 15 | 17 | 0,797 |
| LoRA décodeur (GT plein) | 70 | 18 | 19 | 0,799 |
| LoRA encodeur (GT plein) | 59 | 22 | 27 | 0,803 |
| LoRA les deux (GT plein) | 72 | 28 | 29 | 0,819 |
| LoRA décodeur (GT brut) | 39 | 15 | 12 | 0,557 |
| LoRA encodeur (GT brut) | 40 | 17 | 21 | 0,667 |
| LoRA les deux (GT brut) | 44 | 20 | 23 | 0,726 |

## Ce qui a été fait

LoRA ajoute à certaines couches de SAM2 deux petites matrices apprises, de rang 8. Les 80 millions de poids d'origine ne bougent pas.

**Où LoRA intervient.** C'était la question de Nicolas : on a comparé trois endroits.

| Endroit | Couches | Paramètres appris | Temps (3000 pas) |
|---|---|---|---|
| Décodeur de masque | 14 couches d'attention (q, v) | 47 000 | 23 min |
| Encodeur d'image (Hiera) | 24 couches d'attention (qkv) | 338 000 | 30 min |
| Les deux | 38 couches | 385 000 | 30 min |

La mémoire de SAM2, qui sert à la propagation, n'est pas modifiée.

**Données** (`sam2_lora_data.py`) :
- 2400 coupes de 320 × 320, prises hors R1 à R3 et leur marge, fenêtrées comme dans le pipeline. Les coupes des blocs z // 16 % 10 == 3 servent à la validation.
- Environ 40 000 boîtes de deux sortes :
  - les instances du U-Net retenu, avec la pré-fusion 0,6, exactement comme dans le pipeline ;
  - les boîtes du GT, décalées de 10 % et une fois sur trois rognées.
- Cible : l'os entier du GT plein (ou du GT brut, la deuxième modalité demandée par Nicolas).

**Apprentissage** (`sam2_lora.py`) :
- une coupe et une boîte en entrée, l'os en sortie ;
- même traitement d'image que le pipeline (RGB8, PIL bicubique 1024, ImageNet) ;
- pertes BCE + Dice, 3000 pas, lot de 4 coupes × 8 boîtes, retournements en miroir.

**Branchement** : `run_stride --lora <fichier>` remplace les mêmes couches dans le SAM2 vidéo.

## Les tests

**1. Coupe par coupe** (validation, IoU moyenne masque / os, boîtes du U-Net) : LoRA apprend bien.

| Cible | SAM2 d'origine | Décodeur | Encodeur | Les deux |
|---|---|---|---|---|
| GT plein | 0,682 | 0,712 | 0,729 | 0,736 |
| GT brut | 0,504 | 0,626 | 0,647 | 0,666 |

**2. Pipeline complet**, tableau du haut : aucun LoRA ne bat 75. Avec « les deux », le recouvrement voxel par voxel est meilleur (Dice 0,819), mais les os sont plus souvent coupés (28 contre 15).

**3. Fusion re-réglée pour LoRA**, 9 réglages, la même grille pour tous :

| SAM2 | Meilleur | Plage |
|---|---|---|
| SAM2 d'origine | 77 | 72 à 77 |
| LoRA décodeur | 74 | 68 à 74 |
| LoRA les deux | 73 | 68 à 73 |

Les réglages de la fusion n'expliquent donc pas l'écart.

**4. Plafond de SAM2 avec des boîtes parfaites** (GT plein) :

| SAM2 | R1 | R2 | Total |
|---|---|---|---|
| SAM2 d'origine | 62 | 50 | 112 |
| LoRA les deux | 64 | 46 | 110 |
| LoRA décodeur | 61 | 47 | 108 |

Même avec des boîtes parfaites, LoRA ne fait pas mieux.

## Ce qu'on en retient

- **SAM2 n'est pas le goulot**, comme le diagnostic du 11/12 le disait déjà : avec de bonnes boîtes, il retrouve 112 os sur 134. L'écart entre 75 et 112 vient des boîtes et de la gestion des objets, pas de SAM2.
- **Le gain coupe par coupe ne passe pas la propagation.** LoRA a appris sur des coupes seules. En vidéo, SAM2 s'appuie sur sa mémoire, qui n'a pas été adaptée à ces nouveaux masques. Il en sort des objets plus pleins mais plus souvent coupés.
- **Apprendre sur le GT brut est nettement moins bon** contre le GT plein (39 à 44 os). C'est attendu, et ça confirme le choix du GT plein (brique 1).
- **Pour aller plus loin**, il faudrait apprendre LoRA à travers la propagation, sur des petites séquences de coupes avec la mémoire. C'est beaucoup plus lourd, pour un gain plafonné : SAM2 n'a que 22 os de marge au-dessus de 112. Ce n'est pas prioritaire.

## Note sur la réunion du 11/12

En réunion, il a été dit qu'un entraînement LoRA tournait déjà sur deepeirb. C'était Yahya qui parlait, et ce qui tournait ce jour-là était l'entraînement du U-Net ResNet. Aucun travail LoRA n'existait avant le 14/12. Le dépôt de l'équipe ne contenait que la couche `training/lora.py`, sans boucle d'apprentissage, et c'est elle qui est réutilisée ici.
