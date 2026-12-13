# Brique 2 : le modèle qui génère les prompts pour SAM2

*13/12/2026. Mesures sur R1 + R2 contre le GT plein (134 gros os). Chaque modèle passe dans le pipeline final de la brique 4 : pré-fusion, SAM2, fusion, puis séparation 3D. R3 n'a pas été touchée.*

Figure : `resultats/brique2_prompts.png` (`python -m funeria.proposer.figures_brique2`).

## Résultat

Le **petit U-Net appris de zéro** remplace le ResNet34 de zéro.

| Générateur de prompts (appris sur le GT plein) | Graine 0 | Graine 1 | Moyenne | Bonnes boîtes |
|---|---|---|---|---|
| ResNet34 de zéro (retenu jusqu'ici) | 69 | 61 | 65 | 48 % |
| ResNet34 ImageNet | 71 | 75 | 73 | 50 % |
| ResNet34 ImageNet, 2 étages gelés | 70 | | | 48 % |
| ResNet34 auto-supervisé | 67 | | | 46 % |
| Petit U-Net auto-supervisé | 57 | 58 | 57,5 | |
| **Petit U-Net de zéro (retenu)** | **75** | **72** | **73,5** | **53 %** |

Pourquoi le petit U-Net est retenu :

- Il gagne **+8,5 os en moyenne** sur le ResNet34 de zéro (73,5 contre 65), avec moins d'os coupés (14,5 contre 17,5) et un peu moins de mélanges (15,5 contre 16,5).
- Il fait jeu égal avec le ResNet34 ImageNet (73), mais :
  - il varie moins d'une graine à l'autre ;
  - il est bien plus léger : 4 niveaux et 32 canaux de départ, contre un ResNet34 ;
  - il ne dépend pas de poids extérieurs.
- C'est la remarque de Nicolas le 11/12 : le ResNet, malgré ses dizaines de couches, n'apporte rien de plus.
- Commande du pipeline complet :

```
python -m funeria.proposer.run_stride --region R1 --step 8 --core-threshold 0.3 \
  --pre-merge 0.6 --cannot-gap 10 --merge-iou 0.3 --merge-contain 1.1 --split 0.3 \
  --unet runs/proposer640/models/unet_plein.pt
```

- Entraînement : `python -m funeria.proposer.unet --arch unet --target plein --steps 12000`. Il prend 22 min sur un GPU. Dice de validation : 0,906.

## Les pistes de Nicolas, une par une

Chaque bloc a la même entrée (3 coupes voisines du scanner) et la même sortie : la probabilité d'os et la carte de cœur des os. Tous sont appris sur le GT plein, 12 000 pas. Les zones R1 à R3, plus une marge, sont exclues.

1. **U-Net de zéro ou ResNet pré-entraîné.**
   - Le ResNet pré-entraîné sur ImageNet bat le ResNet appris de zéro (73 contre 65).
   - Mais il ne bat pas le petit U-Net de zéro (73,5).
   - Les poids ImageNet compensent la taille du ResNet ; un réseau plus petit n'en a pas besoin.
2. **Geler les premières couches de l'encodeur** (`unet --freeze 2` : conv1 et layer1 du ResNet ImageNet).
   - 70 os, contre 71 et 75 sans gel. Pas de gain.
   - On note un peu moins d'os coupés (12), sur une seule graine.
3. **Pré-entraînement auto-supervisé** (`unet_ssl.py`).
   - Le réseau apprend d'abord à reconstruire le scanner à partir d'une version abîmée : 40 % de blocs 16×16 masqués, plus du bruit.
   - Ce pré-entraînement porte sur toutes les coupes de l'urne, hors R1 à R3, et sans annotation. On affine ensuite sur le GT plein.
   - Résultat : **il nuit.** Le petit U-Net passe de 75 et 72 à 57 et 58. Sur le ResNet34 : 67, contre 65 en moyenne sans pré-entraînement.
   - Avec une seule urne, le réseau a déjà vu toutes les images pendant l'apprentissage supervisé. Reconstruire des pixels ne lui apprend pas à séparer les os, et son départ s'en trouve faussé.
   - Cette piste n'aurait de sens qu'avec **les autres scans d'urnes de Nicolas** : il faut les lui demander.
4. **Augmentation forte** (`unet --aug fort` : rotation quelconque, gamma, gain, bruit ; ni élastique, ni cisaillement).
   - Testée le 12/12 sur le ResNet34 : 45,6 % de bonnes boîtes, contre 47,7 %. Pas de gain.

## Ce qu'on en retient

- **Le choix du générateur compte autant que la gestion des labels.**
  - Brique 4 : de 54 à 69 os.
  - Brique 2 : de 65 à 73,5 en moyenne, avec le même pipeline.
- **Il faut deux graines.** D'une graine à l'autre, un même réglage varie de 3 à 8 os : 69 et 61 pour le ResNet34 de zéro. Un seul entraînement ne suffit pas pour trancher.
- Le diagnostic des boîtes classe les modèles dans le même ordre que le pipeline complet : 53 % de bonnes boîtes pour le petit U-Net, 46 à 50 % pour les autres. Pour comparer des générateurs de prompts, c'est un filtre rapide fiable. Ce n'était pas vrai pour comparer des fusions.

## Limites

- Tout est réglé sur R1 + R2. Le chiffre final viendra de R3, une seule fois.
- Les réglages de la brique 4 ont été choisis avec le ResNet34. J'ai revérifié la séparation 3D avec le petit U-Net (`split3d --run unet_p8_box_cl10_b2_unet_tracks`). Les mêmes réglages restent valables :

  | Seuil de séparation 3D | Sans | 0,2 | **0,3** | 0,4 | 0,5 |
  |---|---|---|---|---|---|
  | Os trouvés | 65 | 74 | **75** | 74 | 72 |

  La pré-fusion (0,6) n'a pas été réajustée : il faudrait relancer SAM2.
