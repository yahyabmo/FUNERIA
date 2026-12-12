# Brique 4 : gestion des labels (fusion et séparation)

*12/12/2026. Mesures sur R1 + R2 contre le GT plein (134 gros os). R3 n'a pas été touchée : elle reste réservée au chiffre final.*

Figure : `resultats/brique4_labels.png` (`python -m funeria.proposer.figures_brique4`).

## Résultat

| Étape | Os trouvés (/134) | Os coupés | Objets mélangés |
|---|---|---|---|
| Retenu le 11/12 (U-Net plein + fusion avec interdictions) | 54 | 19 | 27 |
| + fusion avant séparation (pré-fusion 0,6) | 60 | 16 | 26 |
| **+ séparation 3D des objets mélangés** | **69** | **17** | **18** |

Ces chiffres se lisent ainsi :

- **+28 % d'os trouvés.** Les deux défauts que Nicolas veut voir baisser baissent tous les deux : moins d'os coupés, et un tiers d'objets mélangés en moins.
- **Vérifié de bout en bout** : une seule commande donne 69 (R1 43/69, R2 26/65). Dice sur le GT plein : 0,876 (R1) et 0,688 (R2). Temps : environ 3 min par région.
- **Ce n'est pas un réglage chanceux.** La séparation 3D donne entre 61 et 64 os sur toute une plage de réglages (cœur de 0,2 à 0,5). La pré-fusion à 0,4 donne 67, à 0,6 donne 69.

Commande :

```
python -m funeria.proposer.run_stride --region R1 --step 8 --core-threshold 0.3 \
  --pre-merge 0.6 --cannot-gap 10 --merge-iou 0.3 --merge-contain 1.1 --split 0.3 \
  --unet runs/proposer640/models/unet_resnet34_none_plein.pt
```

## Le pipeline et ce que fait chaque étape

Pour chaque bloc, voici ce qui entre et ce qui sort, comme Nicolas l'a demandé.

1. **U-Net plein, sur une coupe sur 8.**
   - Entre : 3 coupes du scanner.
   - Sort : une probabilité d'os et une carte de « cœur ». Le cœur vaut 1 au centre d'un os et s'effondre aux contacts entre os.
   - Appris sur le GT avec fermeture (rayon 3). La fermeture est appliquée par nous, sur la vérité terrain seulement. En utilisation, le scanner reste brut.
2. **Instances 2D.**
   - Graines = cœurs de fragments, puis watershed. Sort : un objet 2D par os supposé, sur chaque coupe clé.
3. **Fusion avant séparation (nouveau), `hierarchy.py`.**
   - Sur chaque coupe clé, on recolle les instances voisines par clustering hiérarchique : à chaque étape, on fusionne la paire dont la frontière a le cœur le plus élevé *par rapport au cœur des deux morceaux*, puis on recalcule les frontières.
   - Arrêt sous 0,6.
   - Sort : des boîtes plus grosses, moins d'os coupés en plusieurs boîtes.
4. **SAM2.**
   - Une boîte par instance, propagée sur ±8 coupes.
5. **Fusion après SAM2** (inchangée), `merge.py`.
   - Les doublons (IoU ≥ 0,3) et les contacts sont fusionnés.
   - Deux instances éloignées de 10 px ou plus sur une même coupe clé sont interdites de fusion.
6. **Séparation 3D (nouveau), `split3d.py`.**
   - Dans chaque objet final, on cherche les cœurs U-Net en 3D (cœur > 0,3, au moins 500 voxels).
   - S'il y en a au moins deux, l'objet est recoupé par watershed. Un morceau n'est gardé que s'il fait au moins 3000 voxels.
   - Sort : les objets qui englobaient plusieurs os sont séparés.

## Comment on est arrivé là : les plafonds

Le 12/12, on a mesuré ce que rapporterait une gestion des labels *parfaite* : on se sert de la vérité terrain pour recoller ou recouper, ce qui donne une borne haute (`diag_contact3d.py`).

| Plafond (R1 + R2, GT plein) | Os trouvés |
|---|---|
| Pipeline du 11/12 | 54 |
| Fusion parfaite des morceaux d'un même os qui se touchent | 62 |
| Séparation parfaite des 27 objets mélangés | 88 |

**Le levier est la séparation, pas la fusion.** SAM2 rend souvent un bon masque qui englobe deux ou trois os voisins. La séparation 3D en récupère une partie (69 sur un plafond de 88).

## Ce qui n'a pas marché (élagué)

- **Fusion hiérarchique jugée seulement sur les boîtes des coupes clés.** Sur ce diagnostic, de 47,7 % à 48,2 % de bonnes boîtes : chaque os recollé en mélange un autre. De bout en bout pourtant, la même fusion rapporte 6 os. Le diagnostic des boîtes ne suffit donc pas pour juger une fusion.
- **Critère absolu (cœur moyen de la frontière).** Le watershed place toujours ses frontières dans les creux du cœur, donc ce critère est bas partout. D'où le critère relatif.
- **Intensité du scanner au contact entre deux objets**, pour la fusion 3D. AUC de 0,47 à 0,57 : le hasard. Un contact entre deux os n'est pas plus sombre qu'une coupure dans un même os.
- **Seuils de fusion après SAM2.** Le réglage d'écart 5 au lieu de 10 gagne 3 os seul, mais rien une fois la séparation 3D ajoutée. On garde l'écart 10.

## En parallèle, pour la brique 2

**L'U-Net avec augmentation forte** (rotation quelconque, gamma, gain, bruit, sans élastique ni cisaillement, `unet --aug fort`) n'améliore pas les boîtes : 45,6 % de bonnes boîtes, contre 47,7 % sans. On garde `unet_resnet34_none_plein`.

## Limites

- Tout est réglé sur R1 + R2. Le chiffre honnête viendra de R3, une seule fois, à la fin.
- Il reste 17 os coupés. Ce sont les cas que Nicolas trouve les plus pénibles, et la fusion parfaite ne rapporterait que 8 os.
- Il reste 18 objets mélangés. L'écart entre 69 et le plafond de 88 est encore là, mais il faudrait un meilleur signal que le cœur du U-Net pour séparer les os collés.
