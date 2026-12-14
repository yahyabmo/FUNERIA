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
- 11/12 : option C mise de côté. Il n'existe qu'un scanner (SP141), entièrement annoté : un
  pré-entraînement sans annotation n'aurait rien de plus à apprendre. À reprendre si Nicolas
  a d'autres urnes scannées, même sans annotation.
- 11/12 : diagnostic de SAM2 (`diag_sam2`). Entonnoir des gros os (U-Net ResNet34 + fusion A) :
  sur R1 + R2, GT brut, 27 retrouvés, 19 perdus à la fusion, 59 « perdus dans SAM2 » (prompt
  présent mais IoU < 0,5 même en recollant parfaitement), 25 sans prompt. Plafond de SAM2 avec
  des boîtes GT parfaites et un recollage parfait :

  | Plafond SAM2, boîtes parfaites | R1 | R2 | Total |
  | --- | --- | --- | --- |
  | contre le GT brut (os ajourés) | 27 / 67 | 22 / 63 | 49 |
  | contre le GT plein (os bouchés) | 62 / 69 | 50 / 65 | 112 |

  - SAM2 dessine bien la forme des os ; contre le GT brut, ses masques pleins sont pénalisés par
    les os trabéculaires ajourés. Adapter SAM2 (LoRA) reviendrait à lui apprendre les trous.
  - L'écart est dans les boîtes données à SAM2. **D recentrée : de meilleures boîtes.**
    Le GT plein devient la référence principale (à confirmer avec Nicolas).
- 11/12 : qualité des boîtes sur les coupes clés (`diag_prompts`, 539 os-coupes R1 + R2, bonne
  boîte = IoU de boîte >= 0,7 avec l'os GT plein) :

  | U-Net | Seuil cœur | Bonnes boîtes | Os coupés | Mélangés | Ratés |
  | --- | --- | --- | --- | --- | --- |
  | ResNet34, GT brut (réglage du pipeline) | 0,4 | 8 % | 255 | 25 | 218 |
  | ResNet34, GT brut + regroupement par contact | 0,4 | 18 % | 161 | 34 | 247 |
  | **ResNet34, appris sur le GT plein** | 0,3 | **48 %** | 87 | 48 | 147 |

  - Le U-Net appris sur le GT ajouré découpe chaque os spongieux en morceaux, d'où des boîtes
    partielles. Appris sur le GT plein (`solid_volume`, `unet --target plein`), il donne des
    boîtes six fois plus souvent bonnes.
- 11/12 : pipeline complet avec ce U-Net (`plein.sh`, seuil cœur 0,3), fusion rejouée sur R1 + R2
  (`refusion --out refusion_r34_plein`, 30 réglages) :

  | Pipeline | GT plein R1 / R2 / total (sur 134) | GT brut total (sur 130) |
  | --- | --- | --- |
  | Départ (équipe) | 9 / 14 / 23 | 20 |
  | + fusion avec interdictions + ResNet34 | 16 / 19 / 35 | 27 |
  | + U-Net appris sur le GT plein, même fusion (20 / 0,5 / 0,6) | 28 / 19 / 47 | 16 |
  | **+ fusion re-réglée (écart 10, IoU 0,3, sans inclusion)** | **33 / 21 / 54** | 22 |

  - Contre le GT plein, on passe de 35 à 54 os (+54 %), de 23 à 54 depuis le départ. Huit
    réglages de fusion donnent entre 51 et 55 : le gain ne tient pas à un réglage chanceux.
  - Contre le GT brut, le score baisse (27 à 22) : c'est attendu, les os sont rendus pleins.
  - Les objets à cheval sur deux os remontent (R1 : 8 à 18). Plafond avec boîtes parfaites : 112.
- 11/12 : décision de l'équipe (Florian, Noé, Discord) : les encadrants avaient dit que combler
  les os spongieux n'était pas gênant, et conseillé une fermeture des masques pour les avoir
  pleins. **Le GT plein est la référence principale** ; U-Net retenu :
  `unet_resnet34_none_plein` (seuil cœur 0,3), fusion écart 10 / IoU 0,3 / sans inclusion.
  Idée de Noé : un U-Net qui « débouche » ensuite les masques pleins, si on veut aussi le GT brut.
- 11/12 : variantes du U-Net plein, boîtes mesurées par partie d'os (`diag_prompts --parts`,
  556 parties R1 + R2, meilleur seuil cœur) : ResNet34 49 %, ResNet50 49 %, ResNet34 à
  5 coupes 50 %, ResNet34 24 000 pas 49 %. Plateau : capacité, contexte et durée n'y changent
  rien. Échecs restants à parts à peu près égales : os coupés, os mélangés, os invisibles.
  Le U-Net retenu reste `unet_resnet34_none_plein`.
- 11/12 soir : réunion avec Nicolas, compte rendu dans
  `docs/point_encadrant_20261211/compte_rendu_reunion.md` (cadre en 4 briques, il préfère les
  os trop fusionnés aux os trop coupés, livrable unique avec `pixi.toml`).
- 12/12 : fusion hiérarchique des instances sur les coupes clés (`hierarchy.py`, lien moyen sur
  le graphe de contact, critère absolu ou relatif au cœur des morceaux), mesurée par
  `diag_prompts --hier/--hier-rel` (539 os R1 + R2, U-Net plein) :

  | Fusion sur les coupes clés | Bonnes boîtes | Coupés | Mélangés | Ratés |
  | --- | --- | --- | --- | --- |
  | Aucune (retenu, cœur 0,3) | 47,7 % | 87 | 48 | 147 |
  | Hiérarchique absolue 0,15 | 46,0 % | 57 | 91 | 143 |
  | Hiérarchique relative 0,6 | 48,2 % | 57 | 81 | 141 |
  | Hiérarchique relative 0,4 | 44,0 % | 42 | 129 | 131 |

  - Chaque os recollé en crée un mélangé : le cœur du U-Net ne distingue pas un contact entre
    deux os d'une coupure dans un même os. Le watershed met toujours ses frontières dans les
    creux du cœur. Pas de gain : la fusion sur ce signal est épuisée.
- 12/12 : `evaluate` compte aussi les os coupés (`gt_large_split_2plus` : gros os GT couvert à
  20 % ou plus par 2 objets ou plus). Fusion rejouée sur le run retenu
  (`refusion --run unet_p8_box_cl20_r34_plein --out refusion_coupes`, 36 réglages, GT plein) :

  | Fusion (écart interdit / IoU / inclusion) | Os trouvés /134 | Os coupés | Objets mélangés |
  | --- | --- | --- | --- |
  | 10 / 0,3 / non (retenu le 11/12) | 54 | 19 | 27 |
  | 5 / 0,3 / non | 57 | 19 | 27 |
  | sans interdiction / 0,5 / non | 45 | 10 | 21 |

  - Écart 5 : +3 os, même nombre de coupés ; à confirmer, l'écart avec 10 reste dans le bruit
    des réglages. Sans interdiction, deux fois moins d'os coupés mais 12 os trouvés de moins.
- 12/12 : U-Net plein avec augmentation forte (`unet --aug fort` : rotation quelconque, gamma,
  gain, bruit par pixel, sans élastique ni cisaillement) : 45,6 % de bonnes boîtes contre 47,7 %.
  Pas de gain, on garde `unet_resnet34_none_plein`.
- 12/12 : **brique 4 terminée**, synthèse dans `docs/brique4_gestion_labels.md`, figure
  `resultats/brique4_labels.png`. Plafonds (`diag_contact3d`) : fusion parfaite 62, séparation
  parfaite des objets mélangés 88 : le levier est la séparation. Intensité au contact : AUC 0,5,
  inutile. Pipeline final, vérifié de bout en bout (`run_stride --pre-merge 0.6 --cannot-gap 10
  --merge-iou 0.3 --merge-contain 1.1 --split 0.3`) :

  | Étape (R1 + R2, GT plein) | Os trouvés /134 | Os coupés | Objets mélangés |
  | --- | --- | --- | --- |
  | Retenu le 11/12 | 54 | 19 | 27 |
  | + fusion avant séparation (`hierarchy`, relative 0,6) | 60 | 16 | 26 |
  | **+ séparation 3D (`split3d`, cœur 0,3)** | **69** | **17** | **18** |

  Plateau de la séparation : 61 à 64 os pour un cœur de 0,2 à 0,5. Pré-fusion 0,4 : 67.
- 13/12 : **brique 2 terminée**, synthèse dans `docs/brique2_generateur_prompts.md`, figure
  `resultats/brique2_prompts.png`. Chaque générateur de prompts passe dans le pipeline final de
  la brique 4 (R1 + R2, GT plein, deux graines quand c'est possible) :

  | Générateur (GT plein) | Graine 0 | Graine 1 | Moyenne | Bonnes boîtes |
  | --- | --- | --- | --- | --- |
  | ResNet34 de zéro (retenu jusqu'ici) | 69 | 61 | 65 | 48 % |
  | ResNet34 ImageNet | 71 | 75 | 73 | 50 % |
  | ResNet34 ImageNet, 2 étages gelés (`--freeze 2`) | 70 | | | 48 % |
  | ResNet34 auto-supervisé (`unet_ssl`) | 67 | | | 46 % |
  | Petit U-Net auto-supervisé | 57 | 58 | 57,5 | |
  | **Petit U-Net de zéro (`unet --arch unet --target plein`)** | **75** | **72** | **73,5** | **53 %** |

  Retenu : `unet_plein`. L'auto-supervisé sur la seule urne SP141 nuit (à refaire seulement
  avec d'autres urnes). Séparation 3D revérifiée avec ce modèle : 0,3 reste le meilleur (75,
  sans séparation 65). Pipeline : `run_stride --core-threshold 0.3 --pre-merge 0.6
  --cannot-gap 10 --merge-iou 0.3 --merge-contain 1.1 --split 0.3 --unet .../unet_plein.pt`.
- 14/12 : **brique 3 terminée, LoRA pas retenu**, synthèse dans `docs/brique3_lora_sam2.md`.
  LoRA rang 8 sur SAM2.1 b+ (`sam2_lora.py`, données `sam2_lora_data.py`, `run_stride --lora`),
  3 endroits × 2 cibles, puis pipeline v7 sur R1 + R2 (GT plein) :

  | SAM2 | IoU coupe par coupe (val.) | Os trouvés /134 | Coupés | Mélangés |
  | --- | --- | --- | --- | --- |
  | **D'origine** | 0,682 | **75** | 15 | 17 |
  | LoRA décodeur | 0,712 | 70 | 18 | 19 |
  | LoRA encodeur | 0,729 | 59 | 22 | 27 |
  | LoRA les deux | 0,736 | 72 | 28 | 29 |
  | LoRA appris sur GT brut (3 endroits) | 0,63 à 0,67 (brut) | 39 à 44 | | |

  - Fusion re-réglée (9 réglages, même grille) : d'origine 72 à 77, LoRA 68 à 74.
  - Plafond SAM2 avec boîtes GT parfaites : d'origine 112, LoRA les deux 110, décodeur 108.
  - Le gain coupe par coupe ne passe pas la propagation (mémoire de SAM2 non adaptée). SAM2
    n'est pas le goulot. LoRA « vidéo » possible mais lourd pour un gain plafonné.
  - Le LoRA « déjà lancé » évoqué en réunion n'existait pas (c'était l'entraînement du ResNet).
- 14/12 : **brique 5 (cohérence 3D)**, plan dans `docs/brique5_plan_coherence_3d.md`. Étape 0,
  tableau de bord `coherence3d.py` (R1 + R2, 134 gros os) :

  | Variante | Os 3D propres | Os retrouvés | Changements d'identité | VOI split | VOI merge |
  | --- | --- | --- | --- | --- | --- |
  | **v7** | **41** | 75 | 124 (54 os) | 1,07 | 1,09 |
  | Identité parfaite (oracle) | 55 | 85 | 67 | 0,71 | 1,10 |
  | Séparation parfaite (oracle) | 57 | 85 | 122 | 1,07 | 0,96 |
  | Les deux (oracle) | 81 | 98 | 43 | 0,67 | 0,97 |
- 14/12 : brique 5, étapes 1 à 3 (R1 + R2, GT plein, 134 gros os) :

  | Variante | Os 3D propres | Os retrouvés | Changements d'identité | VOI merge |
  | --- | --- | --- | --- | --- |
  | v7 | 41 | 75 | 124 | 1,09 |
  | Suivi continu SAM2 (`suivi.py`, fusion 0,2) | 46 | 72 | 94 | 1,21 |
  | v8 = v7 + séparation par la frontière apprise (`unet --frontiere`, `frontiere.py`) | 43 | 80 | 127 | 1,06 |
  | Suivi + frontière (+ raccord) | 44 à 48 | 68 à 72 | 88 à 168 | 1,16 à 1,22 |
  | **v8 + raccord 0,3 (`--raccord 0.3`)** | **46** | **80** | **102** | 1,06 |

  - Frontière : AUC du contact entre os dans les objets mélangés 0,89 / 0,82 (cœur : 0,83 / 0,71).
    Gain stable sur deux graines quand elle s'ajoute à la v7 ; un U-Net à frontière pour tout le
    pipeline dépend trop de la graine (39 et 45 os propres).
  - Suivi : moins de changements d'identité mais plus de débordements, os retrouvés perdus : non retenu.
  - Bug corrigé dans le suivi : `add_all_frames_to_correct_as_cond` doit être vrai, sinon SAM2
    efface les corrections des coupes déjà suivies.
