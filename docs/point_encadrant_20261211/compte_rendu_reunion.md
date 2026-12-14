# Réunion avec Nicolas Vanderesse, 11/12/2026

L'enregistrement dure 44 min. La transcription a été faite en local avec Whisper large-v3, sans séparation des voix : elle contient des erreurs d'écoute, corrigées ici. Whisper a par exemple entendu « l'aura » pour LoRA, « Sam/SAF2 » pour SAM2, « eaux » pour os, « RASNET » pour ResNet et « Hyperb » pour deepeirb.

Les horodatages renvoient à `transcription_brute_*.txt`.

Les deux parties sont transcrites : 00:00 à 29:00 (présentation de nos résultats et questions) et 29:00 à 44:00 (LoRA, livrable, récap et conclusion). La conclusion de Nicolas est en tête, parce que c'est elle qui fixe la suite.

---

## 1. Conclusion de Nicolas : le projet en 4 briques (41:00 à 42:00)

Nicolas résume le projet en quatre axes. C'est le cadre à suivre pour la suite et pour le rendu.

| # | Brique | Choix possibles |
|---|---|---|
| 1 | **Données d'entrée** | GT brut (os spongieux avec les petits trous) ou GT avec **fermeture** (os remplis) |
| 2 | **Modèle qui génère les prompts** pour SAM2 | U-Net appris de zéro, ou ResNet pré-entraîné |
| 3 | **Apprentissage de SAM2** (LoRA) | Beaucoup de paramètres. Il faut savoir où on les place (encodeur d'image ou de masque) |
| 4 | **Gestion des labels** | Fusionner ou séparer les zones produites, au début ou à la fin, éventuellement en 3D |

Sa consigne : « essayer de cibler ces trucs-là ».

## 2. Ce qui est déjà prouvé, à mettre en avant (42:03 à 43:07)

Il cite ces trois enseignements comme les apports du projet.

1. **Les boîtes valent mieux que les points.** Nos prompts en boîte donnent de bien meilleurs résultats que les clics ponctuels.
2. **Une petite fermeture avant vaut mieux que les annotations telles quelles.**
   - L'étudiante qui a annoté a très bien travaillé, mais « limite trop détaillé ».
   - En usage réel, quand il clique sur un os spongieux, il veut que l'os entier soit entouré, pas les petits morceaux un par un.
   - S'il a besoin des détails internes, il pourra les re-segmenter séparément ensuite.
   - Cela valide la décision d'équipe de prendre le **GT plein** comme référence.
3. **SAM2 n'est pas si mal.** On a bien réussi à lui dire ce qu'il fallait regarder.

## 3. Difficultés actuelles, selon lui (43:09 à 43:44)

- **Donner des prompts vraiment corrects.** Cela rejoint notre diagnostic : avec des boîtes parfaites, SAM2 retrouve 112 os sur 134. Le goulot, ce sont les boîtes.
- **Les labels sont soit trop segmentés, soit trop fusionnés.**
- **S'il faut choisir, il préfère trop fusionné que trop segmenté.**
- **SAM2 a aussi des paramètres** à régler : la taille maximale de ce qui est détecté et le pas d'une image à l'autre lors de la propagation.

## 4. Point de vue de l'utilisateur : fusionner plutôt que découper (34:13 à 34:45)

- Il vaut mieux tout segmenter, quitte à ce que des os restent un peu accrochés entre eux, plutôt que de rater des morceaux.
- Le pire pour l'utilisateur :
  - des morceaux qui **changent d'une coupe à l'autre** ;
  - **un os complet coupé en 4 ou 5 morceaux**, qui est ensuite très long à recoller à la main.

Conséquence pour nous : à score égal, préférer un réglage qui produit du « mélange » plutôt que de la « coupe ». Il faut peut-être aussi pondérer nos métriques dans ce sens.

## 5. Fusion de labels : piste qu'on n'a pas regardée (34:49 à 35:18)

- Il nous avait déjà parlé, la séance précédente, d'une approche de **fusion de labels**, et nous ne l'avons pas regardée.
- Il cite le **clustering hiérarchique de labels** (« hierarchical clustering »). C'est une opération de fusion qui peut recoller des objets trop segmentés.
- À faire :
  - chercher les méthodes de fusion hiérarchique de régions (region adjacency graph, fusion hiérarchique, agglomératif sur graphe de contact) ;
  - les comparer à notre fusion actuelle (contacts + IoU/inclusion + interdictions).

## 6. LoRA sur SAM2 (29:21 à 33:56)

État annoncé en réunion : un entraînement LoRA de SAM2 serait déjà lancé sur deepeirb. Correction du 14/12 : c'était Yahya qui parlait, et ce qui tournait ce jour-là était l'entraînement du U-Net ResNet. Aucun travail LoRA n'existait avant le 14/12. La brique 3 a été faite ce jour-là (`docs/brique3_lora_sam2.md`).

Ses remarques :

- **Principe** : LoRA ajoute de petites matrices sur lesquelles se fait l'apprentissage, sans réapprendre les poids d'origine du modèle.
- **Il faut savoir où LoRA intervient** :
  - à chaque étape de SAM2, ou seulement à des étapes précises ;
  - SAM2 a deux encodeurs, celui de l'image et celui du masque ;
  - il suppose qu'entraîner sur l'encodeur de masque coûte moins de ressources que sur l'encodeur d'image.
- **Garder une trace de chaque essai**, comme un **plan d'expérience** : ce qui a été essayé, avec quels réglages, et ce qui marche.
- **Deux modalités à tester** pour l'apprentissage :
  - à partir des **annotations d'origine** (os spongieux avec les trous) ;
  - à partir des **os remplis** (fermeture).
  - Sans entraînement, SAM2 s'en sort bien quand on clique pile sur un os spongieux. Il n'est pas sûr que SAM2 sache trouver des objets troués à l'intérieur.
  - Des cibles plus faciles (os fermés) aident peut-être l'apprentissage.
- **Ne pas se baser sur le premier test** (33:50 à 34:07). Les premiers résultats suggèrent que les os fermés sont mieux, mais :
  - ce n'est que du diagnostic, pas le test final ;
  - il faut tout retester à la fin avant de retenir un modèle.

## 7. Augmentation de données pour le U-Net / ResNet (35:18 à 37:43)

Contexte : Yahya a montré l'expérience d'augmentation de son projet IRM (HippoCora). L'augmentation « légère » y était la meilleure, sans élastique, flou ni biais.

Consigne de Nicolas pour nos U-Net :

- **À utiliser** : miroir, rotation, contraste, bruit, gain. Tout ce qui augmente la difficulté pour l'apprentissage.
- **À éviter** : les déformations élastiques et le cisaillement.

## 8. Livrable final (37:50 à 40:17)

- **Un seul code à la fin.** On a plein de pistes en parallèle, il faudra tout fusionner (merge). « C'est très important. »
- Le livrable doit pouvoir être **lancé par quelqu'un qui n'est pas archéologue ni développeur**, lui par exemple, sur un dépôt (« un dépôt de 2 » dans la transcription, mot mal compris).
- **Des instructions** d'utilisation, écrites par nous.
- **Dépendances avec Pixi** (`pixi.toml`) :
  - c'est une couche au-dessus de conda et pip, qui gère beaucoup mieux la compatibilité ;
  - il n'a jamais eu d'erreur avec ;
  - attention notamment à l'accord entre torch et numpy ;
  - le `pixi.toml` doit lister toutes les librairies nécessaires et garantir qu'elles fonctionnent ensemble.
- **Il faut que ce soit intelligible.** À un moment, il faut **élaguer** les pistes qui ne marchent pas : « il faut tester, et des fois il faut savoir abandonner des trucs ».
- Faire une **synthèse**.

## 9. Pour la semaine prochaine (43:51 à 44:03)

- **Lui envoyer un document à lire avant la prochaine réunion**, pour qu'il ne découvre pas tout en séance et qu'on avance plus vite.

---

## 10. Plan d'action qui en découle

| Brique | Où on en est | Prochaine étape |
|---|---|---|
| 1. Données | GT plein adopté (équipe + validé par Nicolas) | Garder le GT brut comme 2ᵉ modalité dans les comparaisons finales |
| 2. Prompts | U-Net ResNet34 plein, 49 % de bonnes boîtes, plateau | Augmentation de données (miroir, rotation, contraste, bruit, gain) ; comparer U-Net de zéro et ResNet pré-entraîné |
| 3. SAM2 | LoRA pas encore commencé (fait le 14/12, sans gain) | Documenter où LoRA s'applique (encodeur image / masque), plan d'expérience, apprentissage sur brut et sur plein ; régler taille max et pas de propagation |
| 4. Labels | Fusion avec interdictions (gap 10, IoU 0.3) | Essayer le clustering hiérarchique de labels ; privilégier la sur-fusion à la sur-segmentation |
| Livrable | Code dispersé (plusieurs dépôts) | Fusionner en un seul dépôt, `pixi.toml`, instructions, élaguer les pistes mortes |
| Rendu | | Document de synthèse envoyé à Nicolas avant la prochaine réunion |

À ne pas oublier : toutes les décisions sont **provisoires** jusqu'au test final. On retient un modèle seulement après avoir tout retesté (R3 réservé au chiffre final).

---


## 11. Début de la réunion : nos résultats et ses questions (00:00 à 29:00)

### 11.1 U-Net avec encodeur ResNet (00:31 à 02:03)

- Il demande d'abord : **« c'est quoi qui rentre, c'est quoi qui sort ? »** Il faut toujours présenter un bloc par ses entrées et ses sorties.
- Explication donnée : mêmes entrées et mêmes sorties qu'avant, seul le modèle change (encodeur ResNet dans le U-Net). Deux versions ont été testées : une pré-entraînée ImageNet et une entraînée de zéro.
- Graines 0 et 1 : 24 puis 27 os. Il a demandé ce qui différait entre les deux ; réponse : mêmes réglages, autres tirages de batchs. Il a compris qu'une graine 2 ne donnerait pas « la suite » de la progression. C'est de la variance, pas un progrès.

### 11.2 Fusion avec interdictions (02:05 à 03:26)

- Présentée comme des règles ajoutées pour que SAM2 ne mette pas deux os différents dans la même classe.
- Il rappelle les **deux obstacles** vus la dernière fois :
  - **sur-segmentation** : un os se retrouve en plusieurs morceaux alors qu'on voit bien que c'est un seul os ;
  - **sur-fusion** : deux os qui se touchent deviennent un seul objet.

### 11.3 Sa proposition de la dernière fois : inverser le pipeline (03:28 à 07:44)

- Rappel de notre pipeline : U-Net, puis séparation (graines de cœur + watershed), puis prompts SAM2, propagation, puis fusion à la fin. Nicolas précise que le watershed est un outil de **séparation**.
- Il n'était déjà pas persuadé qu'il soit utile de **séparer les objets dès le début**, puisque c'est ce qui cause la sur-segmentation.
- **Sa proposition : inverser**, c'est-à-dire commencer plutôt par une **fusion** que par une séparation, en travaillant sur le traitement des segmentations produites par le U-Net (« le traitement des groupes »).
- **Nous ne sommes pas partis sur cette piste.** Il ne l'impose pas, mais il l'a demandé.
- Ce qu'il retient :
  - **le U-Net était bon pour détecter** ; le problème, c'est le découpage en objets (objets collés vus comme un seul, ou os long en 3 morceaux) ;
  - **la propagation SAM2 n'est plus le problème** : une fois qu'on lui donne un bon prompt, ça se déroule ;
  - **les boîtes sont une bonne pratique** (elles évitent que ça « explose »), à condition que la boîte encadre à peu près l'objet. « Si tu donnes une box qui fait l'image, bonne chance. »

### 11.4 Résultats R1 + R2 de la fusion (07:49 à 09:52)

- Présenté : de 8 à 12 os sur 67 (GT brut), avec 12 % de volume en mélange, puis mieux après réglage de la fusion.
- Il a demandé ce que voulait dire « 12 % en mélange » (des os différents mis dans la même classe) et ce qui différait entre deux lignes du tableau (uniquement le réglage de la fusion, même modèle).
- **« C'est important de regarder les images »** : les chiffres seuls ne suffisent pas, il faut montrer des coupes.

### 11.5 GT brut ou GT plein, et le plafond SAM2 (09:54 à 11:25)

- Plafond de SAM2 avec des boîtes parfaites : GT brut nettement moins bon que GT avec fermeture (le plein est bien meilleur). Sa réaction : **« ça, c'est un résultat », et un résultat qu'on comprend.**
- Sur le vocabulaire : os spongieux, os trabéculaire, travées. Il dit que les termes du document sont à revoir (traductions maladroites). Le document a été présenté comme une synthèse générée de nos résultats.

### 11.6 Où est appliquée la fermeture ? (12:03 à 20:04)

C'est le plus long passage de confusion de la réunion. **Nicolas n'arrivait pas à comprendre qui applique la fermeture et à quel moment.** Les explications sur un « seuil à 0,7 » et un « filtre » l'ont embrouillé.

- C'est Florian qui a reformulé clairement (17:43) : on a entraîné un U-Net sur les os sans modification, un autre sur les os avec fermeture, et on envoie chacun dans SAM2 pour voir lequel donne les meilleurs résultats.
- Réponse finale à sa question : **c'est nous qui appliquons la fermeture sur la vérité terrain** (fermeture morphologique, disque de rayon 3), pas le modèle.
- Sa leçon : **il faut être clair sur les données d'entraînement.** Il y a deux jeux d'apprentissage différents, et il faut dire lequel est utilisé à chaque fois.
- Le rayon est un réglage (3, 5…).
- Son point de vue :
  - la fermeture sert surtout à **aider le ResNet / U-Net** ; SAM2 y est moins sensible, puisqu'il détecte déjà des os spongieux pleins de trous ;
  - question pratique pour l'archéologue : devra-t-il prétraiter ses données, ou les donner telles quelles ? (Avec notre méthode, la fermeture ne touche que la cible d'apprentissage : en utilisation, l'entrée reste brute.)
- Il veut **voir des images intermédiaires**.
- Sa conclusion (20:13) : ça vaut le coup d'apprendre sur des données avec un **petit bouchage des trous**, parce que le modèle ne s'acharne plus à segmenter chaque travée, ce qui évite de sur-segmenter.

### 11.7 Tableau du pipeline plein (20:49 à 22:12)

- Présenté : départ, puis U-Net plein, puis fusion re-réglée (jusqu'à 54 sur 134).
- Il a demandé ce que voulait dire « 134 » : c'est le nombre d'os de la vérité terrain sur R1+R2.
- Nous avons précisé que ce sont des diagnostics, pas les tests finaux.

### 11.8 ResNet pré-entraîné ou de zéro (22:17 à 25:02)

- Question : avez-vous regardé s'il fallait **entraîner tout l'encodeur ou seulement les dernières couches** ? Les premières couches détectent les détails fins, donc peut-être pas utile de les ré-entraîner. Le décodeur, lui, part de zéro.
- Nous : ImageNet et de zéro donnent 27 et 29 os, Dice 0,816 / 0,821 / 0,824. C'est **équivalent**.
- Il a demandé sur quoi est calculé le Dice : os pleins ou os ajourés ? **À préciser dans les documents.**
- Sa remarque : le ResNet a beaucoup plus de couches que le petit U-Net d'il y a deux semaines (3-4 niveaux), et pourtant les résultats sont équivalents. **Utiliser un ResNet pré-entraîné ne change pas grand-chose.**
- **À tester** : geler les premières couches de l'encodeur.

### 11.9 LoRA, puis apprentissage auto-supervisé (25:09 à 29:00)

- Nous avons dit que la grande question du moment est LoRA sur SAM2 (détails en section 6).
- Il propose une **dernière option : l'apprentissage auto-supervisé** du U-Net ou du ResNet.
  - Principe : on donne au modèle des images perturbées (bruit, pixels masqués, déformations) et on lui demande de **reconstruire l'image d'origine**. La sortie prédit des intensités (0 à 255), pas os ou pas os.
  - Ça se fait avec des données **non annotées ou très peu annotées**. Utile ici : une seule urne, SP141, est entièrement annotée, et on n'a pas des milliers d'urnes.
  - **Nicolas a d'autres scans d'urnes** qui pourraient augmenter le corpus.
  - But : que le modèle **s'acclimate aux données** sur lesquelles il travaillera ensuite, avant l'apprentissage supervisé.
  - Différence avec l'augmentation de données : on le fait sur des **séries d'images complètes**, pour que le modèle apprenne « à quoi ressemble une urne ». Ensuite, pour la vraie segmentation, on remplace seulement la tête qui prédit les pixels par une tête qui prédit la segmentation (28:16).
  - Ça peut coûter cher en calcul, mais il suffit de le laisser tourner.
  - Yahya a signalé l'avoir fait dans le projet IRM, où ça marchait nettement mieux (28:40).
- Nous avions mal présenté l'idée (on la liait à SP141 déjà annoté). Il a corrigé : l'auto-supervisé sert justement avec des données non annotées.

### 11.10 Ce que le début ajoute au plan d'action

| Point | À faire |
|---|---|
| Inverser le pipeline (fusion avant séparation) | Il l'avait proposé et nous ne l'avons pas essayé. À tester, avec le clustering hiérarchique (section 5) |
| Clarté des présentations | Toujours dire entrée / sortie de chaque bloc, quelles données d'entraînement (brut ou plein), qui applique la fermeture, sur quoi est calculé le Dice |
| Images | Montrer des images intermédiaires et des coupes, pas seulement des chiffres |
| Encodeur | Essayer de geler les premières couches du ResNet |
| Auto-supervisé | Pré-entraîner le U-Net par reconstruction d'images perturbées ; demander à Nicolas ses autres scans d'urnes |
| Graines | Présenter la variance entre graines comme du bruit, pas comme un progrès |
