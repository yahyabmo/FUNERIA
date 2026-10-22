# Migration FUNERIA V2 : SAM2, expériences et exécution CPU/GPU

État au **22 octobre 2026**. Ce document distingue le code présent, les
modifications de cette mise à jour et les validations réellement exécutées.

## 1. Pourquoi passer à SAM2 ?

La V1 reposait principalement sur SAM appliqué coupe par coupe, avec une voie
LoRA 2.5D distincte du pipeline principal. Une référence à un checkpoint SAM2
ne constituait pas à elle seule une migration complète. L'analyse historique
est conservée dans [l'état des lieux V1](../ETAT_DES_LIEUX_FUNERIA.md) et
[les orientations initiales](../AVANCEMENT_PROJET.md).

La V2 intègre le **prédicteur vidéo officiel SAM2.1**, en considérant les coupes
spatiales Z comme une séquence. Des objets sont indiqués sur une coupe
d'ancrage, puis propagés vers les Z supérieurs et inférieurs dans deux états
indépendants. Le lecteur TIFF, les coordonnées, l'évaluation et les exports
restent gérés par FUNERIA.

Ce choix permet de conserver une identité par objet entre les coupes.
Il ne transforme pas SAM2 en modèle volumétrique entraîné en 3D et ne garantit
pas la découverte des objets absents de la coupe d'ancrage.
Le bénéfice scientifique par rapport à la V1 reste à mesurer sur un protocole
contrôlé ; les tests logiciels ne prouvent pas un gain de Dice sur les urnes.

## 2. Travail déjà présent et intégré dans le dépôt

Avant cette mise à jour, le code V2 existait localement mais n'était pas encore
suivi dans Git : seul le README figurait dans le commit initial du dépôt.
Les commits thématiques ajoutent cet état existant ; ils ne prétendent pas
reconstituer les dates ni les étapes exactes de son développement.

### Chaîne commune et données

- Paquet Python `funeria`, installation editable et interfaces en ligne de commande.
- Lecture TIFF partielle, manifeste explicite, crop et conversion de coordonnées.
- Fenêtrage des intensités, conversion RGB8 et cache des images.
- Prompts par points, boîtes ou masques 2D, avec origine conservée.
- Instances et masques séparés par objet ; export NumPy et TIFF.

### Modèles

- Backend `toy` : contrôle CPU de la chaîne, sans dépendance à PyTorch.
- Adaptateur SAM2.1 : modèle officiel, checkpoint local, CPU ou CUDA.
- Adaptateur SAM3-PVS : interface distincte, limitée à CUDA:0 dans cette version.
- Aucun téléchargement implicite de poids ni remplacement silencieux par `toy`.
- État SAM initialisé depuis les coupes TIFF, sans conversion JPEG ou MP4.
  La quantification vers RGB8 reste néanmoins une transformation explicite.

L'initialisation SAM2 dépend de structures internes du prédicteur officiel :
une mise à jour du dépôt amont doit être accompagnée de tests d'intégration.

### Évaluation et traçabilité

- Dice, IoU, précision, rappel et comptes de confusion.
- Séparation des coupes support et query et respect des zones d'annotation valides.
- Sauvegarde de la configuration, des prompts, de la provenance et des ressources.
- Statut explicite des runs et protection contre l'écrasement des résultats.
- Hydra et journalisation MLflow facultatifs.

### Campagnes d'expériences

- Une configuration pour choisir région, ancrage, cibles et moteur.
- Préparation des indications depuis les labels de l'ancrage ou réutilisation
  de prompts existants.
- Modes plan, préparation seule et inférence ; campagnes de variantes séquentielles.
- Sous-processus séparés et tableaux de synthèse, sans modification du manifeste source.

Les prompts issus de la vérité terrain définissent une expérience assistée :
ce n'est pas une détection autonome ni une annotation gratuite.

### Préparation de l'adaptation LoRA

Les modules de LoRA, de perte masquée et de sauvegarde constituent des briques
testables. Ils ne forment pas un trainer SAM complet. Aucun apprentissage LoRA
ou SANSA n'a été exécuté pour cette mise à jour.

## 3. Ajouts de cette mise à jour

- Option `--device cpu|cuda` dans le CLI de prédiction. En son absence, le
  comportement configuré dans le YAML est conservé.
- Refus explicite de cette option pour `toy`, qui fonctionne déjà sur CPU.
- Tests du remplacement de périphérique et du maintien des autres paramètres.
- [requirements.txt](../requirements.txt) pour le cœur,
  [requirements-dev.txt](../requirements-dev.txt) pour tests/Hydra et
  [requirements-sam2.txt](../requirements-sam2.txt) pour le dépôt modèle local.
- Documentation des installations PyTorch CPU/CUDA, sans imposer un index
  CUDA universel ni installer de poids automatiquement.
- Exclusion Git des dépôts tiers, des métadonnées Windows `Zone.Identifier`,
  des démos générées et des inventaires locaux, en complément des données,
  poids, environnements et résultats déjà exclus.
- README et guide de lancement remis à jour, avec distinction entre documents
  historiques et état actuel.

Les requirements réutilisent les déclarations de dépendances des paquets :
NumPy, tifffile, Pillow, PyYAML, psutil et SciPy pour le cœur ; les dépendances
modèle sont fournies par SAM2. Ce ne sont pas des fichiers de gel d'environnement.

## 4. Validation réellement exécutée

Environnement des tests modèle : Python **3.12.3**, PyTorch **2.14.1+cu130**,
torchvision **0.29.1**, SAM2 au commit
`2b90b9f5ceec907a1c18123530e92e794ad901a4`, checkpoint
`sam2.1_hiera_base_plus.pt`. Ces versions décrivent la machine testée, pas des
minima supplémentaires imposés à tous les utilisateurs.

| Contrôle | Résultat |
|---|---|
| Tests ciblés CLI, adaptateurs, chaîne et structure | 17 réussis |
| Suite complète par défaut | 123 réussis, 2 intégrations opt-in ignorées |
| SAM2 réel, CPU, volume synthétique | 1 réussi, environ 67 s pour le test pytest |
| SAM2 réel, CUDA, NVIDIA GeForce RTX 3080 | 1 réussi, environ 10 s pour le test pytest |
| Résolution requirements développement et SAM2 | Vérifiée par `pip install --dry-run` |

Les deux intégrations SAM2 utilisent le même volume synthétique, le même
checkpoint et le même test. Les durées comprennent le chargement et les
opérations du test ; **ce ne sont pas des benchmarks reproductibles de débit**.
Le test CPU a été lancé avec quatre threads OpenMP/MKL.

Pour reproduire les contrôles après installation :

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

Non validés par ces contrôles :

- la qualité de segmentation et la validité des annotations sur l'urne réelle ;
- SAM3 avec un checkpoint réel et le service MLflow ;
- un environnement neuf équipé d'une distribution PyTorch CPU uniquement
  (le test CPU a utilisé la distribution CUDA installée, avec calcul sur CPU) ;
- la segmentation de l'urne entière, la fusion de blocs et l'entraînement.

Les rapports sous `validation/` décrivent des vérifications antérieures :
ils ne doivent pas être confondus avec ces nouveaux résultats.

## 5. Découpage des commits

L'intégration dans Git est organisée par responsabilité :

1. **Pipeline V2 et SAM2/SAM3** : paquet, données/coordonnées, backends,
   métriques, traçabilité, choix CPU/CUDA et tests de base.
2. **Campagnes** : préparation, sélection de cibles, variantes, exécution
   isolée et tests associés.
3. **Briques LoRA** : modules d'adaptation, pertes et sauvegarde, sans trainer.
4. **Dépendances** : fichiers requirements du cœur, du développement et de SAM2.
5. **Documentation** : présentation, lancement, bilan de migration et rapports
   historiques de validation.

Les données, checkpoints, résultats, environnements et sources tierces restent
locaux et ne sont pas publiés avec les commits. La publication requiert un
accès GitHub fonctionnel ; des commits locaux ne prouvent pas un push réussi.

## 6. Publier l'avancement

Les cinq commits ont été créés localement sur `main`. À la demande de
l'utilisateur, le push reste manuel. L'accès HTTPS et l'accès SSH testés depuis
l'environnement de travail étaient refusés ; aucune clé ni configuration
d'authentification n'a été modifiée.

Après avoir rendu l'authentification fonctionnelle :

```bash
git status
git log --oneline -6
git remote -v

# Seulement si l'on souhaite utiliser SSH plutôt que le remote HTTPS actuel.
git remote set-url origin git@github.com:malghor/Funeria_explore.git

git fetch origin
git log --oneline --graph --all -12
git push -u origin main
```

Vérifier l'historique distant après le fetch. Si Git signale une divergence,
intégrer les changements distants avant de pousser ; ne pas utiliser
`--force` pour contourner le refus. Une clé SSH doit être accessible au
processus Git et autorisée sur GitHub ; sa simple présence sur une autre
machine ne suffit pas.
