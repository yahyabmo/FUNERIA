# Où modifier le projet

## Ajouter/changer un modèle

Implémenter `propagate`, `describe` et `close` suivant `contracts.Backend`, puis ajouter une entrée
explicite à `backends/factory.py`. Ne pas changer le manifeste ou l'évaluateur pour chaque modèle.
Une adaptation PCS, SANSA ou multi-axes mérite un protocole séparé plutôt qu'un argument qui
change discrètement la tâche. Les backends SAM2/SAM3 fournis appellent de vrais modèles lorsqu'ils
sont installés ; seuls les tests leur injectent de faux predictors.

## Changer le prétraitement

Commencer dans `preprocessing.py`. Conserver une transformation commune documentée et la trace
de ses paramètres. Une entrée 2,5D est une ablation à ajouter, avec une politique de bord et un
contrôle du contexte à cheval entre partitions. Ne pas modifier les seuils de labels en même temps.

## Étendre les entrées

`io/tiff.py` porte la lecture partielle. Ajouter un autre stockage (par exemple un tableau chunké)
en respectant les retours canoniques ZYX et les coordonnées. Ne pas employer un fallback qui
matérialise silencieusement plusieurs dizaines de gigaoctets. Le choix d'un axe Y/X de propagation
est distinct de la simple lecture d'un TIFF dont les axes de stockage sont permutés.

## LoRA : ce qui existe déjà

`training/lora.py` : couche linéaire gelée + delta de rang faible, sélection explicite des couches.
`training/checkpoints.py` : sauvegarde/chargement stricts, avec identité du modèle de base.
`training/losses.py` : BCE + Dice avec masque de validité. Les tests vérifient l'identité initiale,
les gradients, le gel de la base, les sauvegardes et l'ignorance des voxels non annotés.

Ces fichiers ne contiennent **pas** un entraînement SAM complet, ni un import des anciens checkpoints
LoRA SAM1. Avant de créer un `LightningModule`, développer et tester un `forward_train` différentiable
sur un petit batch. Ne pas passer par les méthodes d'inférence décorées sous no_grad/inference_mode.
La documentation d'entraînement SAM2 est une base à consulter [S10].

Ordre proposé : choisir les partitions → lister les Linear ciblées et leurs paramètres → tester
la circulation effective des gradients dans le modèle réel → entraîner peu de paramètres →
valider sur des épisodes de propagation avec prompts identiques au baseline. Ne pas imposer
une perte de cohérence inter-coupes avant d'avoir vérifié son intérêt sur les petits fragments.

## Workflow historique

Les fonctions d'instanciation et de logging V1 restent utilisables dans une future branche Lightning.
Ce paquet conserve Hydra et MLflow comme interfaces, mais ne copie pas tous les callbacks liés au
format de sortie Ultralytics : `MetricStackOverBatchAxis` doit notamment être adapté aux vrais indices
Z et aux identifiants, pas recopié avec batch_idx [V1-4].

`train.py` V1 peut rester le point d'entrée du futur apprentissage après correction de ses contrats.
Il ne doit pas piloter une fausse training_step qui calcule simplement un score de segmentation.
La V1 et la V2 peuvent coexister : mettre ce paquet sous `FUNERIA/v2/` et l'installer en editable,
ou intégrer `src/funeria/` et ses dépendances dans le pyproject existant sans l'écraser.

## Hors de cette première livraison

Entraînement séquentiel différentiable de SAM, LightningDataModule de clips, SANSA, SAM3-PCS,
SAM3.1, interface de clics, corrections multi-coupes, association globale de fragments,
fusion multi-axes, raccordement de blocs, téléchargement de checkpoints et protocole statistique
sur plusieurs urnes. Ces éléments sont laissés comme travaux explicites plutôt que des stubs
qui renverraient des résultats inventés.

Les références sont listées dans SOURCES.md.
