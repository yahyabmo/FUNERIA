# Validation — extension de lancement modulaire

Date : 11 octobre 2026.

## Résultats exécutés

- **45 nouveaux tests réussis** pour le lanceur, la configuration, la sélection, la préparation et les campagnes.
- **115 tests réussis, 5 sautés** après ajout de l'extension à une copie propre de la première livraison V2.
- Une campagne lancée par la CLI a exécuté **six inférences CPU** de bout en bout :
  profondeurs `[4, 12, 80]` × nombres de cibles `[4, 12]` sur un volume synthétique.
- Manifeste/prompts/config du runner générés, propagation, évaluations, TIFF et synthèse de campagne vérifiés.
- Appels `python -m funeria.experiment` ET `python -m src.funeria.experiment` vérifiés dans des sous-processus.
- Les **62 fichiers source/configuration initiaux** présents dans l'archive de référence sont restés
  identiques octet par octet dans la copie utilisée pour les tests.
- 16 nouveaux modules Python de source ; le plus long compte **92 lignes**. Aucune dépendance aux
  préparateurs autonomes fournis dans les échanges précédents.

Le backend exécuté est **toy**, un outil de contrôle de la chaîne logicielle. Ce n'est pas SAM.
Les Dice parfaits de la campagne synthétique ne sont pas des résultats sur les urnes.
Les tests ne prouvent pas l'absence de tout défaut logiciel ; ils contrôlent les contrats listés ici.

## Contrôles importants

Les tests couvrent : produit cartésien, cas nommés, priorité des options plan/prepare, paramètres inconnus,
profondeur exacte (dont 1 coupe), région pleine/centrée/bornée, absence de clamp silencieux,
points dans leur label et conversion des coordonnées, boîtes compatibles avec le lecteur de prompts,
cap d'objets, sélection explicite, conservation des préfixes à budgets 4/12 et seed fixé,
lecture de la seule coupe d'ancrage pour les prompts, indépendance à une modification des labels query,
validité partielle, schéma de labels actualisé, mapping des prompts existants,
exhaustivité non inventée, absence d'évaluation si annotation=null,
limites de stockage, synchronisation max_frames, refus d'écrasement, poursuite explicite après erreur,
statut et code de sortie non nuls lors d'échecs, sauvegarde des journaux et signatures des prompts.

## Ce qui n'a pas été exécuté

Aucun checkpoint SAM2/SAM3 et aucun TIFF réel d'urne n'ont été exécutés dans cet environnement.
La compatibilité réelle de SAM reste celle de votre backend existant : celui-ci n'est pas modifié.

Les cinq tests sautés sont :

1. Le test du nouvel adaptateur Hydra, bibliothèque absente.
2. Les deux tests Hydra déjà présents dans la V2, même raison.
3. Les deux tests d'intégration avec checkpoints SAM2/SAM3, checkpoints absents.

L'installation de Hydra dans l'environnement de livraison a été tentée, mais l'accès réseau du
conteneur n'a pas permis de récupérer le package. Aucun double de test n'est présenté comme une
exécution de Hydra. L'entrée CLI principale fonctionne sans Hydra et a été réellement testée.
La documentation officielle Hydra 1.3 a été consultée pour le wrapper facultatif.

MLflow n'a pas été lancé : sa configuration est transmise au runner existant, sans réécriture.
Aucune validation d'alignement ou d'exhaustivité des annotations réelles n'est revendiquée.
Aucune estimation de stockage n'est présentée comme une garantie de mémoire GPU ou de durée.

## Reproduire chez vous

Depuis la racine du paquet V2 complété :

```bash
python -m pytest -q tests/experiments
python -m pytest -q
```

Les tests peuvent sauter des dépendances facultatives absentes. Les journaux exacts de cette livraison
sont dans `validation/experiments/pytest_full.txt` et `pytest_full.xml`.
La liste des modules et leur taille est dans `code_stats.json`, l'environnement dans `environment.json`,
et une synthèse réelle du test à six runs dans `synthetic_sweep_summary.json`.
Le nombre de tests sautés peut différer sur votre machine si Hydra ou les checkpoints sont disponibles.
