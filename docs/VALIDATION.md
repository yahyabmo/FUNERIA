# Validation de la première implémentation

Contrôles exécutés le **11 octobre 2026**, dans l'environnement CPU décrit dans
`validation/environment.json`. Les journaux bruts sont fournis dans `validation/`.

## Résultat

```text
70 passed, 4 skipped
```

Commande exécutée :

```bash
python -m pytest -q --junitxml=validation/pytest.xml
```

Les 4 tests sautés sont précisément deux tests de composition Hydra (`hydra-core` absent)
et deux tests de réseaux réels (variables `FUNERIA_SAM2_CHECKPOINT` et
`FUNERIA_SAM3_CHECKPOINT` absentes). Les tests d'adaptateurs exécutés utilisent des
**doubles** : ils vérifient appels, coordonnées, cache et formats de retour, pas le réseau.
Aucun checkpoint SAM ni scan réel d'urne n'a été exécuté. Aucun service MLflow n'a été lancé.
Le test du logger vérifie que les artefacts sont finalisés avant journalisation, via un double.

## Contrôles couverts

| Domaine | Ce que vérifient les tests exécutés |
|---|---|
| Géométrie | Crops non carrés, axes de stockage permutés, limites, conversion global/local |
| TIFF | Six permutations d'axes, lecture memmap et pile compressée, refus des shapes incohérentes et de 4D |
| Entrées | Fenêtrage fixe/percentiles, constance par épisode, NaN/Inf, canaux RGB |
| Prompts | Points/boîtes/supports 2D, identifiants, origine, ancrage, coordonnées |
| Métriques | TP/FP/FN/TN, cas vides, validité, labels 1/2/255, addition des comptes |
| Stockage | Écriture incrémentale, format natif, chevauchements, coupures manquantes et doublons |
| Chaîne | Démo à deux objets, exports TIFF, réinsertion du crop, couverture et absence d'écrasement |
| Évaluation | Séparation query/support, annotation absente, zone partielle invalide ignorée |
| SAM2/SAM3 | Appels aux APIs et conversion des coordonnées **via doubles seulement** |
| LoRA | Delta initial nul, gradients, poids gelés, checkpoint strict, perte masquée sur petits réseaux |
| Structure | Syntaxe des sources et limite de 220 lignes par module |

## Exécutions de bout en bout

Les commandes suivantes ont également été exécutées avec succès :

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m funeria.demo
python -m funeria.predict --config configs/demo.yaml --output /mnt/data/_funeria_demo_final
python -m funeria.evaluate --manifest examples/demo/manifest.yaml \
  --predictions /mnt/data/_funeria_demo_final/predictions \
  --output /mnt/data/_funeria_reevaluation_final
python -m funeria.analytics /mnt/data/_funeria_demo_final --output /mnt/data/_funeria_analytics_final
# Point d'entrée du paquet lancé depuis un répertoire extérieur au dépôt :
funeria-inventory /mnt/data/funeria_v2/examples/demo --output /mnt/data/_funeria_inventory_final.json
```

Les chemins `/mnt/data/...` désignent uniquement l'environnement de vérification.
Sur votre machine, suivre les chemins relatifs du README. L'installation editable locale a été
validée avec les dépendances déjà présentes ; cela ne valide pas une nouvelle résolution complète
sur toutes les plateformes ni les extras absents.

La démo `toy` retrouve ses objets synthétiques avec un Dice query égal à 1.
**Ce chiffre n'est ni un résultat SAM, ni un résultat FUNERIA sur données archéologiques.**
Il vérifie uniquement les calculs sur un cas conçu pour être simple.
Les ressources archivées concernent cette seule démo CPU et ne prédisent aucun coût SAM.

## À valider dans votre environnement

Installer les extras souhaités, relancer pytest, puis exécuter les tests d'intégration opt-in
avec les checkpoints officiels. Contrôler visuellement une première prédiction sur un petit crop
réel et la correspondance des coordonnées. Revérifier les contrats privés SAM lors d'un changement
de révision amont. Tester ensuite MLflow et la composition Hydra réelle avec SAM2.

Les sources officielles consultées sont dans SOURCES.md. Des tests réussis sur les doubles
ne permettent pas d'affirmer que les modèles réels fonctionneront sans ajustement sur chaque
révision amont. L'échantillon de données, la qualité des annotations et le protocole de
partitionnement restent à valider par l'équipe.
