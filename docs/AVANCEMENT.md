# Avancement d'implémentation

## Mise à jour du 22 octobre 2026

- Nouveau parcours SAM2 image automatique par coupe, sans prompts d'annotation
  ni état vidéo : grille/ROI/filtres alignés sur la recherche SAM V1,
  union binaire incrémentale et compteurs par coupe.
- Contrôle réel automatique Z=319–321 sur l'urne réduite 640³ : 49/47/42
  masques retenus avant union pour 193/193/186 points ; aucune qualité GT
  ni exhaustivité déduite de ces compteurs. L'urne entière n'a pas été
  relancée avec ce nouveau mode.
- La [configuration automatique](../configs/sam2_automatic_640.yaml) et la
  comparaison Napari sont documentées dans [MIGRATION_V2.md](MIGRATION_V2.md).
- Pour cet ajout : 43 tests ciblés réussis et un test d'intégration SAM2
  image réel sur données synthétiques réussi avec CUDA. Préparation des
  couches du comparatif vérifiée, rendu graphique Napari non vérifié.
- SAM2.1 : inférence réelle validée sur le volume synthétique avec le checkpoint
  Base+, sur CPU puis CUDA (RTX 3080).
- Choix CPU/CUDA exposé par `funeria.predict --device` ; les campagnes et Hydra
  utilisent déjà les overrides du moteur.
- Dépendances installables via trois fichiers requirements, sans recopier les
  listes déclarées par les paquets.
- Suite complète : 123 tests réussis, 2 tests d'intégration opt-in ignorés
  lors de l'exécution par défaut ; le test SAM2 a été exécuté séparément
  avec succès sur chacun des deux périphériques.
- SAM3, entraînement et qualité sur l'urne réelle : non validés par ces tests.

Le [bilan de migration](MIGRATION_V2.md) explique le passage depuis la V1,
les fonctionnalités intégrées et le découpage de l'historique Git.
Le [guide de lancement](../LANCEMENT.md) contient les commandes reproductibles.

## Livraison initiale — 11 octobre 2026

Livrable : paquet autonome FUNERIA V2 0.1.0, sans modification du dépôt original.

| Lot | État dans cette livraison |
|---|---|
| L1 — Données | Manifeste, inventaire, TIFF partiel, crop, axes, fenêtrage, prompts implémentés et testés CPU |
| L2 — Métriques | Labels explicites, validité, scores 3D/query/support et exports testés |
| L3 — SAM2.1 | Adaptateur implémenté ; tests par doubles ; réseau réel à exécuter avec checkpoint |
| L4 — SAM3-PVS | Adaptateur implémenté ; tests par doubles ; réseau réel à exécuter sur CUDA:0 |
| L5 — Reproductibilité | CLI YAML, exports, traces, ressources testés ; Hydra/MLflow à valider dans l'environnement projet |
| L6 — LoRA | Briques linéaires/perte/checkpoint testées ; trainer SAM volontairement non implémenté |
| L7 — Extensions | Documentées dans EXTENSIONS.md, non présentées comme exécutées |

Première action sur la machine du projet : exécuter la démo et pytest, puis inventorier `data`
et valider humainement un petit épisode. Exécuter ensuite le test d'intégration SAM2,
puis SAM3, avant toute mesure comparative ou entraînement.

La donnée réelle, le nombre d'urnes indépendantes, la complétude des annotations et la disponibilité
GPU restent non vérifiés ici. Le passage de tous les tests CPU ne valide pas ces propriétés.
Les détails des contrôles exécutés sont dans VALIDATION.md et dans `validation/`.
