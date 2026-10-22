# Sources consultées et origine des décisions

Consultation : **11 octobre 2026**. Les pages `main` ci-dessous sont des sources d'API consultées,
pas une garantie de compatibilité future. Aucune révision Git externe figée n'a pu être installée/testée
avec des poids dans l'environnement de création. La provenance d'un run enregistre le SHA Git et les
empreintes des sources locales lorsqu'ils sont disponibles.

## Sources primaires externes

- **S1 — Installation, configurations/checkpoints et prédicteur vidéo SAM2** :
  https://github.com/facebookresearch/sam2
- **S2 — État et propagation SAM2** (`init_state`, `add_new_points_or_box`, `add_new_mask`, `propagate_in_video`) :
  https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_video_predictor.py
- **S3 — Normalisation et chargement des images SAM2** :
  https://github.com/facebookresearch/sam2/blob/main/sam2/utils/misc.py
- **S4 — Installation et accès aux checkpoints SAM3** :
  https://github.com/facebookresearch/sam3
- **S5 — Exemple officiel SAM3 pour la tâche SAM2 (PVS)** :
  https://github.com/facebookresearch/sam3/blob/main/examples/sam3_for_sam2_video_task_example.ipynb
- **S6 — Tracker SAM3 : initialisation par dimensions, coordonnées relatives et préflight** :
  https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_tracking_predictor.py
- **S7 — Chargeur/normalisation du tracker SAM3 et constructeur** :
  https://github.com/facebookresearch/sam3/blob/main/sam3/model/utils/sam2_utils.py
  https://github.com/facebookresearch/sam3/blob/main/sam3/model_builder.py
- **S8 — Hydra 1.3, chemin de recherche de configurations** :
  https://hydra.cc/docs/1.3/advanced/search_path/
- **S9 — MLflow, contexte de run et logging** :
  https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html
- **S10 — Entraînement SAM2** :
  https://github.com/facebookresearch/sam2/tree/main/training

## Sources V1 fournies par l'utilisateur

- **V1-1 — `redim_urn.py`, fonctions de lecture partielle** : structure de lecture memmap/pages
  réutilisée comme principe, sans imposer le resize en cube.
- **V1-2 — `compare_tiff_metrics(1).py`, fonction `to_binary`** : le traitement heuristique des entiers
  est remplacé par un schéma de labels explicite.
- **V1-3 — `lora(1).py`** : principe du delta linéaire faible rang et initialisation à delta nul conservés ;
  API, sélection, tests et format de sauvegarde réécrits pour cette v0.1.
- **V1-4 — `log_stacking.py`** : analytics conservés en intention, indexation par vrais Z dans la V2.
- **V1-5 — `instantiators.py`, `logging_utils.py`, `train.py`** : orchestration configurable conservée
  comme direction ; le runner d'inférence séquentielle est nouveau et indépendant de Lightning.
- **Plan fourni — `plan_implementation_FUNERIA_V2.md`** : lots L1–L5, séparation données/prompts/backend/
  évaluation, sorties traçables et démarrage avant apprentissage. La présente arborescence regroupe
  les modules de lecture dans `io/` et utilise le paquet `funeria` au lieu du nom générique `src.v2`.

Le code livré est une première implémentation nouvelle. Les formules, contrats, gestion de fichiers,
politiques de cas vides et arbitrage des chevauchements décrivent les **choix de ce paquet**.
Leurs tests ne démontrent aucune performance sur les urnes ni aucune supériorité d'un modèle.
Les bibliothèques et checkpoints externes restent soumis à leurs licences respectives ; ils ne sont
pas redistribués dans l'archive.
