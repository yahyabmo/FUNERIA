# Extension FUNERIA : un seul workflow pour vos expériences

Fusionner le contenu de cette archive avec la racine de votre **Funeria_V2 existant**.
Elle ajoute uniquement des chemins nouveaux par rapport à la première livraison ; elle ne remplace
ni votre `pyproject.toml`, ni `configs/sam2.yaml`, ni les modules du moteur existant.
En cas de conflit avec un fichier que vous avez créé vous-même, conserver votre version et comparer.

Le point d'entrée courant devient :

```bash
python -m src.funeria.experiment --set region.depth=80 objects.count=12
```

Le même lanceur pour six variantes :

```bash
python -m src.funeria.experiment --sweep region.depth=4,12,80 objects.count=4,12
```

Configurer `configs/experiment.yaml` une fois. Les manifests et prompts de chaque run sont générés
et archivés automatiquement. Les scripts `prepare_wide_test.py` et `prepare_anchor_prompts.py`
ne sont plus nécessaires pour ce workflow ; aucune suppression n'est effectuée.

Guide complet : `docs/EXPERIMENTS.md`.
État des tests et limites : `docs/EXPERIMENTS_VALIDATION.md`.
