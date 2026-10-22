# Installation et validation sur la machine du projet

> Pour les commandes actuelles d'installation via `requirements*.txt`, le choix
> CPU/CUDA et le bilan des tests du 22 octobre 2026, voir
> [le guide de lancement](../LANCEMENT.md) et [la migration V2](MIGRATION_V2.md).
> Les mentions « ici » ci-dessous décrivent la validation initiale du 11 octobre,
> pas les tests supplémentaires réalisés depuis.

## 1. Cœur CPU

Le paquet de base requiert Python >=3.10. SAM3 annonce Python >=3.12 ; un environnement 3.12
est donc un point de départ pour son intégration [S4]. Les versions du test CPU réalisé ici sont
archivées dans `validation/environment.json`. Ce relevé **n'est pas** un lockfile CUDA validé.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,workflow]"
python -m pytest -q
```

Pour travailler dans un notebook/IDE, sélectionner ce même interpréteur. Ne pas importer
les fichiers V1 `types.py` ou `utils.py` en les ajoutant arbitrairement au PYTHONPATH.
Le paquet porte volontairement le nom `funeria`, pas le nom générique `src`.

## 2. Installation des modèles : explicite et séparée

Installer d'abord un couple PyTorch/torchvision approprié à votre carte et au pilote.
Ce paquet n'installe pas implicitement un énorme environnement CUDA.
Les dépôts amont documentent les environnements et téléchargements [S1, S4].
SAM2 indique torch >=2.5.1 et torchvision >=0.20.1 ; SAM3 indique torch >=2.7 et CUDA >=12.6.
Ces minima ne constituent pas une validation de toutes leurs combinaisons.

Exemple d'organisation, depuis la racine du paquet :

```bash
mkdir -p external checkpoints
# Prérequis PyTorch/torchvision à installer avant ces lignes selon les README officiels.
git clone https://github.com/facebookresearch/sam2.git external/sam2
python -m pip install -e external/sam2
git -C external/sam2 rev-parse HEAD

# Dans un environnement distinct au besoin :
git clone https://github.com/facebookresearch/sam3.git external/sam3
python -m pip install -e external/sam3
git -C external/sam3 rev-parse HEAD
```

**Aucun SHA amont vérifié n'est imposé dans cette livraison.** Les interfaces ont été relues
sur `main` le 11 octobre 2026. Figer le commit qui passe vos tests, conserver les empreintes
locales, et ne pas faire de mise à jour amont en plein benchmark. Les sources installées
sont hachées par `tracking/provenance.py` lors d'un run SAM.

Utiliser uniquement des checkpoints obtenus par les canaux officiels et de confiance.
SAM2 donne des liens de téléchargement et un script dans `checkpoints/` [S1].
Pour SAM3, demander l'accès au dépôt Hugging Face officiel, s'authentifier puis placer `sam3.pt`
localement [S4]. Ne pas mettre le jeton dans un YAML, Git, cette archive ou MLflow.
Le backend ne télécharge pas de poids automatiquement et refuse un checkpoint absent.

## 3. Premier test SAM2

Adapter le chemin du checkpoint et la configuration correspondante. Tiny exige son YAML Tiny,
Base+ son YAML Base+, etc. Les configurations livrées utilisent Base+.

```bash
FUNERIA_SAM2_CHECKPOINT=/chemin/sam2.1_hiera_base_plus.pt \
python -m pytest tests/test_sam_integration.py -k sam2 -v
```

CPU est autorisé par l'adaptateur SAM2 pour déboguer, sans promesse de vitesse :

```bash
FUNERIA_SAM2_CHECKPOINT=/chemin/sam2.1_hiera_base_plus.pt \
FUNERIA_SAM2_DEVICE=cpu \
python -m pytest tests/test_sam_integration.py -k sam2 -v
```

Le helper `backends/sam2_state.py` construit l'état depuis nos plans. Il utilise un contrat
interne SAM2 et doit être revérifié si les clés de l'initialiseur officiel changent [S2].
Les tests unitaires avec doubles ne suffisent pas à valider ce contrat face à toute nouvelle révision.

## 4. Premier test SAM3

```bash
FUNERIA_SAM3_CHECKPOINT=/chemin/sam3.pt \
python -m pytest tests/test_sam_integration.py -k sam3 -v
```

L'adaptateur cible le tracker de l'exemple PVS officiel [S5], pas le serveur de segmentation textuelle.
Il utilise le constructeur vidéo complet, ce qui peut coûter sensiblement plus de mémoire
qu'une future extraction optimisée des seuls composants nécessaires. CUDA:0 est la seule voie
activée ici car le tracker consulté contient des accès CUDA explicites [S6].

Dans cette révision, le constructeur amont ouvre aussi un contexte autocast persistant ; l'adaptateur
le referme puis gère un contexte local. Vérifier ce comportement lors d'une évolution de SAM3.
Exécuter un backend par processus reste la voie proposée. Aucun calcul réseau SAM3 n'a été testé ici.

## 5. Hydra et MLflow

Le YAML principal `sam2_predict.yaml` déclare `pkg://sam2` dans `hydra.searchpath` [S8].
Ne pas effacer `GlobalHydra` dans le runner. La configuration `predict.yaml` seule suffit
pour toy/SAM3 et évite d'exiger SAM2 pour lancer la démo.

```bash
python -m pip install -e ".[tracking]"
# Activer ensuite tracking.enabled dans le YAML ou la ligne de commande Hydra.
```

Le logger utilise l'API contextuelle MLflow [S9]. Le service n'a pas été testé ici.
Aucune URL distante n'est nécessaire pour le backend toy ou pour les logs JSON/CSV locaux.

Les références [S1] à [S9] sont détaillées dans SOURCES.md.
