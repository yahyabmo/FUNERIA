# Installation des environnements FUNERIA V2

## Parcours actuels : Napari et développement complet

Toutes les commandes suivantes utilisent **Bash sous Linux**, depuis la racine
de `Funeria_explore` (le dossier contenant [pyproject.toml](../pyproject.toml)).
Elles ne dépendent pas de la présence du projet historique `FUNERIA` à côté.
Ne pas recréer ni remplacer un environnement déjà fonctionnel.

### 1. Prérequis communs

- Git, un accès Internet pour installer les paquets, et un Python disposant du
  module `venv`. **Python 3.12 est le choix proposé pour ces installations
  neuves**, notamment pour le couple PyTorch/SAM2 ci-dessous. Le minimum du cœur
  reste Python 3.10 ; cela ne garantit pas la disponibilité de toutes les
  bibliothèques optionnelles sur toute version plus récente.
- Pour Napari : une session graphique locale avec Qt/OpenGL et des pilotes
  graphiques fonctionnels. Une connexion SSH sans affichage ne suffit pas.
- Pour SAM sur GPU : un GPU NVIDIA et un pilote compatible avec les roues
  PyTorch choisies. Napari et le backend `toy` ne nécessitent ni CUDA ni poids.

```bash
cd /chemin/vers/Funeria_explore
git --version
python3.12 --version
python3.12 -m venv --help
```

Remplacer le chemin par celui du clone. Si `python3.12` est absent, installer
Python 3.12 via les paquets de votre distribution ou une installation officielle
avant de continuer ; ne pas remplacer le Python système. Sur Debian/Ubuntu,
**si ces paquets sont disponibles dans vos dépôts**, les prérequis sont :

```bash
sudo apt-get update
sudo apt-get install git python3.12 python3.12-venv
```

Le Python 3.10 de Pixi déjà présent dans le projet historique peut aussi servir
à créer l'environnement Napari, comme dans
[l'annexe de démonstration](../DEMO_COMPARAISON.md#napari--environnement-graphique-séparé).
Le Python de base utilisé pour un `venv` doit rester installé.

### 2. Environnement Napari indépendant

Ce parcours suffit pour afficher les TIFF et les prédictions déjà calculées.
Il n'installe pas SAM ni PyTorch et ne recalcule aucune segmentation.

```bash
python3.12 -m venv .venv-napari
.venv-napari/bin/python -m pip install --upgrade pip "setuptools>=68" wheel
.venv-napari/bin/python -m pip install -e ".[visualization]"
.venv-napari/bin/python -m pip check
.venv-napari/bin/python -c \
  'import sys, napari, funeria.visualize; from qtpy import API_NAME; print(sys.executable); print("Napari", napari.__version__, "| Qt", API_NAME)'
```

L'extra `visualization` installe `napari[pyqt6]>=0.5`, donc Napari, PyQt6
et leurs dépendances transitives, ainsi que tout le cœur FUNERIA.
Il n'est pas nécessaire d'installer un autre binding Qt.
Attendre la réussite de chaque commande avant de passer à la suivante.

Vérifier **l'ouverture effective** d'une fenêtre, puis la fermer :

```bash
.venv-napari/bin/python -m napari
```

Pour un essai autonome sans données privées, choisir un dossier de démo
encore inexistant :

```bash
.venv-napari/bin/python -m funeria.demo --output examples/demo_napari_install
.venv-napari/bin/python -m funeria.visualize \
  --manifest examples/demo_napari_install/manifest.yaml \
  --prediction "Annotation synthétique" examples/demo_napari_install/labels.tif
```

Si la démo existe déjà, réutiliser son manifeste sans relancer le générateur.
La couche affichée ici est l'annotation synthétique, pas une prédiction SAM.
Pour comparer des prédictions, voir les
[options et exemples du visualiseur](../LANCEMENT.md#comparer-les-résultats-avec-le-script-napari).

**Erreur Qt `Could not load the Qt platform plugin "xcb"` sous Debian/Ubuntu :**
les bibliothèques système ci-dessous ont manqué sur la machine de démonstration.
Elles ne s'installent pas avec pip :

```bash
sudo apt-get update
sudo apt-get install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 \
  libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-xkb1
```

Relancer ensuite la fenêtre Napari. Si l'erreur persiste, afficher les diagnostics
avec `QT_DEBUG_PLUGINS=1 .venv-napari/bin/python -m napari` et identifier la
bibliothèque manquante ou le problème d'affichage ; ne pas réinstaller les
paquets Python au hasard.

### 3. Environnement de développement complet

Ce parcours installe **tous les extras déclarés par FUNERIA**, y compris
l'affichage graphique. L'environnement Napari séparé reste utile pour isoler
Qt des dépendances des modèles, mais n'est pas obligatoire si cet environnement
complet suffit sur votre machine.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip "setuptools>=68" wheel
```

**Installer d'abord un seul couple PyTorch/torchvision.** Pour un environnement
CPU compatible avec SAM2 :

```bash
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cpu
```

Ou, **à la place de la commande CPU**, exemple NVIDIA CUDA 12.4 avec pilote
compatible (pas pour SAM3) :

```bash
nvidia-smi
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -c \
  'import torch; print(torch.__version__); print(torch.version.cuda); assert torch.cuda.is_available(), "CUDA indisponible : vérifier le pilote et les roues PyTorch"'
```

Pour un autre matériel/pilote, choisir un couple compatible via le
[sélecteur officiel PyTorch](https://pytorch.org/get-started/locally/).
Le toolkit CUDA système et `nvcc` ne sont pas requis pour ce parcours SAM2
sans compilation de l'extension CUDA facultative.

Installer ensuite toutes les bibliothèques du projet en une commande :

```bash
.venv/bin/python -m pip install -e ".[dev,workflow,tracking,plots,visualization,lora,proposer]"
```

| Groupe | Bibliothèques déclarées directement |
|---|---|
| Cœur, toujours installé | NumPy >=1.26, tifffile >=2024.8.30, Pillow >=10, PyYAML >=6, psutil >=5.9, SciPy >=1.11 |
| `dev` | pytest >=8 |
| `workflow` | hydra-core ==1.3.2, OmegaConf >=2.3.0 |
| `tracking` | MLflow >=2.12,<4 |
| `plots` | Matplotlib >=3.8 |
| `visualization` | napari[pyqt6] >=0.5 |
| `lora` | PyTorch >=2.5.1, installé au préalable selon le matériel |
| `proposer` | scikit-image >=0.22, PyTorch >=2.5.1 : U-Net + SAM2 de `funeria.proposer` |

Pip résout aussi les dépendances transitives. La source de vérité reste
[pyproject.toml](../pyproject.toml) ; cette liste n'est pas un lockfile.
[requirements-dev.txt](../requirements-dev.txt) seul installe le cœur, pytest
et Hydra, **pas** tous les extras ci-dessus. Il n'y a pas de linter ni de
serveur de notebooks imposé par le projet.

#### Ajouter SAM2 pour développer et tester le vrai backend

Les extras FUNERIA n'installent pas les dépôts des modèles. Si
`external/sam2` est absent, le cloner et sélectionner la révision utilisée
pour les tests du 22 octobre 2026 :

```bash
mkdir -p external checkpoints
git clone https://github.com/facebookresearch/sam2.git external/sam2
git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
```

Si le dépôt existe déjà, ne pas le recloner ni changer sa révision sans
vérifier ses modifications locales.

**Erreur `./external/sam2 is not a valid editable requirement` :** pip attend
le dépôt SAM2 local, pas seulement les extras FUNERIA. Depuis la racine
de `Funeria_explore`, vérifier `ls external/sam2/setup.py`.
Si le dossier est absent, exécuter d'abord les commandes de clonage ci-dessus.
Si le dossier existe mais ne contient pas ce fichier, vérifier le clonage sans
supprimer ni écraser son contenu. Le chemin `./external/sam2` est relatif au
répertoire depuis lequel pip est lancé, pas au fichier requirements.
Un `ModuleNotFoundError: No module named 'sam2'` après cet échec est attendu :
l'installation n'a pas eu lieu.

Après l'installation de PyTorch et le clonage réussi de SAM2 :

```bash
SAM2_BUILD_CUDA=0 .venv/bin/python -m pip install --no-build-isolation \
  -r requirements-sam2.txt &&
.venv/bin/python -c 'import torch, torchvision, sam2; print(torch.__version__, torchvision.__version__); print(sam2.__file__)'
```

SAM2 installe ses propres dépendances, notamment iopath et tqdm.
`SAM2_BUILD_CUDA=0` désactive seulement l'extension de post-traitement,
pas l'inférence GPU ; le moteur FUNERIA désactive ce post-traitement.
Les poids ne sont pas des bibliothèques pip : récupérer un checkpoint officiel
et faire correspondre sa variante au YAML, selon le
[guide de lancement](../LANCEMENT.md#installer-le-modèle-choisi).

**SAM3-PVS est un parcours distinct**, pas une dépendance obligatoire pour
développer FUNERIA/SAM2. Ne pas l'ajouter au couple PyTorch 2.5.1 ci-dessus :
les exigences relevées pour SAM3 sont Python >=3.12, PyTorch >=2.7 et CUDA >=12.6.
Prévoir un environnement séparé avec les dépendances officielles SAM3 et les
extras FUNERIA souhaités. L'installation du dépôt, l'accès aux poids et le test
d'intégration sont détaillés dans le relevé ci-dessous, sections 2 et 4.

#### Contrôler l'installation et travailler dans VS Code

```bash
.venv/bin/python -m pip check
.venv/bin/python -c \
  'import funeria, numpy, tifffile, PIL, yaml, psutil, scipy, skimage, pytest, hydra, omegaconf, mlflow, matplotlib, napari, torch, torchvision; from qtpy import API_NAME; print("Imports OK | Qt", API_NAME)'
.venv/bin/python -m pytest -q
```

Les tests nécessitant des checkpoints restent sautés tant que leurs variables
ne sont pas définies. **Installer SAM2 avec pip ne télécharge pas ses poids.**
Si `FUNERIA_SAM2_CHECKPOINT` désigne un fichier absent, les tests échouent
avec `FileNotFoundError: Checkpoint SAM2 local requis`.

Pour les configurations Base+ fournies, télécharger le checkpoint SAM2.1
officiel (~308 Mio), uniquement s'il est absent, depuis la racine du projet :

```bash
mkdir -p checkpoints
if [ ! -e checkpoints/sam2.1_hiera_base_plus.pt ]; then
  curl -fL --retry 3 \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
    -o checkpoints/sam2.1_hiera_base_plus.pt.part &&
    mv checkpoints/sam2.1_hiera_base_plus.pt.part checkpoints/sam2.1_hiera_base_plus.pt
fi
ls -lh checkpoints/sam2.1_hiera_base_plus.pt
```

Cette URL est celle du script `checkpoints/download_ckpts.sh` du dépôt officiel
SAM2. Attendre la fin du téléchargement sans erreur ; un fichier `.part`
n'est pas un checkpoint prêt à l'emploi. Les poids restent locaux et exclus de Git.

Lancer ensuite les trois tests d'intégration SAM2 (inférence guidée, automatique
et cubes sur trois axes) :

```bash
FUNERIA_SAM2_CHECKPOINT="$PWD/checkpoints/sam2.1_hiera_base_plus.pt" \
FUNERIA_SAM2_DEVICE=cpu \
.venv/bin/python -m pytest tests/test_sam_integration.py -k sam2 -v
```

Utiliser `FUNERIA_SAM2_DEVICE=cuda` pour le contrôle GPU. Un succès des imports,
de `pip check` ou des tests sans checkpoint ne prouve pas une inférence SAM.
Tester également une fenêtre Napari avec `.venv/bin/python -m napari` si
l'affichage est utilisé depuis cet environnement complet.

Dans VS Code, utiliser **Python: Select Interpreter**, puis choisir
`.venv/bin/python` pour développer ou `.venv-napari/bin/python` pour visualiser.
L'activation est facultative avec les chemins explicites ci-dessus ; pour
utiliser simplement `python`, exécuter `source .venv/bin/activate` ou
`source .venv-napari/bin/activate`, et `deactivate` pour quitter.
Sous Windows PowerShell, créer le venv avec `py -3.12 -m venv .venv`,
utiliser `.\.venv\Scripts\python.exe`, et adapter les continuations de ligne ;
pour SAM2, définir `$env:SAM2_BUILD_CUDA = "0"` avant l'installation.

Pour conserver les versions réellement résolues sans écraser un relevé existant :

```bash
.venv/bin/python -m pip freeze > /tmp/funeria-dev-freeze-$(date +%Y%m%d-%H%M%S).txt
.venv-napari/bin/python -m pip freeze > /tmp/funeria-napari-freeze-$(date +%Y%m%d-%H%M%S).txt
```

N'exécuter que la commande correspondant à un environnement créé. Ces relevés
locaux, à conserver avec la version de Python, le pilote et le SHA SAM2, ne
constituent pas un verrouillage portable CPU/CUDA. Les installations ci-dessus
doivent être vérifiées sur la machine cible ; elles ne sont pas un nouveau
résultat de validation GPU.

---

## Relevé historique : installation et validation initiales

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
