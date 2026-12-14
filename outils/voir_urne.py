"""Regarder dans napari un résultat du pipeline exporté par `funeria.proposer.export_vue`.

    .venv-napari/bin/python outils/voir_urne.py runs/vue/R1
    .venv-napari/bin/python outils/voir_urne.py runs/vue/urne

Le curseur en bas de la fenêtre fait défiler les coupes (axe Z) ; le bouton lecture à sa gauche
les fait défiler comme une vidéo. Les calques se montrent et se cachent avec l'œil, à gauche.
- Scanner : la coupe, avec le même fenêtrage que le pipeline.
- Statut : vert = os retrouvé (IoU >= 0,5 avec un os du GT plein), jaune = os retrouvé mais
  l'objet déborde sur un voisin (20 % ou plus d'un autre os), rouge = objet qui mélange
  plusieurs os sans en retrouver aucun, gris = autre objet (morceau, faux positif).
- Pipeline : un objet par couleur (caché au départ).
- GT plein : la vérité terrain, un os par couleur (caché au départ).
- Os manqués : les gros os du GT plein que le pipeline ne retrouve pas (caché au départ).
Seulement numpy et napari : pas besoin de torch ni de SAM2.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np


def main(folder: str) -> None:
    import napari
    from napari.utils.colormaps import DirectLabelColormap
    root = Path(folder)
    info = json.loads((root / "info.json").read_text())
    load = lambda name: np.load(root / f"{name}.npy", mmap_mode="r")
    viewer = napari.Viewer(title=f"FUNERIA : {info['nom']} ({info['run']})")
    viewer.add_image(load("scanner"), name="Scanner", colormap="gray")
    viewer.add_labels(load("gt_plein"), name="GT plein", opacity=0.45, visible=False)
    viewer.add_labels(load("manques"), name="Os manqués", opacity=0.6, visible=False,
                      colormap=DirectLabelColormap(color_dict={None: "orange", 0: "transparent"}))
    viewer.add_labels(load("pipeline"), name="Pipeline (un objet par couleur)", opacity=0.5,
                      visible=False)
    colors = {None: "transparent", 0: "transparent", 1: "#33CC59", 2: "#F2C230", 3: "#EB3833",
              4: "#8C9EBF"}
    viewer.add_labels(load("statut"), name="Statut : vert retrouvé, jaune déborde, rouge mélange",
                      opacity=0.55, colormap=DirectLabelColormap(color_dict=colors))
    viewer.dims.set_point(0, load("scanner").shape[0] // 2)
    print(json.dumps(info, indent=1, ensure_ascii=False))
    napari.run()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/vue/R1")
