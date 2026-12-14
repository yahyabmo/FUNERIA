"""Vidéo d'un défilement en Z dans napari : GT plein à gauche, puis une colonne par prédiction.

    .venv-napari/bin/python outils/video_napari.py runs/vue/R1 resultats/videos/R1 --fps 25 10 \
        --pred pipeline.npy suivi.npy

Ouvre une vraie fenêtre napari (il faut un écran), fait défiler les coupes une à une, capture la
fenêtre à chaque coupe, puis assemble une vidéo MP4 par fréquence d'images demandée (ffmpeg).
Couleurs : un os par couleur ; un objet du pipeline qui retrouve un os du GT plein
(IoU 3D >= 0,5) prend l'identifiant de cet os, donc la même couleur des deux côtés.
"""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np


def same_ids(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Pipeline renuméroté : ID de l'os retrouvé, sinon un ID au-delà de ceux du GT."""
    both = (pred > 0) & (gt > 0)
    key = pred[both].astype(np.int64) * 65536 + gt[both].astype(np.int64)
    pairs, inter = np.unique(key, return_counts=True)
    p_ids, g_ids = pairs // 65536, pairs % 65536
    p_size = np.bincount(pred.ravel().astype(np.int64))
    g_size = np.bincount(gt.ravel().astype(np.int64))
    iou = inter / (p_size[p_ids] + g_size[g_ids] - inter)
    lut = np.zeros(len(p_size), np.int64)
    for p, g, v in zip(p_ids, g_ids, iou):
        if v >= 0.5:
            lut[p] = g
    top = int(gt.max())
    for p in np.nonzero(p_size)[0]:
        if p and not lut[p]:
            top += 1
            lut[p] = top
    return lut[pred].astype(np.uint32)


def main(folder: str, out: str, rates: list[int], preds: list[str], gt_col=True,
         titles=None, zoom=1.0) -> None:
    import napari
    from qtpy.QtWidgets import QApplication
    root, out = Path(folder), Path(out)
    info = json.loads((root / "info.json").read_text())
    scanner = np.load(root / "scanner.npy")
    gt = np.load(root / "gt_plein.npy")
    names = titles or [Path(p).stem for p in preds]
    panels = ([("GT plein", gt)] if gt_col else []) + [
        (n, same_ids(np.load(root / p), gt)) for n, p in zip(names, preds)]
    viewer = napari.Viewer(title=f"FUNERIA : {info['nom']}")
    viewer.window.resize(800 * len(panels), 900)
    for name, lab in reversed(panels):           # la grille se remplit depuis le haut de la liste
        viewer.add_image(scanner, name=f"Scanner ({name})", colormap="gray")
        viewer.add_labels(lab, name=name, opacity=0.55)
    viewer.grid.enabled = True
    viewer.grid.stride = -2
    viewer.grid.shape = (1, len(panels))
    viewer.text_overlay.visible = True
    viewer.text_overlay.font_size = 13
    viewer.text_overlay.color = "white"
    viewer.reset_view()
    viewer.camera.zoom *= zoom
    frames = Path(tempfile.mkdtemp(prefix="napari_frames_"))
    z0 = info["crop_zyx"][0][0]
    titles = "   |   ".join(name for name, _ in panels)
    for z in range(scanner.shape[0]):
        viewer.dims.set_point(0, z)
        viewer.text_overlay.text = f"{info['nom']}  |  {titles}  |  coupe {z0 + z}"
        for _ in range(3):
            QApplication.processEvents()
        viewer.screenshot(str(frames / f"f{z:04d}.png"), canvas_only=False, flash=False)
    viewer.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    for fps in rates:
        path = out.parent / f"{out.name}_{fps}fps.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                        "-i", str(frames / "f%04d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)],
                       check=True)
        print("Vidéo :", path, f"({scanner.shape[0] / fps:.1f} s)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dossier")
    parser.add_argument("sortie")
    parser.add_argument("--fps", nargs="+", type=int, default=[10])
    parser.add_argument("--pred", nargs="+", default=["pipeline.npy"],
                        help="prédictions du dossier, une colonne chacune après le GT")
    parser.add_argument("--titres", nargs="+", help="titre de chaque colonne de prédiction")
    parser.add_argument("--zoom", type=float, default=1.0, help="agrandissement de la vue")
    parser.add_argument("--sans-gt", action="store_true",
                        help="pas de colonne GT (il sert seulement à accorder les couleurs)")
    a = parser.parse_args()
    main(a.dossier, a.sortie, a.fps, a.pred, not a.sans_gt, a.titres, a.zoom)
