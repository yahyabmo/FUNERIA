"""Vidéo d'un défilement en Z dans napari : GT plein à gauche, pipeline à droite.

    .venv-napari/bin/python outils/video_napari.py runs/vue/R1 resultats/videos/R1 25 8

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


def main(folder: str, out: str, rates: list[int]) -> None:
    import napari
    from qtpy.QtWidgets import QApplication
    root, out = Path(folder), Path(out)
    info = json.loads((root / "info.json").read_text())
    scanner = np.load(root / "scanner.npy")
    gt = np.load(root / "gt_plein.npy")
    pred = same_ids(np.load(root / "pipeline.npy"), gt)
    viewer = napari.Viewer(title=f"FUNERIA : {info['nom']}")
    viewer.window.resize(1600, 900)
    viewer.add_image(scanner, name="Scanner (pipeline)", colormap="gray")
    viewer.add_labels(pred, name="Pipeline retenu", opacity=0.55)
    viewer.add_image(scanner, name="Scanner (GT)", colormap="gray")
    viewer.add_labels(gt, name="GT plein", opacity=0.55)
    viewer.grid.enabled = True
    viewer.grid.stride = -2               # (scanner, GT) à gauche, (scanner, pipeline) à droite
    viewer.grid.shape = (1, 2)
    viewer.text_overlay.visible = True
    viewer.text_overlay.font_size = 13
    viewer.text_overlay.color = "white"
    viewer.reset_view()
    frames = Path(tempfile.mkdtemp(prefix="napari_frames_"))
    z0 = info["crop_zyx"][0][0]
    for z in range(scanner.shape[0]):
        viewer.dims.set_point(0, z)
        viewer.text_overlay.text = (f"{info['nom']}  |  gauche : GT plein   droite : pipeline retenu"
                                    f"  |  coupe {z0 + z}")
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
    main(sys.argv[1], sys.argv[2], [int(r) for r in sys.argv[3:]] or [25])
