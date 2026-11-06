"""Comparer une image et des prédictions TIFF/NPY ou runs FUNERIA avec Napari."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from .geometry import Crop
from .io.json_utils import read_document
from .io.comparison import Comparison, disagreement, load_comparison, recorded_overlays, run_directory
from .visualize_grid import CubePointGrid, add_point_grid


def rectangle(z, y, x):
    return np.array([[z, y[0], x[0]], [z, y[0], x[1]],
                     [z, y[1], x[1]], [z, y[1], x[0]]], dtype=float)


def add_overlays(viewer, root: Path, overlays) -> None:
    prompts, cubes = overlays
    crop = Crop.from_dict(read_document(root / "predictions/metadata.json")["crop_bounds"])
    offset = np.array([crop.z[0], crop.y[0], crop.x[0]])
    points, ids, colors, boxes, masks = [], [], [], [], []
    for prompt in prompts:
        z = prompt.z + crop.z[0]
        if prompt.points is not None:
            points.extend([[z, y + crop.y[0], x + crop.x[0]] for x, y in prompt.points])
            ids.extend([prompt.object_id] * len(prompt.points))
            colors.extend(["lime" if value else "red" for value in prompt.labels])
        if prompt.box is not None:
            x0, y0, x1, y1 = prompt.box
            boxes.append(rectangle(prompt.z, (y0, y1), (x0, x1)) + offset)
        if prompt.mask is not None:
            origin = "GT (oracle)" if prompt.origin == "simulated_from_gt" else prompt.origin
            # Regrouper les supports disjoints sans effacer les masques qui se chevauchent.
            group = next((item for item in masks if item[0:2] == (z, origin)
                          and not np.any(item[2][0][prompt.mask])), None)
            if group is None:
                group = (z, origin, np.zeros((1, *crop.shape[1:]), np.uint32))
                masks.append(group)
            group[2][0][prompt.mask] = prompt.object_id
    for z, origin, data in masks:
        viewer.add_labels(data, name=f"Supports {origin} Z={z}", opacity=0.8,
                          translate=(z, crop.y[0], crop.x[0]))
    if points:
        viewer.add_points(points, name="Prompts : positif / négatif", size=5, face_color=colors,
                          properties={"id": ids}, text={"string": "{id}", "color": "yellow"})
    if boxes:
        viewer.add_shapes(boxes, name="Boîtes de prompt", shape_type="rectangle",
                          edge_color="yellow", face_color="transparent")
    if cubes:
        layer = viewer.add_shapes(ndim=3, name="Cubes actifs (coupe Z)", shape_type="rectangle",
                                  edge_color="cyan", face_color="transparent", edge_width=1)
        def update_cubes(event=None):
            z = int(round(viewer.dims.point[0]))
            active = dict.fromkeys((cube.y, cube.x) for cube in cubes if cube.z[0] <= z < cube.z[1])
            layer.data = [rectangle(z, (y[0]-.5, y[1]-.5), (x[0]-.5, x[1]-.5)) for y, x in active]
        viewer.dims.events.current_step.connect(update_cubes)
        update_cubes()


def show(comparison: Comparison, *, z: int, differences: bool = False, overlays=None,
         grid: CubePointGrid | None = None) -> None:
    if differences and len(comparison.predictions) != 2:
        raise ValueError("--disagreement exige exactement deux prédictions.")
    if not comparison.crop.z[0] <= z < comparison.crop.z[1]:
        raise ValueError(f"Z={z} hors de la région commune {comparison.crop.z}.")
    try:
        import napari
    except ImportError as exc:
        raise RuntimeError('Installer Napari dans cet environnement : '
                           'python -m pip install "napari[pyqt6]"') from exc
    viewer = napari.Viewer(title="FUNERIA — comparaison visuelle")
    offset = (comparison.crop.z[0], comparison.crop.y[0], comparison.crop.x[0])
    viewer.add_image(comparison.image, name="Image source", colormap="gray", translate=offset)
    for index, (name, labels) in enumerate(comparison.predictions):
        viewer.add_labels(labels, name=name, opacity=0.5, visible=index == 0, translate=offset)
    if differences:
        (first_name, first), (second_name, second) = comparison.predictions
        viewer.add_labels(disagreement(first, second),
                          name=f"Désaccord : 1={first_name} seul ; 2={second_name} seul",
                          visible=False, translate=offset)
    if overlays is not None:
        if comparison.run is None:
            raise ValueError("Une run archivée est requise pour ses supports.")
        add_overlays(viewer, comparison.run, overlays)
    if comparison.run is not None:
        window = read_document(comparison.run / "preprocessing.json")
        viewer.layers[0].contrast_limits = (window["lower"], window["upper"])
    viewer.dims.axis_labels = ("Z global (voxel)", "Y global (voxel)", "X global (voxel)")
    viewer.dims.set_point(0, z)
    if grid is not None:
        add_point_grid(viewer, grid)
    napari.run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Run ou predictions/instances.npy : image retrouvée dans l'archive.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Manifeste : image, axes et région source.")
    source.add_argument("--image", type=Path, help="Image TIFF non compressé ou NPY scalaire 3D.")
    parser.add_argument("--axes", default="ZYX", help="Axes de --image, déclarés ZYX par défaut.")
    parser.add_argument("--prediction", nargs=2, action="append",
                        metavar=("NAME", "PATH"),
                        help="Nom et chemin : run V2, dossier predictions, TIFF ou NPY. Répétable.")
    parser.add_argument("--overlays", action="store_true", help="Couches activables : supports réels et cubes archivés.")
    parser.add_argument("--grid", action="store_true",
                        help="Grille XY activable par coupe et points soumis reconstitués ; implique --overlays.")
    parser.add_argument("--z", type=int, help="Coupe Z globale initiale ; milieu de la région sinon.")
    parser.add_argument("--disagreement", action="store_true",
                        help="Ajouter le désaccord binaire entre exactement deux prédictions.")
    parser.add_argument("--check-only", action="store_true",
                        help="Vérifier les entrées et la région commune sans ouvrir Napari.")
    args = parser.parse_args()
    root = run_directory(args.run) if args.run is not None else None
    if root is not None:
        if args.manifest or args.image or args.prediction or args.axes != "ZYX":
            parser.error("Le chemin de run suffit ; ne pas ajouter --manifest, --image, --prediction ou --axes.")
        path = args.run if args.run.is_file() else root / "predictions/instances.npy"
        if not path.exists():
            path = root / "predictions/union.npy"
        args.prediction = [(root.name, str(path))]
    elif not args.prediction or (args.manifest is None and args.image is None):
        parser.error("Indiquer une run, ou --manifest/--image avec --prediction.")
    if (args.overlays or args.grid) and root is None:
        parser.error("--overlays et --grid exigent un chemin de run en premier argument.")
    if args.manifest is not None and args.axes != "ZYX":
        parser.error("--axes concerne --image ; les axes du manifeste font référence.")
    if args.disagreement and len(args.prediction) != 2:
        parser.error("--disagreement exige exactement deux --prediction.")
    with ExitStack() as stack:
        comparison = load_comparison(
            stack, [(name, Path(path)) for name, path in args.prediction],
            manifest=args.manifest, image=args.image, axes=args.axes, run=root)
        overlays = recorded_overlays(root) if args.overlays or args.grid else None
        grid = CubePointGrid(comparison) if args.grid else None
        crop = comparison.crop
        z = args.z if args.z is not None else (crop.z[0] + crop.z[1]) // 2
        if not crop.z[0] <= z < crop.z[1]:
            parser.error(f"--z {z} hors de la région commune {crop.z}.")
        print(f"Région commune ZYX : {crop.z}, {crop.y}, {crop.x} ; forme {crop.shape}.")
        print(f"Coupe initiale Z={z}. Aucun recalage, redimensionnement ni calcul SAM.")
        if args.disagreement:
            print(f"Désaccord : allocation RAM supplémentaire d'environ "
                  f"{comparison.image.size / 1e6:.1f} Mo à l'ouverture.")
        if not args.check_only:
            show(comparison, z=z, differences=args.disagreement, overlays=overlays, grid=grid)


if __name__ == "__main__":
    main()
