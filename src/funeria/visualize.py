"""Comparer une image et des prédictions TIFF/NPY ou runs FUNERIA avec Napari."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from pathlib import Path
from .io.comparison import Comparison, disagreement, load_comparison


def show(comparison: Comparison, *, z: int, differences: bool = False) -> None:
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
    viewer.dims.axis_labels = ("Z global (voxel)", "Y global (voxel)", "X global (voxel)")
    viewer.dims.set_point(0, z)
    napari.run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="Manifeste : image, axes et région source.")
    source.add_argument("--image", type=Path, help="Image TIFF non compressé ou NPY scalaire 3D.")
    parser.add_argument("--axes", default="ZYX", help="Axes de --image, déclarés ZYX par défaut.")
    parser.add_argument("--prediction", nargs=2, action="append", required=True,
                        metavar=("NAME", "PATH"),
                        help="Nom et chemin : run V2, dossier predictions, TIFF ou NPY. Répétable.")
    parser.add_argument("--z", type=int, help="Coupe Z globale initiale ; milieu de la région sinon.")
    parser.add_argument("--disagreement", action="store_true",
                        help="Ajouter le désaccord binaire entre exactement deux prédictions.")
    parser.add_argument("--check-only", action="store_true",
                        help="Vérifier les entrées et la région commune sans ouvrir Napari.")
    args = parser.parse_args()
    if args.manifest is not None and args.axes != "ZYX":
        parser.error("--axes concerne --image ; les axes du manifeste font référence.")
    if args.disagreement and len(args.prediction) != 2:
        parser.error("--disagreement exige exactement deux --prediction.")
    with ExitStack() as stack:
        comparison = load_comparison(
            stack, [(name, Path(path)) for name, path in args.prediction],
            manifest=args.manifest, image=args.image, axes=args.axes)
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
            show(comparison, z=z, differences=args.disagreement)


if __name__ == "__main__":
    main()
