"""Lecture mappée et alignement explicite des couches à comparer dans Napari."""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import tifffile
from ..contracts import VolumeSpec
from ..geometry import Crop
from .json_utils import read_document
from .manifest import load_episode, volume_spec
from ..prompts import load_prompts


@dataclass
class Comparison:
    image: np.ndarray
    predictions: list[tuple[str, np.ndarray]]
    crop: Crop
    run: Path | None = None


def run_directory(path: Path) -> Path:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Résultat absent : {path}.")
    folder = path if path.is_dir() else path.parent
    root = folder.parent if folder.name == "predictions" else folder
    if not (root / "run_status.json").is_file() or read_document(root / "run_status.json")["status"] != "completed":
        raise ValueError(f"Run terminé requis : {root}.")
    return root


def recorded_overlays(root: Path):
    meta = read_document(root / "predictions/metadata.json")
    region = Crop.from_dict(meta["crop_bounds"])
    snapshot = root / "prompts_snapshot.json"
    if snapshot.is_file():
        provenance = read_document(root / "provenance.json")["files"]
        episode = replace(load_episode(root / "manifest_snapshot.json"),
                          prompts_path=Path(provenance["prompts"]["path"]))
        if episode.crop != region or episode.image.shape_zyx != tuple(meta["source_shape_zyx"]):
            raise ValueError("Supports et prédictions hors de la même grille.")
        prompts = load_prompts(episode, scheduled=True, document=read_document(snapshot))
    else:
        prompts = []
    plan = root / "cube_plan.json"
    cubes = [Crop.from_dict(item["crop_bounds"]) for item in read_document(plan)["cubes"]] if plan.is_file() else []
    for cube in cubes:
        if any(getattr(cube, a)[0] < getattr(region, a)[0] or getattr(cube, a)[1] > getattr(region, a)[1]
               for a in "zyx"):
            raise ValueError("Cube archivé hors de la région prédite.")
    if cubes:
        print(f"Pavage archivé : {len(cubes)} visites ; contours des cubes actifs sur la coupe Z.")
    else:
        print("Aucun pavage de cubes dans cette run. Aucune grille fictive ne sera affichée.")
    if not prompts:
        print("Pas de prompts archivés. --grid propose une reconstruction distincte des supports enregistrés.")
    else:
        print(f"{len(prompts)} supports archivés ; Z={sorted({p.z + episode.crop.z[0] for p in prompts})}.")
    return prompts, cubes


def _open_array(path: Path, stack: ExitStack) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    elif suffix in (".tif", ".tiff"):
        try:
            array = tifffile.memmap(path, mode="r", series=0)
        except ValueError as exc:
            raise ValueError(f"TIFF non mappable : {path}. Utiliser un TIFF non compressé "
                             "ou un NPY 3D ; pas de chargement intégral implicite.") from exc
    else:
        raise ValueError(f"Format non pris en charge : {path}. TIFF ou NPY requis.")
    stack.callback(array._mmap.close)
    if array.ndim != 3 or array.dtype.kind not in "buif":
        raise ValueError(f"Volume scalaire 3D requis : {path}, {array.shape}, {array.dtype}.")
    return array


def _prediction(path: Path, shape: tuple[int, ...], volume_id: str | None,
                stack: ExitStack) -> tuple[np.ndarray, Crop]:
    path = path.resolve()
    meta_path = None
    if path.is_dir():
        folder = path / "predictions" if (path / "predictions").is_dir() else path
        root = folder.parent
        status = root / "run_status.json"
        if not status.is_file() or read_document(status).get("status") != "completed":
            raise ValueError(f"Run absent ou non terminé : {root}.")
        path = folder / "union.npy"
        meta_path = folder / "metadata.json"
        if not meta_path.is_file():
            raise ValueError(f"Métadonnées de prédiction absentes : {meta_path}.")
    else:
        for name in ("metadata.json", "geometry.json"):
            candidate = path.parent / name
            if candidate.is_file():
                meta_path = candidate
                break
        if meta_path is not None:
            status = path.parent.parent / "run_status.json"
            if status.is_file() and read_document(status).get("status") != "completed":
                raise ValueError(f"Run non terminé : {status.parent}.")
    array = _open_array(path, stack)
    if array.dtype.kind not in "bui":
        raise ValueError(f"Labels entiers requis : {path}, pas {array.dtype}.")
    if meta_path is None:
        if array.shape != shape:
            raise ValueError(f"Prédiction sans métadonnées : grille source complète {shape} "
                             f"requise, reçu {array.shape}.")
        crop = Crop(*((0, n) for n in shape))
        print(f"{path.name} : pas de sidecar ; grille ZYX source supposée, "
              "alignement physique à confirmer.")
    else:
        meta = read_document(meta_path)
        if meta.get("complete") is not True or meta.get("resampling") != "none":
            raise ValueError(f"Prédiction incomplète ou rééchantillonnée : {meta_path}.")
        if meta.get("axes") != "ZYX" or tuple(meta["source_shape_zyx"]) != shape:
            raise ValueError(f"Grille source incompatible : {meta_path}.")
        if volume_id is not None and meta.get("volume_id") != volume_id:
            raise ValueError(f"Identité du volume incompatible : {meta_path}.")
        crop = Crop.from_dict(meta["crop_bounds"])
        crop.validate_in(shape)
        if array.shape != crop.shape or tuple(meta["shape_zyx"]) != crop.shape:
            raise ValueError(f"Prédictions et bornes du crop incompatibles : {path}.")
    print(f"{path.name} : bornes ZYX {crop.z}, {crop.y}, {crop.x}")
    return array, crop


def load_comparison(stack: ExitStack, predictions: list[tuple[str, Path]], *,
                    manifest: Path | None = None, image: Path | None = None,
                    axes: str = "ZYX", run: Path | None = None) -> Comparison:
    if not predictions:
        raise ValueError("Au moins une prédiction est requise.")
    names = [name for name, _ in predictions]
    if any(not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("Les noms de prédictions doivent être non vides et distincts.")
    if sum(value is not None for value in (manifest, image, run)) != 1:
        raise ValueError("Fournir soit une run, soit un manifeste, soit une image source.")
    volume_id = None
    if run is not None:
        run = run_directory(run)
        snapshot = read_document(run / "manifest_snapshot.json")
        provenance = read_document(run / "provenance.json")["files"]
        spec = volume_spec(snapshot["image"], Path(provenance["manifest"]["path"]).parent)
        source_crop = Crop.from_dict(snapshot["crop"])
        volume_id = snapshot["volume_id"]
        recorded = provenance["image"]
        stat = spec.path.stat()
        if stat.st_size != recorded["size_bytes"] or stat.st_mtime_ns != recorded["mtime_ns"]:
            raise ValueError("L'image a changé depuis cette run.")
        if spec.series != 0:
            raise ValueError("La visualisation prend en charge la série TIFF 0 uniquement.")
        source = _open_array(spec.path, stack)
    elif manifest is not None:
        episode = load_episode(manifest)
        spec, source_crop, volume_id = episode.image, episode.crop, episode.volume_id
        if spec.series != 0:
            raise ValueError("La visualisation prend en charge la série TIFF 0 uniquement.")
        source = _open_array(spec.path, stack)
    else:
        if image is None:
            raise ValueError("Image source requise.")
        source = _open_array(image, stack)
        if len(axes) != 3 or set(axes) != set("ZYX"):
            raise ValueError("Déclarer les axes de l'image par une permutation de ZYX.")
        shape = tuple(source.shape[axes.index(a)] for a in "ZYX")
        spec = VolumeSpec(image, axes, shape)
        source_crop = Crop(*((0, n) for n in shape))
    if len(spec.axes) != 3 or set(spec.axes) != set("ZYX"):
        raise ValueError("Axes source : permutation de ZYX requise.")
    source = source.transpose(tuple(spec.axes.index(a) for a in "ZYX"))
    if source.shape != tuple(spec.shape_zyx):
        raise ValueError("Dimensions de l'image incompatibles avec le manifeste.")
    source_crop.validate_in(source.shape)
    layers = [(name, *_prediction(path, source.shape, volume_id, stack))
              for name, path in predictions]
    crops = [source_crop, *(crop for _, _, crop in layers)]
    bounds = [(max(getattr(c, a)[0] for c in crops), min(getattr(c, a)[1] for c in crops))
              for a in "zyx"]
    if any(start >= stop for start, stop in bounds):
        raise ValueError("Les régions à comparer n'ont aucune intersection.")
    common = Crop(*bounds)
    aligned = []
    for name, array, crop in layers:
        slices = tuple(slice(getattr(common, a)[0] - getattr(crop, a)[0],
                             getattr(common, a)[1] - getattr(crop, a)[0]) for a in "zyx")
        data = array[slices]
        if data.dtype.kind == "i" and any((plane < 0).any() for plane in data):
            raise ValueError(f"Labels négatifs non pris en charge : {name}.")
        aligned.append((name, data))
    return Comparison(source[common.slices], aligned, common, run)


def disagreement(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """1 = première seule, 2 = seconde seule. Aucune référence de qualité."""
    if first.shape != second.shape:
        raise ValueError("La carte de désaccord exige deux volumes de même forme.")
    result = np.zeros(first.shape, dtype=np.uint8)
    for z in range(len(first)):
        a, b = first[z] > 0, second[z] > 0
        result[z][a & ~b] = 1
        result[z][b & ~a] = 2
    return result
