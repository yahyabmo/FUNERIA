"""Reconstruct cube Z grids for inspection, never rerun SAM or alter predictions."""
import json
import numpy as np
from .backends.sam2_automatic import point_grid
from .cubes.geometry import CubeOptions, anchor_indices, initialization_count, iter_cubes
from .geometry import Crop
from .io.comparison import Comparison
from .io.json_utils import read_document


class CubePointGrid:
    def __init__(self, comparison: Comparison):
        if comparison.run is None:
            raise ValueError("La grille exige une run de cubes archivee.")
        root = comparison.run
        meta = read_document(root / "predictions/metadata.json")
        if meta.get("mode") != "experimental_cube_memory":
            raise ValueError("Cette run n'utilise pas de cubes : aucune grille ne peut lui etre attribuee.")
        self.comparison = comparison
        self.region = Crop.from_dict(meta["crop_bounds"])
        if self.region != comparison.crop or comparison.image.shape != self.region.shape:
            raise ValueError("Grille et image doivent partager la region predite complete.")
        config = read_document(root / "config_resolved.yaml")
        if Crop.from_dict(config["crop"]) != self.region:
            raise ValueError("Region configuree incompatible avec les predictions.")
        options = CubeOptions(**config["cubes"])
        if "z" not in options.axes:
            raise ValueError("Ce visualiseur de grille XY exige des decouvertes selon Z.")
        plan = read_document(root / "cube_plan.json")
        self.cubes = [Crop.from_dict(item["crop_bounds"]) for item in plan["cubes"]]
        if self.cubes != list(iter_cubes(self.region, options)) or tuple(plan["axes"]) != options.axes:
            raise ValueError("Pavage archive incompatible avec la configuration des cubes.")
        self.stride = config["discovery"].get("grid_stride", 32)
        self.threshold = config["discovery"].get("foreground_threshold", 60.)
        if not np.isfinite(self.threshold):
            raise ValueError("Seuil d'intensite fini requis pour la grille.")
        self.points = [point_grid(cube.shape[1:], self.stride) for cube in self.cubes]
        first = initialization_count(self.region, options)
        self.anchors = [
            {0} if index < first else set(anchor_indices(cube.shape[0], options.anchor_stride))
            for index, cube in enumerate(self.cubes)]
        # En Z seul, chaque ancrage memoire est aussi un plan de redecouverte.
        with (root / "predictions/observations.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                index, source = event["cube"], event["source"]
                if type(index) is not int or not 0 <= index < len(self.cubes):
                    raise ValueError("Observation associee a un cube inexistant.")
                axis, anchor = source["axis"], source["anchor_local"]
                if source["kind"] not in ("memory", "discovery"):
                    raise ValueError("Type de source inconnu dans les observations.")
                if axis not in options.axes or type(anchor) is not int or not 0 <= anchor < getattr(
                        self.cubes[index], axis)[1] - getattr(self.cubes[index], axis)[0]:
                    raise ValueError("Ancrage d'observation hors du cube.")
                if axis == "z" and (source["kind"] == "discovery" or index >= first):
                    self.anchors[index].add(anchor)
        self.note = ("Grilles reconstituees depuis les parametres et observations archives, pas un journal "
                     "des clics. Cyan = position admissible (> seuil), rouge = exclue. "
                     "Les reperes de toutes les coupes ne sont PAS tous des prompts executes. "
                     "Vert = point soumis reconstitue sur un plan de decouverte, pas un masque accepte.")
        if options.axes != ("z",):
            self.note += (" Z uniquement : les grilles X/Y ne sont pas affichees ; des plans Z ajoutes "
                          "par la memoire multi-axe peuvent ne pas etre documentes.")
        print(self.note, flush=True)
        print(f"Pas XY={self.stride}, seuil brut >{self.threshold}; plans Z reconstitues par visite : "
              f"{[sorted(cube.z[0] + a for a in anchors) for cube, anchors in zip(self.cubes, self.anchors)]}",
              flush=True)

    def sample(self, z: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        local_z = self.region.local_z(z)
        positions: dict[tuple[int, int], bool] = {}
        for cube, points, anchors in zip(self.cubes, self.points, self.anchors):
            if cube.z[0] <= z < cube.z[1]:
                for x, y in points:
                    key = (int(y) + cube.y[0], int(x) + cube.x[0])
                    positions[key] = positions.get(key, False) or z - cube.z[0] in anchors
        coordinates = np.asarray([(z, y, x) for y, x in positions], dtype=float).reshape(-1, 3)
        yy = coordinates[:, 1].astype(int) - self.region.y[0]
        xx = coordinates[:, 2].astype(int) - self.region.x[0]
        values = np.asarray(self.comparison.image[local_z, yy, xx])
        if not np.isfinite(values).all():
            raise ValueError("Intensites NaN/Inf aux points de grille.")
        admissible = values > self.threshold
        submitted = np.asarray(list(positions.values()), dtype=bool) & admissible
        return coordinates, admissible, submitted


def add_point_grid(viewer, grid: CubePointGrid) -> None:
    reference = viewer.add_points(
        ndim=3, name="Grille XY (repere, toutes coupes)", size=9, face_color="transparent",
        border_color="cyan", border_width=.15, metadata={"meaning": grid.note})
    prompts = viewer.add_points(
        ndim=3, name="Points soumis (reconstitues, plans Z)", size=5, face_color="lime",
        border_color="lime", metadata={"meaning": grid.note})

    def update_grid(_event=None):
        if reference not in viewer.layers and prompts not in viewer.layers:
            viewer.dims.events.current_step.disconnect(update_grid)
            return
        z = int(round(viewer.dims.point[0]))
        coordinates, admissible, submitted = grid.sample(z)
        if reference in viewer.layers:
            reference.data = coordinates
            if len(coordinates):
                reference.border_color = np.where(admissible[:, None], (0., 1., 1., 1.), (1., .2, .2, 1.))
        if prompts in viewer.layers:
            prompts.data = coordinates[submitted]

    viewer.dims.events.current_step.connect(update_grid)
    update_grid()
