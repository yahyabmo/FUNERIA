"""Interface napari : cliquer des points / tracer des boîtes, segmenter et propager avec SAM2.1.

Lancement : funeria-sam2-napari --region R2 --resolution 640   (ou --resolution full)
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import numpy as np
from .engine import ObjectPrompt, dice_report, load_backend, matched_label, segment
from .volumes import REGIONS, ROOT, load_region, parse_crop

HELP = ("1. Choisir le n° d'objet. 2. Sur la coupe affichée : points positifs (vert), "
        "négatifs (rouge) et/ou une boîte (calque Boîtes, outil rectangle). "
        "3. « Segmenter la coupe » ou « Propager ». Un même n° d'objet = un seul os.")


class PromptTool:
    def __init__(self, viewer, region, backend):
        from magicgui import widgets
        self.viewer, self.region, self.backend = viewer, region, backend
        self.worker, self.matches, self.slices = None, {}, defaultdict(set)
        self.done_z: set[int] = set()
        z0, y0, x0 = region.offset
        kw = dict(translate=region.offset)
        viewer.add_image(region.image, name="Scanner", colormap="gray",
                         contrast_limits=(region.window.lower, region.window.upper), **kw)
        if region.labels is not None:
            viewer.add_labels(region.labels, name="GT", opacity=0.3, **kw)
        dtype = np.uint16
        self.pred = viewer.add_labels(np.zeros(region.image.shape, dtype), name="Prédiction SAM2",
                                      opacity=0.6, **kw)
        text = {"string": "{objet}", "color": "yellow", "size": 10}
        feats = dict(features={"objet": np.zeros(0, int)}, feature_defaults={"objet": 1})
        self.pos = viewer.add_points(ndim=3, name="Points positifs", face_color="lime",
                                     size=max(4, region.image.shape[1] // 80), text=text, **feats, **kw)
        self.neg = viewer.add_points(ndim=3, name="Points négatifs", face_color="red",
                                     size=max(4, region.image.shape[1] // 80), text=text, **feats, **kw)
        self.boxes = viewer.add_shapes(ndim=3, name="Boîtes", edge_color="yellow",
                                       face_color="transparent", edge_width=2, text=text,
                                       **feats, **kw)
        self.obj = widgets.SpinBox(label="N° d'objet", value=1, min=1, max=999)
        self.before = widgets.SpinBox(label="Coupes vers Z−", value=10, min=0, max=5000)
        self.after = widgets.SpinBox(label="Coupes vers Z+", value=10, min=0, max=5000)
        self.run_one = widgets.PushButton(text="Segmenter la coupe")
        self.run_all = widgets.PushButton(text="Propager Z− / Z+")
        self.clear_pred = widgets.PushButton(text="Effacer les prédictions")
        self.clear_prompts = widgets.PushButton(text="Effacer les prompts de la coupe")
        self.status = widgets.Label(value="Prêt.")
        self.obj.changed.connect(self._set_object)
        self.run_one.changed.connect(lambda: self.run(0, 0))
        self.run_all.changed.connect(lambda: self.run(self.before.value, self.after.value))
        self.clear_pred.changed.connect(self._clear_predictions)
        self.clear_prompts.changed.connect(self._clear_prompts)
        info = widgets.Label(value=(f"Résolution {region.resolution} — crop "
                                    f"Z{region.crop.z} Y{region.crop.y} X{region.crop.x}"))
        help_label = widgets.Label(value=HELP)
        container = widgets.Container(widgets=[
            info, help_label, self.obj, self.run_one, self.before, self.after,
            self.run_all, self.clear_prompts, self.clear_pred, self.status])
        for label in (info, help_label, self.status):
            label.native.setWordWrap(True)
        container.native.setMaximumWidth(380)
        viewer.window.add_dock_widget(container, name="SAM2 manuel", area="right")
        viewer.dims.set_point(0, z0 + region.image.shape[0] // 2)
        viewer.layers.selection.active = self.pos
        self.pos.mode = "add"

    def _set_object(self, value):
        for layer in (self.pos, self.neg, self.boxes):
            layer.feature_defaults = {"objet": int(value)}

    def current_z(self) -> int:
        z = int(round(self.viewer.dims.point[0])) - self.region.offset[0]
        return min(max(z, 0), self.region.image.shape[0] - 1)

    def collect(self, z: int) -> dict[int, ObjectPrompt]:
        objects: dict[int, ObjectPrompt] = defaultdict(ObjectPrompt)
        for layer, attr in ((self.pos, "positive"), (self.neg, "negative")):
            for point, obj in zip(layer.data, layer.features["objet"]):
                if int(round(point[0])) == z:
                    getattr(objects[int(obj)], attr).append((float(point[1]), float(point[2])))
        for shape, obj in zip(self.boxes.data, self.boxes.features["objet"]):
            if int(round(shape[0, 0])) == z and np.allclose(shape[:, 0], shape[0, 0]):
                ys, xs = shape[:, 1], shape[:, 2]
                objects[int(obj)].box = (ys.min(), xs.min(), ys.max(), xs.max())
        return dict(objects)

    def run(self, before: int, after: int):
        from napari.qt.threading import create_worker
        if self.worker is not None:
            self.status.value = "Calcul déjà en cours."
            return
        z = self.current_z()
        objects = self.collect(z)
        empty = [i for i, o in objects.items() if not o.positive and o.box is None]
        if not objects or empty:
            self.status.value = (f"Coupe Z={z + self.region.offset[0]} : il faut au moins un point "
                                 "positif ou une boîte par objet.")
            return
        data = self.pred.data
        for obj in objects:
            for zz in self.slices.pop(obj, ()):
                plane = data[zz]
                plane[plane == obj] = 0
            if self.region.labels is not None:
                self.matches[obj] = matched_label(self.region.labels, z, objects[obj])
        self.pred.refresh()
        self.done_z = set()
        self.status.value = f"SAM2 en cours sur {len(objects)} objet(s)…"
        self.worker = create_worker(segment, self.backend, self.region.frames, objects, z,
                                    before, after, _start_thread=False)
        self.worker.yielded.connect(self._show)
        self.worker.finished.connect(self._finished)
        self.worker.errored.connect(lambda exc: setattr(self.status, "value", f"Erreur : {exc}"))
        self.worker.start()

    def _show(self, item):
        z, ids, masks = item
        plane = self.pred.data[z]
        for obj, mask in zip(ids, masks):
            plane[plane == obj] = 0
            plane[mask & (plane == 0)] = obj
            self.slices[obj].add(z)
        self.done_z.add(z)
        self.pred.refresh()

    def _finished(self):
        self.worker = None
        if self.region.labels is None:
            self.status.value = f"Terminé : {len(self.done_z)} coupe(s)."
            return
        current = {o: g for o, g in self.matches.items() if self.slices.get(o)}
        self.status.value = dice_report(self.pred.data, self.region.labels, current,
                                        sorted(self.done_z), self.region.offset[0])

    def _clear_predictions(self):
        self.pred.data[:] = 0
        self.slices.clear()
        self.matches.clear()
        self.pred.refresh()
        self.status.value = "Prédictions effacées."

    def _clear_prompts(self):
        z = self.current_z()
        for layer in (self.pos, self.neg):
            if len(layer.data):
                layer.selected_data = set(np.flatnonzero(np.round(layer.data[:, 0]) == z).tolist())
                layer.remove_selected()
        drop = {i for i, s in enumerate(self.boxes.data) if int(round(s[0, 0])) == z}
        self.boxes.selected_data = drop
        self.boxes.remove_selected()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", default="R2", help="R1, R2, R3 (coordonnées 640)")
    parser.add_argument("--crop", help="z0:z1,y0:y1,x0:x1 en coordonnées 640 (remplace --region)")
    parser.add_argument("--resolution", choices=("640", "full"), default="640")
    parser.add_argument("--no-gt", action="store_true", help="ne pas charger le GT")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"))
    parser.add_argument("--model-config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    crop640 = parse_crop(args.crop) if args.crop else REGIONS[args.region.upper()]
    import napari
    print("Chargement de la région et de SAM2…", flush=True)
    region = load_region(args.resolution, crop640, with_labels=not args.no_gt)
    backend = load_backend(args.checkpoint, args.model_config, args.device)
    try:
        viewer = napari.Viewer(title=f"FUNERIA — SAM2 manuel ({args.resolution})")
        viewer.window._sam2_tool = PromptTool(viewer, region, backend)
        napari.run()
    finally:
        backend.close()
        region.close()


if __name__ == "__main__":
    main()
