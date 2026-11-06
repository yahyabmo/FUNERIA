"""Interactive guided-result viewer with explicit prompt origin and native IDs."""
from contextlib import ExitStack
import numpy as np
from ..io.tiff import TiffVolume
from .cube_viewer import write_cube_viewer
from .data import optional_json
from .html import note
from .previews import preview_source


def interactive_section(result, folder):
    _, _, crop, spec, transform = preview_source(result)
    prompts = optional_json(result.root, "prompts_snapshot.json").get("objects", [])
    starts = {}
    for prompt in prompts:
        if prompt.get("action", "initialize") == "initialize":
            starts[prompt["object_id"]] = prompt["z"]
    if set(starts) != set(result.meta["object_ids"]):
        raise ValueError("Les initialisations et les IDs du visualiseur doivent correspondre.")
    first = min(starts.values())
    initial_ids = {oid for oid, z in starts.items() if z == first}
    oracle = result.protocol.get("protocol", {}).get("oracle") or any(
        prompt["origin"] == "simulated_from_gt" for prompt in prompts)
    context = ("GUIDE PAR ANNOTATIONS (ORACLE) : supports fournis depuis la reference ; "
               "ce n'est pas une detection autonome d'os. " if oracle else
               "Suivi des objets indiques par les prompts ; pas une recherche exhaustive de nouveaux os. ")
    context += (f"Supports d'initialisation : Z={sorted(set(starts.values()))}. "
                "Vert = IDs du premier support ; orange = IDs introduits aux supports suivants. "
                "Avant l'initialisation, une sortie vide ne prouve pas une absence anatomique.")
    if result.backend.get("name") == "toy":
        context = "TOY : test synthetique, pas SAM2. " + context
    with ExitStack() as stack:
        image = stack.enter_context(TiffVolume(spec))
        labels = np.load(result.root / "predictions/instances.npy", mmap_mode="r", allow_pickle=False)
        stack.callback(labels._mmap.close)
        if labels.shape != crop.shape or labels.dtype.kind not in "ui":
            raise ValueError("Instances du visualiseur hors grille native.")
        expected = {0, *result.meta["object_ids"]}
        for plane in labels:
            if not set(int(oid) for oid in np.unique(plane)) <= expected:
                raise ValueError("ID absent des metadonnees du visualiseur.")
        write_cube_viewer(folder, image, crop, transform, labels, initial_ids, context_note=context,
                          object_ids=result.meta["object_ids"])
    return ('<section><h2>Visualisation interactive des objets suivis</h2>' + note(context, True) +
            '<p><a href="viewer.html" target="_blank">Ouvrir le visualiseur en grand</a> : '
            'toutes les coupes, lecture/pause, opacite et filtre par ID.</p>'
            '<iframe src="viewer.html" title="Suivi guide des objets" '
            'style="width:100%;height:1050px;border:0"></iframe></section>')
