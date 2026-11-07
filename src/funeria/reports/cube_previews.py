"""Native cube-instance previews, without reading annotations or running a model."""
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from ..io.tiff import TiffVolume
from ..io.json_utils import read_document
from .data import Result
from .cube_viewer import write_cube_viewer
from .plots import figure, save
from .previews import preview_source


def cube_previews(result: Result, folder: Path, indices: list[int],
                  initial_ids: set[int]) -> list[tuple[str, str]]:
    _, _, crop, spec, transform = preview_source(result)
    generated = []
    with ExitStack() as stack:
        image = stack.enter_context(TiffVolume(spec))
        arrays = {}
        for name in ("instances", "coverage"):
            array = np.load(result.root / "predictions" / f"{name}.npy",
                            mmap_mode="r", allow_pickle=False)
            stack.callback(array._mmap.close)
            if array.shape != crop.shape or array.dtype.kind not in "ui":
                raise ValueError(f"Cube preview: invalid {name} shape or dtype.")
            arrays[name] = array
        if not np.all(arrays["coverage"] == 1):
            raise ValueError("Cube preview: exploration coverage is incomplete.")
        expected = [0, *result.meta["object_ids"]]
        areas = {oid: [] for oid in result.meta["object_ids"]}
        for plane in arrays["instances"]:
            values, counts = np.unique(plane, return_counts=True)
            if not set(int(value) for value in values) <= set(expected):
                raise ValueError("Cube preview: instance ID absent from the registry.")
            counts_by_id = dict(zip(values, counts))
            for oid in areas:
                areas[oid].append(int(counts_by_id.get(oid, 0)))
        fig = figure(10, 4)
        ax = fig.subplots()
        for oid in list(areas)[:12]:
            ax.plot(range(*crop.z), areas[oid], label=f"ID {oid}")
        ax.set(xlabel="Z global", ylabel="Aire predite (pixels)",
               title=f"Presence des predictions ({min(12, len(areas))}/{len(areas)} IDs affiches)")
        if areas:
            ax.legend()
        save(fig, folder / "cube_presence.png")
        generated.append(("cube_presence.png", "Aires predites sur toutes les coupes, pas une mesure de justesse"))
        for z in indices:
            labels = arrays["instances"][crop.local_z(z)]
            if not np.isin(labels, expected).all():
                raise ValueError("Cube preview: instance ID absent from the registry.")
            background = transform.rgb(image.plane(z, crop))
            fig = figure(12, 4)
            axes = fig.subplots(1, 3)
            for ax in axes:
                ax.imshow(background, interpolation="nearest")
                ax.set_axis_off()
            axes[0].set_title(f"Image - Z={z}")
            overlay = np.zeros((*labels.shape, 4))
            overlay[labels > 0] = (1., .65, 0., .65)
            axes[1].imshow(overlay, interpolation="nearest")
            axes[1].set_title("Union predite")
            axes[2].imshow(np.ma.masked_where(labels == 0, labels % 20), cmap="tab20",
                           vmin=0, vmax=19, alpha=.7, interpolation="nearest")
            axes[2].set_title("IDs provisoires (couleurs)")
            visible = [int(value) for value in np.unique(labels) if value]
            phase = "Premiere coupe exploree" if z == crop.z[0] else "Coupes suivantes"
            fig.suptitle(f"{phase} - Z={z} - IDs visibles : {visible}")
            filename = f"slice_z{z}.png"
            save(fig, folder / filename)
            generated.append((filename, f"{phase}, Z={z}, IDs {visible}"))
        prompts_path = result.root / "cube_prompts.json"
        prompt_events = read_document(prompts_path)["events"] if prompts_path.exists() else []
        context_note = ("ORACLE : initialisation par masque GT, pas une detection autonome. "
                        "Les croix de masque sont des reperes, pas des points fournis a SAM2."
                        if result.meta.get("oracle_initialization") else None)
        write_cube_viewer(folder, image, crop, transform, arrays["instances"], initial_ids,
                          object_ids=result.meta["object_ids"], prompt_events=prompt_events,
                          context_note=context_note)
    return generated
