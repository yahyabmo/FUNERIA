"""Accès aux labels et à la validité, sans inférer l'exhaustivité."""
from __future__ import annotations
from contextlib import ExitStack
import numpy as np
from ..io.manifest import volume_spec
from ..io.tiff import TiffVolume
from ..labels import LabelSchema


class MaskReader:
    def __init__(self, context, policy: str):
        self.context, self.policy = context, policy
        self.stack = ExitStack()
        try:
            if context.mask is None:
                raise ValueError("Aucun masque source.")
            self.reader = self.stack.enter_context(TiffVolume(context.mask))
            ann = context.annotation or {}
            self.schema = ann.get("labels", {"background": [0], "ignore": []})
            if policy == "positive" and self.schema.get("background", [0]) != [0]:
                raise ValueError("label_policy=positive exige background=[0].")
            if policy == "declared":
                self.declared = LabelSchema.from_dict(self.schema)
            validity = ann.get("validity")
            self.validity = self.stack.enter_context(TiffVolume(volume_spec(
                validity, context.episode.manifest_path.parent))) if validity else None
            shape = context.episode.image.shape_zyx
            if self.reader.shape != shape or (self.validity and self.validity.shape != shape):
                raise ValueError("Image, masque et validité doivent partager toute la grille.")
            if self.reader.dtype.kind not in "bui":
                raise ValueError("Masque discret entier requis.")
        except BaseException:
            self.stack.close()
            raise

    def plane(self, z: int):
        raw = self.reader.plane(z, self.context.crop)
        valid = np.ones(raw.shape, dtype=bool)
        if self.validity:
            arr = self.validity.plane(z, self.context.crop)
            if not np.isin(arr, [0, 1]).all():
                raise ValueError("validity doit contenir uniquement 0/1.")
            valid &= arr.astype(bool)
        ignored = self.schema.get("ignore", [])
        valid &= ~np.isin(raw, ignored)
        if self.policy == "declared":
            foreground, valid = self.declared.decode(raw, valid)
        else:
            if (raw[valid] < 0).any():
                raise ValueError("Label négatif inattendu dans la zone valide.")
            foreground = raw > 0
        return raw, valid, foreground

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()
