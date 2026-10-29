"""Double déterministe pour les tests de sessions, sans prétention SAM."""
from dataclasses import replace


class ToySession:
    def __init__(self, backend, frames):
        self.backend, self.frames, self.prompts = backend, frames, {}

    def __enter__(self):
        return self

    def add(self, prompt):
        if (prompt.object_id in self.prompts) != (prompt.action == "correct"):
            raise ValueError("Événement incompatible avec l'état toy.")
        self.prompts[prompt.object_id] = prompt

    def segment(self, start, end, *, reverse=False):
        stream = self.backend.propagate(self.frames, list(self.prompts.values()), start, reverse)
        try:
            for frame in stream:
                for i, oid in enumerate(frame.object_ids):
                    mask = frame.logits[i] > 0
                    if mask.any():
                        self.prompts[oid] = replace(self.prompts[oid], z=frame.index,
                                                   mask=mask, box=None, points=None, labels=None)
                yield frame
                if frame.index == end:
                    break
        finally:
            stream.close()

    def __exit__(self, *exc):
        self.prompts.clear()
