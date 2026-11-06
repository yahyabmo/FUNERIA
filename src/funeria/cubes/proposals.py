"""Shared overlap suppression for individual automatic mask proposals."""
import numpy as np


def merge_proposal(proposals: list[tuple[np.ndarray, float]], mask: np.ndarray,
                   score: float, overlap: float) -> None:
    for index, (previous, previous_score) in enumerate(proposals):
        intersection = int(np.count_nonzero(mask & previous))
        if intersection / min(int(mask.sum()), int(previous.sum())) >= overlap:
            if score > previous_score:
                proposals[index] = (mask.copy(), score)
            return
    proposals.append((mask.copy(), score))
