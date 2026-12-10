"""Fusion avec interdictions (cannot-link)."""
import numpy as np
from funeria.proposer.contact import cannot_links
from funeria.proposer.merge import merge_groups

LIMITS = {1: (0, 4), 2: (0, 4), 3: (0, 4)}


def test_without_cannot_link_fusion_is_transitive():
    stats = {(1, 2): (90, 100, 100), (2, 3): (90, 100, 100)}
    group = merge_groups(LIMITS, stats, iou=0.5)
    assert len(set(group.values())) == 1


def test_cannot_link_blocks_the_weakest_chain_link():
    # 1-2 très sûr, 2-3 moins sûr ; 1 et 3 interdits ensemble : 3 reste seul.
    stats = {(1, 2): (95, 100, 100), (2, 3): (70, 100, 100)}
    report = {}
    group = merge_groups(LIMITS, stats, iou=0.5, cannot={(1, 3)}, report=report)
    assert group[1] == group[2] != group[3]
    assert report == {"unions": 1, "refused": 1}


def test_cannot_links_respect_gap_and_contacts():
    labels = np.zeros((20, 40), np.uint32)
    labels[5:10, 0:5] = 1
    labels[5:10, 5:10] = 2      # touche 1, relié par le contact
    labels[5:10, 30:35] = 3     # loin de 1 et 2
    links = [(1, 2, 0.9)]
    assert cannot_links([labels], links, 0) == {(1, 3), (2, 3)}
    assert cannot_links([labels], links, 22) == {(1, 3)}   # 2-3 : écart 21 px
    assert cannot_links([labels], [], 0) == {(1, 2), (1, 3), (2, 3)}
