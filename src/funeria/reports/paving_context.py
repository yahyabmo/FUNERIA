"""Explain the selected demonstration separately from theoretical tiling options."""
import os
from .data import optional_json
from .html import cards, link, note


def is_guided(result):
    return bool(result and result.protocol.get("protocol", {}).get("oracle"))


def introduction(result, schedule, region, output):
    body = "<section><h2>Decision pour la demonstration client</h2>"
    guided = is_guided(result)
    body += note(
        "CONTROLE GUIDE PAR ANNOTATIONS (ORACLE) : les contours fournis initialisent SAM2. "
        "Le resultat montre leur propagation, pas une detection autonome d'os. "
        "L'essai automatique a ete ecarte comme demonstration principale apres controle visuel."
        if guided else
        "Objectif : un resultat concret sur de grandes coupes, sans pavage XYZ exhaustif. "
        "Le mode rapide change le protocole : suivi Z partage, decouverte espacee et budget explicite.", True)
    supports = result.meta["support_z"] if guided else schedule.anchors
    count = len(result.meta["object_ids"]) if result else schedule.max_objects
    body += cards([("Coupes de la region", region.shape[0]), ("Champ XY", f"{region.shape[1]} x {region.shape[2]}"),
                   ("Plans de support" if guided else "Plans de decouverte", len(supports)),
                   ("IDs fournis" if guided else "Plafond d'IDs", count)])
    if result:
        target = os.path.relpath(result.root / "rapport_html/index.html", output)
        body += f'<p>{link("OUVRIR LA DEMONSTRATION INTERACTIVE", target)}</p>'
        gpu = optional_json(result.root, "gpu_profile.json")
        body += cards([("Duree reelle (s)", result.resources.get("wall_seconds")),
                       ("Activite GPU mediane (%)", gpu.get("utilization_gpu_median_percent")),
                       ("VRAM max appareil (MiB)", gpu.get("memory_used_peak_mib")),
                       ("Echantillons GPU", gpu.get("samples"))])
        if guided:
            body += cards([(f"Dice {result.primary}", result.scores.get("dice")),
                           (f"IoU {result.primary}", result.scores.get("iou"))])
    return body + note(
        "Des masques peuvent deriver ou absorber d'autres regions. Dans l'essai automatique, la paroi et "
        "le sediment peuvent aussi etre proposes. Ni un score SAM eleve ni un ID stable ne prouvent un os.", True)


def coverage_note(result, schedule, region):
    if is_guided(result):
        return note(f"Controle guide : supports sur Z={result.meta['support_z']}. "
                    "Les masques GT des autres couches ne sont pas fournis a SAM2. "
                    "Les scores sont calcules apres propagation, sur les cibles indiquees ; "
                    "ce n'est pas un rappel de tous les os de l'urne.", True)
    return note(f"Mode rapide : decouverte sur Z={list(schedule.anchors)}, soit "
                f"{100*len(schedule.anchors)/region.shape[0]:.2f}% des plans Z. Les autres coupes "
                "servent au suivi des IDs connus, pas a une recherche exhaustive de nouveaux os.", True)
