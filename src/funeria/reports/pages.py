"""Pages de synthèse et détails interprétables d'une expérience."""
from .data import Result, read_csv, number
from .html import GUIDE, cards, fmt, image_gallery, link, note, table, text


def context(result: Result) -> str:
    body = f'<p class="path">{text(result.root)}</p>'
    if result.backend.get("name") == "toy":
        body += note("TOY — test logiciel synthétique, pas SAM2. Ces scores ne valident pas la segmentation des urnes.", True)
    cfg = result.protocol.get("protocol", {})
    if cfg.get("oracle"):
        body += note("ORACLE — initialisations ou corrections issues des annotations. Ce n'est pas une méthode autonome.", True)
    if result.protocol:
        body += table(["Initialisation", "Propagation", "Méthode", "Corrections", "Graine"],
                      [[fmt(cfg.get(k)) for k in ("initialization", "direction", "method", "corrections", "seed")]])
    coverage = result.meta.get("propagation_coverage", {})
    counts = coverage.get("covered_frames_per_object", {})
    if any(value < result.meta["shape_zyx"][0] for value in counts.values()):
        body += note("Certaines coupes/objets ne sont pas couverts dans cette direction. Leur sortie vide n'est pas une absence réelle.", True)
    return body


def instance_section(result: Result) -> str:
    data = result.instances
    if data.get("status") != "evaluated":
        return "<section><h2>Objets et identités</h2>" + note(
            "Évaluation par instance indisponible : annotations ou identités persistantes non déclarées.") + "</section>"
    body = cards([("Objets retrouvés / annotés", f'{data["matched_objects"]} / {data["gt_object_count"]}'),
                  ("Rappel des objets", data.get("object_recall")),
                  ("Tracks faux positifs", data.get("false_positive_tracks")),
                  ("Rappel petits objets Z", data.get("small_object_recall"))])
    body += note(f"Diagnostics sur tous les voxels valides, supports inclus — pas le score primaire holdout. "
                 f"Appariement à IoU ≥ {data.get('iou_threshold')}. "
                 f"Petit objet : au plus {data.get('small_z_max_visible_slices')} coupes visibles.")
    rows = []
    primary_objects = result.metrics.get("subsets", {}).get(result.primary, {})
    for obj in data.get("objects", []):
        oid = obj["object_id"]
        scores = primary_objects.get(f"object_{oid}", {})
        rows.append([fmt(oid), fmt(obj["gt_label"]), fmt(scores.get("dice")),
                     f'{fmt(obj.get("assd"))} ({text(obj.get("assd_status"))})',
                     fmt(obj.get("identity_confusion_slices")), fmt(obj.get("identity_switches_adjacent")),
                     fmt(obj.get("predicted_slices_after_last_visible"))])
    body += table(["ID prédit", "Label GT", f"Dice {result.primary}", f'ASSD 3D ({data.get("assd_unit")}) ↓',
                   "Coupes ID confondu", "Changements d'ID", "Coupes prédites après dernière présence"], rows)
    body += "<p>ASSD : distance moyenne entre surfaces, plus faible = meilleur. Une valeur N/D n'est pas zéro. " \
            "La dernière présence est limitée au crop, pas une disparition anatomique certaine.</p>"
    missed = [row for row in data.get("gt_instances", []) if not row["detected"]]
    if missed:
        body += "<h3>Objets de référence non appariés</h3>" + table(
            ["Label GT", "Premier Z", "Dernier Z", "Coupes visibles"],
            [[fmt(r.get(k)) for k in ("gt_label", "first_visible_z", "last_visible_z", "visible_slices")] for r in missed])
    else:
        body += "<p>Aucun objet GT non apparié au seuil choisi. Cela ne garantit ni des contours corrects ni les bonnes identités.</p>"
    return "<section><h2>Objets et identités</h2>" + body + "</section>"


def detail_page(result: Result, charts, previews, command: str | None, metrics_only=False) -> str:
    if result.status != "completed":
        return "<section><h2>Run non exploitable pour une évaluation finale</h2>" + note(
            f"Statut : {result.status}. {result.error or 'Run absente, préparée ou encore en cours.'}", True) + "</section>"
    body = "<section><h2>Contexte</h2>" + context(result) + "</section>"
    scores = result.scores
    body += f"<section><h2>Qualité primaire — {text(result.primary)}</h2>"
    if result.metrics.get("status") != "evaluated":
        body += note("Pas d'annotation d'évaluation : la qualité est inconnue. Les images et la cohérence ne suffisent pas.", True)
    else:
        body += cards([(f"Dice {result.primary} ↑", scores.get("dice")), ("IoU ↑", scores.get("iou")),
                       ("Précision voxel ↑", scores.get("precision")), ("Rappel voxel ↑", scores.get("recall"))])
        body += table(["Zone", "Dice", "IoU", "Faux positifs (voxels)", "Manqués (voxels)", "Voxels évalués"],
                      [[text(scope), *[fmt(groups.get("union", {}).get(k))
                                       for k in ("dice", "iou", "fp", "fn", "evaluated_voxels")]]
                       for scope, groups in result.metrics["subsets"].items()])
        if scores.get("both_empty"):
            body += note("Référence et prédiction vides : Dice/IoU=1 par convention, sans objet segmenté à valider.", True)
        if not scores.get("evaluated_voxels"):
            body += note("Aucun voxel évaluable dans le sous-ensemble primaire : pas de verdict de qualité.", True)
        body += f'<p>Tâche évaluée : <b>{text(result.metrics.get("task"))}</b>. ' \
                'Foreground vise tous les labels foreground ; prompted vise seulement les objets désignés.</p>'
    body += "</section>"
    body += "<section><h2>Courbes par coupe</h2>" + (image_gallery(charts) or note(
        "Aucune courbe disponible : métriques par coupe ou diagnostics absents.")) + "</section>"
    body += "<section><h2>Coupes à inspecter</h2>"
    worst = result.worst(6)
    if worst:
        body += note(f"Coupes les moins bonnes dans {result.primary}, selon le Dice de l'union. "
                     "Les coupes vides des deux côtés ou sans voxels valides sont exclues de cette sélection.")
        body += table(["Z global", "Dice", "IoU", "FP", "FN"],
                      [[fmt(r["z"]), *[fmt(number(r.get(k))) for k in ("dice", "iou")],
                        fmt(r.get("fp")), fmt(r.get("fn"))] for r in worst])
    else:
        body += note("Pas de coupe primaire non vide classable. Les éventuels aperçus sont répartis dans le crop.")
    if metrics_only:
        body += note("Mode --metrics-only : TIFF et masques non ouverts, aucun aperçu ni contrôle des pixels actuels.")
    else:
        body += image_gallery(previews)
        body += "<p><b>Vert</b> : vrai positif ; <b>rouge</b> : faux positif ; <b>bleu</b> : faux négatif ; " \
                "<b>gris</b> : zone non évaluable. Les erreurs concernent l'union, pas les identités.</p>"
    if command:
        body += "<details><summary>Inspecter les identités et toutes les coupes dans Napari</summary>" \
                "<p>Depuis la racine du projet, dans un terminal disposant d'un affichage graphique :</p>" \
                f"<pre>{text(command)}</pre></details>"
    body += "</section>" + instance_section(result)
    protocol = result.protocol
    body += "<section><h2>Cohérence et coûts — diagnostics distincts de la qualité</h2>"
    body += cards([("Dice de cycle ↑ (diagnostic)", protocol.get("cycle_dice_mean")),
                   ("Cycles mesurables", protocol.get("cycle_pairs_measured")),
                   ("Demandes totales", protocol.get("annotation_requests_total")),
                   ("Temps mural (s)", result.resources.get("wall_seconds"))])
    body += note("Un mauvais masque stable peut avoir un excellent cycle. "
                 "Les demandes incluent les réponses non visibles ; elles ne mesurent pas le temps humain.")
    cycles = read_csv(result.root, "cycle_consistency.csv")
    if cycles:
        body += table(["ID", "Z départ", "Z extrémité", "Statut", "Dice aller-retour"],
                      [[fmt(r.get(k)) for k in ("object_id", "start", "end", "status")] +
                       [fmt(number(r.get("dice")))] for r in cycles[:20]])
        body += f"<p>{min(20, len(cycles))}/{len(cycles)} cycles affichés ; détails dans le CSV.</p>"
    body += "</section><section><h2>Fichiers détaillés</h2><ul>"
    for name in ("config_resolved.yaml", "metrics_3d.json", "metrics_slices.csv", "instance_metrics.json",
                 "instance_slices.csv", "annotation_requests.json", "protocol_summary.json", "resources.json"):
        path = result.root / name
        if path.is_file():
            body += f"<li>{link(name, path.as_uri())}</li>"
    return body + "</ul></section>" + GUIDE


def campaign_page(source, status, results, groups, has_chart, aggregates) -> str:
    body = f'<p class="path">{text(source)}</p>'
    body += cards([("Statut campagne", status.get("status")), ("Cas répertoriés", len(results)),
                   ("Runs terminées", sum(r.status == "completed" for r in results))])
    if status.get("status") != "completed":
        body += note("Campagne non entièrement terminée : les cas absents/en cours/échoués ne valent pas un score nul.", True)
    if any(r.backend.get("name") == "toy" for r in results):
        body += note("Cette campagne contient TOY : test du logiciel, pas validation de SAM2 sur les urnes.", True)
    body += GUIDE + "<section><h2>Ouvrir une run</h2>"
    body += note("L'ordre est celui de la campagne, pas un classement. Un même groupe indique les garde-fous "
                 "de comparaison archivés (données, poids, budget, supports) ; ce n'est pas une preuve d'équivalence. "
                 "Ne pas conclure entre groupes différents sans examiner le protocole.")
    rows = []
    for i, r in enumerate(results):
        rows.append([link(r.name, f"run_{i:03d}/index.html"), text(r.status),
                     fmt(r.backend.get("name")), text(groups.get(r.group, "N/D")), text(r.primary),
                     fmt(r.scores.get("dice")), fmt(r.scores.get("iou")), fmt(r.instances.get("object_recall")),
                     fmt(r.protocol.get("annotation_requests_total")), fmt(r.resources.get("wall_seconds"))])
    body += table(["Expérience — cliquer", "Statut", "Backend", "Groupe", "Zone primaire", "Dice ↑", "IoU ↑",
                   "Rappel objets¹ ↑", "Demandes", "Temps (s)"], rows)
    body += "<p>¹ Rappel des objets : tous les voxels valides, supports inclus ; pas uniquement le holdout.</p>"
    if has_chart:
        body += image_gallery([("campaign.png", "Dice primaire par expérience")])
    body += "</section>"
    groups_data = aggregates.get("groups", [])
    if groups_data:
        body += "<section><h2>Répétitions et graines</h2>" + note(
            "Agrégats descriptifs archivés, sans mélange entre groupes. Les graines ne sont pas des urnes indépendantes.")
        rows = []
        for g in groups_data:
            score = g["metrics"].get("primary_dice", {})
            c = g["condition"]
            rows.append([text(groups.get(g["comparison_key"], "N/D")),
                         text(" / ".join(str(c.get(k)) for k in ("initialization", "direction", "method", "corrections"))),
                         text(g["seeds"]), fmt(score.get("n")), fmt(score.get("mean")), fmt(score.get("std_population"))])
        body += table(["Groupe", "Condition", "Graines", "n", "Dice moyen", "Écart-type"], rows) + "</section>"
    return body
