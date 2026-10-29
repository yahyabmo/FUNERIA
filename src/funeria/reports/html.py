"""HTML autonome : tous les contenus provenant des résultats sont échappés."""
from html import escape
from pathlib import Path


def text(value) -> str:
    return escape(str(value), quote=True)


def fmt(value, digits=3) -> str:
    if value is None or value == "":
        return "N/D"
    if type(value) is float:
        return f"{value:.{digits}f}"
    return text(value)


def link(label, target) -> str:
    return f'<a href="{text(target)}">{text(label)}</a>'


def table(headers, rows) -> str:
    head = "".join(f"<th>{text(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def note(message, warning=False):
    return f'<p class="note{" warning" if warning else ""}">{text(message)}</p>'


def cards(values):
    return '<div class="cards">' + "".join(
        f'<div class="card"><span>{text(label)}</span><strong>{fmt(value)}</strong></div>'
        for label, value in values) + "</div>"


def image_gallery(images):
    return "".join(f'<figure><a href="{text(path)}"><img loading="lazy" src="{text(path)}" '
                   f'alt="{text(label)}"></a><figcaption>{text(label)} — cliquer pour agrandir</figcaption></figure>'
                   for path, label in images)


def write_page(path: Path, title: str, body: str):
    css = """
    :root{color-scheme:light;--ink:#172d42;--muted:#52667a;--line:#dbe3eb}
    *{box-sizing:border-box}body{margin:0;background:#eef2f6;color:var(--ink);
      font:16px/1.55 system-ui,sans-serif}header{background:#162f46;color:white;padding:28px max(24px,5vw)}
    header p{margin:0;color:#a6d9e6;font-size:13px;text-transform:uppercase;letter-spacing:2px}
    h1{font-size:clamp(24px,3vw,36px);margin:6px 0;overflow-wrap:anywhere}h2{margin-top:0;font-size:23px}
    main{max-width:1260px;margin:24px auto;padding:0 20px}section{background:white;border:1px solid var(--line);
      border-radius:12px;padding:24px;margin:20px 0}a{color:#075f93;text-underline-offset:3px}
    .note{padding:14px 18px;background:#e9f4f8;border-left:4px solid #1489a1}
    .warning{background:#fff1d9;border-color:#d09322}.cards{display:grid;
      grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
    .card{border:1px solid var(--line);border-radius:9px;padding:16px}.card span{display:block;
      color:var(--muted);font-size:13px}.card strong{font-size:27px;display:block}
    .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
    th,td{text-align:left;padding:11px;border-bottom:1px solid var(--line);vertical-align:top}
    th{background:#f0f5f8;white-space:nowrap}tbody tr:hover{background:#f8fbfd}
    code,pre{background:#f0f4f7;border-radius:6px}pre{padding:15px;overflow:auto;font-size:13px}
    figure{margin:20px 0}img{display:block;max-width:100%;height:auto}figcaption{font-size:13px;color:var(--muted)}
    details{margin:18px 0}summary{cursor:pointer;font-weight:600}footer{padding:24px;color:var(--muted);
      font-size:13px}li{margin:6px 0}.path{overflow-wrap:anywhere;font-size:13px;color:var(--muted)}
    @media print{body{background:white}section{break-inside:avoid}header{color:black;background:white}}
    """
    document = ('<!doctype html><html lang="fr"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{text(title)} — FUNERIA</title><style>{css}</style></head><body>'
                f'<header><p>FUNERIA · rapport expérimental</p><h1>{text(title)}</h1></header>'
                f'<main>{body}</main><footer>Rapport local, sans réseau ni nouveau calcul SAM. '
                'N/D = non disponible ou non défini ; jamais remplacé par zéro.</footer></body></html>')
    path.write_text(document, encoding="utf-8")


GUIDE = """
<section><h2>Comment lire la qualité ?</h2><ol>
<li><b>Vérifier le contexte.</b> Une run terminée signifie que le logiciel a fini, pas que la segmentation est bonne.
Le backend toy n'est pas SAM. Un protocole oracle reçoit des indications issues des annotations.</li>
<li><b>Lire Dice et IoU sur le sous-ensemble primaire.</b> Plus proches de 1 = meilleur accord avec la référence.
Le holdout contient des coupes sans prompts. Query exclut les supports ; deux calendriers peuvent donc
avoir des query différentes. All et support ne remplacent pas un holdout commun.</li>
<li><b>Distinguer les erreurs.</b> Rappel voxel bas = régions manquées (FN) ; précision basse =
régions prédites en trop (FP). Le rappel des objets est différent du rappel voxel.</li>
<li><b>Inspecter les coupes et les identités.</b> Une union correcte peut cacher des fusions d'objets,
des échanges d'ID ou des prédictions qui persistent après la dernière présence annotée.</li>
<li><b>Comparer à coût et données contrôlés.</b> Mêmes volume, crop, prétraitement, poids, supports initiaux,
holdout et budget pour comparer les politiques de correction. Les temps toy ne prédisent pas ceux de SAM.</li>
</ol><p>Aucun seuil universel ne permet de déclarer une run « bonne ». La tolérance aux erreurs dépend de
l'usage et de la qualité des annotations. Ne pas régler le protocole sur les coupes holdout après les avoir inspectées.</p></section>
"""
