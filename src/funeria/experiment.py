"""Lanceur commun : une configuration, un run ou une campagne de variantes."""
from __future__ import annotations
import argparse
import shlex
from pathlib import Path
from .experiments.config import load_config
from .experiments.variants import expand
from .experiments.campaign import run_campaign
from .io.json_utils import read_document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", help="Nom du profil, par exemple guided_masks ou cubes_pilot.")
    parser.add_argument("--config", type=Path, help="YAML personnalisé ; remplace le choix d'un profil.")
    parser.add_argument("--list", action="store_true", help="Lister les profils disponibles sans lancer de calcul.")
    parser.add_argument("--set", action="extend", nargs="+", default=[], metavar="CLÉ=VALEUR",
                        help="Paramètres ponctuels ; exemple region.depth=80 objects.count=12.")
    parser.add_argument("--sweep", action="extend", nargs="+", default=[], metavar="CLÉ=V1,V2",
                        help="Produit cartésien ; exemple region.depth=4,12,80 objects.count=4,12.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Plan sans lecture des pixels ni modèle.")
    mode.add_argument("--prepare-only", action="store_true", help="Générer et vérifier les entrées, sans SAM.")
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument("--report", dest="report", action="store_true", default=None,
                         help="Generer le rapport HTML de la campagne apres les calculs.")
    reports.add_argument("--no-report", dest="report", action="store_false")
    parser.add_argument("--interactive", action="store_true", help="Activer le rapport et son visualiseur par ID.")
    args = parser.parse_args()
    profiles = {p.stem: p for p in sorted(Path("configs/experiments").glob("[!_]*.yaml"))}
    if args.list:
        if not profiles:
            parser.error("Aucun profil trouvé ; lancer depuis la racine du dépôt.")
        print("Profils disponibles :\n" + "\n".join(f"  {name}" for name in profiles))
        return
    if args.profile and args.config:
        parser.error("Choisir un profil OU --config, pas les deux.")
    if args.profile and args.profile not in profiles:
        parser.error(f"Profil inconnu : {args.profile}. Utiliser --list depuis la racine du dépôt.")
    cfg = load_config(profiles[args.profile] if args.profile else args.config or Path("configs/experiment.yaml"))
    sets = list(args.set)
    if args.report is not None:
        sets.append(f"report.enabled={str(args.report).lower()}")
    if args.interactive:
        if args.report is False:
            parser.error("--interactive et --no-report sont incompatibles.")
        sets.extend(["report.enabled=true", "report.interactive=true"])
    if args.plan or args.prepare_only:
        sets.append("action=" + ("plan" if args.plan else "prepare"))
    variants = expand(cfg, sets, args.sweep)
    if args.plan or args.prepare_only:
        for _, config in variants:
            config["action"] = "plan" if args.plan else "prepare"
    directory = run_campaign(variants, Path.cwd().resolve())
    print(f"\nRésultats et tableau de synthèse : {directory}", flush=True)
    if (directory / "report/index.html").is_file():
        print(f"Ouvrir : {(directory / 'report/index.html').as_uri()}", flush=True)
    else:
        print("Rapport visuel : python -m funeria.analytics "
              f"{shlex.quote(str(directory))} --report", flush=True)
    if read_document(directory / "campaign_status.json")["status"] == "completed_with_errors":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
