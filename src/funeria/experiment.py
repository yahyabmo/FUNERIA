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
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--set", action="extend", nargs="+", default=[], metavar="CLÉ=VALEUR",
                        help="Paramètres ponctuels ; exemple region.depth=80 objects.count=12.")
    parser.add_argument("--sweep", action="extend", nargs="+", default=[], metavar="CLÉ=V1,V2",
                        help="Produit cartésien ; exemple region.depth=4,12,80 objects.count=4,12.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Plan sans lecture des pixels ni modèle.")
    mode.add_argument("--prepare-only", action="store_true", help="Générer et vérifier les entrées, sans SAM.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    sets = list(args.set)
    if args.plan or args.prepare_only:
        sets.append("action=" + ("plan" if args.plan else "prepare"))
    variants = expand(cfg, sets, args.sweep)
    if args.plan or args.prepare_only:
        for _, config in variants:
            config["action"] = "plan" if args.plan else "prepare"
    directory = run_campaign(variants, Path.cwd().resolve())
    print(f"\nRésultats et tableau de synthèse : {directory}", flush=True)
    print("Rapport visuel : python -m funeria.analytics "
          f"{shlex.quote(str(directory))} --report", flush=True)
    if read_document(directory / "campaign_status.json")["status"] == "completed_with_errors":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
