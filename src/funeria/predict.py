"""Point d'entrée YAML simple, aussi utilisable lorsque Hydra n'est pas installé."""
import argparse
from .io.json_utils import read_document
from .runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        help="Périphérique SAM ; remplace backend.device du YAML.")
    args = parser.parse_args()
    cfg = read_document(args.config)
    if args.device:
        if cfg["backend"]["name"] == "toy":
            parser.error("--device concerne SAM2/SAM3 ; le backend toy fonctionne sur CPU.")
        cfg["backend"] = {**cfg["backend"], "device": args.device}
    if args.manifest:
        cfg["manifest"] = args.manifest
    if args.output:
        cfg["output_dir"] = args.output
    print(f"Résultats : {run(cfg)}")


if __name__ == "__main__":
    main()
