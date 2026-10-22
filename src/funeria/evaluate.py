"""Recalcule les métriques sans charger SAM."""
import argparse
from pathlib import Path
from .evaluation import evaluate_saved
from .io.manifest import load_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    result = evaluate_saved(load_episode(args.manifest), Path(args.predictions), out)
    print(result["status"], out)


if __name__ == "__main__":
    main()
