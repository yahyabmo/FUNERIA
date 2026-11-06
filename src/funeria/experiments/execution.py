"""Un processus d'inférence neuf par run ; même Python, sans collision Hydra/SAM."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
from ..io.json_utils import read_document


def run_inference(directory: Path, cwd: Path) -> None:
    from .preparation import MODULES
    workflow = read_document(directory / "plan.json").get("workflow", "guided")
    module = MODULES[workflow]
    filename = "predict.yaml" if workflow == "guided" else "config.yaml"
    package = __package__.rsplit(".", 1)[0]
    command = [sys.executable, "-u", "-m", f"{package}.{module}",
               "--config", str((directory / "inputs" / filename).resolve())]
    print("  Lancement du moteur d'inférence...", flush=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    with (directory / "inference.log").open("x", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    if code:
        raise RuntimeError(f"Le moteur a terminé avec le code {code}. Voir {directory / 'inference.log'}")
