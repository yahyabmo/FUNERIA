"""Empreintes et versions locales. Aucun secret ni variable d'environnement exporté."""
from __future__ import annotations
import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path


def file_identity(path: str | Path, digest: bool = True) -> dict:
    path = Path(path).resolve()
    stat = path.stat()
    result = {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
              "sha256": None}
    if digest:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4*1024*1024), b""):
                h.update(block)
        result["sha256"] = h.hexdigest()
    return result


def git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, timeout=3, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def package_digest() -> str:
    """Empreinte du code livré et des configurations de package, pas du cwd."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".yaml"):
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def software_provenance() -> dict:
    packages = {}
    for name in ("numpy", "tifffile", "Pillow", "PyYAML", "scipy", "torch", "torchvision",
                 "hydra-core", "omegaconf", "mlflow", "funeria-v2", "psutil"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    external = {}
    for name in ("sam2.sam2_video_predictor", "sam2.build_sam", "sam3.model.sam3_tracking_predictor",
                 "sam3.model_builder"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__file__", None):
            path = Path(module.__file__)
            external[name] = {**file_identity(path), "git_revision": git_revision(path.parent)}
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "external_sources": external,
            "funeria_git_revision": git_revision(Path(__file__).resolve().parent),
            "funeria_sources_sha256": package_digest()}
