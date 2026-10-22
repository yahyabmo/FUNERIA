"""Un choix explicite. Un échec SAM n'est jamais remplacé silencieusement par toy."""
from ..contracts import Backend


def build_backend(config: dict) -> Backend:
    args = config.copy()
    name = args.pop("name")
    args.pop("config_package", None)  # Utilisé seulement par le chemin de recherche Hydra.
    if name == "toy":
        from .toy import ToyBackend
        return ToyBackend(**args)
    if name == "sam2":
        from .sam2_backend import Sam2Backend
        return Sam2Backend(**args)
    if name == "sam3_pvs":
        from .sam3_backend import Sam3Backend
        return Sam3Backend(**args)
    raise ValueError(f"Backend inconnu : {name}")
