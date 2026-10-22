"""Entrée Hydra facultative, réutilisant EXACTEMENT le même service de préparation."""
from pathlib import Path
try:
    import hydra
    from hydra.core.hydra_config import HydraConfig
    from hydra.utils import get_original_cwd
    from omegaconf import DictConfig, OmegaConf
except ImportError as exc:
    raise ImportError('Installer hydra-core==1.3.2 et omegaconf==2.3.0 dans le même environnement.') from exc
from .experiments.config import normalize
from .experiments.campaign import run_campaign
from .io.json_utils import read_document


@hydra.main(version_base="1.3", config_path=str((Path.cwd() / "configs").resolve()), config_name="experiment")
def main(cfg: DictConfig):
    values = normalize(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    if values["sweep"] or values["cases"]:
        raise ValueError("Avec Hydra, utiliser -m pour les variantes et laisser sweep:{} et cases:[].")
    directory = Path(HydraConfig.get().runtime.output_dir)
    run_campaign([("run", values)], Path(get_original_cwd()), directory)
    if read_document(directory / "campaign_status.json")["status"] == "completed_with_errors":
        raise RuntimeError("Expérience en échec ; voir summary.json.")


if __name__ == "__main__":
    main()
