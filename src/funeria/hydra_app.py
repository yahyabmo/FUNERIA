"""Hydra compose les mêmes arguments que predict.py ; le runner reste indépendant."""
try:
    import hydra
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import DictConfig, OmegaConf
except ImportError as exc:
    raise ImportError('Installer : python -m pip install -e ".[workflow]"') from exc
from .runner import run


@hydra.main(version_base="1.3", config_path="conf", config_name="predict")
def main(cfg: DictConfig):
    values = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if values.get("output_dir") is None:
        values["output_dir"] = HydraConfig.get().runtime.output_dir
    print(f"Résultats : {run(values)}")


if __name__ == "__main__":
    main()
