"""Load inference YAML and merge local paths.yaml."""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REQUIRED_PATH_KEYS = (
    "checkpoint_path",
    "vae_ckpt_path",
    "clip_hf_hub_path",
    "dinov3_repo",
    "dinov3_weights",
)


def paths_yaml_for(config_path: Path, paths_file: Path | str | None = None) -> Path:
    if paths_file is not None:
        return Path(paths_file).expanduser().resolve()
    env_override = os.environ.get("GROUNDCONTROL_PATHS_YAML")
    if env_override:
        return Path(env_override).expanduser().resolve()
    return Path(config_path).resolve().parent / "paths.yaml"


def load_inference_config(
    config_path: Path | str,
    paths_file: Path | str | None = None,
) -> DictConfig:
    """Load an inference config and merge local ``paths.yaml``."""
    config_path = Path(config_path)
    cfg = OmegaConf.load(config_path)

    resolved_paths_file = paths_yaml_for(config_path, paths_file=paths_file)
    if not resolved_paths_file.exists():
        raise FileNotFoundError(
            f"Missing paths file: {resolved_paths_file}\n"
            "Run `python scripts/download_checkpoints.py --dinov3-url <url>` "
            "or pass `--paths-yaml <path>`."
        )

    local = OmegaConf.load(resolved_paths_file)
    missing = [key for key in REQUIRED_PATH_KEYS if local.get(key) in (None, "")]
    if missing:
        raise ValueError(
            f"{resolved_paths_file} is missing required keys: {', '.join(missing)}"
        )

    def _optional(key: str):
        value = local.get(key)
        return None if value in (None, "") else value

    data_overlay = {}
    if _optional("data_dir") is not None:
        data_overlay["data_dir"] = local.data_dir
    if _optional("satellite_dir") is not None:
        data_overlay["satellite_dir"] = local.satellite_dir

    overlay = OmegaConf.create(
        {
            "inference": {
                "checkpoint_path": local.checkpoint_path,
                "output_dir": local.get("output_dir", "outputs"),
            },
            "paths": {
                "pretrained_weights_path": _optional("pretrained_weights_path"),
                "vae_ckpt_path": local.vae_ckpt_path,
                "clip_hf_hub_path": local.clip_hf_hub_path,
                "dinov3_repo": local.dinov3_repo,
                "dinov3_weights": local.dinov3_weights,
                "dino_weights": _optional("dino_weights"),
                "sam_weights": _optional("sam_weights"),
            },
            "data": data_overlay,
        }
    )
    return OmegaConf.merge(cfg, overlay)
