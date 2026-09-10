"""Load the pipeline settings from a YAML file."""
from pathlib import Path

import yaml

# src/flowml/config.py -> parents[2] is the project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_SECTIONS = {"data", "synthetic", "features", "cv", "dl"}


def load_config(path=None):
    """Read a config file (default: configs/default.yaml) and check it has every section."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = REQUIRED_SECTIONS - set(cfg)
    if missing:
        raise KeyError(f"config file {path} is missing sections: {sorted(missing)}")
    return cfg