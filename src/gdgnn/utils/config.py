"""YAML configuration loading and device resolution helpers."""

from pathlib import Path
from typing import Any, Dict, Union

import torch
import yaml


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML experiment configuration file into a nested dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


def resolve_device(device_setting: str) -> torch.device:
    """Resolve the 'device' config field ('auto' | 'cpu' | 'cuda') to a torch.device."""
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_setting)
