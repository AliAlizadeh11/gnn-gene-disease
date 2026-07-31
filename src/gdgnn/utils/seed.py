"""Global random-seed control for reproducible multi-seed experiments."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python, numpy, and torch (CPU + CUDA) RNGs.

    The paper reports mean +/- std over multiple random seeds (Table 3),
    so every training/evaluation run must be fully reproducible per seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
