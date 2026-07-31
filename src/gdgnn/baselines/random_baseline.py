"""Random-chance baseline (paper Table 3: "Random (chance)", AUC ~0.5)."""

import numpy as np


def score_random(num_queries: int, seed: int) -> np.ndarray:
    """Assign i.i.d. Uniform(0, 1) scores to every candidate pair."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=num_queries)
