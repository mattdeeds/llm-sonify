"""Group layers into bands (early layers low, late layers high)."""
from __future__ import annotations

import numpy as np


def layer_bands(cfg: dict, n_layers: int) -> list[tuple[int, int]]:
    """[start, end) layer ranges, early to late."""
    explicit = cfg["layers"].get("bands") or []
    if explicit:
        bands = [(int(a), int(b)) for a, b in explicit]
        if bands[0][0] != 0 or bands[-1][1] != n_layers:
            raise ValueError(f"bands {bands} don't cover layers 0..{n_layers}")
        return bands
    n = int(cfg["layers"]["n_bands"])
    edges = np.linspace(0, n_layers, n + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n)]
