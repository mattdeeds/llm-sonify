"""Load mapping.toml, with optional overrides from another TOML file."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MAPPING = PROJECT_DIR / "mapping.toml"
DEFAULT_CALIBRATION = PROJECT_DIR / "calibration"
STYLES = {"readout": None, "ambient": PROJECT_DIR / "ambient.toml"}  # style -> file on top of mapping.toml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | Path | None = None, style: str | None = None) -> dict:
    """The defaults in mapping.toml, then the style's file (ambient.toml for
    style "ambient"), then `path` if one is given.

    A user file only needs the keys it changes.
    """
    with open(DEFAULT_MAPPING, "rb") as f:
        cfg = tomllib.load(f)
    if style not in (None, *STYLES):
        raise ValueError(f"style must be one of {list(STYLES)}, not {style!r}")
    if STYLES.get(style) is not None:
        with open(STYLES[style], "rb") as f:
            cfg = _merge(cfg, tomllib.load(f))
    if path is not None and Path(path).resolve() != DEFAULT_MAPPING:
        with open(path, "rb") as f:
            cfg = _merge(cfg, tomllib.load(f))
    cfg["style"] = style or "readout"  # live mode records it in its traces
    return cfg


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def variant(cfg: dict) -> str | None:
    """"onnx-q8" etc. when [model].onnx picks the browser version's graph."""
    q = cfg["model"].get("onnx")
    return f"onnx-{q}" if q else None


def calibration_variant(trace_variant: str | None, cfg: dict) -> str | None:
    """Which calibration a trace from `trace_variant` is normalized against:
    PyTorch's (None) unless [model].onnx_calibration = "own"."""
    own = cfg["model"].get("onnx_calibration", "pytorch") == "own"
    return trace_variant if own else None
