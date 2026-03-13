from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.avatar_segmenter import LAYER_SPECS


def load_avatar(folder: Path) -> Dict[str, Path]:
    layers: Dict[str, Path] = {}
    required = [spec["name"] for spec in LAYER_SPECS] + ["eyes_closed", "mouth_open"]
    for name in required:
        path = folder / "layers" / f"{name}.png"
        if path.exists():
            layers[name] = path
    return layers


def assign_default_animations(model: Any, layers: Dict[str, Path]) -> None:
    if hasattr(model, "set_layer_state"):
        if "mouth_closed" in layers and "mouth_open" in layers:
            model.set_layer_state("mouth", {
                "0": str(layers["mouth_closed"]),
                "1": str(layers["mouth_open"]),
                "2": str(layers["mouth_open"]),
            })
        if "eyes_open" in layers and "eyes_closed" in layers:
            model.set_layer_state("eyes", {
                "open": str(layers["eyes_open"]),
                "closed": str(layers["eyes_closed"]),
            })
