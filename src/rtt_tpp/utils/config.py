from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf


def to_plain_dict(config: DictConfig) -> dict[str, Any]:
    return OmegaConf.to_container(config, resolve=True)  # type: ignore[return-value]
