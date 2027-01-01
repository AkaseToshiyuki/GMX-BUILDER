"""Pipeline configuration via pydantic models and YAML/JSON parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, PrivateAttr


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration.

    Can be constructed from a YAML file or dictionary.
    """

    pipeline_type: str = "membrane-bilayer"
    modules: dict[str, dict[str, Any]] = Field(default_factory=dict)
    global_params: dict[str, Any] = Field(default_factory=dict)
    output_dir: Path = Path("./output")
    system_name: str = "system"
    seed: int = 42
    _galactose_replay: dict | None = PrivateAttr(default=None)

    @classmethod
    def from_yaml(cls, path: str | Path, *, replay: bool = False) -> PipelineConfig:
        """Load configuration from a YAML file."""
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("Expected a configuration object")
        config = cls(**data)
        if replay and {"gmxbuilder_manifest_version", "provenance", "replayable"} & data.keys():
            from gmxbuilder.pipeline.provenance import resolve_manifest_inputs

            resolve_manifest_inputs(path, data, config.modules)
            config._galactose_replay = data.get("galactose_ring_diagnostics")
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> PipelineConfig:
        """Load configuration from a JSON file."""
        import json

        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Write configuration to a YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.model_dump(mode="json"), fh, allow_unicode=True, sort_keys=False)

    def module_config(self, name: str) -> dict[str, Any] | None:
        """Return the config dict for a specific module, or None."""
        return self.modules.get(name)
