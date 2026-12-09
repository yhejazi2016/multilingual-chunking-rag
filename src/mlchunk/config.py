"""Tiny YAML config system: an experiment names data/model/chunker configs and may override fields."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load(kind: str, name: str) -> dict:
    path = ROOT / "configs" / kind / f"{name}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("name", name)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_experiment(path: str | Path) -> dict:
    exp = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ov = exp.get("overrides", {})
    exp["data_cfgs"] = [_merge(_merge(_load("data", n), ov.get("data", {})), ov.get(f"data.{n}", {}))
                        for n in exp["data"]]
    exp["model_cfg"] = _merge(_load("model", exp["model"]), ov.get("model", {}))
    exp["chunker_cfgs"] = [_merge(_load("chunker", n), ov.get(f"chunker.{n}", {})) for n in exp["chunkers"]]
    return exp
