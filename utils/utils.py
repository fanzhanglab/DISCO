from __future__ import annotations
import json
import os
import random
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch


def set_seed(seed: int, deterministic: bool, allow_tf32: bool) -> None:
    """Set original Python/NumPy/PyTorch seeds and determinism/TF32 settings."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def json_default(value: Any) -> Any:
    """Convert Path and NumPy values for JSON; reject unsupported types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path: str | Path, value: Any) -> None:
    """Write a value as formatted JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")


def write_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame without its index, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def save_npz(path: str | Path, **arrays: Any) -> None:
    """Save named arrays in a compressed NPZ, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_config(path: str | Path, *, base_dir: str | Path | None = None, data_root: str | Path | None = None, output_root: str | Path | None = None) -> dict:
    """Read config JSON and resolve paths, with optional input/output overrides.

    Relative data/output paths use base_dir, or the config directory if omitted.
    Scientific parameter values are retained without conversion or defaults.
    """
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    config["_config_path"] = str(path)
    if data_root is not None:
        config["paths"]["data_root"] = data_root
    if output_root is not None:
        config["paths"]["output_root"] = output_root
    base = path.parent if base_dir is None else Path(base_dir).expanduser().resolve()
    config["paths"] = {
        key: str((base / Path(value).expanduser()).resolve())
        for key, value in config["paths"].items()
    }
    return config


def initialize_run(config: dict | None = None, seed: int | None = None, device: str | torch.device | None = None, *, args=None) -> tuple[torch.device, Path]:
    """Initialize from CODEX args or a legacy config, preserving runtime order."""
    if args is not None:
        from args.args_CODEX import to_config

        base = Path(__file__).resolve().parents[1]
        args.data_root = str((base / Path(args.data_root).expanduser()).resolve())
        args.output_root = str((base / Path(args.output_root).expanduser()).resolve())
        args.seed = args.seed if seed is None else seed
        args.device = args.device if device is None else str(device)
        config = to_config(args)
        seed, device = args.seed, args.device
    output_root = Path(config["paths"]["output_root"])
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError("Choose an empty output_root for this training run.")
    output_root.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("This training tutorial requires a CUDA GPU.")
    device = torch.device(device)
    torch.set_float32_matmul_precision(config["runtime"]["matmul_precision"])
    set_seed(seed, bool(config["runtime"]["deterministic"]), bool(config["runtime"]["allow_tf32"]))
    write_json(output_root / "config.json", config)
    return device, output_root
