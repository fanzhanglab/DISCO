
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from datasets.data_loader import collate_variable_samples
from model.module2 import Baseline1
from .utils import save_npz


class InferenceLatentSampleDataset(Dataset):
    """Read latent NPZs in manifest order; condition metadata is optional.

    Required manifest columns are latent_file and sample_id. Array loading
    follows LatentSampleDataset; no condition values are invented or inferred.
    """

    def __init__(self, manifest: pd.DataFrame):
        self.samples = [self._load(row) for _, row in manifest.iterrows()]

    @staticmethod
    def _load(row: pd.Series) -> dict:
        with np.load(row.latent_file, allow_pickle=False) as values:
            sample = {
                "z": torch.from_numpy(values["z"].copy()),
                "x_processed": torch.from_numpy(values["x_processed"].copy()),
                "coords_raw": torch.from_numpy(values["coords_raw"].copy()),
                "cell_id": values["cell_id"].astype(str),
                "cell_types": values["cell_types"].astype(str),
                "sample_id": str(row.sample_id),
            }
            condition = row.get("condition")
            if condition is not None and not pd.isna(condition):
                sample["condition"] = torch.tensor(int(condition), dtype=torch.float32)
            for key in ("feature_names", "protein_names"):
                if key in values:
                    sample[key] = values[key].astype(str)
        return sample

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def make_inference_loader(manifest: pd.DataFrame, batch_size: int, shuffle: bool, seed: int, num_workers: int, use_cuda: bool) -> DataLoader:
    """Build a latent loader with optional labels; use shuffle=False for export."""
    return DataLoader(
        InferenceLatentSampleDataset(manifest),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate_variable_samples,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )


def as_codex_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Adapt Xenium prediction columns to the original CODEX output schema."""
    result = predictions.rename(columns={
        "logit": "fitted_logit",
        "predicted_probability": "fitted_probability_lupus",
    }).copy()
    if "condition_label" in result:
        result["condition_label"] = result["condition_label"].replace({"Disease": "Lupus"})
    return result


def predict_CODEX(model: Baseline1, loader: DataLoader | None = None, device: torch.device | None = None, *, embedding_index: pd.DataFrame | None = None, manifest: pd.DataFrame | None = None, batch_size: int | None = None, seed: int | None = None, num_workers: int | None = None):
    """Predict from a latent manifest or an existing loader with CODEX columns."""
    from args.args_CODEX import args

    device = torch.device(args.device) if device is None else device
    if loader is None:
        batch_size = args.module2_batch_size_samples if batch_size is None else batch_size
        seed = args.seed + 300 if seed is None else seed
        num_workers = args.module2_num_workers if num_workers is None else num_workers
        loader = make_inference_loader(
            manifest=embedding_index if embedding_index is not None else manifest,
            batch_size=batch_size, shuffle=False, seed=seed,
            num_workers=num_workers, use_cuda=device.type == "cuda",
        )
    predictions, records = predict(model, loader, device)
    return as_codex_predictions(predictions), records


@torch.no_grad()
def extract_embeddings(samples: list[dict], system: torch.nn.Module, device: torch.device) -> list[dict]:
    """Return CPU embedding records without files or required condition labels.

    Forward operations match export_latents; Z is (N, D), attention is (N,),
    and the original cell/feature order and processed expression are retained.
    """
    system.eval()
    records = []
    for sample in samples:
        result = system(
            torch.from_numpy(sample["x"]).to(device).unsqueeze(0),
            torch.from_numpy(sample["knn_idx"]).to(device).unsqueeze(0),
            torch.from_numpy(sample["knn_dist"]).to(device).unsqueeze(0),
            return_attention=True,
        )
        h0, spatial, z, pooled, logits, attention = result
        record = {
            "sample_id": sample["sample_id"],
            "h0": h0.squeeze(0).cpu().numpy(),
            "spatial": spatial.squeeze(0).cpu().numpy(),
            "z": z.squeeze(0).cpu().numpy(),
            "pooled_representation": pooled.squeeze(0).cpu().numpy(),
            "module1_attention": attention.squeeze(0).cpu().numpy(),
            "module1_logit": logits.squeeze(0).cpu().numpy(),
            "module1_probability": torch.sigmoid(logits).squeeze(0).cpu().numpy(),
            "x_processed": sample["x"],
            "coords_raw": sample["coords_raw"],
            "cell_id": sample["cell_id"],
            "cell_types": sample["cell_types"],
        }
        for key in ("feature_names", "protein_names", "condition", "condition_label", "patient", "tma"):
            if sample.get(key) is not None:
                record[key] = sample[key]
        records.append(record)
    return records


def to_device(sample: dict, device: torch.device):
    """Add the original single-tissue batch axis to Z and processed expression."""
    return (
        sample["z"].to(device, non_blocking=True).unsqueeze(0),
        sample["x_processed"].to(device, non_blocking=True).unsqueeze(0),
    )


@torch.no_grad()
def predict(model: Baseline1, loader: DataLoader, device: torch.device):
    """Predict with frozen scaler/parameters; condition is optional metadata."""
    model.eval()
    rows, records = [], []
    for batch in loader:
        for sample in batch:
            z, x = to_device(sample, device)
            output = model(z, x)
            logit = float(output["logits"].squeeze(0).cpu())
            probability = float(torch.sigmoid(output["logits"]).squeeze(0).cpu())
            if sample.get("condition") is not None:
                rows.append({
                    "sample_id": sample["sample_id"],
                    "condition": int(sample["condition"].item()),
                    "condition_label": "Control" if int(sample["condition"].item()) == 0 else "Disease",
                    "logit": logit,
                    "predicted_probability": probability,
                })
                records.append({
                    "sample_id": sample["sample_id"],
                    "condition": int(sample["condition"].item()),
                    "coords_raw": sample["coords_raw"].numpy(),
                    "cell_id": sample["cell_id"],
                    "cell_types": sample["cell_types"],
                    **{key: value.squeeze(0).cpu().numpy() for key, value in output.items()},
                })
            else:
                rows.append({
                    "sample_id": sample["sample_id"],
                    "logit": logit,
                    "predicted_probability": probability,
                })
                records.append({
                    "sample_id": sample["sample_id"],
                    "coords_raw": sample["coords_raw"].numpy(),
                    "cell_id": sample["cell_id"],
                    "cell_types": sample["cell_types"],
                    **{key: value.squeeze(0).cpu().numpy() for key, value in output.items()},
                })
            for key in ("feature_names", "protein_names"):
                if key in sample:
                    records[-1][key] = sample[key]
    return pd.DataFrame(rows), records


@torch.no_grad()
def export_latents(samples: list[dict], system: torch.nn.Module, device: torch.device, output_dir: Path) -> pd.DataFrame:
    """Export frozen Module 1 latents in the original application schema; labels optional."""
    system.eval()
    rows = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        result = system(
            torch.from_numpy(sample["x"]).to(device).unsqueeze(0),
            torch.from_numpy(sample["knn_idx"]).to(device).unsqueeze(0),
            torch.from_numpy(sample["knn_dist"]).to(device).unsqueeze(0),
            return_attention=True,
        )
        _, _, z, pooled, logits, attention = result
        path = output_dir / f"{sample['sample_id']}.npz"
        save_npz(
            path,
            sample_id=np.asarray(sample["sample_id"]),
            **({"condition": np.asarray(sample["condition"])} if sample.get("condition") is not None else {}),
            z=z.squeeze(0).cpu().numpy(),
            pooled_representation=pooled.squeeze(0).cpu().numpy(),
            module1_attention=attention.squeeze(0).cpu().numpy(),
            module1_logit=logits.squeeze(0).cpu().numpy(),
            module1_probability_disease=torch.sigmoid(logits).squeeze(0).cpu().numpy(),
            x_processed=sample["x"],
            coords_raw=sample["coords_raw"],
            cell_id=np.asarray(sample["cell_id"], dtype=str),
            cell_types=np.asarray(sample["cell_types"], dtype=str),
            feature_names=np.asarray(sample["feature_names"], dtype=str),
        )
        rows.append({
            "sample_id": sample["sample_id"],
            **({"condition": sample["condition"]} if sample.get("condition") is not None else {}),
            **({"condition_label": sample["condition_label"]} if sample.get("condition_label") is not None else {}),
            **({"patient": sample["patient"]} if sample.get("patient") is not None else {}),
            **({"tma": sample["tma"]} if sample.get("tma") is not None else {}),
            "n_cells": len(sample["x"]),
            "latent_file": str(path),
        })
        print(f"Exported latent Z: {sample['sample_id']}", flush=True)
    return pd.DataFrame(rows)


@torch.no_grad()
def extract_embeddings_CODEX(samples: list[dict], system: torch.nn.Module, device: torch.device, output_dir: Path) -> pd.DataFrame:
    """Export frozen Module 1 latents in the original application schema; labels optional."""
    system.eval()
    rows = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        result = system(
            torch.from_numpy(sample["x"]).to(device).unsqueeze(0),
            torch.from_numpy(sample["knn_idx"]).to(device).unsqueeze(0),
            torch.from_numpy(sample["knn_dist"]).to(device).unsqueeze(0),
            return_attention=True,
        )
        _, _, z, pooled, logits, attention = result
        path = output_dir / f"{sample['sample_id']}.npz"
        save_npz(
            path,
            sample_id=np.asarray(sample["sample_id"]),
            **({"condition": np.asarray(sample["condition"])} if sample.get("condition") is not None else {}),
            z=z.squeeze(0).cpu().numpy(),
            pooled_representation=pooled.squeeze(0).cpu().numpy(),
            module1_attention=attention.squeeze(0).cpu().numpy(),
            module1_logit=logits.squeeze(0).cpu().numpy(),
            module1_probability_lupus=torch.sigmoid(logits).squeeze(0).cpu().numpy(),
            x_processed=sample["x"],
            coords_raw=sample["coords_raw"],
            cell_id=sample["cell_id"],
            cell_types=sample["cell_types"],
            protein_names=sample["protein_names"],
        )
        rows.append({
            "sample_id": sample["sample_id"],
            **({"condition": sample["condition"]} if sample.get("condition") is not None else {}),
            **({"condition_label": sample["condition_label"]} if sample.get("condition_label") is not None else {}),
            "n_cells": len(sample["x"]),
            "latent_file": str(path),
        })
    return pd.DataFrame(rows)


export_latents_CODEX = extract_embeddings_CODEX
