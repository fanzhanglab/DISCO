
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model.module1 import Module1System
from model.module2 import build_model
from .utils import save_npz, write_csv, write_json


def protein_contribution_table(records: list[dict], protein_names: np.ndarray) -> pd.DataFrame:
    """Return original cohort-level signed/absolute protein contribution ranks."""
    signed = np.stack([record["gene_contribution"] for record in records])
    mean_signed = signed.mean(axis=0)
    mean_absolute = np.abs(signed).mean(axis=0)
    table = pd.DataFrame({
        "protein_name": protein_names,
        "signed_contribution_score": mean_signed,
        "absolute_contribution_score": mean_absolute,
    })
    table["full_cohort_rank"] = table.absolute_contribution_score.rank(method="min", ascending=False).astype(int)
    table["percentile_rank"] = 100 * table.absolute_contribution_score.rank(method="average", pct=True)
    return table.sort_values("full_cohort_rank")


def save_prototype_bank(model: torch.nn.Module, protein_names: np.ndarray, output_dir: Path) -> None:
    """Save the CODEX prototype bank, projection weights and classifier coefficients."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prototypes = model.prototype_attention.prototypes.detach().cpu().numpy()
    normalized = prototypes / np.clip(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12, None)
    similarity = normalized @ normalized.T
    save_npz(
        output_dir / "prototype_bank_full_cohort.npz",
        prototypes=prototypes,
        query_weight=model.prototype_attention.query.weight.detach().cpu().numpy(),
        key_weight=model.prototype_attention.key.weight.detach().cpu().numpy(),
        value_weight=model.prototype_attention.value.weight.detach().cpu().numpy(),
        w_pattern=model.w_pattern.detach().cpu().numpy(),
        protein_names=protein_names,
    )
    np.save(output_dir / "prototype_similarity_full_cohort.npy", similarity)


def save_interpretation_outputs(records: list[dict], predictions: pd.DataFrame, output_dir: Path) -> None:
    """Save original CODEX cell-routing and tissue/prototype contribution tables."""
    routing_dir = output_dir / "cell_routing"
    routing_dir.mkdir(parents=True, exist_ok=True)
    prediction_lookup = predictions.set_index("sample_id")
    prototype_rows = []
    sample_ids, activations, contributions, logits = [], [], [], []

    for record in records:
        sample_id = record["sample_id"]
        prediction = prediction_lookup.loc[sample_id]
        prototype_activation = np.linalg.norm(record["prototype_features"], axis=1)
        prototype_contribution = record["gene_by_prototype_contribution"].sum(axis=0)
        n_prototypes, n_cells = record["attention"].shape

        for prototype_id in range(n_prototypes):
            prototype_rows.append({
                "sample_id": sample_id,
                "condition_label": prediction.condition_label,
                "prototype_id": prototype_id,
                "prototype_activation": prototype_activation[prototype_id],
                "prototype_logit_contribution": prototype_contribution[prototype_id],
                "fitted_logit": prediction.fitted_logit,
                "fitted_probability_lupus": prediction.fitted_probability_lupus,
            })

        routing = pd.DataFrame({
            "sample_id": sample_id,
            "cell_id": np.tile(record["cell_id"], n_prototypes),
            "cell_type": np.tile(record["cell_types"], n_prototypes),
            "spatial_x": np.tile(record["coords_raw"][:, 0], n_prototypes),
            "spatial_y": np.tile(record["coords_raw"][:, 1], n_prototypes),
            "prototype_id": np.repeat(np.arange(n_prototypes), n_cells),
            "similarity": record["similarity"].reshape(-1),
            "attention_weight": record["attention"].reshape(-1),
            "selected_by_topk": (record["attention"] > 0).reshape(-1),
            "prototype_logit_contribution": np.repeat(prototype_contribution, n_cells),
        })
        routing.to_csv(routing_dir / f"{sample_id}.csv.gz", index=False, compression="gzip")
        sample_ids.append(sample_id)
        activations.append(prototype_activation)
        contributions.append(prototype_contribution)
        logits.append(prediction.fitted_logit)

    write_csv(pd.DataFrame(prototype_rows), output_dir / "sample_prototype_contributions.csv")
    save_npz(
        output_dir / "sample_prototype_outputs.npz",
        sample_ids=np.asarray(sample_ids),
        prototype_activation=np.stack(activations),
        prototype_logit_contribution=np.stack(contributions),
        fitted_logit=np.asarray(logits),
    )


def create_model_bundle(output_root: Path, config: dict, protein_names: np.ndarray) -> Path:
    """Copy CODEX checkpoints, config and ordered proteins into the original bundle."""
    bundle = output_root / "deployable_model"
    bundle.mkdir(parents=True, exist_ok=True)
    shutil.copy2(output_root / "module1" / "final_model.pt", bundle / "module1.pt")
    shutil.copy2(output_root / "module2" / "final_model.pt", bundle / "module2.pt")
    (bundle / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (bundle / "protein_order.txt").write_text("\n".join(protein_names) + "\n", encoding="utf-8")
    return bundle


def load_full_cohort_model(bundle_path: str | Path, device: str | torch.device = "cpu") -> dict:
    """Restore standard DISCO outputs or a legacy CODEX bundle on CPU by default."""
    bundle = Path(bundle_path)
    device = torch.device(device)
    if (bundle / "args.pt").exists():
        saved_args = torch.load(bundle / "args.pt", map_location="cpu", weights_only=True)
        config = saved_args["config"]
        proteins = np.asarray(saved_args["protein_names"])
        module1_checkpoint = torch.load(bundle / "module1.pt", map_location=device, weights_only=True)
        module2_checkpoint = torch.load(bundle / "module2.pt", map_location=device, weights_only=True)
    else:
        config = json.loads((bundle / "model_config.json").read_text(encoding="utf-8"))
        proteins = np.asarray((bundle / "protein_order.txt").read_text(encoding="utf-8").splitlines())
        module1_checkpoint = torch.load(bundle / "module1.pt", map_location=device, weights_only=False)
        module2_checkpoint = torch.load(bundle / "module2.pt", map_location=device, weights_only=False)
    module1 = Module1System(
        len(proteins),
        int(module1_checkpoint["n_control"]),
        int(module1_checkpoint["n_lupus"]),
        int(config["module1"]["latent_dim"]),
        config["module1"]["pooling"],
        float(config["module1"]["lambda_grl"]),
    ).to(device)
    module1.load_state_dict(module1_checkpoint["state_dict"])
    module2 = build_model(len(proteins), int(config["module1"]["latent_dim"]), config["module2"]).to(device)
    module2.load_state_dict(module2_checkpoint["state_dict"])
    module1.eval()
    module2.eval()
    return {"module1": module1, "module2": module2, "config": config, "protein_names": proteins, "device": device}


def save_pattern_outputs(records: list[dict], protein_names: np.ndarray, output_dir: Path) -> None:
    """Save compact PET and additive contributions for CPU analysis without a forward pass.

    Arrays are (samples, proteins, prototypes) or (samples, proteins).
    Per-cell arrays remain in the existing latent files and routing CSVs.
    """
    save_npz(
        output_dir / "protein_pattern_outputs.npz",
        sample_ids=np.asarray([record["sample_id"] for record in records]),
        protein_names=np.asarray(protein_names, dtype=str),
        prototype_ids=np.arange(records[0]["m_pattern"].shape[1]),
        m_pattern=np.stack([record["m_pattern"] for record in records]),
        m_pattern_scaled=np.stack([record["m_pattern_scaled"] for record in records]),
        gene_by_prototype_contribution=np.stack([
            record["gene_by_prototype_contribution"] for record in records
        ]),
        gene_contribution=np.stack([record["gene_contribution"] for record in records]),
    )


def save_full_cohort_summary(output_root: Path, config: dict, sample_manifest: pd.DataFrame, protein_names: np.ndarray, module1_summary: dict, module2_summary: dict, bundle: Path) -> dict:
    """Write the original CODEX full-cohort summary and completion marker."""
    module2_epochs = config["full_cohort"]["module2_epochs"]
    summary = {
        "fit_id": config["full_cohort"]["fit_id"],
        "number_of_mice": len(sample_manifest),
        "number_control": int((sample_manifest.condition == 0).sum()),
        "number_lupus": int((sample_manifest.condition == 1).sum()),
        "number_of_proteins": len(protein_names),
        "module1_epochs": int(module1_summary["stopping_epoch"]),
        "module2_epochs": int(module2_epochs),
        "lambda_grl": float(config["module1"]["lambda_grl"]),
        "number_of_prototypes": int(config["module2"]["n_prototypes"]),
        "topk_cells": int(config["module2"]["topk_cells"]),
        "module1": module1_summary,
        "module2": module2_summary,
        "model_bundle": str(bundle),
        "fitted_predictions_are_not_independent_test_performance": True,
    }
    write_json(output_root / "full_cohort_summary.json", summary)
    (output_root / "COMPLETED").write_text("CODEX mouse spleen full-cohort fit complete\n", encoding="utf-8")
    return summary


def save_DISCO_outputs(model: torch.nn.Module, predictions: pd.DataFrame, records: list[dict], protein_names: np.ndarray, sample_metadata: pd.DataFrame, embedding_index: pd.DataFrame, module1_summary: dict, module2_summary: dict, output_root: Path, args) -> dict:
    """Save the eight standard CPU-readable DISCO outputs."""
    from args.args_CODEX import to_config

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    config = to_config(args)
    config["module1"] = module1_summary["config"]
    config["module2"] = module2_summary["config"]
    config["full_cohort"]["module2_epochs"] = module2_summary["epoch"]
    sample_ids = sample_metadata["sample_id"].astype(str).tolist()
    sample_roles = (sample_metadata["sample_role"].fillna("train").astype(str).tolist()
                    if "sample_role" in sample_metadata else ["train"] * len(sample_ids))
    names = np.asarray(protein_names, dtype=str).tolist()
    prototype_ids = list(range(int(config["module2"]["n_prototypes"])))
    record_by_id = {str(record["sample_id"]): record for record in records}
    ordered_records = [record_by_id[sample_id] for sample_id in sample_ids]
    prediction_by_id = predictions.set_index("sample_id").loc[sample_ids]
    metadata_by_id = sample_metadata.set_index("sample_id")

    torch.save({
        "config": config,
        "protein_names": names,
        "sample_ids": sample_ids,
        "sample_metadata": sample_metadata.to_dict(orient="list"),
        "module1_summary": module1_summary,
        "module2_summary": module2_summary,
    }, output_root / "args.pt")
    torch.save(torch.load(output_root / "module1" / "final_model.pt", map_location="cpu", weights_only=True),
               output_root / "module1.pt")
    torch.save(torch.load(output_root / "module2" / "final_model.pt", map_location="cpu", weights_only=True),
               output_root / "module2.pt")

    latent_by_id = embedding_index.set_index("sample_id")
    embedding_samples = []
    for sample_id, sample_role in zip(sample_ids, sample_roles):
        with np.load(latent_by_id.loc[sample_id, "latent_file"], allow_pickle=False) as latent:
            condition = (int(latent["condition"]) if "condition" in latent else
                         int(metadata_by_id.loc[sample_id, "condition"])
                         if "condition" in metadata_by_id and pd.notna(metadata_by_id.loc[sample_id, "condition"])
                         else None)
            embedding_samples.append({
                "sample_id": sample_id,
                "sample_role": sample_role,
                "condition": condition,
                "cell_id": latent["cell_id"].astype(str).tolist(),
                "cell_types": latent["cell_types"].astype(str).tolist(),
                "coords_raw": torch.from_numpy(latent["coords_raw"].copy()),
                "z": torch.from_numpy(latent["z"].copy()),
            })
    torch.save({"sample_ids": sample_ids, "sample_roles": sample_roles,
                "protein_names": names, "samples": embedding_samples},
               output_root / "cell_embeddings.pt")

    def stacked(key: str) -> torch.Tensor:
        return torch.from_numpy(np.stack([record[key] for record in ordered_records]).copy())

    torch.save({
        "sample_ids": sample_ids,
        "sample_roles": sample_roles,
        "protein_names": names,
        "prototype_ids": prototype_ids,
        "m_pattern": stacked("m_pattern"),
        "m_pattern_scaled": stacked("m_pattern_scaled"),
    }, output_root / "PET.pt")

    ranking = protein_contribution_table(ordered_records, np.asarray(names))
    torch.save({
        "protein_names": names,
        "protein_contribution_ranking": ranking.to_dict(orient="list"),
    }, output_root / "DSP_ranking.pt")

    selected_samples = []
    for record, sample_role in zip(ordered_records, sample_roles):
        selected_prototypes = []
        for prototype_id in prototype_ids:
            indices = np.flatnonzero(record["attention"][prototype_id] > 0)
            selected_prototypes.append({
                "prototype_id": prototype_id,
                "cell_index": torch.from_numpy(indices.astype(np.int64)),
                "cell_id": np.asarray(record["cell_id"])[indices].astype(str).tolist(),
                "similarity": torch.from_numpy(record["similarity"][prototype_id, indices].copy()),
                "attention_weight": torch.from_numpy(record["attention"][prototype_id, indices].copy()),
            })
        selected_samples.append({"sample_id": str(record["sample_id"]), "sample_role": sample_role,
                                 "prototypes": selected_prototypes})
    torch.save({"sample_ids": sample_ids, "sample_roles": sample_roles,
                "prototype_ids": prototype_ids, "samples": selected_samples},
               output_root / "selected_cells.pt")

    torch.save({
        "sample_ids": sample_ids,
        "sample_roles": sample_roles,
        "condition": [int(value) if pd.notna(value) else None for value in prediction_by_id["condition"]]
                     if "condition" in prediction_by_id else [None] * len(sample_ids),
        "condition_label": [str(value) if pd.notna(value) else None
                            for value in prediction_by_id["condition_label"]]
                           if "condition_label" in prediction_by_id else [None] * len(sample_ids),
        "fitted_logit": torch.tensor(prediction_by_id["fitted_logit"].to_numpy(), dtype=torch.float64),
        "fitted_probability_lupus": torch.tensor(
            prediction_by_id["fitted_probability_lupus"].to_numpy(), dtype=torch.float64),
    }, output_root / "predictions.pt")
    return {
        "fit_id": config["full_cohort"]["fit_id"],
        "number_of_mice": len(sample_ids),
        "number_of_proteins": len(names),
        "number_of_prototypes": len(prototype_ids),
        "module1": module1_summary,
        "module2": module2_summary,
    }


def save_codex_results(model: torch.nn.Module, predictions: pd.DataFrame, records: list[dict], protein_names: np.ndarray, sample_manifest: pd.DataFrame, latent_manifest: pd.DataFrame, module1_summary: dict, module2_summary: dict, output_root: Path, args) -> dict:
    """Compatibility alias for existing CODEX result-saving callers."""
    return save_DISCO_outputs(model, predictions, records, protein_names, sample_manifest,
                              latent_manifest, module1_summary, module2_summary, output_root, args)
