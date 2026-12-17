from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from torch.utils.data import DataLoader
from datasets.data_loader import LatentSampleDataset, collate_variable_samples
from model.module2 import Baseline1, Module2Model, build_model
from model.losses import prototype_consistency_loss
from .inference import to_device, predict, predict_CODEX
from .utils import write_csv


def make_loader(manifest: pd.DataFrame, batch_size: int, shuffle: bool, seed: int, num_workers: int, use_cuda: bool) -> DataLoader:
    """Build the original labeled Module 2 training/evaluation loader."""
    return DataLoader(
        LatentSampleDataset(manifest),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate_variable_samples,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def fit_train_scaler(model: Baseline1, loader: DataLoader, device: torch.device) -> None:
    """Fit scaler buffers using only the caller-supplied training loader."""
    model.eval()
    pattern, abundance, global_mean = [], [], []
    for batch in loader:
        for sample in batch:
            z, x = to_device(sample, device)
            raw = model.prototype_attention(z, x)
            pattern.append(raw["m_pattern"])
            abundance.append(raw["m_abundance"])
            global_mean.append(raw["gene_global_mean"])
    model.scaler.fit(torch.cat(pattern), torch.cat(abundance), torch.cat(global_mean))


@torch.no_grad()
def validation_metrics(model, loader, device) -> tuple[float, float]:
    """Return Xenium validation log loss and AUROC from frozen-scaler predictions."""
    predictions, _ = predict(model, loader, device)
    labels = predictions["condition"].to_numpy()
    probabilities = predictions["predicted_probability"].to_numpy()
    loss = float(log_loss(labels, probabilities, labels=[0, 1]))
    auroc = float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else float("nan")
    return loss, auroc


def train_module2(
    train_manifest: pd.DataFrame,
    validation_manifest: pd.DataFrame | None,
    n_genes: int,
    latent_dim: int,
    config: dict,
    seed: int,
    device: torch.device,
    output_dir: Path,
    fixed_epochs: int | None = None,
):
    """Fit Xenium Module 2 with validation selection or fixed final-refit epochs."""
    workers = int(config["num_workers"])
    batch_size = int(config["batch_size_samples"])
    train_loader = make_loader(train_manifest, batch_size, True, seed + 1, workers, device.type == "cuda")
    scaler_loader = make_loader(train_manifest, batch_size, False, seed + 2, workers, device.type == "cuda")
    validation_loader = None
    if validation_manifest is not None:
        validation_loader = make_loader(validation_manifest, batch_size, False, seed + 3, workers, device.type == "cuda")

    model = build_model(n_genes, latent_dim, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    torch.manual_seed(seed + 4)
    torch.cuda.manual_seed_all(seed + 4)
    positive_weight = torch.tensor(float(config["positive_class_weight"]), device=device)
    max_epochs = int(fixed_epochs) if fixed_epochs is not None else int(config["max_epochs"])
    min_epochs = int(config["min_epochs"])
    patience = int(config["patience"])
    min_delta = float(config["min_delta"])
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        fit_train_scaler(model, scaler_loader, device)
        model.train()
        total_loss = 0.0
        seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = []
            for sample in batch:
                z, x = to_device(sample, device)
                outputs.append(model(z, x))
            logits = torch.cat([output["logits"] for output in outputs])
            targets = torch.stack([sample["condition"] for sample in batch]).to(device, non_blocking=True)
            classification = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=positive_weight)
            l1, group = model.classifier_penalties()
            consistency = torch.stack([
                prototype_consistency_loss(output["attention"], output["cell_values"], float(config["view_keep_fraction"]))
                for output in outputs
            ]).mean()
            loss = (
                classification
                + float(config["l1_weight"]) * l1
                + float(config["group_weight"]) * group
                + float(config["diversity_weight"]) * model.prototype_attention.diversity_loss()
                + float(config["consistency_weight"]) * consistency
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch)
            seen += len(batch)

        if fixed_epochs is None:
            if validation_loader is None:
                raise ValueError("Module 2 early stopping requires validation tissues")
            validation_loss, validation_auroc = validation_metrics(model, validation_loader, device)
            eligible = epoch >= min_epochs
            is_best = eligible and validation_loss <= best_loss - min_delta
            if is_best:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            elif eligible:
                epochs_without_improvement += 1
        else:
            validation_loss = float("nan")
            validation_auroc = float("nan")
            eligible = False
            is_best = epoch == max_epochs

        history.append({
            "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "validation_loss": validation_loss,
            "validation_auroc": validation_auroc,
            "checkpoint_eligible": eligible,
            "is_best_checkpoint": is_best,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        print(
            f"Module2 epoch={epoch}/{max_epochs} train={history[-1]['train_loss']:.6f} "
            f"validation={validation_loss:.6f}",
            flush=True,
        )
        if fixed_epochs is None and eligible and epochs_without_improvement >= patience:
            break

    if fixed_epochs is None:
        if best_state is None:
            raise RuntimeError("Module 2 completed without an eligible checkpoint")
        model.load_state_dict(best_state)
        monitor_definition = "minimum validation classification log loss"
    else:
        best_epoch = max_epochs
        best_loss = None
        monitor_definition = "fixed epoch training; no early stopping"

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "stopping_epoch": int(history[-1]["epoch"]),
        "best_validation_loss": best_loss,
        "monitor_definition": monitor_definition,
        "n_genes": n_genes,
        "latent_dim": latent_dim,
        "config": config,
    }
    torch.save(checkpoint, output_dir / "final_model.pt")
    write_csv(pd.DataFrame(history), output_dir / "training_history.csv")
    return model, {key: value for key, value in checkpoint.items() if key != "state_dict"}


@torch.no_grad()
def training_diagnostics(model, loader, device, threshold: float) -> dict[str, float]:
    """Return in-sample CODEX fitted AUROC/accuracy without refitting the scaler."""
    predictions, _ = predict_CODEX(model, loader, device)
    labels = predictions.condition.to_numpy()
    probabilities = predictions.fitted_probability_lupus.to_numpy()
    return {
        "fitted_auroc": float(roc_auc_score(labels, probabilities)),
        "fitted_accuracy": float(accuracy_score(labels, probabilities >= threshold)),
    }


def make_module2_training_data_CODEX(embedding_index: pd.DataFrame, config: dict,
                                     seed: int, device: torch.device) -> tuple:
    """Create the original loaders using independent seeded generators."""
    workers = int(config["num_workers"])
    batch_size = int(config["batch_size_samples"])
    train_loader = make_loader(embedding_index, batch_size, True, seed + 1, workers, device.type == "cuda")
    scaler_loader = make_loader(embedding_index, batch_size, False, seed + 2, workers, device.type == "cuda")
    diagnostic_loader = make_loader(embedding_index, batch_size, False, seed + 3, workers, device.type == "cuda")
    return train_loader, scaler_loader, diagnostic_loader


def prepare_module2_CODEX(training_data: tuple, model: Baseline1, config: dict,
                          seed: int, device: torch.device) -> dict:
    """Prepare the optimizer and original post-initialization seed reset."""
    train_loader, scaler_loader, diagnostic_loader = training_data
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    torch.manual_seed(seed + 4)
    torch.cuda.manual_seed_all(seed + 4)
    positive_weight = torch.tensor(float(config["positive_class_weight"]), device=device)
    return {
        "model": model, "config": config, "device": device,
        "train_loader": train_loader, "scaler_loader": scaler_loader,
        "diagnostic_loader": diagnostic_loader, "optimizer": optimizer,
        "positive_weight": positive_weight, "history": [],
    }


def train_module2_epoch_CODEX(state: dict, epoch: int) -> None:
    """Run one CODEX epoch, including scaler fitting and fitted diagnostics."""
    model, config, device = (state[key] for key in ("model", "config", "device"))
    train_loader, scaler_loader, diagnostic_loader = (
        state[key] for key in ("train_loader", "scaler_loader", "diagnostic_loader")
    )
    optimizer, positive_weight = state["optimizer"], state["positive_weight"]
    fit_train_scaler(model, scaler_loader, device)
    model.train()
    totals = {key: 0.0 for key in ("total", "classification", "l1", "group", "diversity", "consistency")}
    seen = 0
    for batch in train_loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = []
        for sample in batch:
            z, x = to_device(sample, device)
            outputs.append(model(z, x))
        logits = torch.cat([output["logits"] for output in outputs])
        targets = torch.stack([sample["condition"] for sample in batch]).to(device, non_blocking=True)
        classification = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=positive_weight)
        l1, group = model.classifier_penalties()
        diversity = model.prototype_attention.diversity_loss()
        consistency = torch.stack([
            prototype_consistency_loss(output["attention"], output["cell_values"], float(config["view_keep_fraction"]))
            for output in outputs
        ]).mean()
        total = (
            classification
            + float(config["l1_weight"]) * l1
            + float(config["group_weight"]) * group
            + float(config["diversity_weight"]) * diversity
            + float(config["consistency_weight"]) * consistency
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        optimizer.step()
        count = len(batch)
        for key, value in {
            "total": total, "classification": classification, "l1": l1,
            "group": group, "diversity": diversity, "consistency": consistency,
        }.items():
            totals[key] += float(value.detach().cpu()) * count
        seen += count
    state["history"].append({
        "epoch": epoch,
        **{f"{key}_loss": value / seen for key, value in totals.items()},
        **training_diagnostics(model, diagnostic_loader, device, float(config["classification_threshold"])),
        "learning_rate": optimizer.param_groups[0]["lr"],
    })


def finish_module2_CODEX(state: dict, output_dir: Path, n_genes: int,
                         latent_dim: int) -> dict:
    """Save the original Module 2 history and return checkpoint metadata."""
    summary = {
        "epoch": state["history"][-1]["epoch"],
        "n_genes": n_genes,
        "latent_dim": latent_dim,
        "config": state["config"],
    }
    write_csv(pd.DataFrame(state["history"]), output_dir / "training_history.csv")
    return summary


def build_module2(n_genes: int, latent_dim: int | None = None,
                  n_prototypes: int | None = None, topk_cells: int | None = None,
                  device: torch.device | None = None, *, prototype_dim: int | None = None,
                  temperature: float | None = None) -> Module2Model:
    """Initialize CODEX Module 2 once, without resetting the global RNG."""
    from args.args_CODEX import args

    return Module2Model(
        n_genes=n_genes,
        latent_dim=args.latent_dim if latent_dim is None else latent_dim,
        n_prototypes=args.n_prototypes if n_prototypes is None else n_prototypes,
        prototype_dim=args.prototype_dim if prototype_dim is None else prototype_dim,
        temperature=args.temperature if temperature is None else temperature,
        topk_cells=args.topk_cells if topk_cells is None else topk_cells,
    ).to(args.device if device is None else device)


def train_module2_CODEX(
    embedding_index: pd.DataFrame, n_genes: int | None = None, latent_dim: int | None = None,
    config: dict | None = None, fixed_epochs: int | None = None,
    seed: int | None = None, device: torch.device | None = None,
    output_dir: Path | None = None, *, model: Module2Model | None = None,
    epochs: int | None = None, n_prototypes: int | None = None,
    prototype_dim: int | None = None, topk_cells: int | None = None,
    temperature: float | None = None, batch_size_samples: int | None = None,
    num_workers: int | None = None, learning_rate: float | None = None,
    weight_decay: float | None = None, l1_weight: float | None = None,
    group_weight: float | None = None, diversity_weight: float | None = None,
    consistency_weight: float | None = None, view_keep_fraction: float | None = None,
    positive_class_weight: float | None = None, gradient_clip: float | None = None,
    classification_threshold: float | None = None,
):
    """Train a supplied model and save its original history, including diagnostics.

    Legacy calls without a model also save the final checkpoint. Loader creation
    uses independent generators; the original global seed reset remains after
    model and optimizer initialization and before any loader iteration.
    """
    from args.args_CODEX import args, module2_config

    overrides = {key: value for key, value in locals().items()
                 if key in ("n_prototypes", "prototype_dim", "topk_cells", "temperature",
                            "batch_size_samples", "num_workers", "learning_rate", "weight_decay",
                            "l1_weight", "group_weight", "diversity_weight", "consistency_weight",
                            "view_keep_fraction", "positive_class_weight", "gradient_clip",
                            "classification_threshold") and value is not None}
    config = {**module2_config(), **(config or {}), **overrides}
    latent_dim = args.latent_dim if latent_dim is None else latent_dim
    fixed_epochs = args.module2_epochs if fixed_epochs is None else fixed_epochs
    fixed_epochs = fixed_epochs if epochs is None else epochs
    seed = args.seed + 200 if seed is None else seed
    device = (next(model.parameters()).device if model is not None else torch.device(args.device)) if device is None else device
    output_dir = Path(args.output_root) / "module2" if output_dir is None else Path(output_dir)
    training_data = make_module2_training_data_CODEX(embedding_index, config, seed, device)
    created_model = model is None
    if created_model:
        model = build_model(n_genes, latent_dim, config).to(device)
    n_genes = model.w_pattern.shape[0]
    latent_dim = model.prototype_attention.key.in_features
    config.update(
        n_prototypes=model.prototype_attention.prototypes.shape[0],
        prototype_dim=model.prototype_attention.prototypes.shape[1],
        temperature=model.prototype_attention.temperature,
        topk_cells=model.prototype_attention.topk_cells,
    )
    state = prepare_module2_CODEX(training_data, model, config, seed, device)
    for epoch in tqdm(range(1, fixed_epochs + 1), desc="Module 2"):
        train_module2_epoch_CODEX(state, epoch)
    summary = finish_module2_CODEX(state, output_dir, n_genes, latent_dim)
    if created_model:
        torch.save({"state_dict": model.state_dict(), **summary}, output_dir / "final_model.pt")
    return model, summary


def train_module2_fixed_epochs(
    latent_manifest: pd.DataFrame, n_genes: int, latent_dim: int | None = None,
    config: dict | None = None, fixed_epochs: int | None = None,
    seed: int | None = None, device: torch.device | None = None,
    output_dir: Path | None = None, **overrides,
):
    """Compatibility alias for existing CODEX callers."""
    return train_module2_CODEX(latent_manifest, n_genes, latent_dim, config, fixed_epochs,
                              seed, device, output_dir, **overrides)
