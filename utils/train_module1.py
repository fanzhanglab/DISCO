

from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from datasets.data_loader import Module1SampleDataset, collate_variable_samples
from model.module1 import Module1System
from model.losses import exact_local_spatial_infonce
from .utils import write_csv


class BalancedConditionBatchSampler(Sampler[list[int]]):
    """Yield condition-balanced batches using the original per-epoch NumPy RNG."""
    def __init__(self, samples: list[dict], batch_size: int, seed: int):
        self.control = [i for i, sample in enumerate(samples) if sample["condition"] == 0]
        self.disease = [i for i, sample in enumerate(samples) if sample["condition"] == 1]
        self.half = batch_size // 2
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(len(self)):
            batch = rng.choice(self.control, self.half, replace=len(self.control) < self.half).tolist()
            batch += rng.choice(self.disease, self.half, replace=len(self.disease) < self.half).tolist()
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return int(np.ceil(max(len(self.control), len(self.disease)) / self.half))


def make_module1_loader(samples: list[dict], config: dict, seed: int, use_cuda: bool) -> DataLoader:
    """Build the application-specific Module 1 loader of variable-cell tissues."""
    workers = int(config["num_workers"])
    return DataLoader(
        Module1SampleDataset(samples),
        batch_sampler=BalancedConditionBatchSampler(samples, int(config["batch_size_samples"]), seed),
        collate_fn=collate_variable_samples,
        num_workers=workers,
        pin_memory=use_cuda,
        persistent_workers=workers > 0,
    )


def forward_sample(system: Module1System, sample: dict, device: torch.device, return_attention: bool = False):
    """Forward one tensor sample through Module1System with tissue batch size 1."""
    return system(
        sample["X"].to(device, non_blocking=True).unsqueeze(0),
        sample["knn_idx"].to(device, non_blocking=True).unsqueeze(0),
        sample["knn_dist"].to(device, non_blocking=True).unsqueeze(0),
        return_attention=return_attention,
    )


def schedule(epoch: int) -> dict[str, float]:
    """Return the original application-specific epoch loss weights."""
    adversarial = 0.1 if epoch <= 4 else 0.15 if epoch <= 10 else 0.2
    return {
        "lambda_local": 1.0,
        "lambda_control_adv": adversarial,
        "lambda_disease_adv": adversarial,
        "lambda_cond": 0.4,
    }


def batch_losses(batch: list[dict], system: Module1System, sample_maps: dict, weights: dict, config: dict, device: torch.device):
    """Compute spatial, condition and within-condition tissue-adversarial losses."""
    local_losses, condition_logits, conditions = [], [], []
    z_by_condition = {0: [], 1: []}
    targets_by_condition = {0: [], 1: []}
    for sample in batch:
        _, _, z, _, logits = forward_sample(system, sample, device)
        condition = int(sample["condition"])
        local_losses.append(exact_local_spatial_infonce(z, sample["knn_idx"].to(device).unsqueeze(0), float(config["tau"]), int(config["infonce_chunk_size"])))
        condition_logits.append(logits.squeeze(0))
        conditions.append(condition)
        z_flat = z.squeeze(0)
        z_by_condition[condition].append(z_flat)
        targets_by_condition[condition].append(torch.full((len(z_flat),), sample_maps[condition][sample["sample_id"]], dtype=torch.long, device=device))

    loss_local = torch.stack(local_losses).mean()
    loss_condition = F.binary_cross_entropy_with_logits(torch.stack(condition_logits), torch.tensor(conditions, dtype=torch.float32, device=device))
    loss_control_adv = F.cross_entropy(system.control_disc(torch.cat(z_by_condition[0])), torch.cat(targets_by_condition[0]))
    loss_disease_adv = F.cross_entropy(system.ad_disc(torch.cat(z_by_condition[1])), torch.cat(targets_by_condition[1]))
    total = (
        weights["lambda_local"] * loss_local
        + weights["lambda_control_adv"] * loss_control_adv
        + weights["lambda_disease_adv"] * loss_disease_adv
        + weights["lambda_cond"] * loss_condition
    )
    return {
        "loss_total": total,
        "loss_local": loss_local,
        "loss_control_adv": loss_control_adv,
        "loss_disease_adv": loss_disease_adv,
        "loss_cond": loss_condition,
    }


@torch.no_grad()
def monitor_module1(samples: list[dict], system: Module1System, config: dict, device: torch.device) -> float:
    """Evaluate the original no-gradient local-plus-condition monitor over samples."""
    system.eval()
    local_losses, condition_logits, conditions = [], [], []
    for sample in samples:
        knn_idx = torch.from_numpy(sample["knn_idx"]).to(device).unsqueeze(0)
        _, _, z, _, logits = system(
            torch.from_numpy(sample["x"]).to(device).unsqueeze(0),
            knn_idx,
            torch.from_numpy(sample["knn_dist"]).to(device).unsqueeze(0),
        )
        local_losses.append(
            exact_local_spatial_infonce(
                z,
                knn_idx,
                float(config["tau"]),
                int(config["infonce_chunk_size"]),
                use_checkpoint=False,
            )
        )
        condition_logits.append(logits.squeeze(0))
        conditions.append(int(sample["condition"]))
    loss_local = torch.stack(local_losses).mean()
    loss_cond = F.binary_cross_entropy_with_logits(
        torch.stack(condition_logits),
        torch.tensor(conditions, dtype=torch.float32, device=device),
    )
    return float((loss_local + 0.4 * loss_cond).cpu())


def train_module1(
    fitting_samples: list[dict],
    validation_samples: list[dict] | None,
    n_genes: int,
    config: dict,
    seed: int,
    device: torch.device,
    output_dir: Path,
    fixed_epochs: int | None = None,
):
    """Fit Xenium Module 1 with validation early stopping or fixed refit epochs."""
    loader = make_module1_loader(fitting_samples, config, seed + 1, device.type == "cuda")
    maps = {
        condition: {sample_id: index for index, sample_id in enumerate(sorted(sample["sample_id"] for sample in fitting_samples if sample["condition"] == condition))}
        for condition in (0, 1)
    }
    system = Module1System(n_genes, len(maps[0]), len(maps[1]), int(config["latent_dim"]), config["pooling"], float(config["lambda_grl"])).to(device)
    optimizer = torch.optim.Adam(system.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_monitor_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    min_delta = float(config["min_delta"])
    patience = int(config["patience"])
    max_epochs = int(fixed_epochs) if fixed_epochs is not None else int(config["max_epochs"])
    min_epochs = int(config["min_epochs"])
    for epoch in range(1, max_epochs + 1):
        system.train()
        weights = schedule(epoch)
        totals = {key: 0.0 for key in ("loss_total", "loss_local", "loss_control_adv", "loss_disease_adv", "loss_cond")}
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            losses = batch_losses(batch, system, maps, weights, config, device)
            losses["loss_total"].backward()
            if config.get("gradient_clip") is not None:
                torch.nn.utils.clip_grad_norm_(system.parameters(), float(config["gradient_clip"]))
            optimizer.step()
            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
        if fixed_epochs is None:
            if validation_samples is None:
                raise ValueError("Module 1 early stopping requires validation tissues")
            monitor_loss = monitor_module1(validation_samples, system, config, device)
            eligible = epoch >= min_epochs
            is_best = eligible and monitor_loss <= best_monitor_loss - min_delta
            if is_best:
                best_monitor_loss = monitor_loss
                best_epoch = epoch
                best_state = copy.deepcopy(system.state_dict())
                epochs_without_improvement = 0
            elif eligible:
                epochs_without_improvement += 1
        else:
            monitor_loss = float("nan")
            eligible = False
            is_best = epoch == max_epochs
        row = {
            "epoch": epoch,
            **{key: value / len(loader) for key, value in totals.items()},
            **weights,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "monitor_loss": monitor_loss,
            "checkpoint_eligible": eligible,
            "is_best_checkpoint": is_best,
        }
        history.append(row)
        print(
            f"Module1 epoch={epoch}/{max_epochs} loss={row['loss_total']:.6f} "
            f"monitor={monitor_loss:.6f}",
            flush=True,
        )
        if fixed_epochs is None and eligible and epochs_without_improvement >= patience:
            break

    stopping_epoch = history[-1]["epoch"]
    if fixed_epochs is None:
        if best_state is None:
            raise RuntimeError("Module 1 completed without an eligible checkpoint")
        system.load_state_dict(best_state)
        monitor_definition = "validation loss_local + 0.2 * validation loss_cond"
    else:
        best_epoch = stopping_epoch
        best_monitor_loss = None
        monitor_definition = "fixed epoch training; no early stopping"
    checkpoint_data = {
        "state_dict": system.state_dict(),
        "epoch": best_epoch,
        "best_epoch": best_epoch,
        "stopping_epoch": stopping_epoch,
        "best_monitor_loss": best_monitor_loss,
        "monitor_definition": monitor_definition,
        "n_control": len(maps[0]),
        "n_disease": len(maps[1]),
        "n_genes": n_genes,
        "config": config,
    }
    torch.save(checkpoint_data, output_dir / "final_model.pt")
    write_csv(pd.DataFrame(history), output_dir / "training_history.csv")
    return system, {key: value for key, value in checkpoint_data.items() if key != "state_dict"}


class BalancedConditionBatchSampler_CODEX(Sampler[list[int]]):
    """Yield condition-balanced batches using the original per-epoch NumPy RNG."""
    def __init__(self, samples: list[dict], batch_size: int, seed: int):
        self.control = [i for i, sample in enumerate(samples) if sample["condition"] == 0]
        self.lupus = [i for i, sample in enumerate(samples) if sample["condition"] == 1]
        self.half = batch_size // 2
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(len(self)):
            batch = rng.choice(self.control, self.half, replace=len(self.control) < self.half).tolist()
            batch += rng.choice(self.lupus, self.half, replace=len(self.lupus) < self.half).tolist()
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return int(np.ceil(max(len(self.control), len(self.lupus)) / self.half))


def make_module1_loader_CODEX(samples: list[dict], config: dict, seed: int, use_cuda: bool) -> DataLoader:
    """Build the application-specific Module 1 loader of variable-cell tissues."""
    workers = int(config["num_workers"])
    return DataLoader(
        Module1SampleDataset(samples),
        batch_sampler=BalancedConditionBatchSampler_CODEX(samples, int(config["batch_size_samples"]), seed),
        collate_fn=collate_variable_samples,
        num_workers=workers,
        pin_memory=use_cuda,
        persistent_workers=workers > 0,
    )


def schedule_CODEX(epoch: int) -> dict[str, float]:
    """Return the original application-specific epoch loss weights."""
    adversarial = 0.2 if epoch <= 4 else 0.4 if epoch <= 10 else 0.5
    return {
        "lambda_local": 1.0,
        "lambda_control_adv": adversarial,
        "lambda_lupus_adv": adversarial,
        "lambda_cond": 0.2,
    }


def batch_losses_CODEX(batch: list[dict], system: Module1System, sample_maps: dict, weights: dict, config: dict, device: torch.device):
    """Compute spatial, condition and within-condition tissue-adversarial losses."""
    local_losses, condition_logits, conditions = [], [], []
    z_by_condition = {0: [], 1: []}
    targets_by_condition = {0: [], 1: []}
    for sample in batch:
        _, _, z, _, logits = forward_sample(system, sample, device)
        condition = int(sample["condition"])
        local_losses.append(exact_local_spatial_infonce(z, sample["knn_idx"].to(device).unsqueeze(0), float(config["tau"]), int(config["infonce_chunk_size"])))
        condition_logits.append(logits.squeeze(0))
        conditions.append(condition)
        z_flat = z.squeeze(0)
        z_by_condition[condition].append(z_flat)
        targets_by_condition[condition].append(torch.full((len(z_flat),), sample_maps[condition][sample["sample_id"]], dtype=torch.long, device=device))

    loss_local = torch.stack(local_losses).mean()
    loss_condition = F.binary_cross_entropy_with_logits(torch.stack(condition_logits), torch.tensor(conditions, dtype=torch.float32, device=device))
    loss_control_adv = F.cross_entropy(system.control_disc(torch.cat(z_by_condition[0])), torch.cat(targets_by_condition[0]))
    loss_lupus_adv = F.cross_entropy(system.ad_disc(torch.cat(z_by_condition[1])), torch.cat(targets_by_condition[1]))
    total = (
        weights["lambda_local"] * loss_local
        + weights["lambda_control_adv"] * loss_control_adv
        + weights["lambda_lupus_adv"] * loss_lupus_adv
        + weights["lambda_cond"] * loss_condition
    )
    return {
        "loss_total": total,
        "loss_local": loss_local,
        "loss_control_adv": loss_control_adv,
        "loss_lupus_adv": loss_lupus_adv,
        "loss_cond": loss_condition,
    }


@torch.no_grad()
def monitor_module1_CODEX(samples: list[dict], system: Module1System, config: dict, device: torch.device) -> float:
    """Evaluate the original no-gradient local-plus-condition monitor over samples."""
    system.eval()
    local_losses, condition_logits, conditions = [], [], []
    for sample in samples:
        knn_idx = torch.from_numpy(sample["knn_idx"]).to(device).unsqueeze(0)
        _, _, z, _, logits = system(
            torch.from_numpy(sample["x"]).to(device).unsqueeze(0),
            knn_idx,
            torch.from_numpy(sample["knn_dist"]).to(device).unsqueeze(0),
        )
        local_losses.append(
            exact_local_spatial_infonce(
                z,
                knn_idx,
                float(config["tau"]),
                int(config["infonce_chunk_size"]),
                use_checkpoint=False,
            )
        )
        condition_logits.append(logits.squeeze(0))
        conditions.append(int(sample["condition"]))
    loss_local = torch.stack(local_losses).mean()
    loss_cond = F.binary_cross_entropy_with_logits(
        torch.stack(condition_logits),
        torch.tensor(conditions, dtype=torch.float32, device=device),
    )
    return float((loss_local + 0.2 * loss_cond).cpu())


def make_module1_training_data_CODEX(samples: list[dict], config: dict,
                                     seed: int, device: torch.device) -> tuple:
    """Create the original sampler and sample maps without consuming global RNG state."""
    loader = make_module1_loader_CODEX(samples, config, seed + 1, device.type == "cuda")
    maps = {
        condition: {sample_id: index for index, sample_id in enumerate(sorted(sample["sample_id"] for sample in samples if sample["condition"] == condition))}
        for condition in (0, 1)
    }
    return loader, maps


def prepare_module1_CODEX(samples: list[dict], system: Module1System, config: dict,
                          device: torch.device, training_data: tuple) -> dict:
    """Prepare the original CODEX optimizer and best-state monitor."""
    loader, maps = training_data
    optimizer = torch.optim.Adam(system.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    return {
        "system": system, "samples": samples, "config": config, "device": device,
        "loader": loader, "maps": maps, "optimizer": optimizer, "history": [],
        "n_genes": samples[0]["x"].shape[1],
        "best_monitor_loss": float("inf"), "best_epoch": 0,
        "best_state": None, "epochs_without_improvement": 0,
    }


def train_module1_epoch_CODEX(state: dict, epoch: int) -> bool:
    """Run one epoch and return whether the original patience rule has stopped."""
    system, samples, config, device = (state[key] for key in ("system", "samples", "config", "device"))
    loader, maps, optimizer = (state[key] for key in ("loader", "maps", "optimizer"))
    system.train()
    weights = schedule_CODEX(epoch)
    totals = {key: 0.0 for key in ("loss_total", "loss_local", "loss_control_adv", "loss_lupus_adv", "loss_cond")}
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        losses = batch_losses_CODEX(batch, system, maps, weights, config, device)
        losses["loss_total"].backward()
        if config.get("gradient_clip") is not None:
            torch.nn.utils.clip_grad_norm_(system.parameters(), float(config["gradient_clip"]))
        optimizer.step()
        for key in totals:
            totals[key] += float(losses[key].detach().cpu())
    monitor_loss = monitor_module1_CODEX(samples, system, config, device)
    is_best = monitor_loss < state["best_monitor_loss"] - float(config["min_delta"])
    if is_best:
        state["best_monitor_loss"] = monitor_loss
        state["best_epoch"] = epoch
        state["epochs_without_improvement"] = 0
        state["best_state"] = copy.deepcopy(system.state_dict())
    else:
        state["epochs_without_improvement"] += 1
    state["history"].append({
        "epoch": epoch,
        **{key: value / len(loader) for key, value in totals.items()},
        **weights,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "monitor_loss": monitor_loss,
        "is_best_checkpoint": is_best,
    })
    return state["epochs_without_improvement"] >= int(config["patience"])


def finish_module1_CODEX(state: dict, output_dir: Path) -> dict:
    """Restore the selected Module 1 state and save its original history."""
    state["system"].load_state_dict(state["best_state"])
    config, maps = state["config"], state["maps"]
    summary = {
        "epoch": state["best_epoch"],
        "best_epoch": state["best_epoch"],
        "stopping_epoch": state["history"][-1]["epoch"],
        "best_monitor_loss": state["best_monitor_loss"],
        "monitor_definition": "loss_local + 0.2 * loss_cond evaluated over the full training cohort without gradient updates",
        "n_control": len(maps[0]),
        "n_lupus": len(maps[1]),
        "n_genes": state["n_genes"],
        "config": config,
    }
    write_csv(pd.DataFrame(state["history"]), output_dir / "training_history.csv")
    return summary


def build_module1(samples: list[dict], n_genes: int, latent_dim: int | None = None,
                  device: torch.device | None = None, *, pooling: str | None = None,
                  lambda_grl: float | None = None) -> Module1System:
    """Initialize CODEX Module 1 once, using the current global RNG state."""
    from args.args_CODEX import args

    architecture = {
        "latent_dim": args.latent_dim if latent_dim is None else latent_dim,
        "pooling": args.pooling if pooling is None else pooling,
        "lambda_grl": args.lambda_grl if lambda_grl is None else lambda_grl,
    }
    counts = [len({s["sample_id"] for s in samples if s["condition"] == condition})
              for condition in (0, 1)]
    model = Module1System(n_genes, *counts, int(architecture["latent_dim"]),
                          architecture["pooling"], float(architecture["lambda_grl"])).to(
                              args.device if device is None else device)
    model._disco_architecture = architecture
    return model


def train_module1_CODEX(
    samples: list[dict], n_genes: int | None = None, config: dict | None = None,
    seed: int | None = None, device: torch.device | None = None,
    output_dir: Path | None = None, *, model: Module1System | None = None, latent_dim: int | None = None,
    pooling: str | None = None, batch_size_samples: int | None = None,
    num_workers: int | None = None, learning_rate: float | None = None,
    weight_decay: float | None = None, max_epochs: int | None = None,
    patience: int | None = None, min_delta: float | None = None,
    lambda_grl: float | None = None, tau: float | None = None,
    infonce_chunk_size: int | None = None, gradient_clip: float | None = None,
):
    """Train a supplied model, restore its best state, and save the history.

    Legacy calls without a model still construct and save the final checkpoint.
    Loader construction consumes no global random numbers; initialization remains
    before the first loader iteration, with no extra seed reset.
    """
    from args.args_CODEX import args, module1_config

    overrides = {key: value for key, value in locals().items()
                 if key in ("latent_dim", "pooling", "batch_size_samples", "num_workers",
                            "learning_rate", "weight_decay", "max_epochs", "patience",
                            "min_delta", "lambda_grl", "tau", "infonce_chunk_size",
                            "gradient_clip") and value is not None}
    config = {**module1_config(), **getattr(model, "_disco_architecture", {}),
              **(config or {}), **overrides}
    seed = args.seed + 100 if seed is None else seed
    device = (next(model.parameters()).device if model is not None else torch.device(args.device)) if device is None else device
    output_dir = Path(args.output_root) / "module1" if output_dir is None else Path(output_dir)
    training_data = make_module1_training_data_CODEX(samples, config, seed, device)
    created_model = model is None
    if created_model:
        model = build_module1(samples, n_genes, config["latent_dim"], device,
                              pooling=config["pooling"], lambda_grl=config["lambda_grl"])
    system = model
    state = prepare_module1_CODEX(samples, system, config, device, training_data)
    for epoch in tqdm(range(1, int(config["max_epochs"]) + 1), desc="Module 1"):
        if train_module1_epoch_CODEX(state, epoch):
            break
    summary = finish_module1_CODEX(state, output_dir)
    if created_model:
        torch.save({"state_dict": system.state_dict(), **summary}, output_dir / "final_model.pt")
    return system, summary
