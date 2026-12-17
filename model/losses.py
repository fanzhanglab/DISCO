"""Core spatial contrastive loss shared by the Xenium and CODEX sources."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def exact_local_spatial_infonce(z: torch.Tensor, knn_idx: torch.Tensor, tau: float, chunk_size: int, use_checkpoint: bool = True) -> torch.Tensor:
    """Return scalar spatial InfoNCE for one tissue's Z and neighbor indices.

    Inputs have shapes (1, N, D) and (1, N, K). Sum positive-neighbor mass
    against all nonself cells using chunked logsumexp and optional checkpointing.
    """
    z = F.normalize(z.squeeze(0), p=2, dim=-1)
    neighbors = knn_idx.squeeze(0)
    n_cells = z.shape[0]
    total = torch.zeros((), device=z.device, dtype=z.dtype)
    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)

        def chunk_sum(normalized_z: torch.Tensor, start_index: int = start, stop_index: int = stop):
            logits = normalized_z[start_index:stop_index] @ normalized_z.T / tau
            rows = torch.arange(stop_index - start_index, device=normalized_z.device)
            logits[rows, torch.arange(start_index, stop_index, device=normalized_z.device)] = -torch.inf
            positive_logits = logits.gather(1, neighbors[start_index:stop_index])
            return -(torch.logsumexp(positive_logits, dim=1) - torch.logsumexp(logits, dim=1)).sum()

        total = total + (checkpoint(chunk_sum, z, use_reentrant=False) if use_checkpoint else chunk_sum(z))
    return total / n_cells


def prototype_consistency_loss(attention: torch.Tensor, cell_values: torch.Tensor, keep_fraction: float) -> torch.Tensor:
    """Return pooled-feature MSE from two independent cell-retention masks.

    attention is (B, K, N), cell_values is (B, N, P); each (B, N) mask is
    shared across prototypes, and surviving attention is renormalized.
    """
    batch, _, n_cells = attention.shape
    masks = [(torch.rand(batch, n_cells, device=attention.device) < keep_fraction).float() for _ in range(2)]
    views = []
    for mask in masks:
        routed = attention * mask[:, None, :]
        routed = routed / routed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        views.append(torch.einsum("bkn,bnd->bkd", routed, cell_values))
    return F.mse_loss(views[0], views[1])
