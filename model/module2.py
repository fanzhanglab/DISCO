
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeAttention(nn.Module):
    """Route cell latents (B, N, D) to K shared trainable prototypes."""

    def __init__(self, latent_dim: int, prototype_dim: int, n_prototypes: int, temperature: float, topk_cells: int):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, prototype_dim) * 0.1)
        self.query = nn.Linear(prototype_dim, prototype_dim, bias=False)
        self.key = nn.Linear(latent_dim, prototype_dim, bias=False)
        self.value = nn.Linear(latent_dim, prototype_dim, bias=False)
        self.temperature = temperature
        self.topk_cells = topk_cells

    def _attention(self, z: torch.Tensor):
        """Return top-M attention and temperature-scaled similarity, both (B, K, N)."""
        queries = F.normalize(self.query(self.prototypes), dim=-1)
        keys = F.normalize(self.key(z), dim=-1)
        similarity = torch.einsum("kd,bnd->bkn", queries, keys) / self.temperature
        topk = min(self.topk_cells, similarity.shape[-1])
        values, indices = similarity.topk(topk, dim=-1)
        sparse_logits = torch.full_like(similarity, float("-inf"))
        sparse_logits.scatter_(-1, indices, values)
        return torch.softmax(sparse_logits, dim=-1), similarity

    def forward(self, z: torch.Tensor, x_processed: torch.Tensor) -> dict[str, torch.Tensor]:
        """Aggregate aligned (B, N, G) expression into (B, G, K) profiles.

        Also return routing arrays, projected cell values (B, N, P), pooled
        latent features (B, K, P) and global gene means (B, G).
        """
        attention, similarity = self._attention(z)
        cell_values = self.value(z)
        prototype_features = torch.einsum("bkn,bnd->bkd", attention, cell_values)
        mean = x_processed.mean(dim=1, keepdim=True)
        std = x_processed.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        x_pattern = (x_processed - mean) / std
        return {
            "attention": attention,
            "similarity": similarity,
            "cell_values": cell_values,
            "prototype_features": prototype_features,
            "m_pattern": torch.einsum("bkn,bng->bgk", attention, x_pattern),
            "m_abundance": torch.einsum("bkn,bng->bgk", attention, x_processed),
            "gene_global_mean": x_processed.mean(dim=1),
        }

    def diversity_loss(self) -> torch.Tensor:
        """Return mean squared off-diagonal cosine similarity of raw prototypes."""
        normalized = F.normalize(self.prototypes, dim=-1)
        cosine = normalized @ normalized.T
        mask = ~torch.eye(cosine.shape[0], device=cosine.device, dtype=torch.bool)
        return cosine[mask].square().mean()


class FeatureScaler(nn.Module):
    """Store per-feature training statistics as buffers for profile scaling."""

    def __init__(self, n_genes: int, n_prototypes: int):
        super().__init__()
        self.register_buffer("pattern_mean", torch.zeros(n_genes, n_prototypes))
        self.register_buffer("pattern_std", torch.ones(n_genes, n_prototypes))
        self.register_buffer("abundance_mean", torch.zeros(n_genes, n_prototypes))
        self.register_buffer("abundance_std", torch.ones(n_genes, n_prototypes))
        self.register_buffer("global_mean", torch.zeros(n_genes))
        self.register_buffer("global_std", torch.ones(n_genes))

    @torch.no_grad()
    def fit(self, pattern: torch.Tensor, abundance: torch.Tensor, global_mean: torch.Tensor) -> None:
        """Fit buffers from training profiles (S, G, K) and means (S, G)."""
        self.pattern_mean.copy_(pattern.mean(dim=0))
        self.pattern_std.copy_(pattern.std(dim=0, unbiased=False).clamp_min(1e-6))
        self.abundance_mean.copy_(abundance.mean(dim=0))
        self.abundance_std.copy_(abundance.std(dim=0, unbiased=False).clamp_min(1e-6))
        self.global_mean.copy_(global_mean.mean(dim=0))
        self.global_std.copy_(global_mean.std(dim=0, unbiased=False).clamp_min(1e-6))

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Preserve feature entries and add scaled (B, G, K) and (B, G) arrays."""
        return {
            **features,
            "m_pattern_scaled": (features["m_pattern"] - self.pattern_mean) / self.pattern_std,
            "m_abundance_scaled": (features["m_abundance"] - self.abundance_mean) / self.abundance_std,
            "gene_global_mean_scaled": (features["gene_global_mean"] - self.global_mean) / self.global_std,
        }


class Module2Model(nn.Module):
    """Classify tissues with a pattern-only linear head and additive contributions."""

    def __init__(self, n_genes: int, latent_dim: int, n_prototypes: int, prototype_dim: int, temperature: float, topk_cells: int):
        super().__init__()
        self.prototype_attention = PrototypeAttention(latent_dim, prototype_dim, n_prototypes, temperature, topk_cells)
        self.scaler = FeatureScaler(n_genes, n_prototypes)
        self.bias = nn.Parameter(torch.zeros(()))
        self.w_pattern = nn.Parameter(torch.zeros(n_genes, n_prototypes))

    def forward(self, z: torch.Tensor, x_processed: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return profiles, contributions (B, G, K)/(B, G), and logits (B,)."""
        features = self.scaler(self.prototype_attention(z, x_processed))
        gene_by_prototype = features["m_pattern_scaled"] * self.w_pattern
        gene_contribution = gene_by_prototype.sum(dim=-1)
        logits = self.bias + gene_contribution.sum(dim=-1)
        return {
            **features,
            "gene_by_prototype_contribution": gene_by_prototype,
            "gene_contribution": gene_contribution,
            "logits": logits,
        }

    def classifier_penalties(self):
        """Return scalar L1 and grouped-gene penalties for w_pattern (G, K)."""
        l1 = self.w_pattern.abs().sum()
        group = self.w_pattern.square().sum(dim=-1).add(1e-12).sqrt().sum()
        return l1, group


# Retain the original class name for existing imports and serialized models.
Baseline1 = Module2Model


def build_model(n_genes: int, latent_dim: int, config: dict) -> Module2Model:
    """Build Module2Model from feature/latent counts and the original config keys.

    Required keys are n_prototypes, prototype_dim, temperature and topk_cells.
    """
    return Module2Model(
        n_genes=n_genes,
        latent_dim=latent_dim,
        n_prototypes=int(config["n_prototypes"]),
        prototype_dim=int(config["prototype_dim"]),
        temperature=float(config["temperature"]),
        topk_cells=int(config["topk_cells"]),
    )
