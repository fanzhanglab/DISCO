

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CellExpressionEncoder(nn.Module):
    """Map molecular profiles (..., n_genes) to (..., d_model) cell features."""

    def __init__(self, n_genes: int, d_model: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_genes, 128), nn.ReLU(), nn.Linear(128, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return cell embeddings in the input cell order."""
        return self.net(x)


class DistanceAwareGATLayer(nn.Module):
    """Apply distance-aware neighbor attention to one tissue (batch size 1)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.W_q = nn.Linear(d_in, d_out, bias=False)
        self.W_k = nn.Linear(d_in, d_out, bias=False)
        self.W_v = nn.Linear(d_in, d_out, bias=False)
        self.dist_proj = nn.Linear(1, d_out, bias=False)
        self.attn_score = nn.Linear(d_out, 1, bias=False)

    def forward(self, h: torch.Tensor, knn_idx: torch.Tensor, knn_dist: torch.Tensor) -> torch.Tensor:
        """Use (1, N, K) graph arrays to return (1, N, d_out) features."""
        q, k, v = self.W_q(h), self.W_k(h), self.W_v(h)
        neighbor_idx = knn_idx[0]
        k_neighbors = k[0][neighbor_idx].unsqueeze(0)
        v_neighbors = v[0][neighbor_idx].unsqueeze(0)
        distance_features = self.dist_proj(knn_dist.unsqueeze(-1))
        scores = self.attn_score(torch.tanh(q.unsqueeze(2) + k_neighbors - distance_features)).squeeze(-1)
        attention = torch.softmax(scores, dim=-1)
        return torch.sum(attention.unsqueeze(-1) * v_neighbors, dim=2)


class SpatialGATEncoder(nn.Module):
    """Refine cell features with two residual GAT, LayerNorm and ReLU stages."""

    def __init__(self, d_model: int = 64):
        super().__init__()
        self.gat1 = DistanceAwareGATLayer(d_model, d_model)
        self.gat2 = DistanceAwareGATLayer(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h0: torch.Tensor, knn_idx: torch.Tensor, knn_dist: torch.Tensor) -> torch.Tensor:
        """Return spatial embeddings with the same (1, N, d_model) shape."""
        h1 = F.relu(self.norm1(h0 + self.gat1(h0, knn_idx, knn_dist)))
        return F.relu(self.norm2(h1 + self.gat2(h1, knn_idx, knn_dist)))


class Module1Encoder(nn.Module):
    """Combine the expression MLP with the two-stage spatial encoder."""

    def __init__(self, n_genes: int, d_model: int):
        super().__init__()
        self.cell_encoder = CellExpressionEncoder(n_genes, d_model)
        self.spatial_encoder = SpatialGATEncoder(d_model)

    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor, knn_dist: torch.Tensor):
        """Return initial features, spatial features and the same spatial tensor as Z."""
        h0 = self.cell_encoder(x)
        spatial = self.spatial_encoder(h0, knn_idx, knn_dist)
        return h0, spatial, spatial


class AttentionMILPooling(nn.Module):
    """Pool (B, N, d_model) embeddings using gated cell attention."""

    def __init__(self, d_model: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.V = nn.Linear(d_model, hidden_dim)
        self.U = nn.Linear(d_model, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1)

    def forward(self, z: torch.Tensor, return_attention: bool = False):
        """Return (B, d_model) pooled features and optionally (B, N) weights."""
        hidden = torch.tanh(self.V(z)) * torch.sigmoid(self.U(z))
        attention = torch.softmax(self.w(hidden).squeeze(-1), dim=1)
        pooled = torch.sum(attention.unsqueeze(-1) * z, dim=1)
        return (pooled, attention) if return_attention else pooled


class ConditionClassifier(nn.Module):
    """Map pooled tissue features through a hidden layer to condition logits."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Return one unsquashed logit per tissue from (B, d_model) features."""
        return self.net(u).squeeze(-1)


class Module1Model(nn.Module):
    """Encode one tissue, pool its cells and predict its auxiliary condition logit."""

    def __init__(self, n_genes: int, d_model: int):
        super().__init__()
        self.encoder = Module1Encoder(n_genes, d_model)
        self.pooling = AttentionMILPooling(d_model)
        self.classifier = ConditionClassifier(d_model)

    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor, knn_dist: torch.Tensor, return_attention: bool = False):
        """Return h0, spatial, Z, pooled features, logits and optional cell attention."""
        h0, spatial, z = self.encoder(x, knn_idx, knn_dist)
        u, attention = self.pooling(z, return_attention=True)
        logits = self.classifier(u)
        return (h0, spatial, z, u, logits, attention) if return_attention else (h0, spatial, z, u, logits)


class GradientReversalFunction(torch.autograd.Function):
    """Pass features unchanged forward and multiply input gradients by -strength."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, strength: float):
        """Store the reversal strength and return a view of the input tensor."""
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        """Return the reversed feature gradient and no gradient for strength."""
        return -ctx.strength * gradient, None


class SampleDiscriminator(nn.Module):
    """Predict within-condition tissue identity through gradient reversal."""

    def __init__(self, d_model: int, n_samples: int, lambda_grl: float):
        super().__init__()
        self.lambda_grl = lambda_grl
        self.net = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, n_samples))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return (..., n_samples) identity logits from (..., d_model) features."""
        return self.net(GradientReversalFunction.apply(z, self.lambda_grl))


class Module1System(nn.Module):
    """Hold the encoder model and separate control/positive-condition discriminators.

    Retains the Xenium n_disease keyword; CODEX names that argument n_ad.
    The pooling argument remains unused, as in both original constructors.
    """

    def __init__(self, n_genes: int, n_control: int, n_disease: int, d_model: int, pooling: str, lambda_grl: float):
        super().__init__()
        self.model = Module1Model(n_genes, d_model)
        self.control_disc = SampleDiscriminator(d_model, n_control, lambda_grl)
        self.ad_disc = SampleDiscriminator(d_model, n_disease, lambda_grl)

    def forward(self, *args, **kwargs):
        """Delegate to Module1Model; discriminators are called separately."""
        return self.model(*args, **kwargs)
