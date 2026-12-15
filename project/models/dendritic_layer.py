from typing import Tuple
import torch
import torch.nn as nn


class FeatureNormalization(nn.Module):
    """
    Learnable per-feature normalization layer η(x):
        η(x) = ((x - μ) / sqrt(σ² + ε)) * θ + λ
    Mimics homeostatic synaptic scaling across dendritic inputs.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.theta = nn.Parameter(torch.ones(dim))
        self.lambda_param = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.theta + self.lambda_param


class DendriticLayer(nn.Module):
    """
    Bio-inspired Dendritic Neural Network classifier layer:
      1. Feature Normalization η(x)
      2. Synapse Layer: linear synaptic weighting per class & dendritic branch
      3. Dendrite Layer: branch normalization η(.) and sigmoid activation δ(.)
      4. Soma Layer: hierarchical aggregation over branches and features
    """

    def __init__(self, input_dim: int, num_classes: int, num_branches: int = 16):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_branches = num_branches

        # Synapse weights: (num_classes, num_branches, input_dim)
        self.w = nn.Parameter(torch.randn(num_classes, num_branches, input_dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(num_classes, num_branches, input_dim))

        self.feature_norm = FeatureNormalization(input_dim)
        self.branch_norm = FeatureNormalization(input_dim)

    def forward(
        self, x: torch.Tensor, return_branch_activations: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)

        # 1. Input feature normalization η(x): (batch, input_dim)
        x_eta = self.feature_norm(x)

        # 2. Synapse interaction: (batch, num_classes, num_branches, input_dim)
        synapse_out = self.w.unsqueeze(0) * x_eta.unsqueeze(1).unsqueeze(1) + self.b.unsqueeze(0)

        # 3. Branch normalization & nonlinear activation δ
        flat_synapse = synapse_out.reshape(-1, self.input_dim)
        norm_synapse = self.branch_norm(flat_synapse)
        activated = torch.sigmoid(norm_synapse).view(
            batch_size, self.num_classes, self.num_branches, self.input_dim
        )

        # Per-branch energy: (batch, num_classes, num_branches)
        branch_sums = activated.sum(dim=3)

        # 4. Soma aggregation over branches: (batch, num_classes)
        out = branch_sums.sum(dim=2)

        if return_branch_activations:
            return out, branch_sums
        return out


class DendriticClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, num_branches: int = 16):
        super().__init__()
        self.dendritic = DendriticLayer(input_dim, num_classes, num_branches)

    def forward(self, x: torch.Tensor, return_branch_activations: bool = False):
        return self.dendritic(x, return_branch_activations=return_branch_activations)
