from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class LSA(nn.Module):
    """
    Locality Self-Attention (LSA).

    Computes attention as:
        z = softmax(m ⊙ (q k^T * scale)) v
    where m = J_n - ∞ I_n suppresses self-token attention and `scale` is a
    learnable temperature parameter (1 / sqrt(γ)).
    """

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, num_patches: int = 65):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = nn.Parameter(torch.tensor(dim_head ** -0.5))

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

        # Register self-masking diagonal buffer so it moves automatically with the module device
        self.register_buffer("mask", torch.eye(num_patches).bool())

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | torch.Tensor:
        b, n, _, h = *x.shape, self.heads
        if n > self.mask.size(0):
            raise ValueError(f"Sequence length {n} exceeds registered LSA mask size {self.mask.size(0)}.")

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        dots.masked_fill_(self.mask[:n, :n], float("-inf"))

        attn = F.softmax(dots, dim=-1)
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        projected = self.to_out(out)

        if return_attention:
            return projected, attn
        return projected


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0, num_patches: int = 65):
        super().__init__()
        self.attn = LSA(dim, heads=heads, dim_head=dim_head, dropout=dropout, num_patches=num_patches)
        self.ff = FeedForward(dim, mlp_dim, dropout=dropout)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        if return_attention:
            attn_out, attn_weights = self.attn(self.ln1(x), return_attention=True)
            x = x + attn_out
            x = x + self.ff(self.ln2(x))
            return x, attn_weights
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class ViT_Backbone(nn.Module):
    """Vision Transformer backbone with Locality Self-Attention blocks."""

    def __init__(
        self,
        *,
        image_size: int,
        patch_size: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        channels: int = 3,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("Image dimensions must be divisible by the patch size.")

        num_patches = (image_size // patch_size) ** 2
        patch_dim = channels * (patch_size ** 2)
        seq_len = num_patches + 1  # +1 for CLS token

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=patch_size, p2=patch_size),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = nn.Sequential(
            *[
                TransformerBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                    num_patches=seq_len,
                )
                for _ in range(depth)
            ]
        )

        self.to_latent = nn.Identity()

    def forward(self, img: torch.Tensor, return_attention: bool = False):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, : (n + 1)]
        x = self.dropout(x)

        last_attn = None
        if return_attention:
            for idx, block in enumerate(self.transformer):
                if idx == len(self.transformer) - 1:
                    x, last_attn = block(x, return_attention=True)
                else:
                    x = block(x)
        else:
            x = self.transformer(x)

        cls_repr = self.to_latent(x[:, 0])
        if return_attention:
            return cls_repr, last_attn
        return cls_repr
