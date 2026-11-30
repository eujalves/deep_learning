"""Modelos de previsão de nota.

- MFBaseline: fatoração de matrizes clássica (produto escalar + vieses). Linha de base honesta,
  já que Rendle et al. (2020) mostram que ela costuma empatar com o NCF.
- HybridNCF: Neural Collaborative Filtering (He et al., 2017) híbrido. Concatena embedding do
  usuário, embedding do filme e a projeção do multi-hot de gêneros, e passa por camadas densas.
  Os gêneros existem desde o primeiro dia, então ajudam no cold start de filmes novos.
"""
from __future__ import annotations

import torch
from torch import nn


class MFBaseline(nn.Module):
    def __init__(self, n_users: int, n_items: int, emb_dim: int = 32, global_mean: float = 3.5):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        self.register_buffer("mu", torch.tensor(float(global_mean)))
        for emb in (self.user_emb, self.item_emb):
            nn.init.normal_(emb.weight, std=0.05)
        for b in (self.user_bias, self.item_bias):
            nn.init.zeros_(b.weight)

    def forward(self, u: torch.Tensor, i: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        dot = (self.user_emb(u) * self.item_emb(i)).sum(dim=1)
        return dot + self.user_bias(u).squeeze(1) + self.item_bias(i).squeeze(1) + self.mu


class HybridNCF(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_genres: int, emb_dim: int = 32,
                 genre_dim: int = 16, hidden: tuple[int, ...] = (64, 32), dropout: float = 0.2,
                 global_mean: float = 3.5):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.genre_proj = nn.Linear(n_genres, genre_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)

        layers: list[nn.Module] = []
        in_dim = 2 * emb_dim + genre_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)
        self.register_buffer("mu", torch.tensor(float(global_mean)))

    def forward(self, u: torch.Tensor, i: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_emb(u), self.item_emb(i), torch.relu(self.genre_proj(g))], dim=1)
        return self.mlp(x).squeeze(1) + self.mu
