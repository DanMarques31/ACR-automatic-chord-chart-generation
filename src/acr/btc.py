"""BTC com dois ramos direcionais, inspirado em Park et al. (ISMIR 2019)."""
import math
from dataclasses import dataclass
import torch
from torch import nn


@dataclass(frozen=True)
class BTCConfig:
    hidden_size: int = 128
    layers: int = 8
    heads: int = 4
    dropout: float = 0.2
    context: int = 6


def directional_mask(length, future_blocked, device=None):
    """True bloqueia atenção; a diagonal permanece visível nos dois sentidos."""
    grid = torch.ones((length, length), dtype=torch.bool, device=device)
    return torch.triu(grid, diagonal=1) if future_blocked else torch.tril(grid, diagonal=-1)


def positional_encoding(length, channels, device=None):
    if channels < 4 or channels % 2:
        raise ValueError('Canais posicionais devem ser pares e maiores que dois')
    positions = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1)
    inv = torch.exp(torch.arange(channels // 2, dtype=torch.float32, device=device)
                    * (-math.log(10000.0) / (channels // 2 - 1)))
    return torch.cat((torch.sin(positions * inv), torch.cos(positions * inv)), dim=-1)


class DirectionalBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n = cfg.hidden_size
        self.norm_attention = nn.LayerNorm(n, eps=1e-6)
        self.attention = nn.MultiheadAttention(n, cfg.heads, dropout=cfg.dropout,
                                              batch_first=True, bias=False)
        self.norm_conv = nn.LayerNorm(n, eps=1e-6)
        self.conv = nn.Sequential(nn.Conv1d(n, n, 3, padding=1), nn.ReLU(),
                                  nn.Dropout(cfg.dropout), nn.Conv1d(n, n, 3, padding=1))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, mask):
        norm = self.norm_attention(x)
        attention, _ = self.attention(norm, norm, norm, attn_mask=mask, need_weights=False)
        x = self.dropout(x + attention)
        conv = self.conv(self.norm_conv(x).transpose(1, 2)).transpose(1, 2)
        return self.dropout(x + conv)


class BidirectionalLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.past = DirectionalBlock(cfg)
        self.future = DirectionalBlock(cfg)
        self.fuse = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size)

    def forward(self, x):
        n = x.size(1)
        a = self.past(x, directional_mask(n, True, x.device))
        b = self.future(x, directional_mask(n, False, x.device))
        return self.fuse(torch.cat((a, b), dim=-1))


class BTC(nn.Module):
    def __init__(self, output_classes, config=BTCConfig()):
        super().__init__()
        self.config = config
        self.input_dropout = nn.Dropout(config.dropout)
        self.embedding = nn.Linear(144, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(BidirectionalLayer(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.classifier = nn.Linear(config.hidden_size, output_classes)

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != 144:
            raise ValueError('Esperado [batch, 144, frames]')
        x = self.embedding(self.input_dropout(x.transpose(1, 2)))
        x = x + positional_encoding(x.size(1), x.size(2), x.device).to(x.dtype)
        for layer in self.layers:
            x = layer(x)
        return self.classifier(self.norm(x)).transpose(1, 2)
