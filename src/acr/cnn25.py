"""CNN temporal compacta do piloto; não define o modelo de vocabulário amplo."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CNNConfig:
    channels: tuple = (32, 64, 32)
    kernel_size: int = 5
    dropout: float = .1

    def __post_init__(self):
        if not self.channels or min(self.channels) <= 0 or self.kernel_size <= 0 or self.kernel_size % 2 != 1:
            raise ValueError('Canais positivos e kernel ímpar são necessários')
        if not 0 <= self.dropout < 1:
            raise ValueError('Dropout fora de [0,1)')

    @property
    def context(self):
        return len(self.channels)*(self.kernel_size-1)//2


class TemporalCNN25(nn.Module):
    def __init__(self, config=None, input_channels=12, output_classes=25):
        super().__init__()
        self.config = config or CNNConfig()
        if input_channels <= 0 or output_classes <= 1:
            raise ValueError('Dimensões de entrada/saída inválidas')
        self.input_channels = input_channels
        self.output_classes = output_classes
        layers, inputs = [], input_channels
        for width in self.config.channels:
            layers.extend([nn.Conv1d(inputs, width, self.config.kernel_size,
                                     padding=self.config.kernel_size//2),
                           nn.ReLU(), nn.Dropout(self.config.dropout)])
            inputs = width
        layers.append(nn.Conv1d(inputs, output_classes, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError('Entrada deve ter dimensões batch × canais × tempo')
        return self.network(x)

    def probabilities(self, x):
        return torch.softmax(self(x), dim=1)


def masked_cross_entropy(logits, target, mask):
    """Média sobre frames válidos; índices negativos não podem ser supervisionados."""
    if logits.ndim != 3 or logits.shape[1] < 2 or target.shape != mask.shape or target.shape != (logits.shape[0], logits.shape[2]):
        raise ValueError('Dimensões incompatíveis na perda')
    if mask.dtype != torch.bool:
        raise ValueError('Máscara deve ser booleana')
    selected = target[mask]
    if not selected.numel():
        return logits.sum()*0
    if ((selected < 0) | (selected >= logits.shape[1])).any():
        raise ValueError('Alvo inválido marcado como válido')
    return F.cross_entropy(logits.permute(0, 2, 1)[mask], selected)
