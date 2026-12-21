import numpy as np
import torch
import torch.nn as nn

class TimeEncoder(nn.Module):
    def __init__(self, time_dim: int, parameter_requires_grad: bool = True):
        super().__init__()

        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)
        frequencies = 1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)
        self.w.weight = nn.Parameter(torch.from_numpy(frequencies).reshape(time_dim, -1))
        self.w.bias = nn.Parameter(torch.zeros(time_dim))

        if not parameter_requires_grad:
            self.w.weight.requires_grad = False
            self.w.bias.requires_grad = False

    def forward(self, timestamps: torch.Tensor):
        timestamps = timestamps.unsqueeze(dim=2)
        return torch.cos(self.w(timestamps))


