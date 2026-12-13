import torch
import numpy as np


class TimeEncode(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()

        self.dimension = dimension
        self.w = torch.nn.Linear(1, dimension)
        self.register_buffer("time_scale", torch.tensor(1_000_000.0))

        weights = 1 / 10 ** np.linspace(0, 9, dimension)
        self.w.weight = torch.nn.Parameter(
            torch.from_numpy(weights).float().reshape(dimension, -1) * self.time_scale
        )
        self.w.bias = torch.nn.Parameter(torch.zeros(dimension).float())

    def forward(self, t):
        t = (t / self.time_scale).unsqueeze(dim=2)
        output = torch.cos(self.w(t))
        return output

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        scale_key = prefix + "time_scale"
        weight_key = prefix + "w.weight"
        if scale_key not in state_dict:
            if weight_key in state_dict:
                state_dict[weight_key] = state_dict[weight_key] * self.time_scale.to(state_dict[weight_key])
            state_dict[scale_key] = self.time_scale.detach().cpu()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
