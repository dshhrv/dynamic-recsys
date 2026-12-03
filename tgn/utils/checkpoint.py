from contextlib import nullcontext

import torch


class _MPSReplay:
    def __init__(self):
        self.forward_rng = torch.mps.get_rng_state().clone()

    def __enter__(self):
        self.current_rng = torch.mps.get_rng_state()
        torch.mps.set_rng_state(self.forward_rng)

    def __exit__(self, *exc):
        torch.mps.set_rng_state(self.current_rng)


def checkpoint_contexts(device):
    return nullcontext(), _MPSReplay() if device.type == "mps" else nullcontext()
