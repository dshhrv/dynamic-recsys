import optuna
import numpy as np
from pathlib import Path
import os
import torch

from abc import abstractmethod


def save_weights(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    torch.save(
        {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        temporary_path,
    )
    os.replace(temporary_path, path)


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu"))


class BaseModel:
    def __init__(self, name: str, *args, **kwargs):
        self.name = name

    def __str__(self):
        return self.name

    @abstractmethod
    def fit(self, train_dataset, val_dataset):
        pass
    
    @abstractmethod
    def predict(self, dataset, top_n: int) -> np.ndarray:
        pass
    
    @abstractmethod
    def save_checkpoint(self, path: str):
        pass
    
    @abstractmethod
    def load_checkpoint(self, path: str):
        pass

    def suggest_additional_params(self) -> dict:
        return {}


class BaseMetric:
    def __init__(self, name: str, *args, **kwargs):
        self.name = name

    def __str__(self):
        return self.name

    @abstractmethod
    def __call__(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        pass
