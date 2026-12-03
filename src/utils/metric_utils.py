import numpy as np


def check_unique(items: np.ndarray) -> bool:
    sorted_rows = np.sort(items, axis=1)

    return ~np.any(sorted_rows[:, 1:] == sorted_rows[:, :-1], axis=1).any()
