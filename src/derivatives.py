import numpy as np
from numpy import linalg as LA


def gradient_norm_sobel(img: np.ndarray, x: int, y: int) -> float:
    """
    Sobel filter to approximate derivaties.
    """
    dl_dx = 0.25 * (
        img[x - 1, y - 1] * -1
        - 2 * img[x - 1, y]
        - 1 * img[x - 1, y + 1]
        + 1 * img[x + 1, y - 1]
        + 2 * img[x + 1, y]
        + 1 * img[x + 1, y + 1]
    )
    dl_dy = 0.25 * (
        img[x - 1, y - 1] * -1
        - 2 * img[x, y - 1]
        - 1 * img[x + 1, y - 1]
        + 1 * img[x - 1, y + 1]
        + 2 * img[x, y + 1]
        + 1 * img[x + 1, y + 1]
    )
    # dl_dy = img[x, y] - img[x, y - 1]
    gradient = np.array([dl_dx, dl_dy])
    return LA.norm(gradient, ord=2)
