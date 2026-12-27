import cv2
import numpy as np
from numpy import linalg as LA

CUBES_FILEPATH = "data/cubes.png"
EDGES_OUTPUT_FILEPATH = "assets/edges.png"
EDGE_GRADIENT_THRESHOLD = 10


def gradient_norm(img: np.ndarray, x: int, y: int) -> float:
    """
    Linear approximation of a derivative using discrete differences.

    The detection of edges is shifted by 1 pixel -- use Sobel filter
    remedy.
    """
    dl_dx = img[x, y] - img[x - 1, y]
    dl_dy = img[x, y] - img[x, y - 1]
    gradient = np.array([dl_dx, dl_dy])
    return LA.norm(gradient, ord=2)


def is_edge_pixel(img: np.ndarray, x: int, y: int, gradient_func) -> bool:
    return gradient_func(img, x, y) < EDGE_GRADIENT_THRESHOLD


def extract_edges(img: np.ndarray, gradient_func) -> np.ndarray:
    edges = np.zeros(img.shape)
    for x in range(1, img.shape[0] - 1):
        for y in range(1, img.shape[1] - 1):
            edges[x, y] = is_edge_pixel(img, x, y, gradient_func)

    return edges


def main():
    image = cv2.imread(CUBES_FILEPATH)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Grayscale", gray_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    gray_image = np.array(gray_image, dtype=np.int8)

    edges = extract_edges(gray_image, gradient_norm)

    cv2.imwrite(EDGES_OUTPUT_FILEPATH, 255 * edges)

    cv2.imshow("Edges", edges)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
