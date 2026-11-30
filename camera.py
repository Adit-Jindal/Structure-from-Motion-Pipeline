import numpy as np

def initialize_intrinsics(W, H):
    fx = fy = 0.7 * W
    cx = W / 2
    cy = H / 2

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    return K