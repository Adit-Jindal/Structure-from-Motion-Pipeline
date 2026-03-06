import numpy as np

def decompose_essential(E):
    U, S, Vt = np.linalg.svd(E)
    
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt

    W = np.array([
        [0,-1,0],
        [1,0,0],
        [0,0,1]
    ])
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:,2]

    poses = [
        (R1, t),
        (R1,-t),
        (R2, t),
        (R2,-t)
    ]
    return poses

def count_positive_depth(points3D, R, t): # chierality test
    count = 0
    for X in points3D:
        X_cam1 = X[:3]
        X_cam2 = R @ X_cam1 + t
        if X_cam1[2] > 0 and X_cam2[2] > 0:
            count += 1
    return count