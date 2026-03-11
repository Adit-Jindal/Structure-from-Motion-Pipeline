import numpy as np
import cv2

def enforce_rank2(E):
    U, S, Vt = np.linalg.svd(E)
    S[2] = 0
    return U @ np.diag(S) @ Vt

def estimate_E_all(pts1, pts2, K):
    # Estimate without rejecting outliers
    E, _ = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        threshold=1e9
    )
    return enforce_rank2(E)

def estimate_E_ransac(pts1, pts2, K, threshold, prob):
    print("Estimating Essential Matrix with RANSAC...")
    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        threshold=threshold,
        prob=prob
    )
    print(f"RANSAC found {mask.sum()} inliers out of {len(mask)} matches")
    E = enforce_rank2(E)
    return E, mask

def decompose_essential(E):
    U, _, Vt = np.linalg.svd(E)
    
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