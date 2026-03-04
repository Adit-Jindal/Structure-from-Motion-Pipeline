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
    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        threshold=threshold,
        prob=prob
    )
    E = enforce_rank2(E)
    return E, mask