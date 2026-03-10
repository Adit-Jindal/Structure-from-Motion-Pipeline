import numpy as np
from scipy.optimize import least_squares

def project_point(P, X):
    x = P @ X
    x = x / x[2]
    return x[:2]

def reprojection_error(X, P_list, pts):
    X_h = np.append(X,1)
    residuals = []

    for P,p in zip(P_list, pts):
        proj = project_point(P, X_h)
        residuals.extend(proj - p)
    return residuals

def refine_point(X_init, P_list, pts):
    res = least_squares(
        reprojection_error,
        X_init[:3],
        args=(P_list, pts),
        max_nfev=10
    )
    X = np.append(res.x,1)
    return X

def mean_reprojection_error(points,P_list,pts_list):
    total = 0
    count = 0
    for X,p1,p2 in zip(points,pts_list[0],pts_list[1]):
        Xh = X
        for P,p in zip(P_list,[p1,p2]):
            proj = project_point(P,Xh)
            total += np.linalg.norm(proj-p)
            count += 1

    return total/count


def colmap_mean_reprojection_error(reconstruction):
    errors = []

    for point3D in reconstruction.points3D.values():
        if point3D.error > 0:
            errors.append(point3D.error)

    mean_error = np.mean(errors)
    print(f"Mean Reprojection Error: {mean_error:.4f} pixels")

    return mean_error