import numpy as np
from structure import MapPoint

def project_point(P, X):
    X_h = np.append(X, 1) if X.shape[0] == 3 else X
    x = P @ X_h
    x = x / x[2]
    return x[:2]


def mean_reprojection_error(points,P_list,pts_list):
    total = 0
    count = 0
    for X,p1,p2 in zip(points,pts_list[0],pts_list[1]):
        if (isinstance(X, MapPoint)):
            X = X.position
        Xh = X
        for P,p in zip(P_list,[p1,p2]):
            proj = project_point(P,Xh)
            total += np.linalg.norm(proj-p)
            count += 1

    return total/count

def compute_mean_reproj_error(map_points, camera_poses, K):
    Ps = {}
    for fidx, (R_, t_) in camera_poses.items():
        Ps[fidx] = K @ np.hstack((R_, t_.reshape(3, 1)))

    errors = []
    for mp in map_points:
        for (fidx, pt2d) in mp.observations:
            if fidx not in Ps:
                continue
            P = Ps[fidx]
            proj = project_point(P, mp.position)
            errors.append(float(np.linalg.norm(proj - pt2d)))

    return float(np.mean(errors)) if errors else float('nan')




def refine_point(X_init, P_list, pts, n_iter=10):
    """
    Refine a 3D point using Gauss-Newton optimization to minimize reprojection error.
    This function is called for each point.
    """
    X = X_init[:3].copy().astype(np.float64)  # Use non-homogeneous coordinates for optimization

    for _ in range(n_iter):
        # 1. Compute residuals and Jacobian
        residuals = []
        J_list = []
        X_h = np.append(X, 1)

        valid_projections = False
        for P, p_obs in zip(P_list, pts):
            # Project point
            x_proj = P @ X_h
            u, v, w = x_proj

            # Skip points behind the camera
            if w <= 1e-9:
                continue

            valid_projections = True
            p_proj = x_proj[:2] / w

            # Residual for this view
            residuals.extend(p_proj - p_obs)

            # Jacobian of projection function w.r.t. X = (x, y, z)
            du_dX, dv_dX, dw_dX = P[0, :3], P[1, :3], P[2, :3]
            J_proj_row1 = (w * du_dX - u * dw_dX) / (w**2)
            J_proj_row2 = (w * dv_dX - v * dw_dX) / (w**2)
            J_list.append(np.vstack([J_proj_row1, J_proj_row2]))

        if not valid_projections or not J_list:
            return X

        J = np.vstack(J_list)
        # 2. Solve for update step delta using least squares
        delta = np.linalg.lstsq(J, -np.array(residuals), rcond=None)[0]

        # 3. Update parameters
        X += delta
        if np.linalg.norm(delta) < 1e-6:
            break

    return X


def colmap_mean_reprojection_error(reconstruction):
    errors = []

    for point3D in reconstruction.points3D.values():
        if point3D.error > 0:
            errors.append(point3D.error)

    mean_error = np.mean(errors)
    print(f"Mean Reprojection Error: {mean_error:.4f} pixels")

    return mean_error