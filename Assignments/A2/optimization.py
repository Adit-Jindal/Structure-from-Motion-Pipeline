import numpy as np
import cv2
from structure import MapPoint
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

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

def bundle_adjustment(camera_poses, plot_points, K):
    camera_indices = []
    point_indices = []
    points_2d = []
    
    fidx_to_cidx = {fidx: i for i, fidx in enumerate(camera_poses.keys())}
    cidx_to_fidx = {i: fidx for i, fidx in enumerate(camera_poses.keys())}
    
    n_cameras = len(camera_poses)
    n_points = len(plot_points)
    
    camera_params = np.zeros((n_cameras, 6))
    for i, fidx in cidx_to_fidx.items():
        R, t = camera_poses[fidx]
        rvec, _ = cv2.Rodrigues(R)
        camera_params[i, :3] = rvec.flatten()
        camera_params[i, 3:6] = t.flatten()
        
    points_3d = np.zeros((n_points, 3))
    for j, mp in enumerate(plot_points):
        points_3d[j] = mp.position
        for fidx, pt2d in mp.observations:
            if fidx in fidx_to_cidx:
                camera_indices.append(fidx_to_cidx[fidx])
                point_indices.append(j)
                points_2d.append(pt2d)
                
    camera_indices = np.array(camera_indices, dtype=int)
    point_indices = np.array(point_indices, dtype=int)
    points_2d = np.array(points_2d, dtype=float)
    
    x0 = np.hstack((camera_params.flatten(), points_3d.flatten()))
    
    m = camera_indices.size * 2
    n = n_cameras * 6 + n_points * 3
    A = lil_matrix((m, n), dtype=int)

    i = np.arange(camera_indices.size)
    for s in range(6):
        A[2 * i, camera_indices * 6 + s] = 1
        A[2 * i + 1, camera_indices * 6 + s] = 1

    for s in range(3):
        A[2 * i, n_cameras * 6 + point_indices * 3 + s] = 1
        A[2 * i + 1, n_cameras * 6 + point_indices * 3 + s] = 1
        
    def fun(x, n_cameras, n_points, camera_indices, point_indices, points_2d, K):
        camera_params = x[:n_cameras * 6].reshape((n_cameras, 6))
        points_3d = x[n_cameras * 6:].reshape((n_points, 3))
        
        rvecs = camera_params[camera_indices, :3]
        tvecs = camera_params[camera_indices, 3:6]
        pts3d_obs = points_3d[point_indices]
        
        pts2d_proj = np.zeros_like(points_2d)
        
        for idx in range(n_cameras):
            mask = camera_indices == idx
            if not np.any(mask):
                continue
            proj, _ = cv2.projectPoints(pts3d_obs[mask], rvecs[idx], tvecs[idx], K, None)
            pts2d_proj[mask] = proj.reshape(-1, 2)
            
        return (pts2d_proj - points_2d).flatten()
        
    print("Running Bundle Adjustment...")
    res = least_squares(fun, x0, jac_sparsity=A, verbose=2, x_scale='jac', ftol=1e-4, method='trf',
                        args=(n_cameras, n_points, camera_indices, point_indices, points_2d, K))
                        
    opt_camera_params = res.x[:n_cameras * 6].reshape((n_cameras, 6))
    opt_points_3d = res.x[n_cameras * 6:].reshape((n_points, 3))
    
    for i, fidx in cidx_to_fidx.items():
        rvec = opt_camera_params[i, :3]
        t = opt_camera_params[i, 3:6]
        R, _ = cv2.Rodrigues(rvec)
        camera_poses[fidx] = (R, t)
        
    for j, mp in enumerate(plot_points):
        mp.position = opt_points_3d[j]

    return camera_poses, plot_points