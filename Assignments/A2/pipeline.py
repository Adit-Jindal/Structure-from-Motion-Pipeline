import cv2
import numpy as np
from features import *
from structure import *


def frame_to_pt_n_pose(feature1, feature2, K):
    kp1, des1 = feature1
    kp2, des2 = feature2
    matches = match_features(des1, des2)
    R, t, pts1, pts2 = compute_pose(kp1, kp2, matches, K)
    points3D = list(triangulate_points(pts1, pts2, K, R, t))
    return R, t, points3D, matches

def img_reg(kp, des, sfm_map, K):
    if len(sfm_map.plot_points) == 0:
        return None, None, None, None
        
    map_des = np.array([pt.descriptors[-1] for pt in sfm_map.plot_points])
    matches_map = match_features(des, map_des, ratio_thresh=0.8)
    
    if len(matches_map) < 6:
        return None, None, None, None
        
    pts3D = []
    pts2D = []
    for m in matches_map:
        pts2D.append(kp[m.queryIdx].pt)
        pts3D.append(sfm_map.plot_points[m.trainIdx].position)

    pts3D = np.array(pts3D)
    pts2D = np.array(pts2D)

    # Use EPnP to avoid Levenberg-Marquardt Dense Cholesky eigenfailures on degenerate configurations
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3D, pts2D, K, None, reprojectionError=8.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
    )
    if not success:
        return None, None, None, None
        
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.flatten()
    return R, t, inliers, matches_map

def triangulate_new_points(kp_prev, kp_curr, matches, R_curr, t_curr, K):
    pts1 = np.float32([kp_prev[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp_curr[m.trainIdx].pt for m in matches])

    return triangulate_points(pts1, pts2, K, R_curr, t_curr)

from sklearn.neighbors import KDTree

def build_lookup_table(sfm_map):
    final_desc = []
    point3d_coord = []
    for pt, desc_list in sfm_map.points_to_desc_list.items():
        if len(desc_list) == 0:
            continue
        final_desc.append(np.mean(desc_list, axis=0))
        point3d_coord.append(pt[:3])
    
    final_desc = np.array(final_desc)

    # building tree
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    flann.add([final_desc])
    flann.train()

    return {
        "descriptors": final_desc,
        "points3D": np.array(point3d_coord),
        "flann_index": flann
    }

import numpy as np
import matplotlib.pyplot as plt

def plot_camera_trajectory(poses):
    """
    poses: list of (R, t) tuples
           R -> 3x3 rotation matrix
           t -> 3-vector translation

    Plots a connected 3D camera trajectory.
    """

    centers = []

    for x, y, z in poses:
        C = np.array([x, y, z])
        centers.append(C)

    centers = np.array(centers)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(
        centers[:,0],
        centers[:,1],
        centers[:,2],
        '-o',        # connected line with points
        linewidth=2,
        markersize=4
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Camera Trajectory")

    plt.show()