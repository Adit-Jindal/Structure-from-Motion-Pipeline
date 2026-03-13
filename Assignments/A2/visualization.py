import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def draw_matches(img1, kp1, img2, kp2, matches, save_path=None):
    matched_img = cv2.drawMatches(
        img1, kp1, img2, kp2, matches[:50], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    plt.imshow(cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB))
    plt.title("Top 50 Matches")
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def draw_epilines(img1, img2, pts1, pts2, E, K, save_path=None):
    lines = cv2.computeCorrespondEpilines(
        pts1.reshape(-1,1,2), 1, E
    )
    lines = lines.reshape(-1,3)

    img2_copy = img2.copy()

    for r, pt in zip(lines[:10], pts2[:10]):
        a,b,c = r
        x0,y0 = 0, int(-c/b)
        x1 = img2.shape[1]
        y1 = int(-(c+a*x1)/b)
        cv2.line(img2_copy, (x0,y0), (x1,y1), (0,255,0), 5)
        cv2.circle(img2_copy, tuple(pt.astype(int)), 20, (0,0,255), -1)

    plt.imshow(cv2.cvtColor(img2_copy, cv2.COLOR_BGR2RGB))
    plt.title("Epipolar Lines")
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def draw_keypoints(img, keypoints, save_path=None):
    img_copy = cv2.drawKeypoints(img, keypoints, None, color=(0, 0, 255))
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected {len(keypoints)} Keypoints")
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_point_cloud(point_clouds, save_path=None):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    clouds = point_clouds
    if isinstance(point_clouds, np.ndarray) and point_clouds.ndim == 2:
        clouds = [point_clouds]
    elif isinstance(point_clouds, list) and len(point_clouds) > 0:
        if np.array(point_clouds[0]).ndim == 1:
            clouds = [np.array(point_clouds)]

    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

    for i, points in enumerate(clouds):
        points = np.array(points)
        if points.size == 0:
            continue
        xs = points[:,0]
        ys = points[:,1]
        zs = points[:,2]
        ax.scatter(xs,ys,zs,s=3, c=colors[i % len(colors)])
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_traj(map_points, camera_poses, save_path=None):
    pts3d = np.array([mp.position for mp in map_points])

    # IQR-based outlier removal — more robust than σ-based when there are
    # near-parallel-ray triangulation failures that inflate the standard deviation.
    q1 = np.percentile(pts3d, 25, axis=0)
    q3 = np.percentile(pts3d, 75, axis=0)
    iqr = q3 - q1
    lo  = q1 - 1.5 * iqr
    hi  = q3 + 1.5 * iqr
    mask  = np.all((pts3d >= lo) & (pts3d <= hi), axis=1)
    pts_c = pts3d[mask]

    # Collect camera centres in registration order
    frames  = sorted(camera_poses.keys())
    centres = np.array([-(R.T @ t).flatten() for R, t in (camera_poses[fi] for fi in frames)])   # C = -R^T t, shape (N, 3)

    fig = plt.figure(figsize=(12, 9))
    ax  = fig.add_subplot(111, projection="3d")
    ax.scatter(pts_c[:, 0], pts_c[:, 1], pts_c[:, 2],
               s=1, c="steelblue", alpha=0.4, label=f"{mask.sum()} pts")

    # Draw trajectory as a connected coloured path so the arc is visible even
    # when it is small relative to the point-cloud scale.
    cmap = plt.cm.plasma
    n    = len(frames)
    for i in range(n - 1):
        seg_color = cmap(i / max(n - 1, 1))
        ax.plot([centres[i, 0], centres[i + 1, 0]],
                [centres[i, 1], centres[i + 1, 1]],
                [centres[i, 2], centres[i + 1, 2]],
                color=seg_color, linewidth=1.5, alpha=0.9, zorder=4)
    # Draw camera positions on top of the line
    for i, C in enumerate(centres):
        ax.scatter(*C, color=cmap(i / max(n - 1, 1)), s=30, zorder=5)

    # Set equal axes using both the filtered point cloud *and* the camera
    # centres so neither dominates the other.
    combined = np.vstack([pts_c, centres])
    set_equal_axes(ax, combined)

    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(f"Trajectory — {len(frames)} cameras, {mask.sum()} pts")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close()

def set_equal_axes(ax, pts):
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    centre = (mins + maxs) / 2
    half   = (maxs - mins).max() / 2 * 1.1   # 10 % padding

    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)