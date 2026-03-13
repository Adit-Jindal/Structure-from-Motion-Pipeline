import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def draw_matches(img1, kp1, img2, kp2, matches):
    matched_img = cv2.drawMatches(
        img1, kp1, img2, kp2, matches[:50], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    plt.imshow(cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB))
    plt.title("Top 50 Matches")
    plt.show()

def draw_epilines(img1, img2, pts1, pts2, E, K):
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
    plt.show()

def draw_keypoints(img, keypoints):
    img_copy = cv2.drawKeypoints(img, keypoints, None, color=(0, 0, 255))
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected {len(keypoints)} Keypoints")
    plt.show()

def plot_point_cloud(point_clouds):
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
    plt.show()
