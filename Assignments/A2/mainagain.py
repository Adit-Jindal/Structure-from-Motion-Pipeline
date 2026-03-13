import cv2
import argparse
from config import *
from pipeline import *
from utils import *
from camera import initialize_intrinsics
from essential import *
from visualization import *
from features import *
from structure import *
from optimization import *

def main():
    parser = argparse.ArgumentParser(description="Structure from Motion Pipeline")
    parser.add_argument('--task1', action='store_true', help='Task 1: Feature Correspondence and Essential Matrix')
    parser.add_argument('--task2', action='store_true', help='Task 2: Triangulation and Pose Recovery')
    parser.add_argument('--task3', action='store_true', help='Task 3: Incremental Mapping')
    parser.add_argument('--task4', action='store_true', help='Task 4: Bundle Adjustment')
    parser.add_argument('--task5', action='store_true', help='Task 5: Pre-existing SfM Pipeline')
    parser.add_argument('--task6', action='store_true', help='Task 6: Camera Localization')
    args = parser.parse_args()


    # Getting frames from video
    # frames = load_frames_from_video(DATASET_PATH, FRAME_SKIP, MAX_FRAMES, IMG_DIR)
    image_files = sorted([os.path.join(IMG_DIR, f) for f in os.listdir(IMG_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
    frames = [cv2.imread(f) for f in image_files]



    img1 = frames[0]
    img2 = frames[1]

    H, W = img1.shape[:2]
    K = initialize_intrinsics(W, H)



    # Task 1
    if (args.task1 or args.task2):
        features = extract_features(frames[:2], FEATURE_TYPE)
        kp1, des1 = features[0]
        kp2, des2 = features[1]

        matches = match_features(des1, des2)

        pts1 = keypoints_to_array(kp1, matches, True)
        pts2 = keypoints_to_array(kp2, matches, False)

        E2, mask = estimate_E_ransac(
            pts1, pts2, K,
            RANSAC_THRESH,
            RANSAC_CONFIDENCE
        )

    if (args.task1):
        E1 = estimate_E_all(pts1, pts2, K)
        draw_matches(img1, kp1, img2, kp2, matches)
        draw_epilines(img1, img2, pts1, pts2, E1, K)
        draw_epilines(img1, img2, pts1[mask.ravel()==1], pts2[mask.ravel()==1], E2, K)


    ### Task2
    # Filter inliers for robust reconstruction
    if (args.task2):
        inliers = mask.ravel() == 1
        pts1_in = pts1[inliers]
        pts2_in = pts2[inliers]

        poses = decompose_essential(E2) # continuing with E2 only since it is more robust
        best_pose = None
        best_count = 0

        for R,t in poses:
            points = triangulate_points(pts1_in, pts2_in, K, R, t)
            count = count_positive_depth(points,R,t)
            if (args.task2):
                print(f"Pose: R={R}, t={t}, \n\tPositive Depth Count: {count}")
            if count > best_count:
                best_count = count
                best_pose = (R,t)
                best_points = points

        R_best, t_best = best_pose
        P1 = K @ np.hstack((np.eye(3), np.zeros((3,1))))
        P2 = K @ np.hstack((R_best, t_best.reshape(3,1)))

        refined_points = []
        for X, p1, p2 in zip(best_points, pts1_in, pts2_in):
            X_refined = refine_point(X, [P1,P2], [p1,p2])
            refined_points.append(X_refined)
        refined_points = np.array(refined_points)

        error_linear = mean_reprojection_error(best_points, [P1, P2], [pts1_in, pts2_in])
        print(f"Average reprojection error (before refinement): {error_linear:.6f} px")
        error_refined = mean_reprojection_error(refined_points, [P1, P2], [pts1_in, pts2_in])
        print(f"Average reprojection error (after refinement): {error_refined:.6f} px")

        diff = np.linalg.norm(best_points - refined_points, axis=1)
        print(f"Mean displacement: {np.mean(diff):.6f}")
        print(f"Max displacement: {np.max(diff):.6f}")

        plot_point_cloud([best_points, refined_points])






    ### Task 3
    print("Extracting features...")
    features = extract_features(frames, FEATURE_TYPE)
    sfm_map = Map()
    
    # initialise sfm_map with first two frames
    print("Initializing map with first two frames...")
    R, t, pts3D, matches = frame_to_pt_n_pose(features[0], features[1], K)
    
    sfm_map.camera_poses[0] = (np.eye(3), np.zeros(3))
    sfm_map.camera_poses[1] = (R, t)

    _, des1 = features[0]
    for i, m in enumerate(matches):
        desc = des1[m.queryIdx]
        sfm_map.points_to_desc_list.get(tuple(pts3D[i]), []).append(desc)
        sfm_map.descriptors_order.append(desc)
        sfm_map.points_order.append(pts3D[i])

    for i, d in enumerate(sfm_map.descriptors_order):
        if isinstance(d, (list, tuple)):
            print(i, np.shape(d))

    # incremental mapping
    kp_prev, des_prev = features[1]

    print("Starting incremental mapping...")
    for i, (kp, des) in enumerate(features[2:]):
        print(f"Processing frame {i+2}/{len(features)}")
        R, t, inliers = img_reg(kp, des, sfm_map, K)
        if R is None:
            print(f"PnP failed for frame {i+2}, skipping...")
            continue
        sfm_map.camera_poses[len(sfm_map.camera_poses)] = (R, t)
        matches = match_features(des_prev, des)
        new_pts = triangulate_new_points(kp_prev, kp, matches, R, t, K)

        for i, x in enumerate(new_pts):
            desc = des[matches[i].trainIdx]
            sfm_map.points_order.append(x)
            sfm_map.descriptors_order.append(desc)
            sfm_map.points_to_desc_list[tuple(x)] = [desc]
        
        kp_prev, des_prev = kp, des
        print(f"Added {len(new_pts)} new points")

    # 2d-3d lookup
    print("Building lookup table...")
    lookup_table = build_lookup_table(sfm_map)
    print(f"Lookup table has {len(lookup_table['points3D'])} 3D points with descriptors")

    # while plotting, ignore the points that lie absurdly away from the mean
    if len(lookup_table['points3D']) > 0:
        points = lookup_table['points3D']
        mean = np.mean(points, axis=0)
        std = np.std(points, axis=0)
        lookup_table['points3D'] = points[np.all(np.abs(points - mean) < 3 * std, axis=1)]

    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(lookup_table['points3D'])

    colors = plt.get_cmap("jet")(lookup_table['points3D'][:, 2] / np.max(lookup_table['points3D'][:, 2]))
    pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])

    pcd = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]
    # o3d.visualization.draw_geometries([pcd])
    plot_point_cloud([lookup_table['points3D']])

    camera_positions = []
    for R, t in sfm_map.camera_poses.values():
        cam_center = -R.T @ t
        cam_center = cam_center.reshape(3,)
        print(cam_center.shape)
        camera_positions.append(cam_center)
    camera_positions = np.array(camera_positions)
    if len(camera_positions) > 0:
        points = camera_positions
        mean = np.mean(points, axis=0)
        std = np.std(points, axis=0)
        camera_positions = points[np.all(np.abs(points - mean) < 1 * std, axis=1)]
    traj = o3d.geometry.PointCloud()
    traj.points = o3d.utility.Vector3dVector(camera_positions)
    traj.paint_uniform_color([1, 0, 0])
    print(f"The number of points in the camera trajectory is {len(traj.points)}")
    o3d.visualization.draw_geometries([traj])
    plot_camera_trajectory(camera_positions)



    
if __name__ == "__main__":
    main()