import cv2
import argparse
from config import *
from camera import initialize_intrinsics
from features import *
from essential import *
from optimization import *
from visualization import *
from utils import *
from structure import *
from run_colmap import *

def main():
    parser = argparse.ArgumentParser(description="Structure from Motion Pipeline")
    parser.add_argument('--task1', action='store_true', help='Task 1: Feature Correspondence and Essential Matrix')
    parser.add_argument('--task2', action='store_true', help='Task 2: Triangulation and Pose Recovery')
    parser.add_argument('--task3', action='store_true', help='Task 3: Incremental Mapping')
    parser.add_argument('--task4', action='store_true', help='Task 4: Bundle Adjustment')
    parser.add_argument('--task5', action='store_true', help='Task 5: Pre-existing SfM Pipeline')
    parser.add_argument('--task6', action='store_true', help='Task 6: Camera Localization')
    args = parser.parse_args()


    # frames = load_frames_from_video(DATASET_PATH, FRAME_SKIP, MAX_FRAMES, IMG_DIR)
    image_files = sorted([os.path.join(IMG_DIR, f) for f in os.listdir(IMG_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
    frames = [cv2.imread(f) for f in image_files]

    if (args.task5):
        workspace_dir = WORKSPACE_DIR
        reconstruction, database_path = run_sfm_pipeline(
            DATASET_PATH, IMG_DIR, workspace_dir,
            frame_skip=FRAME_SKIP, max_frames=MAX_FRAMES
        )
        lookup_table = build_2d_3d_lookup(reconstruction, database_path)
        print(f"Lookup table has {len(lookup_table['xyz'])} 3D points with descriptors")

        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(lookup_table['xyz'])
        print(len(pcd.points))

        # Colorize by Z-coordinate for depth visualization
        colors = plt.get_cmap("jet")(lookup_table['xyz'][:, 2] / np.max(lookup_table['xyz'][:, 2]))
        pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])

        pcd = pcd.voxel_down_sample(voxel_size=0.05)
        pcd = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]
        # o3d.visualization.draw_geometries([pcd])
        plot_point_cloud(lookup_table['xyz'])

        camera_positions = []
        for img in reconstruction.images.values():
            R = img.cam_from_world().rotation.matrix()
            t = img.cam_from_world().translation
            cam_center = -R.T @ t
            camera_positions.append(cam_center)
        camera_positions = np.array(camera_positions)
        traj = o3d.geometry.PointCloud()
        traj.points = o3d.utility.Vector3dVector(camera_positions)
        traj.paint_uniform_color([1, 0, 0])   # red
        print(f"The number of points in the camera trajectory is {len(traj.points)}")
        o3d.visualization.draw_geometries([pcd, traj])

        return





    ### Task1
    img1 = frames[0]
    img2 = frames[1]

    H, W = img1.shape[:2]
    K = initialize_intrinsics(W, H)

    detector = create_feature_extractor(FEATURE_TYPE)

    kp1, des1 = detect_and_compute(detector, img1)
    kp2, des2 = detect_and_compute(detector, img2)

    # kp1, des1 = filter_keypoints(kp1, des1, img1.shape)
    # kp2, des2 = filter_keypoints(kp2, des2, img2.shape)

    print(f"Image 1: {len(kp1)} keypoints after filtering, and length of descriptors: {len(des1)}")

    matches = match_descriptors(des1, des2, FEATURE_TYPE)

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
    inliers = mask.ravel() == 1
    pts1_in = pts1[inliers]
    pts2_in = pts2[inliers]
    matches_in = [m for i, m in enumerate(matches) if inliers[i]]

    poses = decompose_essential(E2) # continuing with E2 only since it is more robust
    best_pose = None
    best_count = 0

    P1 = projection_matrix(K, np.eye(3), np.zeros(3))
    for R,t in poses:
        P2 = projection_matrix(K, R, t)
        points = triangulate_points(P1, P2, pts1_in, pts2_in)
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

    if (args.task2):
        error_linear = mean_reprojection_error(best_points, [P1, P2], [pts1_in, pts2_in])
        print(f"Average reprojection error (before refinement): {error_linear:.2f} px")
        error_refined = mean_reprojection_error(refined_points, [P1, P2], [pts1_in, pts2_in])
        print(f"Average reprojection error (after refinement): {error_refined:.2f} px")

        plot_point_cloud(best_points)
        plot_point_cloud(refined_points)




    ### Task 3
    sfm_map = Map()
    sfm_map.add_camera(0, np.eye(3), np.zeros(3))
    sfm_map.add_camera(1, R_best, t_best)
    R_prev, t_prev = R_best, t_best
    count_neg_depth = 0
    
    matched_descriptors = np.array([des1[m.queryIdx] for m in matches_in])
    
    for X, des in zip(refined_points, matched_descriptors):
        sfm_map.add_point(X, des)

    for frame_id in range(2, len(frames)):
        img = frames[frame_id]
        kp, des = detect_and_compute(detector, img)
        kp, des = filter_keypoints(kp, des, img.shape)
        map_des = sfm_map.get_descriptors()
        matches_map = match_descriptors(map_des, des, FEATURE_TYPE)
        pts3D = []
        pts2D = []
        for m in matches_map:
            map_pt = sfm_map.points[m.queryIdx]
            map_pt.descriptors.append(des[m.trainIdx])
            if len(map_pt.descriptors) > MAX_DESCRIPTORS:
                map_pt.descriptors.pop(0)
            map_pt.rep_descriptor = np.mean(map_pt.descriptors, axis=0)
            pts3D.append(map_pt.position[:3]/map_pt.position[3])
            pts2D.append(kp[m.trainIdx].pt)
        pts3D = np.array(pts3D, dtype=np.float32)
        pts2D = np.array(pts2D, dtype=np.float32)

        if len(pts3D) < 6:
            print(f"Frame {frame_id}: Not enough matches for PnP ({len(pts3D)})")
            continue

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3D, pts2D, K, None,
            reprojectionError=RANSAC_THRESH,
            confidence=RANSAC_CONFIDENCE
        )
        if not success:
            print(f"Frame {frame_id}: PnP failed")
            continue

        R, _ = cv2.Rodrigues(rvec)
        t = tvec.flatten()
        sfm_map.add_camera(frame_id, R, t)
        
        prev_img = frames[frame_id-1]
        prev_kp, prev_des = detect_and_compute(detector, prev_img)
        prev_kp, prev_des = filter_keypoints(prev_kp, prev_des, prev_img.shape)
        matches_new = match_descriptors(prev_des, des, FEATURE_TYPE)
        pts_prev = keypoints_to_array(prev_kp, matches_new, True)
        pts_curr = keypoints_to_array(kp, matches_new, False)

        # R_prev, t_prev = sfm_map.camera_poses[frame_id-1]
        P_prev = projection_matrix(K, R_prev, t_prev)
        P_curr = projection_matrix(K, R, t)
        new_points = triangulate_points(P_prev, P_curr, pts_prev, pts_curr)
        
        C_curr = -R.T @ t
        
        for X, m in zip(new_points, matches_new):
            if X[2] <= 0:
                count_neg_depth += 1
                continue
            if np.linalg.norm(X[:3] - C_curr) > 50:
                continue
            desc = des[m.trainIdx]
            sfm_map.add_point(X, desc)

        R_prev, t_prev = R, t
        # draw_keypoints(img, kp)
        print(f"Frame {frame_id}: Camera pose added with {len(matches_new)} matches, {len(new_points)} new points")

    print(f"Total map points: {len(sfm_map.points)}\nTotal camera poses: {len(sfm_map.camera_poses)}")
    print(f"Total negative depth points: {count_neg_depth}")
    points = np.array([p.position for p in sfm_map.points])
    plot_point_cloud(points)

    
if __name__ == "__main__":
    main()