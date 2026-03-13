import cv2
import argparse
import os
from collections import defaultdict
from config import *
from pipeline import *
from utils import *
from camera import initialize_intrinsics
from essential import *
from visualization import *
from features import *
from structure import *
from optimization import *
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

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


    # Getting frames from video
    # frames = load_frames_from_video(DATASET_PATH, FRAME_SKIP, MAX_FRAMES, IMG_DIR)
    image_files = sorted([os.path.join(IMG_DIR, f) for f in os.listdir(IMG_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
    frames = [cv2.imread(f) for f in image_files]



    img1 = frames[0]
    img2 = frames[1]

    H, W = img1.shape[:2]
    K = initialize_intrinsics(W, H)

    ############################### Task 1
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

    mask = mask.ravel()==1


    if (args.task1):
        E1 = estimate_E_all(pts1, pts2, K)
        draw_matches(img1, kp1, img2, kp2, matches, save_path=os.path.join(OUTPUT_DIR, "task1_matches.png"))
        draw_epilines(img1, img2, pts1, pts2, E1, K, save_path=os.path.join(OUTPUT_DIR, "task1_epilines_all.png"))
        draw_epilines(img1, img2, pts1[mask.ravel()==1], pts2[mask.ravel()==1], E2, K, save_path=os.path.join(OUTPUT_DIR, "task1_epilines_inliers.png"))

    ############################### Task 2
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

        plot_point_cloud([best_points, refined_points], save_path=os.path.join(OUTPUT_DIR, "task2_point_cloud.png"))

        np.savetxt(os.path.join(OUTPUT_DIR, "task2_best_points.txt"), best_points)
        np.savetxt(os.path.join(OUTPUT_DIR, "task2_refined_points.txt"), refined_points)
        with open(os.path.join(OUTPUT_DIR, "task2_report.txt"), "w") as f:
            f.write(f"Average reprojection error (before refinement): {error_linear:.6f} px\n")
            f.write(f"Average reprojection error (after refinement): {error_refined:.6f} px\n")
            f.write(f"Mean displacement: {np.mean(diff):.6f}\n")
            f.write(f"Max displacement: {np.max(diff):.6f}\n")






    ############################### Task 3
    print("Extracting features...")
    sfm_map = Map()
    frame_to_plot_kp :defaultdict = defaultdict(set)
    frame_to_inliers_id : defaultdict = defaultdict(list)
    frames_active = []

    stats: dict = {'camera_count':[], 'point_count':[], 'reproj_err':[]}

    # extract features
    id_to_frame = extract_features(frames, FEATURE_TYPE)
    
    # initialise sfm_map with first two frames
    print("Initializing map with first two frames...")
    kp1, des1 = id_to_frame[0]
    kp2, des2 = id_to_frame[1]
    matches = match_features(des1, des2)
    R, t, pts1, pts2 = compute_pose(kp1, kp2, matches, K)
    pts3D = triangulate_points(pts1, pts2, K, R, t)

    frame_to_inliers_id[0] = [m.queryIdx for m, keep in zip(matches, mask) if keep]
    frame_to_inliers_id[1] = [m.trainIdx for m, keep in zip(matches, mask) if keep]
    
    sfm_map.camera_poses[0] = (np.eye(3), np.zeros(3))
    sfm_map.camera_poses[1] = (R, t)

    for i, m in enumerate(matches):
        if not mask[i]:
            continue
        mp = MapPoint(pts3D[i])
        mp.observations.append((0, kp1[m.queryIdx].pt))
        mp.observations.append((1, kp2[m.trainIdx].pt))
        mp.descriptors.append(des1[m.queryIdx])
        mp.descriptors.append(des2[m.trainIdx])
        sfm_map.plot_points.append(mp)
        
    # save plotted points ker frame
    for i in frame_to_inliers_id[0]:
        frame_to_plot_kp[0].add(int(i))
    for i in frame_to_inliers_id[1]:
        frame_to_plot_kp[1].add(int(i))

    frames_active = [0,1]

    stats['camera_count'].append(2)
    stats['point_count'].append(len(sfm_map.plot_points))
    P1 = K @ np.hstack((np.eye(3), np.zeros(3).reshape(3,1)))
    P2 = K @ np.hstack((R, t.reshape(3,1)))
    stats['reproj_err'].append(compute_mean_reproj_error(sfm_map.plot_points, sfm_map.camera_poses, K))


    
    # incremental mapping
    print("Starting incremental mapping...")
    for i in range(2, len(id_to_frame)):
        kp, des = id_to_frame[i]
        print(f"Processing frame {i+1}/{len(id_to_frame)}")
        R, t, inliers, matches_map = img_reg(kp, des, sfm_map, K)
        if R is None or inliers is None:
            print(f"PnP failed for frame {i+1}, skipping...")
            continue
        frames_active.append(i)
        sfm_map.camera_poses[i] = (R, t)
        
        matched_kp = set()
        for inlier_idx in inliers.flatten():
            match = matches_map[inlier_idx]
            matched_kp.add(match.queryIdx)
            map_pt = sfm_map.plot_points[match.trainIdx]
            map_pt.observations.append((i, kp[match.queryIdx].pt))
            map_pt.descriptors.append(des[match.queryIdx])
            
        frame_to_plot_kp[i] = matched_kp

        P = K @ np.hstack((R, t.reshape(3,1)))
        window = frames_active[-FRAME_WINDOW-1 : -1]
        for prev_frame_id in window:
            kp_prev, des_prev = id_to_frame[prev_frame_id]
            R_prev, t_prev = sfm_map.camera_poses[prev_frame_id]
            P_prev = K @ np.hstack((R_prev, t_prev.reshape(3,1)))
            new_pt_id = [x for x in range(len(kp)) if x not in frame_to_plot_kp[i]]
            new_pt_id_prev = [x for x in range(len(kp_prev)) if x not in frame_to_plot_kp[prev_frame_id]]
            if not new_pt_id or not new_pt_id_prev:
                continue
                
            new_des = des[new_pt_id]
            new_des_prev = des_prev[new_pt_id_prev]
            new_match = match_features(new_des, new_des_prev)
            
            if not new_match:
                continue

            new_pts_2d = np.float32([kp[new_pt_id[m.queryIdx]].pt for m in new_match])
            new_pts_2d_prev = np.float32([kp_prev[new_pt_id_prev[m.trainIdx]].pt for m in new_match])

            pts4D = cv2.triangulatePoints(P_prev, P, new_pts_2d_prev.T, new_pts_2d.T)
            pts4D /= pts4D[3]
            new_pts_3d = pts4D[:3].T

            for X, pt_new, pt_prev, m in zip(new_pts_3d, new_pts_2d, new_pts_2d_prev, new_match):
                # Positive depth check in both cameras
                Z_new  = float((R @ X + t.flatten())[2])
                Z_prev = float((R_prev @ X + t_prev.flatten())[2])
                if Z_new <= 0 or Z_prev <= 0:
                    continue

                # Reject extreme outliers from near-parallel rays to avoid exploding scale
                if Z_new > 150 or Z_prev > 150 or np.linalg.norm(X) > 200:
                    continue

                new_kp_id = new_pt_id[m.queryIdx]
                new_kp_id_prev = new_pt_id_prev[m.trainIdx]
                pt = MapPoint(X)
                pt.observations.append((i, kp[new_kp_id].pt))
                pt.observations.append((prev_frame_id, kp_prev[new_kp_id_prev].pt))
                pt.descriptors.append(des[new_kp_id])
                pt.descriptors.append(des_prev[new_kp_id_prev])
                sfm_map.plot_points.append(pt)

                frame_to_plot_kp[i].add(new_kp_id)
                frame_to_plot_kp[prev_frame_id].add(new_kp_id_prev)

        stats['camera_count'].append(len(sfm_map.camera_poses))
        stats['point_count'].append(len(sfm_map.plot_points))
        stats['reproj_err'].append(compute_mean_reproj_error(sfm_map.plot_points, sfm_map.camera_poses, K))

    # Memoize custom SfM output for comparison in Task 5
    custom_points = np.array([p.position for p in sfm_map.plot_points])
    custom_camera_centers = np.array([-(R.T @ t).flatten() for R, t in sfm_map.camera_poses.values()])
    custom_reproj_error = stats['reproj_err'][-1] if stats['reproj_err'] else float('nan')

    if args.task3:
        plot_traj(sfm_map.plot_points, sfm_map.camera_poses, save_path=os.path.join(OUTPUT_DIR, "task3_trajectory.png"))
        np.savetxt(os.path.join(OUTPUT_DIR, "task3_custom_points.txt"), custom_points)
        np.savetxt(os.path.join(OUTPUT_DIR, "task3_custom_camera_centers.txt"), custom_camera_centers)
        with open(os.path.join(OUTPUT_DIR, "task3_report.txt"), "w") as f:
            f.write(f"Task 3 Reprojection Error: {custom_reproj_error:.4f}\n")
            f.write(f"Total Map Points: {len(custom_points)}\n")
            f.write(f"Total Camera Poses: {len(custom_camera_centers)}\n")

    ############# Task 5
    if (args.task5):
        workspace_dir = WORKSPACE_DIR
        reconstruction, database_path = run_sfm_pipeline(
            DATASET_PATH, IMG_DIR, workspace_dir,
            frame_skip=FRAME_SKIP, max_frames=MAX_FRAMES
        )
        lookup_table = build_2d_3d_lookup(reconstruction, database_path)
        print(f"Lookup table has {len(lookup_table['xyz'])} 3D points with descriptors")

        import open3d as o3d

        # Helper to filter out extreme outliers that break Open3D's scale and Chamfer distance
        def filter_points_iqr(pts, m=2.5):
            if len(pts) < 10: return pts
            q1 = np.percentile(pts, 25, axis=0)
            q3 = np.percentile(pts, 75, axis=0)
            iqr = q3 - q1
            mask = np.all((pts >= q1 - m * iqr) & (pts <= q3 + m * iqr), axis=1)
            return pts[mask]

        colmap_points = filter_points_iqr(lookup_table['xyz'])
        custom_points = filter_points_iqr(custom_points)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(colmap_points)
        print(len(pcd.points))

        camera_positions = []
        for img in reconstruction.images.values():
            R = img.cam_from_world().rotation.matrix()
            t = img.cam_from_world().translation
            cam_center = -R.T @ t
            camera_positions.append(cam_center)
        camera_positions = np.array(camera_positions)
        
        colmap_reproj_error = colmap_mean_reprojection_error(reconstruction)
        
        # ---------------------------------------------------------
        # Comparison with Custom Pipeline (Tasks 1-4)
        # ---------------------------------------------------------
        print("\n" + "="*50)
        print("TASK 5: COMPARISON (CUSTOM vs COLMAP)")
        print("="*50)
        
        # (a) Pose Comparison
        print("\n(a) Pose Comparison")
        print(f"    Custom Pipeline Recovered Poses: {len(custom_camera_centers)}")
        print(f"    COLMAP Recovered Poses:          {len(camera_positions)}")
        if len(custom_camera_centers) > 0 and len(camera_positions) > 0:
            cd_cameras = chamfer_distance(custom_camera_centers, camera_positions)
            print(f"    Chamfer Distance (Poses):        {cd_cameras:.6f}")
        
        # (b) Reprojection Error
        print("\n(b) Reprojection Error")
        print(f"    Custom Mean Reproj Error: {custom_reproj_error:.4f} pixels")
        
        # (c) Reconstruction Quality
        print("\n(c) Reconstruction Quality")
        print(f"    Custom Sparse Map Density: {len(custom_points)} points")
        print(f"    COLMAP Sparse Map Density: {len(colmap_points)} points")
        if len(custom_points) > 0 and len(colmap_points) > 0:
            cd_points = chamfer_distance(custom_points, colmap_points)
            print(f"    Chamfer Distance (Points): {cd_points:.6f}")
        print("="*50 + "\n")

        with open(os.path.join(OUTPUT_DIR, "task5_comparison_report.txt"), "w") as f:
            f.write("TASK 5: COMPARISON (CUSTOM vs COLMAP)\n")
            f.write("\n(a) Pose Comparison\n")
            f.write(f"    Custom Pipeline Recovered Poses: {len(custom_camera_centers)}\n")
            f.write(f"    COLMAP Recovered Poses:          {len(camera_positions)}\n")
            if len(custom_camera_centers) > 0 and len(camera_positions) > 0:
                f.write(f"    Chamfer Distance (Poses):        {cd_cameras:.6f}\n")
            f.write("\n(b) Reprojection Error\n")
            f.write(f"    Custom Mean Reproj Error: {custom_reproj_error:.4f} pixels\n")
            if colmap_reproj_error:
                f.write(f"    COLMAP Mean Reproj Error: {colmap_reproj_error:.4f} pixels\n")
            f.write("\n(c) Reconstruction Quality\n")
            f.write(f"    Custom Sparse Map Density: {len(custom_points)} points\n")
            f.write(f"    COLMAP Sparse Map Density: {len(colmap_points)} points\n")
            if len(custom_points) > 0 and len(colmap_points) > 0:
                f.write(f"    Chamfer Distance (Points): {cd_points:.6f}\n")

        # Colorize by Z-coordinate for depth visualization
        if len(colmap_points) > 0:
            z_max = np.max(colmap_points[:, 2]) + 1e-6
            colors = plt.get_cmap("jet")(colmap_points[:, 2] / z_max)
            pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])

        pcd = pcd.voxel_down_sample(voxel_size=0.05)
        pcd = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]

        traj = o3d.geometry.PointCloud()
        traj.points = o3d.utility.Vector3dVector(camera_positions)
        traj.paint_uniform_color([1, 0, 0])   # red
        print(f"The number of points in the camera trajectory is {len(traj.points)}")
        
        # Custom point cloud and trajectory
        pcd_custom = o3d.geometry.PointCloud()
        pcd_custom.points = o3d.utility.Vector3dVector(custom_points)
        pcd_custom.paint_uniform_color([0, 1, 0]) # Green for Custom
        pcd_custom = pcd_custom.voxel_down_sample(voxel_size=0.05)
        pcd_custom = pcd_custom.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]
        
        traj_custom = o3d.geometry.PointCloud()
        traj_custom.points = o3d.utility.Vector3dVector(custom_camera_centers)
        traj_custom.paint_uniform_color([0, 0, 1]) # Blue for Custom
        
        print("Visualizing COLMAP (Red traj, Jet pts) and Custom (Blue traj, Green pts)...")
        o3d.visualization.draw_geometries([pcd, traj, pcd_custom, traj_custom])
        
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_colmap_points.ply"), pcd)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_colmap_traj.ply"), traj)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_custom_points.ply"), pcd_custom)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_custom_traj.ply"), traj_custom)

    
if __name__ == "__main__":
    main()