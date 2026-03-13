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
    frames = load_frames_from_video(DATASET_PATH, FRAME_SKIP, MAX_FRAMES, IMG_DIR)
    # image_files = sorted([os.path.join(IMG_DIR, f) for f in os.listdir(IMG_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
    # frames = [cv2.imread(f) for f in image_files]



    img1 = frames[0]
    img2 = frames[1]

    H, W = img1.shape[:2]
    K = initialize_intrinsics(W, H)

    if args.task1 or args.task2 or args.task3:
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
            draw_epilines(img1, img2, pts1[mask], pts2[mask], E2, K, save_path=os.path.join(OUTPUT_DIR, "task1_epilines_inliers.png"))

        ############################### Task 2
        # Filter inliers for robust reconstruction
        if (args.task2):
            inliers = mask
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


        ########### Task 4
        if args.task4:
            print("\n" + "="*50)
            print("TASK 4: BUNDLE ADJUSTMENT")
            print("="*50)
            print(f"Reprojection Error before BA: {custom_reproj_error:.4f} pixels")
            
            sfm_map.camera_poses, sfm_map.plot_points = bundle_adjustment(
                sfm_map.camera_poses, sfm_map.plot_points, K
            )
            
            # Remove outlier camera poses based on IQR to clean up trajectory plot
            centers_dict = {fidx: -(R.T @ t).flatten() for fidx, (R, t) in sfm_map.camera_poses.items()}
            if len(centers_dict) > 4:
                centers_arr = np.array(list(centers_dict.values()))
                q1 = np.percentile(centers_arr, 25, axis=0)
                q3 = np.percentile(centers_arr, 75, axis=0)
                iqr = q3 - q1
                lo = q1 - 1.5 * iqr
                hi = q3 + 1.5 * iqr
                
                filtered_camera_poses = {}
                for fidx, center in centers_dict.items():
                    if np.all((center >= lo) & (center <= hi)):
                        filtered_camera_poses[fidx] = sfm_map.camera_poses[fidx]
                
                print(f"Removed {len(sfm_map.camera_poses) - len(filtered_camera_poses)} outlier camera poses.")
                sfm_map.camera_poses = filtered_camera_poses
            
            custom_points = np.array([p.position for p in sfm_map.plot_points])
            custom_camera_centers = np.array([-(R.T @ t).flatten() for R, t in sfm_map.camera_poses.values()])
            custom_reproj_error = compute_mean_reproj_error(sfm_map.plot_points, sfm_map.camera_poses, K)
            
            print(f"Reprojection Error after BA: {custom_reproj_error:.4f} pixels")
            
            with open(os.path.join(OUTPUT_DIR, "task4_report.txt"), "w") as f:
                f.write(f"Task 4 Reprojection Error before BA: {stats['reproj_err'][-1] if stats['reproj_err'] else float('nan'):.4f}\n")
                f.write(f"Task 4 Reprojection Error after BA: {custom_reproj_error:.4f}\n")

        # Save map for task 6
        np.savez(os.path.join(OUTPUT_DIR, "custom_map.npz"), 
                 points=custom_points,
                 descriptors=np.array([pt.descriptors[-1] for pt in sfm_map.plot_points]) if len(sfm_map.plot_points) > 0 else np.array([]),
                 camera_centers=custom_camera_centers)

        if args.task3 or args.task4:
            prefix = "task4" if args.task4 else "task3"
            plot_traj(sfm_map.plot_points, sfm_map.camera_poses, save_path=os.path.join(OUTPUT_DIR, f"{prefix}_trajectory.png"))
            np.savetxt(os.path.join(OUTPUT_DIR, f"{prefix}_custom_points.txt"), custom_points)
            np.savetxt(os.path.join(OUTPUT_DIR, f"{prefix}_custom_camera_centers.txt"), custom_camera_centers)
            with open(os.path.join(OUTPUT_DIR, f"{prefix}_report.txt"), "w") as f:
                f.write(f"{prefix.capitalize()} Final Reprojection Error: {custom_reproj_error:.4f}\n")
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

        if 'custom_points' not in locals():
            custom_map_path = os.path.join(OUTPUT_DIR, "custom_map.npz")
            if os.path.exists(custom_map_path):
                data = np.load(custom_map_path)
                custom_points = data['points']
                custom_camera_centers = data['camera_centers']
                custom_reproj_error = float('nan')
            else:
                custom_points = np.array([])
                custom_camera_centers = np.array([])
                custom_reproj_error = float('nan')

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
        
        np.savez(os.path.join(OUTPUT_DIR, "colmap_map.npz"),
                 points=lookup_table['xyz'],
                 descriptors=lookup_table['descriptors'],
                 camera_centers=camera_positions)
        
        # ---------------------------------------------------------
        # Comparison with Custom Pipeline (Tasks 1-4)
        # ---------------------------------------------------------
        cd_cameras, cd_points = None, None
        if len(custom_camera_centers) > 0 and len(camera_positions) > 0:
            cd_cameras = chamfer_distance(custom_camera_centers, camera_positions)
        if len(custom_points) > 0 and len(colmap_points) > 0:
            cd_points = chamfer_distance(custom_points, colmap_points)

        report_path = os.path.join(OUTPUT_DIR, "task5_comparison_report.txt")
        print(f"\nSaving Task 5 comparison report to {report_path}...")
        with open(report_path, "w") as f:
            f.write("TASK 5: COMPARISON (CUSTOM vs COLMAP)\n")
            f.write("\n(a) Pose Comparison\n")
            f.write(f"    Custom Pipeline Recovered Poses: {len(custom_camera_centers)}\n")
            f.write(f"    COLMAP Recovered Poses:          {len(camera_positions)}\n")
            if cd_cameras is not None:
                f.write(f"    Chamfer Distance (Poses):        {cd_cameras:.6f}\n")
            f.write("\n(b) Reprojection Error\n")
            f.write(f"    Custom Mean Reproj Error: {custom_reproj_error:.4f} pixels\n")
            if colmap_reproj_error:
                f.write(f"    COLMAP Mean Reproj Error: {colmap_reproj_error:.4f} pixels\n")
            f.write("\n(c) Reconstruction Quality\n")
            f.write(f"    Custom Sparse Map Density: {len(custom_points)} points\n")
            f.write(f"    COLMAP Sparse Map Density: {len(colmap_points)} points\n")
            if cd_points is not None:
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
        
        print("Saving COLMAP and Custom point clouds and trajectories to .ply files...")
        
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_colmap_points.ply"), pcd)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_colmap_traj.ply"), traj)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_custom_points.ply"), pcd_custom)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task5_custom_traj.ply"), traj_custom)

    
    ########## Task 6
    if (args.task6):
        print("\n" + "="*50)
        print("TASK 6: CAMERA LOCALIZATION (SPLIT B)")
        print("="*50)

        # 1. Load Split B frames
        if not os.path.exists(IMG_DIR_B):
            print(f"Video {IMG_DIR_B} not found! Please check the path.")
        else:
            print(f"Loading frames from video {IMG_DIR_B}...")
            frames_b = load_frames_from_video(IMG_DIR_B, skip=FRAME_SKIP, max_frames=MAX_FRAMES, img_dir=None)
            print(f"Loaded {len(frames_b)} frames from Split B.")

            # --- A. Custom Map Localization ---
            custom_centers_b = []
            
            custom_map_path = os.path.join(OUTPUT_DIR, "custom_map.npz")
            if os.path.exists(custom_map_path):
                print("Loading Custom Map from file...")
                data = np.load(custom_map_path)
                map_pts3d = data['points']
                map_des = data['descriptors']
                if 'custom_camera_centers' not in locals():
                    custom_camera_centers = data['camera_centers']
            elif 'sfm_map' in locals() and len(sfm_map.plot_points) > 0:
                print("Using in-memory Custom Map...")
                map_des = np.array([pt.descriptors[-1] for pt in sfm_map.plot_points])
                map_pts3d = np.array([pt.position for pt in sfm_map.plot_points])
            else:
                map_pts3d, map_des = None, None

            if map_pts3d is not None and len(map_pts3d) > 0:
                print("Localizing against Custom Map...")
                custom_poses_b, custom_errors_b, custom_inliers_b, custom_inlier_ratios_b = [], [], [], []
                
                detector = create_feature_extractor(FEATURE_TYPE)

                for i, frame in enumerate(frames_b):
                    kp, des = detect_and_compute(detector, frame)
                    matches = match_features(des, map_des, ratio_thresh=0.8)
                    if len(matches) < 6:
                        continue
                    
                    pts2D = np.array([kp[m.queryIdx].pt for m in matches])
                    pts3D = np.array([map_pts3d[m.trainIdx] for m in matches])
                    
                    # Robust PnP Estimation
                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                        pts3D, pts2D, K, None, reprojectionError=8.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
                    )
                    if not success or inliers is None or len(inliers) < 6:
                        continue
                        
                    # Refine pose by minimizing reprojection error with Levenberg-Marquardt
                    pts3D_in, pts2D_in = pts3D[inliers.flatten()], pts2D[inliers.flatten()]
                    rvec, tvec = cv2.solvePnPRefineLM(pts3D_in, pts2D_in, K, None, rvec, tvec)
                    
                    R, _ = cv2.Rodrigues(rvec)
                    t = tvec.flatten()
                    
                    proj, _ = cv2.projectPoints(pts3D_in, rvec, tvec, K, None)
                    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts2D_in, axis=1)))
                    
                    custom_poses_b.append((R, t))
                    custom_centers_b.append(-(R.T @ t).flatten())
                    custom_errors_b.append(err)
                    custom_inliers_b.append(len(inliers))
                    custom_inlier_ratios_b.append(len(inliers) / len(matches))
                    
                custom_fail_rate = (len(frames_b) - len(custom_poses_b)) / len(frames_b)
                
                # Plot metrics
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.plot(custom_errors_b, marker='o')
                plt.title("Custom Map: Reproj Error (Split B)")
                plt.xlabel("Localized Frame ID"); plt.ylabel("Error (px)")
                
                plt.subplot(1, 2, 2)
                plt.plot(custom_inlier_ratios_b, marker='x', color='orange')
                plt.title("Custom Map: Inlier Ratio (Split B)")
                plt.xlabel("Localized Frame ID"); plt.ylabel("Inlier Ratio")
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, "task6_custom_metrics.png"))
                plt.close()
                
            # --- B. COLMAP Localization ---
            colmap_centers_b = []
            colmap_map_path = os.path.join(OUTPUT_DIR, "colmap_map.npz")
            
            colmap_pts3d, colmap_des = None, None
            if os.path.exists(colmap_map_path):
                print("Loading COLMAP Map from file...")
                data = np.load(colmap_map_path)
                colmap_pts3d = data['points']
                colmap_des = data['descriptors']
                if 'camera_positions' not in locals():
                    camera_positions = data['camera_centers']
            elif 'lookup_table' in locals() and 'flann_index' in lookup_table:
                print("Using in-memory COLMAP Map...")
                colmap_pts3d = lookup_table['xyz']
                colmap_des = lookup_table['descriptors']

            if colmap_pts3d is not None and len(colmap_pts3d) > 0:
                print("Localizing against COLMAP Map...")
                colmap_poses_b, colmap_errors_b, colmap_inliers_b, colmap_inlier_ratios_b = [], [], [], []
                
                sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.01)
                
                print("Building FLANN Index for COLMAP Map...")
                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
                search_params = dict(checks=50)
                flann = cv2.FlannBasedMatcher(index_params, search_params)
                flann.add([colmap_des])
                flann.train()
                
                for i, frame in enumerate(frames_b):
                    kp, des = sift.detectAndCompute(frame, None)
                    if des is None or len(des) < 6: continue
                        
                    matches = flann.knnMatch(des, k=2)
                    good_matches = [m for match_pair in matches if len(match_pair) == 2 for m, n in [match_pair] if m.distance < 0.75 * n.distance]
                    if len(good_matches) < 6: continue
                        
                    pts2D = np.array([kp[m.queryIdx].pt for m in good_matches])
                    pts3D = np.array([colmap_pts3d[m.trainIdx] for m in good_matches])
                    
                    # Robust PnP Estimation
                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                        pts3D, pts2D, K, None, reprojectionError=8.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
                    )
                    if not success or inliers is None or len(inliers) < 6:
                        continue
                        
                    # Refine pose by minimizing reprojection error with Levenberg-Marquardt
                    pts3D_in, pts2D_in = pts3D[inliers.flatten()], pts2D[inliers.flatten()]
                    rvec, tvec = cv2.solvePnPRefineLM(pts3D_in, pts2D_in, K, None, rvec, tvec)
                    
                    R, _ = cv2.Rodrigues(rvec)
                    t = tvec.flatten()
                    
                    proj, _ = cv2.projectPoints(pts3D_in, rvec, tvec, K, None)
                    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts2D_in, axis=1)))
                    
                    colmap_poses_b.append((R, t))
                    colmap_centers_b.append(-(R.T @ t).flatten())
                    colmap_errors_b.append(err)
                    colmap_inliers_b.append(len(inliers))
                    colmap_inlier_ratios_b.append(len(inliers) / len(good_matches))
                    
                colmap_fail_rate = (len(frames_b) - len(colmap_poses_b)) / len(frames_b)
                
                # Plot metrics
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.plot(colmap_errors_b, marker='o')
                plt.title("COLMAP Map: Reproj Error (Split B)")
                plt.xlabel("Localized Frame ID"); plt.ylabel("Error (px)")
                
                plt.subplot(1, 2, 2)
                plt.plot(colmap_inlier_ratios_b, marker='x', color='orange')
                plt.title("COLMAP Map: Inlier Ratio (Split B)")
                plt.xlabel("Localized Frame ID"); plt.ylabel("Inlier Ratio")
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, "task6_colmap_metrics.png"))
                plt.close()

            # Generate Text Report
            report_path = os.path.join(OUTPUT_DIR, "task6_localization_report.txt")
            with open(report_path, "w") as f:
                f.write("TASK 6: CAMERA LOCALIZATION REPORT\n")
                f.write("="*40 + "\n\n")
                
                if 'custom_poses_b' in locals():
                    f.write("--- CUSTOM MAP (Split B Localization) ---\n")
                    f.write(f"Total Frames: {len(frames_b)} | Successfully Localized: {len(custom_poses_b)}\n")
                    f.write(f"Failure Rate: {custom_fail_rate*100:.2f}%\n")
                    if custom_poses_b:
                        f.write(f"Mean Reproj Error: {np.mean(custom_errors_b):.4f} px (std: {np.std(custom_errors_b):.4f})\n")
                        f.write(f"Mean Inliers: {np.mean(custom_inliers_b):.1f} | Ratio: {np.mean(custom_inlier_ratios_b)*100:.2f}%\n")
                        if np.std(custom_inlier_ratios_b) > 0 and np.std(custom_errors_b) > 0:
                            corr = np.corrcoef(custom_inlier_ratios_b, custom_errors_b)[0,1]
                            f.write(f"Correlation (Inlier Ratio vs Reproj Error): {corr:.4f}\n")
                    f.write("\n")
                    
                if 'colmap_poses_b' in locals():
                    f.write("--- COLMAP MAP (Split B Localization) ---\n")
                    f.write(f"Total Frames: {len(frames_b)} | Successfully Localized: {len(colmap_poses_b)}\n")
                    f.write(f"Failure Rate: {colmap_fail_rate*100:.2f}%\n")
                    if colmap_poses_b:
                        f.write(f"Mean Reproj Error: {np.mean(colmap_errors_b):.4f} px (std: {np.std(colmap_errors_b):.4f})\n")
                        f.write(f"Mean Inliers: {np.mean(colmap_inliers_b):.1f} | Ratio: {np.mean(colmap_inlier_ratios_b)*100:.2f}%\n")
                        if np.std(colmap_inlier_ratios_b) > 0 and np.std(colmap_errors_b) > 0:
                            corr = np.corrcoef(colmap_inlier_ratios_b, colmap_errors_b)[0,1]
                            f.write(f"Correlation (Inlier Ratio vs Reproj Error): {corr:.4f}\n")

            print(f"Task 6 report saved to {report_path}")

            # 2. Open3D Aggregated Visualization
            try:
                import open3d as o3d
                vis_elements = []
                
                if 'custom_camera_centers' in locals():
                    traj_c_a = o3d.geometry.PointCloud()
                    traj_c_a.points = o3d.utility.Vector3dVector(custom_camera_centers)
                    traj_c_a.paint_uniform_color([0, 0, 1]) # Blue: Custom Split A
                    vis_elements.append(traj_c_a)
                
                if 'camera_positions' in locals():
                    traj_m_a = o3d.geometry.PointCloud()
                    traj_m_a.points = o3d.utility.Vector3dVector(camera_positions)
                    traj_m_a.paint_uniform_color([1, 0, 0]) # Red: COLMAP Split A
                    vis_elements.append(traj_m_a)
                    
                if len(custom_centers_b) > 0:
                    traj_c_b = o3d.geometry.PointCloud()
                    traj_c_b.points = o3d.utility.Vector3dVector(np.array(custom_centers_b))
                    traj_c_b.paint_uniform_color([0, 1, 1]) # Cyan: Custom Split B
                    vis_elements.append(traj_c_b)
                    
                if len(colmap_centers_b) > 0:
                    traj_m_b = o3d.geometry.PointCloud()
                    traj_m_b.points = o3d.utility.Vector3dVector(np.array(colmap_centers_b))
                    traj_m_b.paint_uniform_color([1, 0, 1]) # Magenta: COLMAP Split B
                    vis_elements.append(traj_m_b)
                
                if vis_elements:
                    print("\nSaving Split A & B Trajectories to task6_trajectories.ply...")
                    combined_pcd = o3d.geometry.PointCloud()
                    for element in vis_elements:
                        combined_pcd += element
                    o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "task6_trajectories.ply"), combined_pcd)
            except ImportError:
                print("Open3D not installed. Skipping Task 6 Trajectory Visualization.")


if __name__ == "__main__":
    try:
        main()
        os.system('say "We have arrived"')
    except Exception as e:
        os.system('say "Not again"')
        raise