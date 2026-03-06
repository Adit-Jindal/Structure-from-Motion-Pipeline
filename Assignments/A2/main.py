import cv2
import argparse
from config import *
from camera import initialize_intrinsics
from features import *
from essential import *
from optimization import *
from visualization import *
from utils import *
from pose import *
from triangulation import *

def main():
    parser = argparse.ArgumentParser(description="Structure from Motion Pipeline")
    parser.add_argument('--task1', action='store_true', help='Task 1: Feature Correspondence and Essential Matrix')
    parser.add_argument('--task2', action='store_true', help='Task 2: Triangulation and Pose Recovery')
    parser.add_argument('--task3', action='store_true', help='Task 3: Incremental Mapping')
    parser.add_argument('--task4', action='store_true', help='Task 4: Bundle Adjustment')
    parser.add_argument('--task5', action='store_true', help='Task 5: Pre-existing SfM Pipeline')
    parser.add_argument('--task6', action='store_true', help='Task 6: Camera Localization')
    args = parser.parse_args()

    frames = load_frames_from_video(DATASET_PATH, FRAME_SKIP, MAX_FRAMES)

    img1 = frames[0]
    img2 = frames[1]

    H, W = img1.shape[:2]
    K = initialize_intrinsics(W, H)

    detector = create_feature_extractor(FEATURE_TYPE)

    kp1, des1 = detect_and_compute(detector, img1)
    kp2, des2 = detect_and_compute(detector, img2)

    matches = match_descriptors(des1, des2, FEATURE_TYPE)

    pts1 = keypoints_to_array(kp1, matches, True)
    pts2 = keypoints_to_array(kp2, matches, False)

    E2, mask = estimate_E_ransac(
        pts1, pts2, K,
        RANSAC_THRESH,
        RANSAC_CONFIDENCE
    )

    # Task1
    if (args.task1):
        E1 = estimate_E_all(pts1, pts2, K)
        draw_matches(img1, kp1, img2, kp2, matches)
        draw_epilines(img1, img2, pts1, pts2, E1, K)
        draw_epilines(img1, img2, pts1[mask.ravel()==1], pts2[mask.ravel()==1], E2, K)

    # Task2
    poses = decompose_essential(E2) # continuing with E2 only since it is more robust
    best_pose = None
    best_count = 0

    for R,t in poses:
        P1 = projection_matrix(K, np.eye(3), np.zeros(3))
        P2 = projection_matrix(K, R, t)
        points = triangulate_points(P1,P2,pts1,pts2)
        count = count_positive_depth(points,R,t)
        print(f"Pose: R={R}, t={t}, Positive Depth Count: {count}")
        if count > best_count:
            best_count = count
            best_pose = (R,t)
            best_points = points

    R_best, t_best = best_pose
    P1 = K @ np.hstack((np.eye(3), np.zeros((3,1))))
    P2 = K @ np.hstack((R_best, t_best.reshape(3,1)))

    refined_points = []
    for X,p1,p2 in zip(best_points,pts1,pts2):
        X_refined = refine_point(X, [P1,P2], [p1,p2])
        refined_points.append(X_refined)
    refined_points = np.array(refined_points)

    error_linear = mean_reprojection_error(best_points, [P1, P2], [pts1, pts2])
    print(f"Average reprojection error (before refinement): {error_linear:.2f} px")
    error_refined = mean_reprojection_error(refined_points, [P1, P2], [pts1, pts2])
    print(f"Average reprojection error (after refinement): {error_refined:.2f} px")

    plot_point_cloud(best_points)
    plot_point_cloud(refined_points)
    
if __name__ == "__main__":
    main()