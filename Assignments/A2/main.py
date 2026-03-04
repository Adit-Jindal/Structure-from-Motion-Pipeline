import cv2
from config import *
from camera import initialize_intrinsics
from features import *
from essential import *
from visualization import *
from utils import *

def main():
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

    E1 = estimate_E_all(pts1, pts2, K)
    E2, mask = estimate_E_ransac(
        pts1, pts2, K,
        RANSAC_THRESH,
        RANSAC_CONFIDENCE
    )

    draw_matches(img1, kp1, img2, kp2, matches)
    draw_epilines(img1, img2, pts1, pts2, E1, K)
    draw_epilines(img1, img2, pts1[mask.ravel()==1], pts2[mask.ravel()==1], E2, K)

if __name__ == "__main__":
    main()