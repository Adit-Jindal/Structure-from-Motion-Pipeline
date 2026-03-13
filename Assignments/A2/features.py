import cv2
import numpy as np

def create_feature_extractor(feature_type="ORB"):
    if feature_type == "ORB":
        return cv2.ORB_create(5000)
    elif feature_type == "SIFT":
        return cv2.SIFT_create(
            nfeatures = 8000,
            contrastThreshold = 0.01,
        )
    else:
        raise ValueError("Unsupported feature type")

def detect_and_compute(detector, image):
    keypoints, descriptors = detector.detectAndCompute(image, None)
    return keypoints, descriptors

def filter_keypoints(kp, des, img_shape):
    # kp, des = central_filter(kp, des, img_shape)
    # kp, des = grid_filter(kp, des, img_shape)
    kp, des = filter_by_scale(kp, des)
    return kp, des

def central_filter(kp, des, img_shape, keep_ratio=0.8):
    h, w = img_shape[:2]
    cx, cy = w // 2, h // 2
    keep_indices = [i for i, k in enumerate(kp) if (abs(k.pt[0] - cx) < w * keep_ratio and abs(k.pt[1] - cy) < h * keep_ratio)]
    kp = [kp[i] for i in keep_indices]
    des = des[keep_indices]
    return kp, des

def grid_filter(kp, des, img_shape, grid=(8,8), max_per_cell=15):
    h, w = img_shape[:2]
    gh, gw = grid
    cell_h = h / gh
    cell_w = w / gw
    cells = {}
    for i, k in enumerate(kp):
        x, y = k.pt
        cx = min(int(x / cell_w), gw-1)
        cy = min(int(y / cell_h), gh-1)
        cells.setdefault((cx, cy), []).append((k.response, i))
    keep = []
    for cell in cells.values():
        # skip dense cells
        if len(cell) > max_per_cell:
            continue
        keep.extend([idx for _, idx in cell])
    kp = [kp[i] for i in keep]
    des = des[keep]
    return kp, des

def filter_by_scale(kp, des, min_size=6):
    kp_f = []
    des_f = []
    for k, d in zip(kp, des):
        if k.size >= min_size:
            kp_f.append(k)
            des_f.append(d)
    return kp_f, np.array(des_f)

def match_descriptors(des1, des2, feature_type="SIFT", ratio=0.75):
    if des1 is None or des2 is None:
        return []
    if feature_type == "ORB":
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des1, des2)
        return sorted(matches, key=lambda x: x.distance)
    elif feature_type == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        knn_matches = matcher.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in knn_matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    return good_matches







def extract_features(frames, feature_type="SIFT", nfeatures=8000):
    features = []
    if feature_type == "SIFT":
        detector = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.01)
    elif feature_type == "ORB":
        detector = cv2.ORB_create(nfeatures=nfeatures)
    else:
        raise ValueError("Unsupported feature type")

    for frame in frames:
        kp, des = detector.detectAndCompute(frame, None)
        features.append((kp, des))
    return features

def match_features(des1, des2, ratio_thresh=0.75):
    # try for window matching as well
    bfmatcher = cv2.BFMatcher()
    matches = bfmatcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for m, n in matches:
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)
    return good_matches
