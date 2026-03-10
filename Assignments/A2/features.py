import cv2

def create_feature_extractor(feature_type="ORB"):
    if feature_type == "ORB":
        return cv2.ORB_create(5000)
    elif feature_type == "SIFT":
        return cv2.SIFT_create()
    else:
        raise ValueError("Unsupported feature type")

def detect_and_compute(detector, image):
    keypoints, descriptors = detector.detectAndCompute(image, None)
    return keypoints, descriptors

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