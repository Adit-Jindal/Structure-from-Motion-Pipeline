import numpy as np
import cv2

def triangulate_points(pts1, pts2, K, R, t):
    '''
    gives back 3D coordinates, homgenized
    '''
    P1 = K @ np.hstack((np.eye(3), np.zeros((3,1))))
    P2 = K @ np.hstack((R, t.reshape(3,1)))
    
    pts4D = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    pts4D /= pts4D[3]  # Convert to Euclidean
    return pts4D[:3].T





def compute_pose(kp1, kp2, matches, K):
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K)

    return R, t, pts1, pts2






class MapPoint:
    def __init__(self, position):
        self.position = position
        self.observations = []
        self.descriptors = []

class Map:
    def __init__(self):
        self.plot_points = []
        self.camera_poses = {}
        self.descriptors_order = []
        self.points_order = []






def count_positive_depth(points3D, R, t): # chierality test
    count = 0
    for X in points3D:
        X_cam1 = X[:3]
        X_cam2 = R @ X_cam1 + t
        if X_cam1[2] > 0 and X_cam2[2] > 0:
            count += 1
    return count
