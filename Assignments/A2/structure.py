import numpy as np
import cv2

def projection_matrix(K, R, t):
    Rt = np.hstack((R, t.reshape(3,1)))
    return K @ Rt

def triangulate_point(P1, P2, x1, x2):
    A = np.zeros((4,4))
    A[0] = x1[0]*P1[2] - P1[0]
    A[1] = x1[1]*P1[2] - P1[1]
    A[2] = x2[0]*P2[2] - P2[0]
    A[3] = x2[1]*P2[2] - P2[1]

    _,_,Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) > 1e-7:
        X = X / X[3]
    return X

def triangulate_points(P1, P2, pts1, pts2):
    # pts1 and pts2 are (N, 2)
    pts1 = pts1.astype(float).T
    pts2 = pts2.astype(float).T
    
    points4D = cv2.triangulatePoints(P1, P2, pts1, pts2)
    points4D /= points4D[3]
    return points4D.T

    

class MapPoint:
    def __init__(self, position, descriptor):
        self.position = position
        self.descriptors = [descriptor]
        self.rep_descriptor = descriptor
        self.observations = 1

class Map:
    def __init__(self):
        self.points = []
        self.camera_poses = {}

    def add_point(self, position, descriptor):
        p = MapPoint(position, descriptor)
        self.points.append(p)

    def add_camera(self, frame_id, R, t):
        self.camera_poses[frame_id] = (R, t)

    def get_descriptors(self):
        return np.array([p.descriptors[0] for p in self.points])
