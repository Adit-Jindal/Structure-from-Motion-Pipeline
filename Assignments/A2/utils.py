import cv2
import numpy as np
import os

def load_frames_from_video(video_path, skip=5, max_frames=None):
    """
    Extract frames from an mp4 video.

    Args:
        video_path (str): path to .mp4 file
        skip (int): sample every `skip` frames
        max_frames (int or None): limit number of frames (for debugging)

    Returns:
        List of BGR images (numpy arrays)
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    frames = []
    frame_id = 0
    extracted = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % skip == 0:
            frames.append(frame)
            extracted += 1

            if max_frames is not None and extracted >= max_frames:
                break

        frame_id += 1

    cap.release()
    return frames

def keypoints_to_array(kp, matches, query=True):
    if query:
        return np.float32([kp[m.queryIdx].pt for m in matches])
    else:
        return np.float32([kp[m.trainIdx].pt for m in matches])