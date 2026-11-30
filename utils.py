import cv2
import numpy as np
import os
import shutil

def load_frames_from_video(video_path, skip=5, max_frames=None, img_dir=None):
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

    scale = 0.5

    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    frames = []
    frame_id = 0
    extracted = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, None, fx=scale, fy=scale)

        if frame_id % skip == 0:
            frames.append(frame)
            extracted += 1

            if max_frames is not None and extracted >= max_frames:
                break

        frame_id += 1

    cap.release()
    if img_dir:
        if not os.path.exists(img_dir):
            os.makedirs(img_dir)
        else:
            shutil.rmtree(img_dir)
            os.makedirs(img_dir)
        for idx, frame in enumerate(frames):
            cv2.imwrite(os.path.join(img_dir, f"frame_{idx:05d}.png"), frame)
    return frames

def keypoints_to_array(kp, matches, query=True):
    """
    Convert matched keypoints to array of coordinates
    kp = lsit of cv2.KeyPoint of a single image
    matches = list of cv2.DMatch between two sets of keypoints
    query = if True, return coordinates from first image in the match, else from second image
    """
    if query:
        return np.float32([kp[m.queryIdx].pt for m in matches])
    else:
        return np.float32([kp[m.trainIdx].pt for m in matches])