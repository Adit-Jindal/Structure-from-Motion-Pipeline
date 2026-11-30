import os
import pycolmap
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import shutil

def run_sfm_pipeline(video_path, img_dir, workspace_path, frame_skip=5, max_frames=None):
    workspace = Path(workspace_path)
    if workspace.exists():
        shutil.rmtree(workspace)
    os.makedirs(workspace)
    img_dir = img_dir
    database_path = workspace / "database.db"
    output_path = workspace / "sparse"
    output_path.mkdir()

    # --- Step 2: COLMAP SfM ---
    pycolmap.extract_features(database_path, img_dir)
    pycolmap.match_exhaustive(database_path)
    reconstructions = pycolmap.incremental_mapping(database_path, img_dir, output_path)
    
    # Assume the largest reconstruction (first in list) is our primary model
    reconstruction = reconstructions[0]
    print(f"Reconstruction has {len(reconstruction.images)} images and {len(reconstruction.points3D)} 3D points.")
    return reconstruction, database_path

def build_2d_3d_lookup(reconstruction, database_path):
    """
    Extracts descriptors for each 3D point by averaging its 2D observations.
    Forms a Lookup Table and a KD-Tree.
    """
    print("Building 2D-3D lookup table...")
    import sqlite3
    
    # Connect to COLMAP database to get raw descriptors
    db = sqlite3.connect(str(database_path))
    cursor = db.cursor()

    # Pre-load all descriptors to avoid repeated DB queries
    print("Pre-loading descriptors from database...")
    cursor.execute("SELECT image_id, data FROM descriptors")
    image_descriptors = {}
    for row in cursor.fetchall():
        image_id = row[0]
        blob = row[1]
        if blob is None:
            continue
        image_descriptors[image_id] = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 128)
    
    cursor.close()
    db.close()

    point3d_to_descriptors = {} # Map Point3D_ID -> List of descriptors

    for point3D_id, point3D in reconstruction.points3D.items():
        point3d_to_descriptors[point3D_id] = []
        
        # Each 3D point has multiple 'tracks' (observations in different images)
        for track_el in point3D.track.elements:
            image_id = track_el.image_id
            point2D_idx = track_el.point2D_idx
            
            if image_id in image_descriptors:
                descriptors = image_descriptors[image_id]
                if point2D_idx < len(descriptors):
                    point3d_to_descriptors[point3D_id].append(descriptors[point2D_idx])

    # Average descriptors for each 3D point (creating a 'mean' descriptor)
    print("Averaging descriptors...")
    final_descriptors = []
    point3d_ids = []
    point3d_coords = []

    for p_id, desc_list in point3d_to_descriptors.items():
        mean_desc = np.mean(desc_list, axis=0).astype(np.float32)
        final_descriptors.append(mean_desc)
        point3d_ids.append(p_id)
        point3d_coords.append(reconstruction.points3D[p_id].xyz)

    final_descriptors = np.array(final_descriptors)
    
    # --- Step 3: Build FLANN KD-Tree ---
    print("Building FLANN KD-Tree...")
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    flann.add([final_descriptors])
    flann.train()

    print("Done!")
    return {
        "descriptors": final_descriptors,
        "point3d_ids": point3d_ids,
        "xyz": np.array(point3d_coords),
        "flann_index": flann
    }


from scipy.spatial import cKDTree

def chamfer_distance(p1, p2):
    # Zero-mean normalization
    p1_norm = p1 - np.mean(p1, axis=0)
    p2_norm = p2 - np.mean(p2, axis=0)
    
    # Normalize both clouds using the same scale
    scale = max(np.max(np.linalg.norm(p1_norm, axis=1)), np.max(np.linalg.norm(p2_norm, axis=1)))
    if scale > 0:
        p1_norm /= scale
        p2_norm /= scale

    tree1 = cKDTree(p1_norm)
    tree2 = cKDTree(p2_norm)
    
    dist1, _ = tree1.query(p2_norm)
    dist2, _ = tree2.query(p1_norm)
    
    return np.mean(dist1) + np.mean(dist2)

# Usage: chamfer_val = chamfer_distance(lookup_table['xyz'], ground_truth_xyz)

def compute_chamfer_distance(reconstruction, gt_points):

    recon_points = np.array([
        p.xyz for p in reconstruction.points3D.values()
    ])

    # zero-mean normalization
    recon_points = zero_mean(recon_points)
    gt_points = zero_mean(gt_points)

    cd = chamfer_distance(recon_points, gt_points)

    print(f"Chamfer Distance: {cd:.6f}")

    return cd

def zero_mean(points):
    return points - np.mean(points, axis=0)