# Structure from Motion: 3D Reconstruction Pipeline

A computer vision project exploring **Structure-from-Motion (SfM)** through a custom incremental reconstruction pipeline and a separate COLMAP-based workflow.

The project reconstructs sparse 3D scene geometry from image sequences by estimating camera motion, establishing feature correspondences across views, and triangulating 3D points.

## Overview

The project implements two approaches to sparse 3D reconstruction:

- **Custom SfM pipeline:** Builds a 3D map incrementally, starting from two-view geometry and registering subsequent camera views.
- **COLMAP-based pipeline:** Uses COLMAP for feature extraction, matching, and incremental reconstruction, then builds a descriptor-based lookup structure associating 3D map points with their image features.

## Pipeline Architecture

```mermaid
flowchart TD
    A["Input image sequence"] --> B["Feature extraction<br/>SIFT / ORB"]
    B --> C["Feature matching"]
    C --> D["Essential Matrix estimation<br/>RANSAC"]
    D --> E["Camera pose recovery<br/>SVD + cheirality"]
    E --> F["Initial 3D points<br/>Triangulation"]
    F --> G["Initial sparse map"]
    G --> H["Process subsequent frames"]
    H --> I["2D–3D correspondences"]
    I --> J["Camera registration<br/>PnP + RANSAC"]
    J --> K["Triangulate new points"]
    K --> L["Updated sparse map"]
    L --> H
    L --> M["Point cloud and camera trajectory"]

    A -.-> N["COLMAP workflow"]
    N --> O["Feature extraction and matching"]
    O --> P["Incremental reconstruction"]
    P --> Q["3D points and feature tracks"]
    Q --> R["Descriptor aggregation"]
    R --> S["FLANN KD-tree"]


style A fill:#d4edda,stroke:#28a745,color:#155724
style B fill:#d4edda,stroke:#28a745,color:#155724
style C fill:#d4edda,stroke:#28a745,color:#155724
style D fill:#d4edda,stroke:#28a745,color:#155724
style E fill:#d4edda,stroke:#28a745,color:#155724
style F fill:#d4edda,stroke:#28a745,color:#155724
style G fill:#d4edda,stroke:#28a745,color:#155724
style H fill:#d4edda,stroke:#28a745,color:#155724
style I fill:#d4edda,stroke:#28a745,color:#155724
style J fill:#d4edda,stroke:#28a745,color:#155724
style K fill:#d4edda,stroke:#28a745,color:#155724
style L fill:#d4edda,stroke:#28a745,color:#155724
style M fill:#d4edda,stroke:#28a745,color:#155724
style N fill:#d4edda,stroke:#28a745,color:#155724
style O fill:#d4edda,stroke:#28a745,color:#155724
style P fill:#d4edda,stroke:#28a745,color:#155724
style Q fill:#d4edda,stroke:#28a745,color:#155724
style R fill:#d4edda,stroke:#28a745,color:#155724
style S fill:#d4edda,stroke:#28a745,color:#155724
```

## Custom Incremental SfM

The custom pipeline combines two-view geometry with incremental map construction.

### 1. Feature Detection and Matching

- Extract image features using SIFT or ORB.
- Match descriptors across consecutive views.
- Estimate the Essential Matrix using RANSAC to reject outlier correspondences.
- Examine feature matches and epipolar geometry.

### 2. Two-View Reconstruction

- Decompose the Essential Matrix into candidate camera poses.
- Select the valid pose using the cheirality constraint.
- Triangulate matched features to obtain initial 3D points.
- Refine triangulated points by minimizing reprojection error.

### 3. Incremental Mapping

- Initialize the map using the first two views.
- Associate features in subsequent frames with existing 3D map points.
- Estimate new camera poses using PnP with RANSAC.
- Triangulate additional points from consecutive views and grow the sparse reconstruction.

## COLMAP-Based Reconstruction

A separate workflow uses **COLMAP** through its Python bindings (`pycolmap`) to perform feature extraction, exhaustive matching, and incremental mapping.

The resulting reconstruction is further processed to build a 2D–3D lookup structure:

- Associate image observations and their descriptors with reconstructed 3D points through feature tracks.
- Aggregate descriptors belonging to each 3D point into a representative descriptor.
- Build a FLANN KD-tree over the representative descriptors for efficient nearest-neighbour lookup.

## Technical Components

- **Feature extraction and matching:** SIFT, ORB
- **Geometric estimation:** Essential Matrix, RANSAC, SVD decomposition, cheirality
- **3D reconstruction:** Triangulation, incremental mapping, PnP
- **Optimization:** Point refinement and reprojection-error evaluation
- **Mapping and retrieval:** Feature tracks, descriptor aggregation, FLANN KD-tree
- **Visualization:** Sparse point clouds and camera trajectories

## Technologies

Python · OpenCV · NumPy · SciPy · COLMAP / pycolmap · Open3D · Matplotlib

## Installation

Clone the repository and navigate into the project directory:

```bash
git clone https://github.com/Adit-Jindal/Structure-from-Motion-Pipeline.git
cd Structure-from-Motion-Pipeline
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Configuration and Input Data

Pipeline settings are defined in `config.py`.

Important configuration values include:

| Setting             | Purpose                                                      |
| ------------------- | ------------------------------------------------------------ |
| `IMG_DIR`           | Directory containing input image frames (default: `images/`) |
| `DATASET_PATH`      | Dataset video path used by the COLMAP workflow               |
| `FEATURE_TYPE`      | Feature extractor (`SIFT` by default)                        |
| `FRAME_SKIP`        | Frame sampling interval for the COLMAP workflow              |
| `MAX_FRAMES`        | Optional limit on the number of frames                       |
| `WORKSPACE_DIR`     | COLMAP workspace directory                                   |
| `RANSAC_THRESH`     | RANSAC reprojection threshold                                |
| `RANSAC_CONFIDENCE` | RANSAC confidence level                                      |

For the custom pipeline, place the extracted image frames in the directory specified by `IMG_DIR`. The images are read in sorted filename order.

Update the paths in `config.py` to match your local dataset and workspace.

The camera intrinsics for the custom pipeline are initialized from the image dimensions using a heuristic focal-length estimate and the image centre as the principal point.

## Usage

The pipeline is launched through `main.py`.

### Custom incremental reconstruction

```bash
python main.py
```

Optional diagnostic flags:

```bash
python main.py --task1 --task2
```

- `--task1`: Displays feature correspondences and epipolar geometry.
- `--task2`: Prints candidate pose and positive-depth information, along with reprojection errors before and after point refinement.

The custom pipeline proceeds through initial two-view reconstruction and incremental mapping in this execution path.

### COLMAP-based reconstruction

```bash
python main.py --task5
```

This executes the separate COLMAP workflow, constructs the descriptor-based 2D–3D lookup structure, and visualizes the resulting point cloud and camera trajectory.

## Repository Structure

```text
Structure-from-Motion-Pipeline/
├── README.md
├── main.py
├── config.py
├── camera.py
├── features.py
├── essential.py
├── structure.py
├── optimization.py
├── visualization.py
├── utils.py
├── run_colmap.py
├── requirements.txt
├── output/
└── colmap/
```

The Python modules separate feature processing, geometric estimation, map construction, optimization, visualization, and COLMAP integration. The `output/` and `colmap/` directories hold generated project artefacts and workspace data.
