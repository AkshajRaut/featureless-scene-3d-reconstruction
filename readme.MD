# Featureless Scene 3D Reconstruction

Reconstructing indoor environments with low texture or featureless surfaces is difficult for traditional Structure-from-Motion pipelines. Methods like COLMAP rely heavily on feature matching, which often fails in scenes such as plain white corridors or smooth walls.

This project explores LiDAR assisted reconstruction using Polycam ARKit poses combined with TSDF fusion to generate stable 3D reconstructions even when feature matching fails.

## Overview

Traditional pipelines:

Camera Images -> Feature Detection -> Feature Matching -> Pose Estimation -> Reconstruction

Failure point in featureless scenes:
Feature matching becomes unreliable or completely fails.

This project bypasses that limitation by using:

- ARKit camera poses
- LiDAR depth maps
- TSDF volumetric fusion

Result:

No feature matching required.

## Method

Pipeline:

1. Capture dataset using Polycam LiDAR mode
2. Export keyframes containing:
   - RGB images
   - Depth maps
   - Confidence maps
   - Camera intrinsics
   - ARKit poses
3. Fuse RGB-D frames into a TSDF volume using Open3D
4. Extract:
   - 3D mesh
   - Point cloud

Key advantages:

- Works in featureless environments
- Uses true depth measurements
- No pose estimation required
- Robust to smooth walls and low texture scenes

## Repository Structure

```
featureless-scene-3d-reconstruction/

polycam_tsdf.py        # TSDF fusion pipeline
polycam/               # Polycam exported dataset
   keyframes/
       cameras/
       depth/
       images/
       confidence/

output_polycam/        # Generated mesh and point cloud
```

## Installation

Requirements:

- Python 3.9+
- Open3D
- NumPy
- Pillow

Install dependencies:

```
pip install open3d numpy pillow
```

## Usage

Run TSDF fusion directly from a Polycam export:

```
python polycam_tsdf.py --data polycam/keyframes --output output_polycam
```

### Important Parameters

| Parameter | Description |
|---|---|
| --voxel-size | TSDF voxel resolution (meters) |
| --max-depth | Maximum depth used for fusion |
| --conf-threshold | Minimum depth confidence |
| --subsample | Use every Nth frame |
| --max-blur | Skip blurry frames |

Example:

```
python polycam_tsdf.py \\
--data polycam/keyframes \\
--output reconstruction \\
--voxel-size 0.03 \\
--subsample 2
```

## Output

The script produces:

```
mesh.ply
pointcloud.ply
```

These can be visualized in:

- Open3D
- MeshLab
- CloudCompare
- Blender

## Example Scenario

[Dataset: 1658 images captured in a plain white indoor corridor](https://drive.google.com/file/d/1iC1NMSPx7gD7Oz1oJ5o-8Uqb7irj0nG8/view?usp=sharing)

Results:

| Method | Outcome |
|---|---|
| COLMAP + Gaussian Splatting | Failed pose estimation |
| LoFTR / LightGlue | Sparse matches |
| Polycam LiDAR + TSDF | Stable reconstruction |

This demonstrates how depth assisted fusion can solve reconstruction problems in featureless environments.

## Key Idea

When visual features disappear, geometry from LiDAR becomes the reliable signal.

Instead of estimating camera poses from images, this pipeline directly uses ARKit poses and depth measurements to build a 3D model.

## Future Improvements

Potential extensions:

- Depth filtering and outlier rejection
- TSDF truncation tuning
- Integration with Gaussian Splatting using known poses
- Real time fusion pipeline

