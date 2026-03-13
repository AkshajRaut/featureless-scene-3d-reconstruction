"""
Direct TSDF fusion from Polycam export.
Uses ARKit camera poses + LiDAR depth maps — no pose estimation needed.

Usage:
    python polycam_tsdf.py --data polycam/keyframes --output output_polycam
"""

import argparse
import json
import os
import numpy as np
import open3d as o3d
from pathlib import Path
from PIL import Image


def load_camera(json_path: str):
    with open(json_path) as f:
        d = json.load(f)

    # Polycam stores c2w as t_RC where R=row, C=col
    c2w = np.array([
        [d['t_00'], d['t_01'], d['t_02'], d['t_03']],
        [d['t_10'], d['t_11'], d['t_12'], d['t_13']],
        [d['t_20'], d['t_21'], d['t_22'], d['t_23']],
        [0,         0,         0,         1        ]
    ], dtype=np.float64)

    # ARKit uses +Y up, +Z toward viewer (backward).
    # Open3D/OpenCV expects +Y down, +Z forward.
    # Apply flip before inverting to get correct w2c.
    flip = np.diag([1., -1., -1., 1.])
    w2c = np.linalg.inv(c2w @ flip)

    intrinsics = np.array([
        [d['fx'],  0,       d['cx']],
        [0,        d['fy'], d['cy']],
        [0,        0,       1      ]
    ], dtype=np.float64)

    return w2c, intrinsics, d['width'], d['height'], d.get('blur_score', 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='polycam/keyframes', help='Path to keyframes dir')
    parser.add_argument('--output', default='output_polycam')
    parser.add_argument('--voxel-size', type=float, default=0.04,
                        help='TSDF voxel size in metres (default 0.04 = 4cm)')
    parser.add_argument('--conf-threshold', type=int, default=128,
                        help='Min confidence value 0-255 (default 128)')
    parser.add_argument('--max-depth', type=float, default=6.0,
                        help='Max depth in metres (default 6.0)')
    parser.add_argument('--subsample', type=int, default=1,
                        help='Use every Nth frame (default 1 = all)')
    parser.add_argument('--max-blur', type=float, default=500.0,
                        help='Skip frames with blur_score above this (default 500)')
    args = parser.parse_args()

    data_dir = Path(args.data)
    cam_dir  = data_dir / 'cameras'
    dep_dir  = data_dir / 'depth'
    img_dir  = data_dir / 'images'
    con_dir  = data_dir / 'confidence'

    # Match frames by timestamp (filename stem)
    cam_files = sorted(cam_dir.glob('*.json'))
    timestamps = [f.stem for f in cam_files]
    print(f"Found {len(timestamps)} frames")

    # Filter: only frames that have all four files
    valid = [t for t in timestamps
             if (dep_dir / f'{t}.png').exists()
             and (img_dir / f'{t}.jpg').exists()]
    valid = valid[::args.subsample]
    print(f"Using {len(valid)} frames (subsample=1/{args.subsample})")

    os.makedirs(args.output, exist_ok=True)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=args.voxel_size,
        sdf_trunc=args.voxel_size * 4,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    integrated = 0
    skipped_blur = 0

    for i, t in enumerate(valid):
        w2c, K, img_w, img_h, blur = load_camera(cam_dir / f'{t}.json')

        if blur > args.max_blur:
            skipped_blur += 1
            continue

        # Load depth (uint16 millimetres → float32 metres)
        depth_raw = np.array(Image.open(dep_dir / f'{t}.png'), dtype=np.float32)
        depth_m = depth_raw / 1000.0

        dep_h, dep_w = depth_m.shape

        # Load confidence and mask low-confidence pixels
        if (con_dir / f'{t}.png').exists():
            conf = np.array(Image.open(con_dir / f'{t}.png'))
            depth_m[conf < args.conf_threshold] = 0.0

        # Clamp max depth
        depth_m[depth_m > args.max_depth] = 0.0

        # Load colour image resized to depth resolution
        color = np.array(Image.open(img_dir / f'{t}.jpg').resize((dep_w, dep_h)))

        # Scale intrinsics to depth resolution
        sx, sy = dep_w / img_w, dep_h / img_h
        K_dep = K.copy()
        K_dep[0] *= sx
        K_dep[1] *= sy

        color_o3d = o3d.geometry.Image(color.astype(np.uint8))
        depth_o3d = o3d.geometry.Image(depth_m.astype(np.float32))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0,
            depth_trunc=args.max_depth,
            convert_rgb_to_intensity=False,
        )

        intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
            dep_w, dep_h,
            K_dep[0, 0], K_dep[1, 1],
            K_dep[0, 2], K_dep[1, 2],
        )

        volume.integrate(rgbd, intrinsic_o3d, w2c)
        integrated += 1

        if (i + 1) % 100 == 0 or i == len(valid) - 1:
            print(f"  Integrated {integrated}/{len(valid)} frames (skipped {skipped_blur} blurry)")

    print(f"\nExtracting mesh...")
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()

    mesh_path = os.path.join(args.output, 'mesh.ply')
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    print(f"Saved mesh      → {mesh_path}  ({len(mesh.vertices):,} vertices)")

    pcd = volume.extract_point_cloud()
    pcd_path = os.path.join(args.output, 'pointcloud.ply')
    o3d.io.write_point_cloud(pcd_path, pcd)
    print(f"Saved pointcloud → {pcd_path}  ({len(pcd.points):,} points)")


if __name__ == '__main__':
    main()
