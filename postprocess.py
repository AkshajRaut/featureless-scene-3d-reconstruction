"""
Post-process the reconstruction mesh:
1. Remove floating artifacts (small disconnected components)
2. Statistical outlier removal
3. Taubin smoothing (removes noise without shrinking)
4. Remove degenerate triangles

Usage:
    python postprocess.py --mesh output/mesh.ply --output output/mesh_clean.ply
"""

import argparse
import open3d as o3d
import numpy as np


def clean_mesh(mesh_path: str, output_path: str, smooth_iter: int = 5):
    print(f"Loading mesh from {mesh_path}...")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.compute_vertex_normals()
    print(f"  Vertices: {len(mesh.vertices):,}  Triangles: {len(mesh.triangles):,}")

    # Step 1: Remove degenerate/duplicate geometry
    print("\nCleaning degenerate geometry...")
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    print(f"  After clean: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles")

    # Step 2: Keep only the largest connected component (removes floating blobs)
    print("\nRemoving floating artifacts (keeping largest component)...")
    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)

    # Keep clusters with > 1% of the largest cluster's triangles
    largest = cluster_n_triangles.max()
    keep_threshold = largest * 0.01
    mask = cluster_n_triangles[triangle_clusters] >= keep_threshold
    mesh.remove_triangles_by_mask(~mask)
    mesh.remove_unreferenced_vertices()
    print(f"  After filtering: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles")

    # Step 3: Taubin smoothing (reduces noise without shrinking)
    print(f"\nApplying Taubin smoothing ({smooth_iter} iterations)...")
    mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iter)
    mesh.compute_vertex_normals()

    # Step 4: Save
    o3d.io.write_triangle_mesh(output_path, mesh)
    print(f"\nSaved cleaned mesh → {output_path}")
    return mesh


def clean_pointcloud(pcd_path: str, output_path: str):
    print(f"\nLoading pointcloud from {pcd_path}...")
    pcd = o3d.io.read_point_cloud(pcd_path)
    print(f"  Points: {len(pcd.points):,}")

    # Statistical outlier removal
    print("Statistical outlier removal...")
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print(f"  After removal: {len(pcd_clean.points):,} points")

    o3d.io.write_point_cloud(output_path, pcd_clean)
    print(f"Saved cleaned pointcloud → {output_path}")
    return pcd_clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", default="output/mesh.ply")
    parser.add_argument("--pcd", default="output/pointcloud.ply")
    parser.add_argument("--output-mesh", default="output/mesh_clean.ply")
    parser.add_argument("--output-pcd", default="output/pointcloud_clean.ply")
    parser.add_argument("--smooth", type=int, default=5, help="Taubin smoothing iterations")
    parser.add_argument("--visualize", action="store_true", help="Open viewer after processing")
    args = parser.parse_args()

    mesh = clean_mesh(args.mesh, args.output_mesh, smooth_iter=args.smooth)
    pcd = clean_pointcloud(args.pcd, args.output_pcd)

    if args.visualize:
        import os
        os.environ.setdefault("DISPLAY", ":1")
        print("\nOpening viewer...")
        o3d.visualization.draw_geometries(
            [mesh],
            window_name="Cleaned Mesh",
            width=1280, height=720,
            mesh_show_back_face=True,
        )


if __name__ == "__main__":
    main()
