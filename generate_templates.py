#!/usr/bin/env python3
import numpy as np
import open3d as o3d
import os

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
CAD_PATH = "ConcreteBlock.ply"
OUT_DIR = "templates"
N_POINTS = 2_000
ANGLE_THRESH_DEG = 15.0

os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Face normals in canonical object frame
# ------------------------------------------------------------
FACE_NORMALS = {
    "top":    np.array([0, 0,  1]),
    # "bottom": np.array([0, 0, -1]),
    "front":  np.array([1, 0,  0]),
    # "back":   np.array([-1, 0,  0]),
    "right":  np.array([0, 1,  0]),
    "left":   np.array([0, -1,  0]),
}

# ------------------------------------------------------------
# Template definitions
# ------------------------------------------------------------
TEMPLATES = {
    "top": ["top"],

    "top_front_short": ["top", "front"],
    "top_front_long":  ["top", "right"],

    "top_front_short_left":  ["top", "front", "left"],
    "top_front_short_right": ["top", "front", "right"],
    # "top_front_long_left":   ["top", "right", "left"],
    # "top_front_long_right":  ["top", "right", "right"],
}

# ------------------------------------------------------------
# Load & sample CAD
# ------------------------------------------------------------
mesh = o3d.io.read_triangle_mesh(CAD_PATH)
assert not mesh.is_empty()

mesh.compute_vertex_normals()
pcd = mesh.sample_points_poisson_disk(N_POINTS)

points  = np.asarray(pcd.points)
normals = np.asarray(pcd.normals)

# ------------------------------------------------------------
# Face classification by normal direction
# ------------------------------------------------------------
cos_thresh = np.cos(np.deg2rad(ANGLE_THRESH_DEG))

def point_matches_faces(n, faces):
    for f in faces:
        if (np.dot(n, FACE_NORMALS[f])) > cos_thresh:
            return True
    return False

# ------------------------------------------------------------
# Generate templates
# ------------------------------------------------------------
for name, faces in TEMPLATES.items():
    mask = np.array([point_matches_faces(n, faces) for n in normals])

    tpl = o3d.geometry.PointCloud()
    tpl.points  = o3d.utility.Vector3dVector(points[mask])
    tpl.normals = o3d.utility.Vector3dVector(normals[mask])

    print(f"{name}: {len(tpl.points)} points")

    # o3d.io.write_point_cloud(
    #     os.path.join(OUT_DIR, f"{name}.pcd"),
    #     tpl
    # )

    o3d.io.write_point_cloud(
        os.path.join(OUT_DIR, f"{name}.ply"),
        tpl,
        write_ascii=False   # binary PLY (recommended)
    )

print("Templates written to:", OUT_DIR)
