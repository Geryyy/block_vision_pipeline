#!/usr/bin/env python3
import numpy as np
import open3d as o3d
import yaml
import os
import glob

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
TEMPLATE_DIR = "templates"
OFFSET = np.array([1.2, 0.0, 0.0])
ANGLE_THRESH_DEG = 15.0

ARROW_LEN = 0.25
ARROW_RAD = 0.01

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def axis_color(n):
    """
    Color-code a normal vector by dominant axis (object frame):
    ±X → red, ±Y → green, ±Z → blue
    """
    n = n / np.linalg.norm(n)
    ax = np.abs(n)

    if ax[0] >= ax[1] and ax[0] >= ax[2]:
        return [1, 0, 0]   # X → red
    elif ax[1] >= ax[0] and ax[1] >= ax[2]:
        return [0, 1, 0]   # Y → green
    else:
        return [0, 0, 1]   # Z → blue


def normalize(v):
    return v / np.linalg.norm(v)

def arrow(origin, direction, color):
    direction = normalize(direction)

    mesh = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=ARROW_RAD,
        cone_radius=ARROW_RAD * 2,
        cylinder_height=ARROW_LEN * 0.8,
        cone_height=ARROW_LEN * 0.2,
    )

    z = np.array([0, 0, 1])
    axis = np.cross(z, direction)
    angle = np.arccos(np.clip(np.dot(z, direction), -1, 1))

    if np.linalg.norm(axis) > 1e-6:
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(
            axis / np.linalg.norm(axis) * angle
        )
        mesh.rotate(R, center=np.zeros(3))

    mesh.translate(origin)
    mesh.paint_uniform_color(color)
    return mesh


def load_metadata(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------
# Load templates
# ------------------------------------------------------------
template_files = sorted(glob.glob(os.path.join(TEMPLATE_DIR, "*.ply")))
assert template_files, "No templates found"

cos_thresh = np.cos(np.deg2rad(ANGLE_THRESH_DEG))

geoms = []
offset = np.zeros(3)

FACE_COLORS = {
    "top":   [1, 0, 0],
    "front": [0, 1, 0],
    "right": [0, 0, 1],
    "left":  [1, 1, 0],
}

for ply_path in template_files:
    name = os.path.splitext(os.path.basename(ply_path))[0]
    yaml_path = os.path.join(TEMPLATE_DIR, f"{name}.yaml")

    if not os.path.exists(yaml_path):
        print(f"[WARN] Missing metadata for {name}")
        continue

    # load template
    pcd = o3d.io.read_point_cloud(ply_path)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    pcd.translate(offset)

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    geoms.append(pcd)

    meta = load_metadata(yaml_path)

    # --------------------------------------------------------
    # Draw face normals at FACE CENTERS
    # --------------------------------------------------------
    for face in meta["faces"]:
        face_name = face["name"]
        n_face = normalize(np.array(face["normal"]))

        # select points belonging to this face
        mask = np.dot(normals, n_face) > cos_thresh
        if not np.any(mask):
            print(f"[WARN] No points for face {face_name} in {name}")
            continue

        face_center = points[mask].mean(axis=0)
        color = axis_color(n_face)#FACE_COLORS.get(face_name, [1, 1, 1])

        geoms.append(arrow(face_center, n_face, color))

    # local frame at template center
    center = points.mean(axis=0)
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    frame.translate(center)
    geoms.append(frame)

    print(f"Loaded template: {name}")

    offset += OFFSET


# ------------------------------------------------------------
# World frame
# ------------------------------------------------------------
geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5))

# ------------------------------------------------------------
# Visualize
# ------------------------------------------------------------
o3d.visualization.draw_geometries(
    geoms,
    window_name="Templates with Face-Centered Normals",
    width=1400,
    height=900
)
