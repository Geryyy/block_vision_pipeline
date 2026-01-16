#!/usr/bin/env python3
import numpy as np
import open3d as o3d
import glob
import yaml
import copy
import os
import time

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
PCD_PLY = "segmented_concrete_block.ply"
TEMPLATE_DIR = "templates"
CALIB_YAML = "/home/geraldebmer/Documents/2025-07-14_concrete_blocks/calib_zed2i_to_seyond.yaml"

DIST_THRESH = 0.05
MAX_PLANES = 3
MIN_INLIERS = 50

ICP_DIST = 0.04

# World frame (after pitch compensation)
Z_WORLD = np.array([0, -1, 0])   # up (top face)
X_WORLD = np.array([0,  0, -1])  # forward (front face)

ANGLE_THRESH = np.cos(np.deg2rad(30.0))

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def normalize(v):
    return v / np.linalg.norm(v)

def compute_center(pcd):
    return np.mean(np.asarray(pcd.points), axis=0)

def extract_planes(pcd, max_planes):
    planes = []
    rest = pcd
    for _ in range(max_planes):
        if len(rest.points) < MIN_INLIERS:
            break
        plane, idx = rest.segment_plane(DIST_THRESH, 3, 2000)
        if len(idx) < MIN_INLIERS:
            break
        pc = rest.select_by_index(idx)
        planes.append((plane, pc))
        rest = rest.select_by_index(idx, invert=True)
    return planes

# ------------------------------------------------------------
# Timing start
# ------------------------------------------------------------
t_start = time.perf_counter()

# ------------------------------------------------------------
# Load & transform observation into world-aligned camera frame
# ------------------------------------------------------------
pcd = o3d.io.read_point_cloud(PCD_PLY)
assert not pcd.is_empty()

with open(CALIB_YAML, "r") as f:
    calib = yaml.safe_load(f)
T_lidar_cam = np.asarray(calib["T"], dtype=float).reshape(4, 4)

T_cam_lidar = np.linalg.inv(T_lidar_cam)
T_pitch = np.eye(4)
T_pitch[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz([-np.pi / 6, 0, 0])

pcd.transform(T_pitch @ T_cam_lidar)

pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
pcd.estimate_normals()
pcd.paint_uniform_color([0.7, 0.7, 0.7])

pcd_center = compute_center(pcd)

# ------------------------------------------------------------
# Extract & classify planes
# ------------------------------------------------------------
planes = extract_planes(pcd, MAX_PLANES)
num_planes = len(planes)

if num_planes < 2:
    raise RuntimeError("Insufficient planes for pose estimation")

n_top = None
n_front = None

for plane, pc in planes:
    n = normalize(plane[:3])
    if np.dot(n, Z_WORLD) < 0:
        n = -n

    if abs(np.dot(n, Z_WORLD)) > ANGLE_THRESH:
        n_top = n
    elif abs(np.dot(n, X_WORLD)) > ANGLE_THRESH:
        n_front = n

if n_top is None or n_front is None:
    raise RuntimeError("Required planes (top/front) not detected")

# ------------------------------------------------------------
# Build object frame from PCL
# ------------------------------------------------------------
z_cam = normalize(n_top)
x_cam = normalize(n_front)
x_cam = normalize(x_cam - np.dot(x_cam, z_cam) * z_cam)
y_cam = normalize(np.cross(z_cam, x_cam))

R_obs = np.column_stack([x_cam, y_cam, z_cam])

# ------------------------------------------------------------
# Load templates + metadata
# ------------------------------------------------------------
templates = []
for ply_path in sorted(glob.glob(f"{TEMPLATE_DIR}/*.ply")):
    yaml_path = ply_path.replace(".ply", ".yaml")
    if not os.path.exists(yaml_path):
        continue

    with open(yaml_path, "r") as f:
        meta = yaml.safe_load(f)

    tpl = o3d.io.read_point_cloud(ply_path)
    tpl.estimate_normals()

    templates.append({
        "name": os.path.basename(ply_path),
        "pcd": tpl,
        "num_faces": meta["num_faces"],
    })

# ------------------------------------------------------------
# Select templates by visible face count
# ------------------------------------------------------------
candidates = [t for t in templates if t["num_faces"] == num_planes]
if not candidates:
    raise RuntimeError("No matching template candidates")

# ------------------------------------------------------------
# Global registration + ICP refinement
# ------------------------------------------------------------
results = []

for tpl in candidates:
    tpl_pcd = tpl["pcd"]
    tpl_center = compute_center(tpl_pcd)

    # Global init
    T_init = np.eye(4)
    T_init[:3, :3] = R_obs
    T_init[:3, 3] = pcd_center - R_obs @ tpl_center

    # ICP refinement
    result_icp = o3d.pipelines.registration.registration_icp(
        tpl_pcd,
        pcd,
        ICP_DIST,
        T_init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
    )

    results.append({
        "name": tpl["name"],
        "result": result_icp,
        "tpl": tpl_pcd,
    })

# ------------------------------------------------------------
# Select best result
# ------------------------------------------------------------
best = max(
    results,
    key=lambda r: (r["result"].fitness, -r["result"].inlier_rmse)
)

# ------------------------------------------------------------
# Timing end
# ------------------------------------------------------------
t_end = time.perf_counter()
print(f"\nExecution time: {(t_end - t_start)*1000:.1f} ms")
print(f"Best template: {best['name']}")
print(
    f"Fitness={best['result'].fitness:.3f}, "
    f"RMSE={best['result'].inlier_rmse:.4f}"
)

# ------------------------------------------------------------
# Final visualization only
# ------------------------------------------------------------
best_vis = copy.deepcopy(best["tpl"])
best_vis.transform(best["result"].transformation)
best_vis.paint_uniform_color([0.0, 1.0, 0.0])

frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)
frame.transform(best["result"].transformation)

o3d.visualization.draw_geometries(
    [pcd, best_vis, frame],
    window_name="Final Pose Estimation Result",
    width=1200,
    height=900
)
