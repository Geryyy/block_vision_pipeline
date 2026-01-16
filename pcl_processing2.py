#!/usr/bin/env python3
import numpy as np
import open3d as o3d
import yaml

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
PLY_PATH = "segmented_concrete_block.ply"
CAD_PATH = "./ConcreteBlock.ply"
CALIB_YAML = "/home/geraldebmer/Documents/2025-07-14_concrete_blocks/calib_zed2i_to_seyond.yaml"

DIST_THRESH   = 0.05
MAX_PLANES    = 3
MIN_INLIERS   = 50
NORMAL_SCALE  = 0.15

# Block geometry (meters)
BLOCK_H = 0.60
HALF_H  = 0.30
HALF_S  = 0.30
HALF_L  = 0.45

# Camera-frame priors
Y_CAM_NEG = np.array([0, -1, 0])
Z_CAM_POS = np.array([0,  0, 1])
ANGLE_THRESH = np.cos(np.deg2rad(45.0))

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def normalize(v):
    return v / np.linalg.norm(v)

def plane_centroid(pcd):
    return np.mean(np.asarray(pcd.points), axis=0)

def extract_planes(pcd, max_planes):
    planes, rest = [], pcd
    for _ in range(max_planes):
        if len(rest.points) < MIN_INLIERS:
            break
        plane, idx = rest.segment_plane(DIST_THRESH, 3, 2000)
        if len(idx) < MIN_INLIERS:
            break
        planes.append((plane, rest.select_by_index(idx)))
        rest = rest.select_by_index(idx, invert=True)
    return planes, rest

def plane_extent(pcd):
    obb = pcd.get_oriented_bounding_box()
    e = np.sort(obb.extent)
    return e[-2:]   # in-plane dimensions

def arrow(origin, direction, color):
    a = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.01, cone_radius=0.02,
        cylinder_height=NORMAL_SCALE, cone_height=0.04
    )
    z = np.array([0, 0, 1])
    axis = np.cross(z, direction)
    angle = np.arccos(np.clip(np.dot(z, direction), -1, 1))
    if np.linalg.norm(axis) > 1e-6:
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis / np.linalg.norm(axis) * angle)
        a.rotate(R, center=np.zeros(3))
    a.translate(origin)
    a.paint_uniform_color(color)
    return a

# ------------------------------------------------------------
# Load & preprocess
# ------------------------------------------------------------
pcd = o3d.io.read_point_cloud(PLY_PATH)
assert not pcd.is_empty()

with open(CALIB_YAML, "r") as f:
    calib = yaml.safe_load(f)
T = np.asarray(calib["T"], dtype=float).reshape(4, 4)

# transform into shifted camera frame
T_cam_lidar = np.linalg.inv(T)
T_cam_shift = np.eye(4)
T_cam_shift[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz([-np.pi/6, 0, 0]) # 30 deg up
T_cam_shift_lidar = T_cam_shift @ T_cam_lidar 
pcd.transform(T_cam_shift_lidar)


pcd, _ = pcd.remove_statistical_outlier(20, 2.0)

planes, remaining = extract_planes(pcd, MAX_PLANES)

# ------------------------------------------------------------
# Plane classification using priors
# ------------------------------------------------------------
top_plane = None
front_plane = None
side_planes = []


# vis = []
# colors = [[1,0,0], [0,1,0], [0,0,1], [1,1,0], [1,0,1], [0,1,1]]
# for i, (plane, pc) in enumerate(planes):
#     pc.paint_uniform_color(colors[i])
#     vis.append(pc)

#     # visualize normals
#     centroid = plane_centroid(pc)
#     normal = normalize(plane[:3])
#     if np.dot(normal, Z_CAM_POS) < 0:
#         normal = -normal
#         print("Flipping normal to face camera")
#     vis.append(arrow(centroid, normal, colors[i]))

#     angle_z = np.arccos(np.clip(np.dot(normal, Z_CAM_POS), -1, 1))
#     angle_y = np.arccos(np.clip(np.dot(normal, Y_CAM_NEG), -1, 1))
#     print(f"Plane {i}: angle to Z_CAM_POS = {np.rad2deg(angle_z):.2f} deg, angle to Y_CAM_NEG = {np.rad2deg(angle_y):.2f} deg")

# # add camera frame
# frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)
# frame.rotate(np.eye(3), center=np.zeros(3))
# vis.append(frame)

# o3d.visualization.draw_geometries(vis, width=1280, height=720)


# exit()

for plane, pc in planes:
    n = normalize(plane[:3])

    # fix normal sign (prefer facing camera)
    if np.dot(n, Z_CAM_POS) < 0:
        n = -n

    coverage = len(pc.points) / len(pcd.points)

    if coverage < 0.08:
        continue

    if np.abs(np.dot(n, Y_CAM_NEG)) > ANGLE_THRESH:
        top_plane = (n, pc)

    elif np.abs(np.dot(n, Z_CAM_POS)) > ANGLE_THRESH:
        front_plane = (n, pc)

    else:
        side_planes.append((n, pc))

assert top_plane is not None, "Top plane not visible — pose invalid"

# ------------------------------------------------------------
# Center computation (deterministic)
# ------------------------------------------------------------
n_top, pc_top = top_plane
p_top = plane_centroid(pc_top)

# vertical anchor
center = p_top + HALF_H * n_top

# front correction if visible
if front_plane is not None:
    n_front, pc_front = front_plane
    u, v = plane_extent(pc_front)

    d_front = HALF_L if max(u, v) > 0.75 else HALF_S
    center -= d_front * n_front
else:
    print("Front plane not visible — skipping front correction")

# ------------------------------------------------------------
# Orientation construction
# ------------------------------------------------------------
z_obj = -n_top

if front_plane is not None:
    y_obj = front_plane[0]
else:
    # fallback if front not visible
    y_obj = normalize(np.cross(z_obj, [1, 0, 0]))

x_obj = normalize(np.cross(y_obj, z_obj))
y_obj = normalize(np.cross(z_obj, x_obj))

R_obj = np.column_stack([x_obj, y_obj, z_obj])

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
vis = []

if top_plane:
    vis += [pc_top.paint_uniform_color([1, 0, 0]),
            arrow(p_top, n_top, [1, 0, 0])]

if front_plane:
    pc_front = front_plane[1]
    vis += [pc_front.paint_uniform_color([0, 1, 0]),
            arrow(plane_centroid(pc_front), front_plane[0], [0, 1, 0])]

remaining.paint_uniform_color([0.6, 0.6, 0.6])
vis.append(remaining)

# center marker
s = o3d.geometry.TriangleMesh.create_sphere(0.03)
s.paint_uniform_color([1, 1, 0])
s.translate(center)
vis.append(s)

# object frame
frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)
frame.rotate(R_obj, center=np.zeros(3))
frame.translate(center)
vis.append(frame)

# ------------------------------------------------------------
# CAD placement (optional)
# ------------------------------------------------------------
# cad_mesh = o3d.io.read_triangle_mesh(CAD_PATH)
# cad_pcd = cad_mesh.sample_points_uniformly(number_of_points=5000)

# T_m2c = np.eye(4)
# T_m2c[:3, :3] = R_obj
# T_m2c[:3, 3] = center

# cad_pcd.transform(T_m2c)
# cad_pcd.paint_uniform_color([0, 0.8, 0])
# vis.append(cad_pcd)

# # camera frame
# vis.append(o3d.geometry.TriangleMesh.create_coordinate_frame(0.3))

o3d.visualization.draw_geometries(vis, width=1280, height=720)
