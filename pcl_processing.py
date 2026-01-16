#!/usr/bin/env python3
import numpy as np
import open3d as o3d
import copy
import yaml

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
PLY_PATH = "segmented_concrete_block.ply"
CAD_PATH = "./ConcreteBlock.ply"

DIST_THRESH   = 0.02
MAX_PLANES    = 2
MIN_INLIERS   = 50
NORMAL_SCALE  = 0.15

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------


normalize = lambda v: v / np.linalg.norm(v)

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

def closest_points_on_normals(c1, n1, c2, n2):
    w0 = c1 - c2
    a, b, c = 1.0, np.dot(n1, n2), 1.0
    d, e = np.dot(n1, w0), np.dot(n2, w0)
    denom = a * c - b * b
    if abs(denom) < 1e-6:
        raise RuntimeError("Normals nearly parallel")
    t = (b * e - c * d) / denom
    s = (a * e - b * d) / denom
    return c1 + t * n1, c2 + s * n2

def arrow(origin, direction, color):
    a = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.01, cone_radius=0.02,
        cylinder_height=NORMAL_SCALE, cone_height=0.04
    )
    z = np.array([0, 0, 1])
    R = o3d.geometry.get_rotation_matrix_from_axis_angle(
        np.cross(z, direction) * np.arccos(np.clip(np.dot(z, direction), -1, 1))
    )
    a.rotate(R, center=np.zeros(3))
    a.translate(origin)
    a.paint_uniform_color(color)
    return a


def refine_registration(source, target, init_transformation, threshold):
    print(":: Refine with ICP, threshold =", threshold)
    result_icp = o3d.pipelines.registration.registration_icp(
        source, target,
        threshold,
        init_transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
    )
    return result_icp


# ------------------------------------------------------------
# Load & preprocess
# ------------------------------------------------------------
pcd = o3d.io.read_point_cloud(PLY_PATH)
assert not pcd.is_empty()

# Load PCL and camera params
calib_yaml = "/home/geraldebmer/Documents/2025-07-14_concrete_blocks/calib_zed2i_to_seyond.yaml"

# extract pointcloud based on segmentation mask
with open(calib_yaml, "r") as f:
    calib = yaml.safe_load(f)

K = np.asarray(calib["K"], dtype=float).reshape(3, 3)
D = np.asarray(calib.get("D", []), dtype=float)
T = np.asarray(calib["T"], dtype=float).reshape(4, 4)

# transform point cloud to camera frame
pcd.transform(np.linalg.inv(T))


pcd, _ = pcd.remove_statistical_outlier(20, 2.0)

planes, remaining = extract_planes(pcd, MAX_PLANES)
assert len(planes) == 2, "Expected exactly two planes"

# ------------------------------------------------------------
# Plane geometry
# ------------------------------------------------------------
normals  = np.array([normalize(p[:3]) for p, _ in planes])
offsets  = np.array([p[3] for p, _ in planes])
centers  = np.array([plane_centroid(pc) for _, pc in planes])

# Least-squares intersection of planes
center, *_ = np.linalg.lstsq(normals, -offsets, rcond=None)

# Closest intersection of normal rays
p1, p2 = closest_points_on_normals(centers[0], normals[0],
                                   centers[1], normals[1])
intersection = 0.5 * (p1 + p2)

# ------------------------------------------------------------
# Orientation construction
# ------------------------------------------------------------
y_lidar = np.array([0, 1, 0])
idx_z   = np.argmax(np.abs(normals @ y_lidar))

z_obj = normals[idx_z]
x_obj = normals[1 - idx_z]

x_obj = normalize(x_obj - np.dot(x_obj, z_obj) * z_obj)
y_obj = normalize(np.cross(z_obj, x_obj))

R_obj = np.column_stack([x_obj, y_obj, z_obj])

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
vis = []

colors = [[1,0,0],[0,1,0]]
for (plane, pc), c, n in zip(planes, colors, normals):
    pc.paint_uniform_color(c)
    vis += [pc, arrow(plane_centroid(pc), n, c)]

# plane-intersection visuals


ls = o3d.geometry.LineSet(
    o3d.utility.Vector3dVector([p1, p2]),
    o3d.utility.Vector2iVector([[0, 1]])
)
ls.colors = o3d.utility.Vector3dVector([[1, 0, 1]])
vis.append(ls)

for p, col in [(center,[1,1,0]), (intersection,[1,0,1])]:
    s = o3d.geometry.TriangleMesh.create_sphere(0.03)
    s.paint_uniform_color(col)
    s.translate(p)
    vis.append(s)

frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)
frame.rotate(R_obj, center=np.zeros(3))
frame.translate(intersection)
vis.append(frame)

remaining.paint_uniform_color([0.6,0.6,0.6])
vis.append(remaining)

# ------------------------------------------------------------
# Optional CAD placement
# ------------------------------------------------------------
cad_mesh = o3d.io.read_triangle_mesh(CAD_PATH)
cad_pcd = cad_mesh.sample_points_uniformly(number_of_points=5000)
T_m2c = np.eye(4)
T_m2c[:3,:3] = R_obj
T_m2c[:3,3]  = intersection
cad_pcd.transform(T_m2c)
cad_pcd.paint_uniform_color([0,1,0])
vis.append(cad_pcd)
# ------------------------------------------------------------


# add camera frame
frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)
frame.rotate(np.eye(3), center=np.zeros(3))
vis.append(frame)

o3d.visualization.draw_geometries(vis, width=1280, height=720)