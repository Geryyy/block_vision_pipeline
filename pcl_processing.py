#!/usr/bin/env python3
import numpy as np
import open3d as o3d

# ------------------------------------------------------------
# Parameters
# ------------------------------------------------------------
PLY_PATH = "segmented_concrete_block.ply"
DIST_THRESH = 0.02
MAX_PLANES = 2
MIN_INLIERS = 50
NORMAL_SCALE = 0.15

# ------------------------------------------------------------
# Utility
# ------------------------------------------------------------

def principal_direction(pcd):
    """
    Returns the principal (longest) direction of a planar point cloud.
    """
    pts = np.asarray(pcd.points)
    pts_centered = pts - pts.mean(axis=0)

    # covariance
    C = np.cov(pts_centered.T)

    # eigen decomposition
    eigvals, eigvecs = np.linalg.eigh(C)

    # largest eigenvector
    idx = np.argmax(eigvals)
    direction = eigvecs[:, idx]

    return normalize(direction), eigvals[idx]


def normalize(v):
    return v / np.linalg.norm(v)

def plane_normal(plane):
    return normalize(np.array(plane[:3]))

def plane_offset(plane):
    return plane[3]

def colorize(pcd, color):
    pcd = pcd
    pcd.paint_uniform_color(color)
    return pcd

def orient_normal_towards_points(n, plane, pcd):
    """Ensure normal points towards the point cloud centroid"""
    centroid = np.mean(np.asarray(pcd.points), axis=0)
    d = plane_offset(plane)
    if np.dot(n, centroid) + d < 0:
        return -n
    return n

def plane_centroid(pcd):
    return np.mean(np.asarray(pcd.points), axis=0)

# ------------------------------------------------------------
# Load and preprocess
# ------------------------------------------------------------
pcd = o3d.io.read_point_cloud(PLY_PATH)
assert not pcd.is_empty(), "Point cloud is empty"

# o3d.visualization.draw_geometries([pcd], window_name="Original Point Cloud")

pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

remaining = pcd
planes = []

# ------------------------------------------------------------
# Iterative plane extraction
# ------------------------------------------------------------
for i in range(MAX_PLANES):
    # print("len(remaining.points) =", len(remaining.points))
    if len(remaining.points) < MIN_INLIERS:
        break

    plane, inliers = remaining.segment_plane(
        distance_threshold=DIST_THRESH,
        ransac_n=3,
        num_iterations=2000,
    )

    if len(inliers) < MIN_INLIERS:
        break

    plane_pcd = remaining.select_by_index(inliers)
    remaining = remaining.select_by_index(inliers, invert=True)
    planes.append((plane, plane_pcd))

# exit()
# ------------------------------------------------------------
# Plane normals + centers
# ------------------------------------------------------------
normals = []
offsets = []
plane_centers = []

for plane, pcd_plane in planes:
    n = plane_normal(plane)
    # n = orient_normal_towards_points(n, plane, pcd_plane)
    d = plane_offset(plane)

    normals.append(n)
    offsets.append(d)
    plane_centers.append(plane_centroid(pcd_plane))

    print(f"plane normal = {n}, d = {d:.3f}")

normals = np.array(normals)
offsets = np.array(offsets)



# ------------------------------------------------------------
# Known block dimensions (meters)
# ------------------------------------------------------------
BLOCK_DIMS = {
    "top": 0.60,    # height
    "front": 0.90,  # depth
    "side": 0.60,   # width
}

# ------------------------------------------------------------
# Compute block center via plane intersection (least squares)
# ------------------------------------------------------------
# Solve: A x = -d
A = normals
b = -offsets

center, *_ = np.linalg.lstsq(A, b, rcond=None)
print(f"\nEstimated block center: {center}")

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
vis_geoms = []

COLORS = [
    [1, 0, 0],  # red
    [0, 1, 0],  # green
    [0, 0, 1],  # blue
]

for i, ((plane, pcd_plane), color) in enumerate(zip(planes, COLORS)):
    vis_geoms.append(colorize(pcd_plane, color))

    # normal arrow
    origin = plane_centers[i]
    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.01,
        cone_radius=0.02,
        cylinder_height=NORMAL_SCALE,
        cone_height=0.04,
    )
    arrow.paint_uniform_color(color)

    z = np.array([0, 0, 1])
    R = o3d.geometry.get_rotation_matrix_from_axis_angle(
        np.cross(z, normals[i]) * np.arccos(np.dot(z, normals[i]))
    )
    arrow.rotate(R, center=np.zeros(3))
    arrow.translate(origin)
    vis_geoms.append(arrow)

# center sphere
center_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
center_sphere.paint_uniform_color([1, 1, 0])
center_sphere.translate(center)
vis_geoms.append(center_sphere)

# leftover points
remaining.paint_uniform_color([0.6, 0.6, 0.6])
vis_geoms.append(remaining)

# coordinate frame at block center
center_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=0.2, origin=[0,0,0]
)
vis_geoms.append(center_frame)






# true block center
# center_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
# center_sphere.paint_uniform_color([0, 1, 1])  # cyan
# center_sphere.translate(center)
# vis_geoms.append(center_sphere)

# coordinate frame at block center
# center_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
#     size=1.0, origin=center
# )
# vis_geoms.append(center_frame)



# ------------------------------------------------------------
# Intersection of normal lines (closest points)
# ------------------------------------------------------------
assert len(normals) == 2, "This method expects exactly 2 planes"

c1, c2 = plane_centers
n1, n2 = normals

w0 = c1 - c2
a = np.dot(n1, n1)
b = np.dot(n1, n2)
c = np.dot(n2, n2)
d = np.dot(n1, w0)
e = np.dot(n2, w0)

denom = a * c - b * b
if abs(denom) < 1e-6:
    raise RuntimeError("Normals are nearly parallel — no unique intersection")

t = (b * e - c * d) / denom
s = (a * e - b * d) / denom

p1 = c1 + t * n1
p2 = c2 + s * n2
intersection = 0.5 * (p1 + p2)

print("Closest point on normal 1:", p1)
print("Closest point on normal 2:", p2)
print("Estimated intersection :", intersection)


# intersection sphere
isect_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
isect_sphere.paint_uniform_color([1, 0, 1])  # magenta
isect_sphere.translate(intersection)
vis_geoms.append(isect_sphere)

# line segments to show closest approach
line_set = o3d.geometry.LineSet(
    points=o3d.utility.Vector3dVector([p1, p2]),
    lines=o3d.utility.Vector2iVector([[0, 1]])
)
line_set.colors = o3d.utility.Vector3dVector([[1, 0, 1]])
vis_geoms.append(line_set)




# # dirs = []
# # lengths = []

# # for plane, pcd_plane in planes:
# #     d, l = principal_direction(pcd_plane)
# #     dirs.append(d)
# #     lengths.append(l)

# # dirs = np.array(dirs)
# # lengths = np.array(lengths)

# merged = planes[0][1] + planes[1][1]
# x_dir, _ = principal_direction(merged)

# # x_dir = dirs[np.argmax(lengths)]
# print("Chosen x direction:", x_dir)


# z_axis = np.array([0, 0, 1])
# z_dir = normals[np.argmax(np.abs(normals @ z_axis))]
# z_dir = normalize(z_dir)

# # make y orthogonal
# y_dir = normalize(np.cross(z_dir, x_dir))
# x_dir = normalize(np.cross(y_dir, z_dir))

# R = np.column_stack([x_dir, y_dir, z_dir])
# frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
# frame.rotate(R, center=np.zeros(3))
# frame.translate(intersection)
# vis_geoms.append(frame)


# LiDAR Y axis
y_lidar = np.array([0.0, 1.0, 0.0])

# normals shape (2,3)
dots = np.abs(normals @ y_lidar)
idx_z = np.argmax(dots)

z_obj = normals[idx_z].copy()
x_obj = normals[1 - idx_z].copy()

x_obj = x_obj - np.dot(x_obj, z_obj) * z_obj
x_obj = x_obj / np.linalg.norm(x_obj)

y_obj = np.cross(z_obj, x_obj)
y_obj = y_obj / np.linalg.norm(y_obj)

R_obj = np.column_stack([x_obj, y_obj, z_obj])

frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
frame.rotate(R_obj, center=np.zeros(3))
frame.translate(intersection)
vis_geoms.append(frame)

CAD_PATH = "./ConcreteBlock.ply"
TARGET_PTS = 1000

cad_model = o3d.io.read_triangle_mesh(CAD_PATH)
T_m2c = np.eye(4)
T_m2c[:3, :3] = R_obj
T_m2c[:3, 3] = intersection
# cad_model.transform(T_m2c)
# cad_model.paint_uniform_color([0.0, 1.0, 0.0])  # green
# vis_geoms.append(cad_model)


cad_pcl = cad_model.sample_points_uniformly(number_of_points=3*TARGET_PTS)
cad_pcl.transform(T_m2c)
_, visible = cad_pcl.hidden_point_removal(
    np.array([[0.0], [0.0], [0.0]], dtype=np.float64),
    15.0
)
cad_pcl = cad_pcl.select_by_index(visible)
cad_pcl.paint_uniform_color([0.0, 1.0, 1.0])  # 
vis_geoms.append(cad_pcl)

dst_cloud = planes[0][1] + planes[1][1]

icp_result = o3d.pipelines.registration.registration_icp(
    cad_pcl, dst_cloud, 0.01, np.eye(4),
    o3d.pipelines.registration.TransformationEstimationPointToPoint()
)
refined_transform = icp_result.transformation  # refined
print("refined_transform:\n", refined_transform)
T_m2c_refined = refined_transform @ T_m2c
cad_model.transform(T_m2c_refined)
vis_geoms.append(cad_model)


o3d.visualization.draw_geometries(
    vis_geoms,
    window_name="Planes, Normals, and Estimated Center",
    width=1280,
    height=720,
)