from ultralytics import FastSAM
import cv2
import numpy as np
import yaml
import open3d as o3d


import teaserpp_python as teaser



def render_partial_view(mesh, sensor_origin, radius=5.0):
    pts = mesh.sample_points_uniformly(number_of_points=50000)

    _, visible = pts.hidden_point_removal(
        sensor_origin=sensor_origin,
        radius=radius
    )

    return pts.select_by_index(visible)



def register_cad_to_cloud_teaser(
    cad_path: str,
    dst_cloud: o3d.geometry.PointCloud,
    target_points: int = 100,
    noise_bound: float = 0.001,
):
    # ------------------------------------------------------------
    # Load CAD → point cloud
    # ------------------------------------------------------------
    mesh = o3d.io.read_triangle_mesh(cad_path)
    mesh.compute_vertex_normals()
    src_cloud = mesh.sample_points_uniformly(number_of_points=target_points)

    # ------------------------------------------------------------
    # Downsample destination
    # ------------------------------------------------------------
    if len(dst_cloud.points) > target_points:
        dst_cloud = dst_cloud.farthest_point_down_sample(target_points)

    src_cloud.estimate_normals()
    dst_cloud.estimate_normals()

    # ------------------------------------------------------------
    # FPFH features
    # ------------------------------------------------------------
    radius = 0.005  # IMPORTANT: scale dependent
    src_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        src_cloud,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=50),
    )
    dst_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        dst_cloud,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=50),
    )

    # ------------------------------------------------------------
    # Feature correspondences (NO mutual filter!)
    # ------------------------------------------------------------
    matches = o3d.pipelines.registration.correspondences_from_features(
        src_fpfh, dst_fpfh, mutual_filter=False
    )

    matches = np.asarray(matches)

    if matches.shape[0] < 5:
        raise RuntimeError(
            f"Too few correspondences for TEASER: {matches.shape[0]}"
        )

    # ------------------------------------------------------------
    # Assemble correspondence matrices
    # ------------------------------------------------------------
    src_pts = np.asarray(src_cloud.points).T
    dst_pts = np.asarray(dst_cloud.points).T

    src_corr = src_pts[:, matches[:, 0]]
    dst_corr = dst_pts[:, matches[:, 1]]

    # ------------------------------------------------------------
    # TEASER++
    # ------------------------------------------------------------
    params = teaser.RobustRegistrationSolver.Params()
    params.noise_bound = noise_bound
    params.cbar2 = 1
    params.estimate_scaling = False
    params.rotation_estimation_algorithm = (
        teaser.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    )

    solver = teaser.RobustRegistrationSolver(params)
    solver.solve(src_corr, dst_corr)
    sol = solver.getSolution()

    # ------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------
    T = np.eye(4)
    T[:3, :3] = sol.rotation
    T[:3, 3] = sol.translation

    return T



class Intrinsics:
    def __init__(self, width, height, fx, fy, cx, cy, coeffs):
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.ppx = cx
        self.ppy = cy
        self.model = 0
        self.coeffs = coeffs


def display_masks(img_bgr, masks):
    # masks = results.masks.data  # shape: [N, H, W]

    vis = img_bgr.copy()

    for i, mask in enumerate(masks):
        # convert torch mask -> uint8 numpy
        mask = mask.cpu().numpy().astype(np.uint8)

        # colorize mask
        color = np.random.randint(0, 255, size=3, dtype=np.uint8)
        
        vis[mask > 0] = (
            0.5 * vis[mask > 0] + 0.5 * color
        )

        cv2.imshow(f"mask_{i}", vis)
        cv2.waitKey(0)

        cv2.destroyAllWindows()

def display_mask(img_bgr, mask):
    # masks = results.masks.data  # shape: [N, H, W]

    vis = img_bgr.copy()

    # convert torch mask -> uint8 numpy
    mask = mask.cpu().numpy().astype(np.uint8)

    # colorize mask
    color = np.random.randint(0, 255, size=3, dtype=np.uint8)
    
    vis[mask > 0] = (
        0.5 * vis[mask > 0] + 0.5 * color
    )

    cv2.imshow(f"mask", vis)
    cv2.waitKey(0)

    cv2.destroyAllWindows()



def segment_objects(image, center_ls):
    model = FastSAM("FastSAM-x.pt")  # or FastSAM-x.pt

    results_ls = []
    for center in center_ls:
        results = model(image, points=[center], labels=[1], device="cuda", retina_masks=True, imgsz=1024, conf=0.1, iou=0.9)
        results_ls.append(results[0])

    return results_ls


import numpy as np
import cv2


def select_points_by_mask(
    pts: np.ndarray,      # (N,3) LiDAR points
    mask: np.ndarray,     # (H,W) boolean or 0/1 mask
    K: np.ndarray,        # (3,3) camera intrinsics
    D: np.ndarray,        # (N,) distortion coeffs (or empty)
    T: np.ndarray,        # (4,4) extrinsic (Cam<-LiDAR OR LiDAR<-Cam)
    z_min: float = 0.1
) -> np.ndarray:
    """
    Project LiDAR points into the image using the INVERSE transform
    and return points whose projections lie inside the mask.
    """

    H, W = mask.shape[:2]

    # ------------------------------------------------------------
    # Use inverse transform (as in reference)
    # ------------------------------------------------------------
    T_inv = np.linalg.inv(T)
    R = T_inv[:3, :3]
    t = T_inv[:3, 3]

    # ------------------------------------------------------------
    # Transform points: LiDAR -> Camera
    # ------------------------------------------------------------
    Xc = (R @ pts.T).T + t
    z = Xc[:, 2]
    front = z > z_min
    if not np.any(front):
        return np.empty((0, 3), dtype=pts.dtype)

    Xf = Xc[front]

    # ------------------------------------------------------------
    # Project to image
    # ------------------------------------------------------------
    uv, _ = cv2.projectPoints(
        Xf.astype(np.float32),
        np.zeros((3, 1)),
        np.zeros((3, 1)),
        K,
        D if D.size in (4, 5, 8) else None
    )
    uv = uv.reshape(-1, 2).astype(np.int32)

    # ------------------------------------------------------------
    # Image bounds
    # ------------------------------------------------------------
    in_img = (
        (uv[:, 0] >= 0) & (uv[:, 0] < W) &
        (uv[:, 1] >= 0) & (uv[:, 1] < H)
    )

    if not np.any(in_img):
        return np.empty((0, 3), dtype=pts.dtype)

    uv = uv[in_img]
    idx_front = np.where(front)[0]
    idx_img = idx_front[in_img]

    # ------------------------------------------------------------
    # Mask lookup (FastSAM)
    # ------------------------------------------------------------
    mask_hit = mask[uv[:, 1], uv[:, 0]] > 0

    return pts[idx_img[mask_hit]]




if __name__ == "__main__":
        
    # Define an inference source
    src_img = "/home/geraldebmer/Documents/2025-12-17/exported_rgb_pcl/1765974787.021287.png"
    src_pcl = "/home/geraldebmer/Documents/2025-12-17/exported_rgb_pcl/1765974787.021287.ply"
    
    # src_img = "/home/geraldebmer/Documents/2025-12-17/exported_rgb_pcl/1765975207.850396.png"
    # src_pcl = "/home/geraldebmer/Documents/2025-12-17/exported_rgb_pcl/1765975207.850396.ply"

    # src_img = "/home/geraldebmer/Documents/2025-12-17/exported_rgb_pcl/1765975163.625873.png"
    # src_pcl = "/home/geraldebmer/Documents/2025-12-17/exported_rgb_pcl/1765975163.625873.ply"



    # Create a FastSAM model
    model = FastSAM("FastSAM-x.pt")  # or FastSAM-x.pt


    clicked_coord = [0,0]
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Clicked at: x={x}, y={y}")
            clicked_coord[0] = x
            clicked_coord[1] = y
            

    img = cv2.imread(src_img)
    cv2.imshow("Click image", img)
    cv2.setMouseCallback("Click image", on_mouse)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


    results = model(src_img, points=[clicked_coord], labels=[1], device="cuda", retina_masks=True, imgsz=1280, conf=0.5, iou=0.9)

    img = cv2.imread(src_img)
    print(f"Number of results: {len(results)}")
    print(f"Number of masks: {results[0].masks.data.shape[0]}")
    # select smallest mask
    areas = []
    for i in range(results[0].masks.data.shape[0]):
        print(f"Mask {i} area: {np.sum(results[0].masks.data[i].cpu().numpy())}")
        areas.append(np.sum(results[0].masks.data[i].cpu().numpy()))
    smallest_idx = np.argmin(areas)
    print(f"Selected mask index: {smallest_idx}")
    min_mask = results[0].masks.data[smallest_idx,:,:]

    display_mask(img, min_mask)
    # exit()


    # Load PCL and camera params
    calib_yaml = "/home/geraldebmer/Documents/2025-07-14_concrete_blocks/calib_zed2i_to_seyond.yaml"

    # extract pointcloud based on segmentation mask
    with open(calib_yaml, "r") as f:
        calib = yaml.safe_load(f)

    K = np.asarray(calib["K"], dtype=float).reshape(3, 3)
    D = np.asarray(calib.get("D", []), dtype=float)
    T = np.asarray(calib["T"], dtype=float).reshape(4, 4)


    pcd = o3d.io.read_point_cloud(src_pcl)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=2.0)
    pcd, _ = pcd.remove_radius_outlier(nb_points=15, radius=0.1)

    pts = np.asarray(pcd.points, dtype=np.float64)

    print(f"Loaded point cloud with {pts.shape[0]} points")

    mask = min_mask.cpu().numpy().astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)   # 3×3 → 1 px erosion
    mask_eroded = cv2.erode(mask, kernel, iterations=1) # 2 iterations -> 2 px erosion
    # mask_eroded = mask  # no erosion

    pts_selected = select_points_by_mask(
        pts=pts,
        mask=mask_eroded,
        K=K,
        D=D,
        T=T
    )

    print(f"Selected {pts_selected.shape[0]} points from mask")

    pcd_sel = o3d.geometry.PointCloud()
    pcd_sel.points = o3d.utility.Vector3dVector(pts_selected)

    # o3d.visualization.draw_geometries([pcd_sel], window_name="Segmented Point Cloud")
    # save selected points
    o3d.io.write_point_cloud("segmented_concrete_block.ply", pcd_sel)


    ## Registration example (teaser + icp) ##
    from pose_estimator.EstimHelpers.PoseEstimator import PoseEstimator
    from pose_estimator.EstimHelpers.HelpersRealtime import (
        enforce_upright_pose_y_up,
    )

    CAD_PATH = "./ConcreteBlock.ply"
    PLY_PATH = "./templates"
    TARGET_PTS = 200


    intr = Intrinsics(width=1280, height=720, fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2], coeffs=D)
    estimator = PoseEstimator(CAD_PATH, PLY_PATH, intr, K, TARGET_PTS)

    dst_cloud = pcd_sel
    H_init, template_ls = estimator.find_best_template_teaser(dst_cloud)
    # H_init = enforce_upright_pose_y_up(H_init)

    T_m2c = H_init.copy()


    cad_model = o3d.io.read_triangle_mesh(CAD_PATH)
    cad_pcl = cad_model.sample_points_uniformly(number_of_points=3*TARGET_PTS)
    cad_pcl.transform(T_m2c)
    _, visible = cad_pcl.hidden_point_removal(
        np.array([[0.0], [0.0], [0.0]], dtype=np.float64),
        5.0
    )
    cad_pcl = cad_pcl.select_by_index(visible)

    # cad_pcl.paint_uniform_color([1.0, 0.0, 0.0])  # red
    # # cad_view_pcl = render_partial_view(cad_model, sensor_origin=T_m2c[:3,3], radius=5.0)
    # dst_cloud.paint_uniform_color([0.0, 0.0, 1.0])  # blue
    # o3d.visualization.draw_geometries([dst_cloud, cad_pcl], window_name="Before refinement")


    # icp refinement

    icp_result = o3d.pipelines.registration.registration_icp(
        cad_pcl, dst_cloud, 0.01, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    refined_transform = icp_result.transformation  # refined
    print("refined_transform:\n", refined_transform)
    T_m2c_refined = refined_transform @ T_m2c

    # T_m2c = refined_transform 

    # src_templ.paint_uniform_color([1.0, 0.0, 0.0])  # red
    # dst_cloud.paint_uniform_color([0.0, 0.0, 1.0])  # blue
    # o3d.visualization.draw_geometries([src_templ, dst_cloud], window_name="Before refinement")  
    

    # for i, (T, score) in enumerate(template_ls):
    #     print(f"Template {i}: score={score:.6f}")

    #     cad_model = o3d.io.read_triangle_mesh(CAD_PATH)
    #     cad_model.transform(T)
    #     cad_model.paint_uniform_color([0.0, 1.0, 0.0])  # green
    #     o3d.visualization.draw([dst_cloud, cad_model])
    
    cad_model = o3d.io.read_triangle_mesh(CAD_PATH)
    cad_model.transform(T_m2c   )
    cad_model2 = o3d.io.read_triangle_mesh(CAD_PATH)
    cad_model2.transform(T_m2c_refined)
    cad_model.paint_uniform_color([0.0, 1.0, 0.0])  # green
    # o3d.visualization.draw([dst_cloud, cad_model, cad_model2])
    o3d.visualization.draw([dst_cloud, cad_model])



