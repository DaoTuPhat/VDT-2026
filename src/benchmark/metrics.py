import os
import cv2
import h5py
import json
import numpy as np
import OpenEXR
import Imath


class MetricEvaluator:
    def __init__(self, metadata_path, pairs_info_path, match_dir):
        self.metadata_path = metadata_path
        self.pairs_info_path = pairs_info_path

        self.match_dir = match_dir
        self.match_path = os.path.join(match_dir, "drone_satellite.h5")


    def parse_pair_key(self, pair_key):
        parts = pair_key.split("_")
        drone_id = f"{parts[0]}_{parts[1]}"
        sat_id = f"{parts[2]}_{parts[3]}"
        return drone_id, sat_id
    

    def get_data(self, item_id):
        with open(self.metadata_path, "r") as f:
            metadata = json.load(f)
        
        return metadata[item_id.split("_")[0]][item_id]
    

    def load_depth(self, path):
        exr = OpenEXR.InputFile(path)
        header = exr.header()
        dw = header["dataWindow"]
        H = dw.max.y - dw.min.y + 1
        W = dw.max.x - dw.min.x + 1

        FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
        channel = next(iter(header["channels"]))

        depth = np.frombuffer(
            exr.channel(channel, FLOAT),
            dtype=np.float32
        ).copy()

        depth = depth.reshape(H, W)
        depth[np.isnan(depth)] = 0
        depth[np.isinf(depth)] = 0

        return depth


    def compute_metrics(self, matches, drone_data, sat_data):
        K_drone = np.array(drone_data.get("intrinsics"))
        K_sat = np.array(sat_data.get("intrinsics"))
        depth_drone = self.load_depth(drone_data.get("depth_path"))
        
        h_d, w_d = 1024, 1280
        h_s, w_s = 1024, 1280

        drone_pts = matches[:, 0:2]
        sat_pts = matches[:, 2:4]

        pts_3d_drone = []
        valid_sat_pts = []

        for (u, v), (su, sv) in zip(drone_pts, sat_pts):
            u_int, v_int = int(u), int(v)
            if 0 <= v_int < h_d and 0 <= u_int < w_d:
                z = depth_drone[v_int, u_int]
                if z > 0:
                    x_b = (u - K_drone[0, 2]) * z / K_drone[0, 0]
                    y_b = (v - K_drone[1, 2]) * z / K_drone[1, 1]
                    z_b = z

                    x_cv = x_b
                    y_cv = -z_b 
                    z_cv = y_b
                    pts_3d_drone.append([x_cv, y_cv, z_cv])
                    valid_sat_pts.append([su, sv])

        pts_3d_drone = np.array(pts_3d_drone, dtype=np.float32)
        valid_sat_pts = np.array(valid_sat_pts, dtype=np.float32)

        if len(pts_3d_drone) < 4:
            R_relative_gt = np.eye(3).tolist()
            t_relative_gt = np.zeros((3, 1)).tolist()
            return {
                "R_relative_gt": R_relative_gt,
                "t_relative_gt": t_relative_gt,
                "overlap_ratio": 0.0,
                "pitch_difference": 0.0,
                "scale_variation": 1.0
            }

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts_3d_drone, 
            imagePoints=valid_sat_pts, 
            cameraMatrix=K_sat, 
            distCoeffs=None,
            flags=cv2.SOLVEPNP_EPNP, 
            reprojectionError=3.0
        )

        if not success:
            return {
                "R_relative_gt": np.eye(3).tolist(),
                "t_relative_gt": np.zeros((3, 1)).tolist(),
                "overlap_ratio": 0.0,
                "pitch_difference": 0.0,
                "scale_variation": 1.0
            }

        # 1. Rodrigues lấy R từ Drone đến Anchor (trong hệ OpenCV)
        R_cv, _ = cv2.Rodrigues(rvec)
        t_cv = tvec.flatten()
        
        # 2. Tạo ma trận T_cv [R_cv | t_cv]
        T_cv = np.eye(4)
        T_cv[:3, :3] = R_cv
        T_cv[:3, 3] = t_cv
        
        # 3. Định nghĩa ma trận đổi trục (từ CV sang Blender)
        # CV: (X, Y, Z) -> Blender: (X, -Y, -Z)
        M = np.array([[1, 0, 0, 0],
                      [0, -1, 0, 0],
                      [0, 0, -1, 0],
                      [0, 0, 0, 1]], dtype=np.float32)
        
        # 4. Chuyển ma trận T sang hệ Blender: T_blender = M * T_cv * M^-1
        # Lưu ý: M = M^-1 với ma trận đổi trục này
        T_blender = M @ T_cv @ M
        
        # 5. T_blender hiện tại là T_object_to_camera_blender.
        # Để lấy T_drone_to_anchor (T_rel_est), ta nghịch đảo nó:
        T_rel_est = np.linalg.inv(T_blender)
        
        R_relative_gt = T_rel_est[:3, :3].tolist()
        t_relative_gt = T_rel_est[:3, 3].tolist()

        step = 4
        u_grid, v_grid = np.meshgrid(np.arange(0, w_d, step), np.arange(0, h_d, step))
        u_flat, v_flat = u_grid.flatten(), v_grid.flatten()
        z_flat = depth_drone[v_flat, u_flat]

        valid_mask = z_flat > 0
        u_v, v_v, z_v = u_flat[valid_mask], v_flat[valid_mask], z_flat[valid_mask]

        x_3d = (u_v - K_drone[0, 2]) * z_v / K_drone[0, 0]
        y_3d = (v_v - K_drone[1, 2]) * z_v / K_drone[1, 1]
        dense_3d_cloud = np.vstack((x_3d, y_3d, z_v)).T

        proj_pts_sat, _ = cv2.projectPoints(
            objectPoints=dense_3d_cloud, 
            rvec=rvec, 
            tvec=tvec, 
            cameraMatrix=K_sat, 
            distCoeffs=None
        )
        proj_pts_sat = proj_pts_sat.reshape(-1, 2)

        valid_x = (proj_pts_sat[:, 0] >= 0) & (proj_pts_sat[:, 0] < w_s)
        valid_y = (proj_pts_sat[:, 1] >= 0) & (proj_pts_sat[:, 1] < h_s)
        in_bounds_pts = proj_pts_sat[valid_x & valid_y].astype(np.int32)

        if len(in_bounds_pts) < 3:
            return {
                "R_relative_gt": R_relative_gt,
                "t_relative_gt": t_relative_gt,
                "overlap_ratio": 0.0,
                "pitch_difference": 0.0,
                "scale_variation": 1.0
            }

        mask_sat = np.zeros((h_s, w_s), dtype=np.uint8)
        hull = cv2.convexHull(in_bounds_pts)
        cv2.fillConvexPoly(mask_sat, hull, 1)

        intersection_area = np.sum(mask_sat)
        area_drone = w_d * h_d
        area_sat = w_s * h_s
        overlap_ratio = (2.0 * intersection_area) / (area_drone + area_sat) * 100.0

        pitch_difference = np.abs(drone_data["pose_6dof"]["pitch"])

        x, y, w_box, h_box = cv2.boundingRect(hull)
        area_bbox_drone_in_sat = max(w_box * h_box, 1)
        scale_variation = max(area_bbox_drone_in_sat / area_sat, area_sat / area_bbox_drone_in_sat)

        return {
            "R_relative_gt": R_relative_gt,
            "t_relative_gt": t_relative_gt,
            "overlap_ratio": np.round(overlap_ratio, 2),
            "pitch_difference": np.round(pitch_difference, 2),
            "scale_variation": np.round(scale_variation, 2)
        }


    def generate(self):
        output_data = {}

        with h5py.File(self.match_path, "r") as f:
            for pair_key in f.keys():
                drone_id, sat_id = self.parse_pair_key(pair_key)
                drone_data = self.get_data(drone_id)
                sat_data = self.get_data(sat_id)
                matches = np.array(f[pair_key])

                metrics = self.compute_metrics(matches, drone_data, sat_data)

                output_data[pair_key] = {
                    "drone_path": drone_data.get("rgb_path"),
                    "satellite_path": sat_data.get("rgb_path"),
                    "K_drone": drone_data.get("intrinsics"),
                    "K_satellite": sat_data.get("intrinsics"),
                    "R_relative_gt": metrics["R_relative_gt"],
                    "t_relative_gt": metrics["t_relative_gt"],
                    "metrics": {
                        "overlap_ratio": metrics["overlap_ratio"],
                        "pitch_diff": metrics["pitch_difference"],
                        "scale_variation": metrics["scale_variation"],
                    }
                }

        with open(self.pairs_info_path, "w", encoding="utf-8") as json_f:
            json.dump(output_data, json_f, indent=4, ensure_ascii=False)

        print("Successfully generated pairs info JSON file at:", self.pairs_info_path)


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if "paths" in cfg:
        match_dir = cfg["paths"].get("match_dir")
        metadata_path = cfg["paths"].get("metadata_path")
        pairs_info_path = cfg["paths"].get("pairs_info_path")

    return {
        "match_dir": match_dir,
        "metadata_path": metadata_path,
        "pairs_info_path": pairs_info_path
    }


def compute_relative_pose(drone_data, anchor_data):
    # Blender matrix_world là Cam_to_World
    T_drone = np.array(drone_data["poses"]) 
    T_anchor = np.array(anchor_data["poses"])
    
    # Ma trận chuyển từ Cam_Drone sang Cam_Anchor:
    # T_drone_to_anchor = T_anchor_inv @ T_drone
    T_rel = np.linalg.inv(T_anchor) @ T_drone
    
    R_rel = T_rel[:3, :3]
    t_rel = T_rel[:3, 3] # Đây là nhãn GT chính xác nhất
    
    return R_rel, t_rel
    
if __name__ == "__main__":
    config_path = "config.json"
    config = load_config(config_path)

    evaluator = MetricEvaluator(
        config["metadata_path"], 
        config["pairs_info_path"], 
        config["match_dir"]
    )
    # evaluator.generate()

    drone_data = {
        "rgb_path": "benchmark/images/drone/drone_0000.jpg",
        "depth_path": "benchmark/depth/drone/drone_0000.exr",
        "gps": {
            "lat": 21.0053613,
            "lon": 105.5457502,
            "alt_meters": 100.0
        },
        "pose_6dof": {
            "x": 0.0,
            "y": 0.0,
            "z": 100.0,
            "pitch": 25.0,
            "roll": 0.0,
            "yaw": 0.0
        },
        "intrinsics": [
            [
                853.3333333333333,
                0.0,
                640.0
            ],
            [
                0.0,
                853.3333333333333,
                512.0
            ],
            [
                0.0,
                0.0,
                1.0
            ]
        ],
        "poses": [
            [
                1.0,
                0.0,
                0.0,
                0.0
            ],
            [
                0.0,
                0.9063077569007874,
                -0.4226182699203491,
                0.0
            ],
            [
                0.0,
                0.4226182699203491,
                0.9063077569007874,
                100.0
            ],
            [
                0.0,
                0.0,
                0.0,
                1.0
            ]
        ]
    }

    anchor_data = {
        "rgb_path": "benchmark/images/anchor/anchor_0001.jpg",
        "depth_path": "benchmark/depth/anchor/anchor_0001.exr",
        "gps": {
            "lat": 21.00401129865,
            "lon": 105.5457502,
            "alt_meters": 300.0
        },
        "pose_6dof": {
            "x": 0.0,
            "y": -150.0,
            "z": 300.0,
            "pitch": 0.0,
            "roll": 0.0,
            "yaw": 0.0
        },
        "intrinsics": [
            [
                853.3333333333333,
                0.0,
                640.0
            ],
            [
                0.0,
                853.3333333333333,
                512.0
            ],
            [
                0.0,
                0.0,
                1.0
            ]
        ],
        "poses": [
            [
                1.0,
                0.0,
                0.0,
                0.0
            ],
            [
                0.0,
                1.0,
                0.0,
                -150.0
            ],
            [
                0.0,
                0.0,
                1.0,
                300.0
            ],
            [
                0.0,
                0.0,
                0.0,
                1.0
            ]
        ]
    }
    
    satellite_data = {
        "rgb_path": "benchmark/images/satellite/satellite_0000.jpg",
        "gps": {
            "lat": 21.0053613,
            "lon": 105.5457502,
            "alt_meters": 300.0,
            "zoom_level": 17.7
        },
        "intrinsics": [
            [
                853.3333333333333,
                0.0,
                640.0
            ],
            [
                0.0,
                853.3333333333333,
                512.0
            ],
            [
                0.0,
                0.0,
                1.0
            ]
        ]
    }


    da_matches_path = "benchmark/match/drone_anchor.h5"
    with h5py.File(da_matches_path, 'r') as h5f:
        da_matches = h5f['drone_0001_anchor_0001'][:]
        print(f"Loaded matches shape: {da_matches.shape}")

    # ds_matches_path = "benchmark/match/drone_satellite.h5"
    # with h5py.File(ds_matches_path, 'r') as h5f:
    #     ds_matches = h5f['drone_0001_satellite_0001'][:]
    #     print(f"Loaded matches shape: {ds_matches.shape}")

    metric_1 = evaluator.compute_metrics(da_matches, drone_data, anchor_data)
    print("Computed Metrics for Drone-Anchor:")
    for key, value in metric_1.items():
        print(f"{key}: {value}")

    R_rel, t_rel = compute_relative_pose(drone_data, anchor_data)
    print("\nComputed Relative Pose (Drone to Anchor):")
    print(f"R_relative: {R_rel}")
    print(f"t_relative: {t_rel}")
