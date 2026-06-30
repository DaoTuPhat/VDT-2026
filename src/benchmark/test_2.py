import os
import cv2
import h5py
import json
import numpy as np
import OpenEXR
import Imath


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
    

def load_depth(path):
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


def compute_metrics(matches, drone_data, sat_data):
    K_drone = np.array(drone_data.get("intrinsics"))
    K_sat = np.array(sat_data.get("intrinsics"))
    depth_drone = load_depth(drone_data.get("depth_path"))
    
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

    R_cv, _ = cv2.Rodrigues(rvec)
    t_cv = tvec.flatten()

    M = np.array([[1, 0, 0], 
              [0, 0, -1],  # Đảo dấu trục Z
              [0, 1, 0]], dtype=np.float32) # Đảo dấu trục Y
    
    R_blender = M @ R_cv @ M.T
    t_blender = M @ t_cv
    
    T_pnp_blender = np.eye(4)
    T_pnp_blender[:3, :3] = R_blender
    T_pnp_blender[:3, 3] = t_blender
    
    T_rel_est = np.linalg.inv(T_pnp_blender)
    
    R_relative_gt = T_rel_est[:3, :3].tolist()
    t_relative_gt = T_rel_est[:3, 3].tolist()

    return R_relative_gt, t_relative_gt


if __name__ == "__main__":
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

    R_rel_1, t_rel_1 = compute_metrics(da_matches, drone_data, anchor_data)
    print(f"R_relative: {R_rel_1}")
    print(f"t_relative: {t_rel_1}")

    R_rel, t_rel = compute_relative_pose(drone_data, anchor_data)
    print("\nComputed Relative Pose (Drone to Anchor):")
    print(f"R_relative: {R_rel}")
    print(f"t_relative: {t_rel}")
