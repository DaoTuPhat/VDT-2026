import os
import cv2
import h5py
import json
import numpy as np
from tqdm import tqdm
import torch
import OpenEXR
import Imath


class MetricEvaluator:
    def __init__(self, metadata_path, pairs_info_path, match_dir):
        self.metadata_path = metadata_path
        self.pairs_info_path = pairs_info_path

        self.match_dir = match_dir
        self.da_match_path = os.path.join(match_dir, "drone_anchor.h5")
        self.as_match_path = os.path.join(match_dir, "anchor_satellite.h5")
        self.ds_match_path = os.path.join(match_dir, "drone_satellite.h5")


    def parse_pair_key(self, pair_key):
        parts = pair_key.split("_")
        drone_id = f"{parts[0]}_{parts[1]}"
        anchor_id = f"anchor_{parts[3]}"
        sat_id = f"{parts[2]}_{parts[3]}"
        return drone_id, anchor_id, sat_id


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


    def compute_relative_pose(self, matches, depth_drone, poses_drone, K_drone, K_sat):
        if matches.shape[0] < 4:
            return np.eye(3), np.zeros(3)

        drone_pts = matches[:, :2]  # N x 2
        sat_pts = matches[:, 2:]    # N x 2

        # 3D points
        h_depth, w_depth = depth_drone.shape
        u_d = drone_pts[:, 0]
        v_d = drone_pts[:, 1]
        
        cols = np.clip(np.round(u_d).astype(int), 0, w_depth - 1)
        rows = np.clip(np.round(v_d).astype(int), 0, h_depth - 1)
        
        z_d = depth_drone[rows, cols]
        valid_mask = (z_d > 0) & np.isfinite(z_d)
        
        u_d = u_d[valid_mask]
        v_d = v_d[valid_mask]
        z_d = z_d[valid_mask]

        fx_d, fy_d = K_drone[0, 0], K_drone[1, 1]
        cx_d, cy_d = K_drone[0, 2], K_drone[1, 2]
        x_d = (u_d - cx_d) * z_d / fx_d
        y_d = (v_d - cy_d) * z_d / fy_d
        
        R_drone = poses_drone[:3, :3]
        t_drone = poses_drone[:3, 3]
        P_camera = np.stack([x_d, y_d, z_d], axis=1)
        P_world = (R_drone @ P_camera.T).T + t_drone.reshape(1, 3)

        object_points = P_world.astype(np.float32)
        image_points = sat_pts[valid_mask].astype(np.float32)

        if object_points.shape[0] < 4:
            return np.eye(3), np.zeros(3)

        # PnP
        success, rvec, tvec, _ = cv2.solvePnPRansac(
            object_points, 
            image_points, 
            K_sat, 
            distCoeffs=None, 
            iterationsCount=100,
            reprojectionError=1.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            # World -> Satellite Camera
            R_w2c, _ = cv2.Rodrigues(rvec)
            t_w2c = tvec.flatten()               
            
            # Satellite Camera -> World
            R_sat_world = R_w2c.T
            t_sat_world = -R_sat_world @ t_w2c
        
            return R_sat_world, t_sat_world
        else:
            return np.eye(3), np.zeros(3)
        

    def compute_pitch_difference(self, drone_data):
        pitch_drone = drone_data["pose_6dof"]["pitch"]
        pitch_difference = np.abs(pitch_drone)
        return pitch_difference


    def compute_overlap_ratio(self, da_matches):
        inliers_drone = da_matches[:, :2].astype(np.float32)
        inliers_anchor = da_matches[:, 2:].astype(np.float32)
        inliers_drone = inliers_drone.reshape(-1, 1, 2)
        inliers_anchor = inliers_anchor.reshape(-1, 1, 2)

        if len(inliers_drone) == 0 or len(inliers_anchor) == 0:
            return 0.0, 0.0
        
        drone_hull = cv2.convexHull(inliers_drone)
        drone_area = cv2.contourArea(drone_hull)

        anchor_hull = cv2.convexHull(inliers_anchor)
        anchor_area = cv2.contourArea(anchor_hull)

        overlap = (drone_area + anchor_area) / (2.0 * 1024 * 1280) * 100.0
        return overlap
        

    def compute_scale_variation(self, K_drone, depth_drone, lat, zoom):
        # Drone
        valid_depths = depth_drone[depth_drone > 0]
        if len(valid_depths) == 0:
            return float('inf')
        z_avg = np.median(valid_depths)
        gsd_drone = z_avg / K_drone[0, 0]
        
        # Satellite
        gsd_sat = 156543.03 * np.cos(np.deg2rad(lat)) / (2 ** (zoom + 0.7))
        
        scale_variation = max(gsd_drone / gsd_sat, gsd_sat / gsd_drone)
        return scale_variation


    def generate(self):
        output_data = {}

        with h5py.File(self.ds_match_path, "r") as f:
            for pair_key in tqdm(
                f.keys(),
                total=len(f.keys()),
                desc="Metrics"
            ):
                drone_id, anchor_id, sat_id = self.parse_pair_key(pair_key)
                drone_data = self.get_data(drone_id)
                sat_data = self.get_data(sat_id)

                # Matches
                ds_matches = np.array(f[pair_key])
                da_matches_id = f"{drone_id}_{anchor_id}"
                with h5py.File(self.da_match_path, 'r') as h5f:
                    da_matches = h5f[da_matches_id][:]

                # Drone
                pitch_drone = drone_data["pose_6dof"]["pitch"]
                depth_drone = self.load_depth(drone_data["depth_path"])
                poses_drone = np.array(drone_data["poses"], dtype=np.float32)
                K_drone = np.array(drone_data["intrinsics"], dtype=np.float32)

                # Satellite
                K_sat = np.array(sat_data["intrinsics"], dtype=np.float32)
                lat = sat_data["gps"]["lat"]
                zoom = sat_data["gps"]["zoom_level"]

                # R_rel, t_rel
                R_relative, t_relative = self.compute_relative_pose(
                    ds_matches, depth_drone, poses_drone, K_drone, K_sat
                )

                # Metrics
                pitch_difference = np.abs(pitch_drone)
                overlap_ratio = self.compute_overlap_ratio(da_matches)
                scale_variation = self.compute_scale_variation(
                    K_drone, depth_drone, lat, zoom
                )

                output_data[pair_key] = {
                    "drone_id": str(drone_id),
                    "satellite_id": str(sat_id),
                    "R_relative": R_relative.tolist(),
                    "t_relative": t_relative.tolist(),
                    "metrics": {
                        "overlap_ratio": float(overlap_ratio),
                        "pitch_diff": float(pitch_difference),
                        "scale_variation": float(scale_variation),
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
    
    
if __name__ == "__main__":
    config_path = "config/config.json"
    config = load_config(config_path)

    evaluator = MetricEvaluator(
        config["metadata_path"], 
        config["pairs_info_path"], 
        config["match_dir"]
    )
    evaluator.generate()