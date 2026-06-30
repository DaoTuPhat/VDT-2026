import os
import json
import h5py
import cv2
import numpy as np
from scipy.spatial import KDTree
import re
from utils import visualize_matches
    

class DroneSatelliteMatcher:
    def __init__(self, match_dir):
        self.match_dir = match_dir

        self.drone_anchor_path = os.path.join(match_dir, "drone_anchor.h5")
        self.anchor_satellite_path = os.path.join(match_dir, "anchor_satellite.h5")
        self.drone_satellite_path = os.path.join(match_dir, "drone_satellite.h5")


    def load_matches(self, file_path):
        pairs_dict = {}
        try:
            with h5py.File(file_path, "r") as f:
                for key in f.keys():
                    pairs_dict[key] = f[key][:]
            return pairs_dict
        except Exception as e:
            raise RuntimeError(f"Failed to load matches from {file_path}: {e}")
        

    def save_matches(self, file_path, output_dict):
        try:
            with h5py.File(file_path, "w") as f:
                for key, data in output_dict.items():
                    f.create_dataset(key, data=data, compression="gzip", chunks=True)
                print(f"Saved matches to: {file_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to save matches to {file_path}: {e}")
        

    def parse1_key(self, key_string):
        match = re.match(r"(drone_\d+)[_-](anchor_\d+)", key_string)
        if match:
            return match.group(1), match.group(2)
        return None, None
    

    def parse2_key(self, key_string):
        match = re.match(r"(anchor_\d+)[_-](satellite_\d+)", key_string)
        if match:
            return match.group(1), match.group(2)
        return None, None


    def match_approximate_float(self, drone_anchor, anchor_satellite, tolerance=1.0):
        anchor_points_1 = drone_anchor[:, 2:4]    
        anchor_points_2 = anchor_satellite[:, 0:2]

        tree = KDTree(anchor_points_2)
        distances, indices = tree.query(anchor_points_1, k=1, distance_upper_bound=tolerance)

        valid_drone_indices = []
        valid_sat_indices = []

        for idx1, idx2 in enumerate(indices):
            if idx2 < len(anchor_points_2):
                valid_drone_indices.append(idx1)
                valid_sat_indices.append(idx2)

        if len(valid_drone_indices) == 0:
            return np.empty((0, 4), dtype=np.float32)

        valid_drone_indices = np.array(valid_drone_indices)
        valid_sat_indices = np.array(valid_sat_indices)

        actual_distances = distances[valid_drone_indices]

        sort_idx = np.argsort(actual_distances)
        valid_drone_indices = valid_drone_indices[sort_idx]
        valid_sat_indices = valid_sat_indices[sort_idx]

        _, unique_sat_mask = np.unique(valid_sat_indices, return_index=True)        
        final_drone_idx = valid_drone_indices[unique_sat_mask]
        final_sat_idx = valid_sat_indices[unique_sat_mask]

        x_d = drone_anchor[final_drone_idx, 0]
        y_d = drone_anchor[final_drone_idx, 1]
        x_s = anchor_satellite[final_sat_idx, 2]
        y_s = anchor_satellite[final_sat_idx, 3]

        transitive_matches = np.column_stack((x_d, y_d, x_s, y_s))

        return transitive_matches.astype(np.float32)
    

    def filter_matches(self, matches):
        if len(matches) < 8: 
            return np.array([])

        pts1 = matches[:, 0:2]
        pts2 = matches[:, 2:4]

        H_mat, mask = cv2.findHomography(pts1, pts2, cv2.USAC_MAGSAC, 1.0)
        if mask is None:
            return np.array([])
        
        inliers_mask = mask.ravel().astype(bool)
        matches_inliers = matches[inliers_mask]
        
        # inliers_int = np.round(matches_inliers).astype(np.int32)
        # _, unique_indices = np.unique(inliers_int[:, 2:4], axis=0, return_index=True)
        # final_matches = inliers_int[unique_indices]
        
        return matches_inliers.astype(np.float32)


    def match(self):
        drone_anchor_dict = self.load_matches(self.drone_anchor_path)
        anchor_satellite_dict = self.load_matches(self.anchor_satellite_path)

        print(f"Loaded {len(drone_anchor_dict)} drone-anchor pairs.")
        print(f"Loaded {len(anchor_satellite_dict)} anchor-satellite pairs.")
        
        anchor_to_sat_map = {}
        for as_key, as_matches in anchor_satellite_dict.items():
            anchor_name, sat_name = self.parse2_key(as_key)
            if anchor_name:
                anchor_to_sat_map[anchor_name] = {
                    "sat_name": sat_name,
                    "matches": as_matches,
                }

        drone_satellite_dict = {}
        for da_key, da_matches in drone_anchor_dict.items():
            drone_name, anchor_name = self.parse1_key(da_key)
            if not drone_name or not anchor_name:
                continue

            if anchor_name in anchor_to_sat_map:
                sat_info = anchor_to_sat_map[anchor_name]
                sat_name = sat_info["sat_name"]
                as_matches = sat_info["matches"]

                # if is_int_data and self.engine.tolerance == 0:
                #     final_matches = self.engine.match_exact_int(
                #         da_matches, as_matches
                #     )
                # else:
                #     final_matches = self.engine.match_approximate_float(
                #         da_matches, as_matches
                #     )
                final_matches = self.match_approximate_float(
                    da_matches, as_matches
                )

                filtered_matches = self.filter_matches(final_matches)

                print(f"Drone-Anchor: {len(da_matches)}")
                print(f"Anchor-Satellite: {len(as_matches)}")
                print(f"Before RANSAC: {len(final_matches)}")
                print(f"After RANSAC: {len(filtered_matches)}")
                print("----------------------------------------")

                # final_matches = self.filter_matches(final_matches)
                # print(len(final_matches), "matches found after filtering.")


                if len(final_matches) > 0:
                    ds_key = f"{drone_name}_{sat_name}"
                    drone_satellite_dict[ds_key] = filtered_matches
            else:
                print(f"No found anchor-satellite matches for anchor: {anchor_name}")

        if len(drone_satellite_dict) > 0:
            self.save_matches(self.drone_satellite_path, drone_satellite_dict)
        
        print(f"Finished. Total drone-satellite pairs: {len(drone_satellite_dict)}")


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if "paths" in cfg:
        match_dir = cfg["paths"].get("match_dir")
        metadata_path = cfg["paths"].get("metadata_path")

    return {
        "match_dir": match_dir,
        "metadata_path": metadata_path
    }


if __name__ == "__main__":
    config_path = "config.json"
    config = load_config(config_path)

    matcher = DroneSatelliteMatcher(
        match_dir=config["match_dir"]
    )
    matcher.match()

    output_h5_path = "benchmark/match/drone_satellite.h5"
    with h5py.File(output_h5_path, 'r') as h5f:
        matches = h5f['drone_0001_satellite_0001'][:]
        print(f"Loaded matches shape: {matches.shape}")

    img1_path = "benchmark/images/drone/drone_0001.jpg"
    img2_path = "benchmark/images/satellite/satellite_0001.jpg"
    output_path = "outputs/drone_satellite_matches.png"
    visualize_matches(img1_path, img2_path, output_path, matches, num_samples=len(matches))