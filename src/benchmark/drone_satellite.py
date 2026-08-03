import os
import json
import h5py
import cv2
import numpy as np
from tqdm import tqdm
from scipy.spatial import KDTree
import re
from utils import visualize_matches
    

class DroneSatelliteMatcher:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.match_dir = os.path.join(output_dir, "matches")
        os.makedirs(self.match_dir, exist_ok=True)

        self.anchor_drone_path = os.path.join(self.match_dir, "anchor_drone.h5")
        self.anchor_satellite_path = os.path.join(self.match_dir, "anchor_satellite.h5")
        self.drone_satellite_path = os.path.join(self.match_dir, "drone_satellite.h5")


    def load_matches(self, file_path):
        pairs_dict = {}
        try:
            with h5py.File(file_path, "r") as f:
                for key in f.keys():
                    pairs_dict[key] = f[key][:]
            return pairs_dict
        except Exception as e:
            raise RuntimeError(f"Failed to load matches from {file_path}: {e}")
        

    def parse_key(self, key_string):
        parts = key_string.split('_')
        if len(parts) != 4:
            return None, None, None

        anchor_id = parts[1]
        drone_id = parts[3]
        drone_name = f"drone_{drone_id}"
        anchor_name = f"anchor_{anchor_id}"
        sat_name = f"satellite_{anchor_id}"
        return drone_name, anchor_name, sat_name


    def match_approximate_float(self, anchor_drone, anchor_satellite, tolerance=1.0):
        anchor_points_1 = anchor_drone[:, 0:2]    
        anchor_points_2 = anchor_satellite[:, 0:2]

        tree = KDTree(anchor_points_2)
        distances, indices = tree.query(
            anchor_points_1, 
            k=1, 
            distance_upper_bound=tolerance
        )

        valid_mask = indices < len(anchor_points_2)
        if not np.any(valid_mask):
            return np.empty((0, 4), dtype=np.float32)
        
        valid_drone_indices = np.where(valid_mask)[0]
        valid_sat_indices = indices[valid_mask]
        actual_distances = distances[valid_mask]

        sort_idx = np.argsort(actual_distances)
        valid_drone_indices = valid_drone_indices[sort_idx]
        valid_sat_indices = valid_sat_indices[sort_idx]

        _, unique_mask = np.unique(valid_sat_indices, return_index=True)
        final_drone_idx = valid_drone_indices[unique_mask]
        final_sat_idx = valid_sat_indices[unique_mask]

        transitive_matches = np.column_stack([
            anchor_drone[final_drone_idx, 2],
            anchor_drone[final_drone_idx, 3],
            anchor_satellite[final_sat_idx, 2],
            anchor_satellite[final_sat_idx, 3],
        ])

        return transitive_matches.astype(np.float32)
    

    def match(self):
        with h5py.File(self.anchor_drone_path, "r") as ad_file, \
            h5py.File(self.anchor_satellite_path, "r") as as_file, \
            h5py.File(self.drone_satellite_path, "w") as ds_file:

            for ad_key in tqdm(ad_file.keys()):
                ad_matches = ad_file[ad_key][:]
                drone_name, anchor_name, sat_name = self.parse_key(ad_key)
                if not drone_name or not anchor_name or not sat_name:
                    continue
                
                as_key = f"{anchor_name}_{sat_name}"
                if as_key in as_file:
                    as_matches = as_file[as_key][:]
                    if len(as_matches) <= 9000:
                        continue

                    ds_matches = self.match_approximate_float(ad_matches, as_matches)

                    ds_key = f"{drone_name}_{sat_name}"
                    ds_file.create_dataset(
                        ds_key,
                        data=ds_matches,
                        compression="gzip",
                        chunks=True
                    )

        print(f"Matching completed. Results saved to {self.drone_satellite_path}")


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if "output" in cfg:
        output_cfg = cfg["output"]
        output_dir = output_cfg.get("output_dir")

    return {
        "output_dir": output_dir
    }


if __name__ == "__main__":
    config_path = "config/config.json"
    config = load_config(config_path)

    matcher = DroneSatelliteMatcher(
        output_dir=config["output_dir"]
    )
    matcher.match()
