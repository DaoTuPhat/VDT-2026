import os
import json
import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from utils import visualize_matches
from src.model.modules.extre import Extre
from src.model.modules.gim import GIM


class AnchorSatelliteMatcher:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.match_dir = os.path.join(output_dir, "matches")
        os.makedirs(self.match_dir, exist_ok=True)
        self.metadata_path = os.path.join(output_dir, "metadata.json")
        self.output_path = os.path.join(self.match_dir, "anchor_satellite.h5")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.anchor_data, self.satellite_data = self.load_data()    


    def load_data(self):
        if not os.path.exists(self.metadata_path):
            print(f"Not found: {self.metadata_path}")
            return

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            try:
                metadata_json = json.load(f)
                anchor_data = metadata_json.get('anchor', {})
                satellite_data = metadata_json.get('satellite', {})
                if not anchor_data or not satellite_data:
                    print(f"Warning: Anchor or Satellite data is empty in {self.metadata_path}")
                    return
                return anchor_data, satellite_data

            except json.JSONDecodeError:
                print(f"Warning: Failed to decode JSON from {self.metadata_path}")
                return


    def extract_exact_matches(self, matches1, matches2, threshold=1.0):
        if len(matches1) == 0 or len(matches2) == 0:
            return np.array([])

        N = len(matches1)
        pt2_img1 = matches2[:, :2].unsqueeze(0)  # [1, M, 2]
        pt2_img2 = matches2[:, 2:].unsqueeze(0)  # [1, M, 2]

        reliable_matches = []
        chunk_size = 500

        for start_idx in range(0, N, chunk_size):
            end_idx = min(start_idx + chunk_size, N)
            chunk_m1 = matches1[start_idx:end_idx]  # [chunk_size, 4]

            pt1_img1 = chunk_m1[:, :2].unsqueeze(1)  # [chunk_size, 1, 2]
            pt1_img2 = chunk_m1[:, 2:].unsqueeze(1)  # [chunk_size, 1, 2]

            dist_img1 = torch.norm(pt1_img1 - pt2_img1, dim=2)  # [chunk_size, M]
            dist_img2 = torch.norm(pt1_img2 - pt2_img2, dim=2)  # [chunk_size, M]

            valid_mask = (dist_img1 < threshold) & (dist_img2 < threshold)

            has_match = valid_mask.any(dim=1)
            if not has_match.any():
                continue

            valid_chunk = chunk_m1[has_match]
            valid_mask_sub = valid_mask[has_match]

            for i in range(len(valid_chunk)):
                matches_idx = valid_mask_sub[i]
                candidates = matches2[matches_idx]
                current_pt = valid_chunk[i]

                d1 = torch.norm(candidates[:, :2] - current_pt[:2], dim=1)
                d2 = torch.norm(candidates[:, 2:] - current_pt[2:], dim=1)
                total_dist = d1 + d2

                best_candidate = candidates[torch.argmin(total_dist)]
                avg_pt = (current_pt + best_candidate) / 2.0
                reliable_matches.append(avg_pt)

        if len(reliable_matches) > 0:
            return torch.stack(reliable_matches).cpu().numpy()
        
        return np.array([])


    def match(self):
        total_anchors = len(self.anchor_data)
        print(f"Total images to process: {total_anchors}")

        gim_model = GIM()
        extre_model = Extre()
        
        with h5py.File(self.output_path, 'w') as h5f:
            for a_id, a_info in tqdm(
                self.anchor_data.items(), 
                total=total_anchors,
                desc="Anchor - Satellite"
            ):
                id_str = a_id.split('_')[-1]
                s_id = f"satellite_{id_str}"
                if s_id not in self.satellite_data:
                    print(f"Warning: Satellite image for anchor {a_id} not found. Skipping.")
                    continue
                
                s_info = self.satellite_data[s_id]
                pair_name = f"{a_id}_{s_id}"
                anchor_path = a_info['rgb_path']
                satellite_path = s_info['rgb_path']

                if not os.path.exists(anchor_path) or not os.path.exists(satellite_path):
                    print(f"Missing image files. Skipping.")
                    continue

                matches1, _, _, _ = gim_model.match_pairs(anchor_path, satellite_path)
                matches2, _, _, _ = extre_model.match_pairs(anchor_path, satellite_path)

                matches = self.extract_exact_matches(
                    matches1=matches1,
                    matches2=matches2,
                    threshold=1.0
                )

                h5f.create_dataset(
                    pair_name, 
                    data=matches, 
                    compression="gzip", 
                    compression_opts=4
                )
            
        print(f"Matching completed. Results saved to {self.output_path}")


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
    
    matcher = AnchorSatelliteMatcher(
        output_dir=config["output_dir"]
    )
    matcher.match()

