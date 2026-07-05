import os
import json
import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from utils import visualize_matches
from romatch import roma_extre


class AnchorSatelliteMatcher:
    def __init__(self, metadata_path, match_dir, model_name="roma_extre"):
        self.metadata_path = metadata_path
        self.match_dir = match_dir
        
        os.makedirs(match_dir, exist_ok=True)
        self.output_path = os.path.join(match_dir, "anchor_satellite.h5")

        self.anchor_data = {}
        self.satellite_data = {}        
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self.H_model = None
        self.W_model = None
        self.load_model(model_name)

        self.load_data()


    def load_data(self):
        if not os.path.exists(self.metadata_path):
            print(f"Not found: {self.metadata_path}")
            return

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            try:
                metadata_json = json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Failed to decode JSON from {self.metadata_path}")
                return

        self.anchor_data = metadata_json.get('anchor', {})
        self.satellite_data = metadata_json.get('satellite', {})


    def load_model(self, model_name):
        print(f"Loading model: {model_name} with device: {self.device}")

        if model_name == "roma_extre":
            self.model = roma_extre(
                device=self.device,
                coarse_res=560,
                upsample_res=(1024, 1280),
            )
            self.model.symmetric = False
            self.H_model, self.W_model = self.model.get_output_resolution()
        else:
            raise ValueError(f"Unsupported model: {model_name}")


    def extract_exact_matches(self, anchor_data, satellite_data):
        anchor_path = anchor_data['rgb_path']
        satellite_path = satellite_data['rgb_path']

        if not os.path.exists(anchor_path) or not os.path.exists(satellite_path):
            print(f"Missing image files. Skipping.")
            return np.array([])

        warp, certainty = self.model.match(
            anchor_path, 
            satellite_path, 
            device=self.device
        )

        valid_mask = certainty > 0.8
        warp = warp[valid_mask]
        matches_norm = warp.cpu().numpy().reshape(-1, 4)    
        
        with Image.open(anchor_path) as img:
            W, H = img.size

        matches_px = np.zeros_like(matches_norm)
        matches_px[:, 0] = (matches_norm[:, 0] + 1.0) * 0.5 * W  # x1
        matches_px[:, 1] = (matches_norm[:, 1] + 1.0) * 0.5 * H  # y1
        matches_px[:, 2] = (matches_norm[:, 2] + 1.0) * 0.5 * W  # x2
        matches_px[:, 3] = (matches_norm[:, 3] + 1.0) * 0.5 * H  # y2

        return matches_px


    def match(self):
        total_anchors = len(self.anchor_data)
        print(f"Total anchor images to process: {total_anchors}")
        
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

                matches = self.extract_exact_matches(
                    anchor_data=a_info,
                    satellite_data=s_info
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

    if "paths" in cfg:
        match_dir = cfg["paths"].get("match_dir")
        metadata_path = cfg["paths"].get("metadata_path")

    return {
        "match_dir": match_dir,
        "metadata_path": metadata_path
    }


if __name__ == "__main__":
    config_path = "config/config.json"
    config = load_config(config_path)
    
    matcher = AnchorSatelliteMatcher(
        metadata_path=config["metadata_path"],
        match_dir=config["match_dir"]
    )
    matcher.match()