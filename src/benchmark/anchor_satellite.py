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
    

    def sample_matches(self, matches, certainty, num_samples, img_shape=(1024, 1280), grid_size=32):
        matches = matches.reshape(-1, 4)
        certainty = certainty.reshape(-1)

        # valid_mask = certainty > 0.1
        # matches = matches[valid_mask]
        # certainty = certainty[valid_mask]

        if len(certainty) <= num_samples:
            return matches.cpu().numpy().astype(np.float32), certainty.cpu().numpy().astype(np.float32)

        H, W = img_shape
        cell_h = H / grid_size
        cell_w = W / grid_size

        grid_x = torch.clamp((matches[:, 0] / cell_w).long(), 0, grid_size - 1)
        grid_y = torch.clamp((matches[:, 1] / cell_h).long(), 0, grid_size - 1)
        grid_ids = grid_y * grid_size + grid_x

        unique_grids, inverse_indices = torch.unique(grid_ids, return_inverse=True)
        num_active_grids = len(unique_grids)

        samples_per_grid = max(1, num_samples // num_active_grids)
        sampled_indices = []

        for g_idx in range(num_active_grids):
            grid_mask = (inverse_indices == g_idx)
            grid_match_idx = torch.where(grid_mask)[0]
            
            if len(grid_match_idx) > samples_per_grid:
                grid_certainties = certainty[grid_match_idx]
                _, topk_local_idx = torch.topk(
                    grid_certainties, 
                    k=samples_per_grid, 
                    sorted=False
                )
                chosen_indices = grid_match_idx[topk_local_idx]
            else:
                chosen_indices = grid_match_idx
                
            sampled_indices.append(chosen_indices)

        sampled_indices = torch.cat(sampled_indices)


        if len(sampled_indices) < num_samples:
            remaining_needed = num_samples - len(sampled_indices)
            
            all_mask = torch.ones(len(certainty), dtype=torch.bool, device=certainty.device)
            all_mask[sampled_indices] = False
            available_indices = torch.where(all_mask)[0]
            
            if len(available_indices) > 0:
                remain_certainties = certainty[available_indices]
                take_amount = min(remaining_needed, len(available_indices))
                _, extra_local_idx = torch.topk(remain_certainties, k=take_amount, sorted=False)
                extra_chosen = available_indices[extra_local_idx]
                sampled_indices = torch.cat([sampled_indices, extra_chosen])

        final_indices = sampled_indices[:num_samples]
        
        final_matches_np = matches[final_indices].cpu().numpy().astype(np.float32)
        final_certainty_np = certainty[final_indices].cpu().numpy().astype(np.float32)
        
        return final_matches_np, final_certainty_np
        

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
        print(f"warp shape: {warp.shape}, certainty shape: {certainty.shape}")
        # valid_mask = certainty > 0.5
        # warp = warp[valid_mask]
        # certainty = certainty[valid_mask]
        # print(f"Warp: {len(warp)}, Certainty: {len(certainty)}")

        # matches_norm, _ = self.sample_matches(warp, certainty, num_samples=num_matches)
        # matches_norm, _ = self.model.sample(warp, certainty, num=num_matches)
        matches_norm = warp.cpu().numpy().reshape(-1, 4)    
        
        with Image.open(anchor_path) as img:
            W, H = img.size

        matches_px = np.zeros_like(matches_norm)
        matches_px[:, 0] = (matches_norm[:, 0] + 1.0) * 0.5 * W  # x1
        matches_px[:, 1] = (matches_norm[:, 1] + 1.0) * 0.5 * H  # y1
        matches_px[:, 2] = (matches_norm[:, 2] + 1.0) * 0.5 * W  # x2
        matches_px[:, 3] = (matches_norm[:, 3] + 1.0) * 0.5 * H  # y2
        print(len(matches_px), "matches found between anchor and satellite images.")

        filtered_matches = self.filter_matches(matches_px)
        print(len(filtered_matches), "matches remaining after filtering.")

        return filtered_matches


    def match(self, num_matches=10_000):
        total_anchors = len(self.anchor_data)
        print(f"Total anchor images to process: {total_anchors}")
        
        with h5py.File(self.output_path, 'w') as h5f:
            for a_id, a_info in self.anchor_data.items():                
                id_str = a_id.split('_')[-1]
                s_id = f"satellite_{id_str}"
                
                if s_id not in self.satellite_data:
                    print(f"Warning: Satellite image for anchor {a_id} not found. Skipping.")
                    continue
                
                s_info = self.satellite_data[s_id]
                pair_name = f"{a_id}_{s_id}"
                    
                try:
                    matches = self.extract_exact_matches(
                        anchor_data=a_info,
                        satellite_data=s_info,
                        # num_matches=num_matches
                    )

                    if len(matches) > 0:
                        h5f.create_dataset(
                            pair_name, 
                            data=matches, 
                            compression="gzip", 
                            compression_opts=4
                        )

                except Exception as e:
                    print(f"Error processing pair {pair_name}: {e}")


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
    
    matcher = AnchorSatelliteMatcher(
        metadata_path=config["metadata_path"],
        match_dir=config["match_dir"]
    )
    matcher.match()



    # anchor_data = {
    #     "rgb_path": "benchmark/images/anchor/anchor_0001.jpg",
    #     "depth_path": "benchmark/depth/anchor/anchor_0001.exr",
    #     "gps": {
    #         "lat": 21.00401129865,
    #         "lon": 105.5457502,
    #         "alt_meters": 300.0
    #     },
    #     "pose_6dof": {
    #         "x": 0.0,
    #         "y": -150.0,
    #         "z": 300.0,
    #         "pitch": 0.0,
    #         "roll": 0.0,
    #         "yaw": 0.0
    #     },
    #     "intrinsics": [
    #         [
    #             853.3333333333333,
    #             0.0,
    #             640.0
    #         ],
    #         [
    #             0.0,
    #             853.3333333333333,
    #             512.0
    #         ],
    #         [
    #             0.0,
    #             0.0,
    #             1.0
    #         ]
    #     ],
    #     "poses": [
    #         [
    #             1.0,
    #             0.0,
    #             0.0,
    #             0.0
    #         ],
    #         [
    #             0.0,
    #             1.0,
    #             0.0,
    #             -150.0
    #         ],
    #         [
    #             0.0,
    #             0.0,
    #             1.0,
    #             300.0
    #         ],
    #         [
    #             0.0,
    #             0.0,
    #             0.0,
    #             1.0
    #         ]
    #     ]
    # }

    # satellite_data = {
    #     "rgb_path": "benchmark/images/satellite/satellite_0001.jpg",
    #     "gps": {
    #         "lat": 21.00401129865,
    #         "lon": 105.5457502,
    #         "alt_meters": 300.0,
    #         "zoom_level": 17.7
    #     },
    #     "intrinsics": [
    #         [
    #             853.3333333333333,
    #             0.0,
    #             640.0
    #         ],
    #         [
    #             0.0,
    #             853.3333333333333,
    #             512.0
    #         ],
    #         [
    #             0.0,
    #             0.0,
    #             1.0
    #         ]
    #     ]
    # }

    # matches = matcher.extract_exact_matches(anchor_data, satellite_data, num_matches=15_000)

    # img1_path = anchor_data['rgb_path']
    # img2_path = satellite_data['rgb_path']
    # output_path = "outputs/anchor_satellite_matches.png"
    # visualize_matches(img1_path, img2_path, output_path, matches, num_samples=len(matches))


    # output_h5_path = "benchmark/match/anchor_satellite.h5"
    # with h5py.File(output_h5_path, 'r') as h5f:
    #     matches = h5f['anchor_0001_satellite_0001'][:]
    #     print(f"Loaded matches shape: {matches.shape}")

    # img1_path = "benchmark/images/anchor/anchor_0001.jpg"
    # img2_path = "benchmark/images/satellite/satellite_0001.jpg"
    # output_path = "outputs/anchor_satellite_matches.png"
    # visualize_matches(img1_path, img2_path, output_path, matches, num_samples=len(matches))