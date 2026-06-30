import os
import json
import cv2
import h5py
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
import OpenEXR
import Imath
from utils import visualize_matches


class DroneAnchorMatcher:
    def __init__(self, metadata_path, match_dir):
        self.metadata_path = metadata_path
        self.match_dir = match_dir

        os.makedirs(match_dir, exist_ok=True)
        self.output_path = os.path.join(match_dir, "drone_anchor.h5")

        self.drone_data = {}
        self.anchor_data = {}
        
        self.anchor_ids = []
        self.anchor_coords = None
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

        self.drone_data = metadata_json.get('drone', {})
        self.anchor_data = metadata_json.get('anchor', {})

        anchor_coords = []
        for a_id, a_info in self.anchor_data.items():
            x = a_info['pose_6dof']['x']
            y = a_info['pose_6dof']['y']
            anchor_coords.append([x, y])
            self.anchor_ids.append(a_id)

        if anchor_coords:
            self.anchor_coords = torch.tensor(
                anchor_coords, dtype=torch.float32, device=self.device
            )

            
    def find_top_k_anchors(self, drone_info, k=10):
        d_x = drone_info['pose_6dof']['x']
        d_y = drone_info['pose_6dof']['y']

        d_coord = torch.tensor([[d_x, d_y]], dtype=torch.float32, device=self.device)
        dists = torch.cdist(d_coord, self.anchor_coords)

        actual_k = min(k, self.anchor_coords.shape[0])
        topk_vals, topk_inds = torch.topk(dists, k=actual_k, largest=False)

        indices = topk_inds[0].tolist()
        nearest_anchors = [self.anchor_ids[i] for i in indices]
        
        return nearest_anchors
    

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


    @torch.no_grad()
    def warp_kpts(
        self,
        kpts0, 
        depth0, 
        depth1, 
        T_0to1, 
        K0, 
        K1, 
        smooth_mask=False, 
        return_relative_depth_error=False, 
        depth_interpolation_mode="bilinear", 
        relative_depth_error_threshold=0.05
    ):
        """
        Warp kpts0 from I0 to I1 with depth, K and Rt.
        Also check covisibility and depth consistency.
        Depth is consistent if relative error < 0.2 (hard-coded).
        # https://github.com/zju3dv/LoFTR/blob/94e98b695be18acb43d5d3250f52226a8e36f839/src/loftr/utils/geometry.py adapted from here
        Args:
            kpts0 (torch.Tensor): [N, L, 2] - <x, y>, should be normalized in (-1,1)
            depth0 (torch.Tensor): [N, H, W],
            depth1 (torch.Tensor): [N, H, W],
            T_0to1 (torch.Tensor): [N, 3, 4],
            K0 (torch.Tensor): [N, 3, 3],
            K1 (torch.Tensor): [N, 3, 3],
        Returns:
            calculable_mask (torch.Tensor): [N, L]
            warped_keypoints0 (torch.Tensor): [N, L, 2] <x0_hat, y1_hat>
        """
        (n, h, w) = depth0.shape
        
        if depth_interpolation_mode == "combined":
            if smooth_mask:
                raise NotImplementedError("Combined bilinear and NN warp not implemented")
            valid_bilinear, warp_bilinear = self.warp_kpts(kpts0, depth0, depth1, T_0to1, K0, K1, 
                    smooth_mask=smooth_mask, 
                    return_relative_depth_error=return_relative_depth_error, 
                    depth_interpolation_mode="bilinear",
                    relative_depth_error_threshold=relative_depth_error_threshold)
            valid_nearest, warp_nearest = self.warp_kpts(kpts0, depth0, depth1, T_0to1, K0, K1, 
                    smooth_mask=smooth_mask, 
                    return_relative_depth_error=return_relative_depth_error, 
                    depth_interpolation_mode="nearest-exact",
                    relative_depth_error_threshold=relative_depth_error_threshold)
            
            nearest_valid_bilinear_invalid = (~valid_bilinear).logical_and(valid_nearest) 
            warp = warp_bilinear.clone()
            warp[nearest_valid_bilinear_invalid] = warp_nearest[nearest_valid_bilinear_invalid]
            valid = valid_bilinear | valid_nearest
            return valid, warp
            
        kpts0_depth = F.grid_sample(depth0[:, None], kpts0[:, :, None], mode=depth_interpolation_mode, align_corners=False)[
            :, 0, :, 0
        ]
        kpts0 = torch.stack(
            (w * (kpts0[..., 0] + 1) / 2, h * (kpts0[..., 1] + 1) / 2), dim=-1
        )  # [-1+1/h, 1-1/h] -> [0.5, h-0.5]
        
        # Sample depth, get calculable_mask on depth != 0
        nonzero_mask = kpts0_depth != 0

        # Unproject
        kpts0_h = (
            torch.cat([kpts0, torch.ones_like(kpts0[:, :, [0]])], dim=-1)
            * kpts0_depth[..., None]
        )  # (N, L, 3)
        kpts0_n = K0.inverse() @ kpts0_h.transpose(2, 1)  # (N, 3, L)
        kpts0_cam = kpts0_n

        # Rigid Transform
        w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]  # (N, 3, L)
        w_kpts0_depth_computed = w_kpts0_cam[:, 2, :]

        # Project
        w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1)  # (N, L, 3)
        w_kpts0 = w_kpts0_h[:, :, :2] / (
            w_kpts0_h[:, :, [2]] + 1e-4
        )  # (N, L, 2), +1e-4 to avoid zero depth

        # Covisible Check
        h_target, w_target = depth1.shape[1:3]
        covisible_mask = (
            (w_kpts0[:, :, 0] > 0)
            * (w_kpts0[:, :, 0] < w_target - 1)
            * (w_kpts0[:, :, 1] > 0)
            * (w_kpts0[:, :, 1] < h_target - 1)
        )
        
        w_kpts0 = torch.stack(
            (2 * w_kpts0[..., 0] / w_target - 1, 2 * w_kpts0[..., 1] / h_target - 1), dim=-1
        )  # from [0.5,h-0.5] -> [-1+1/h, 1-1/h]

        w_kpts0_depth = F.grid_sample(
            depth1[:, None], w_kpts0[:, :, None], mode=depth_interpolation_mode, align_corners=False
        )[:, 0, :, 0]
        
        relative_depth_error = (
            (w_kpts0_depth - w_kpts0_depth_computed) / w_kpts0_depth
        ).abs()
        
        if not smooth_mask:
            consistent_mask = relative_depth_error < relative_depth_error_threshold
        else:
            consistent_mask = (-relative_depth_error/smooth_mask).exp()
            
        valid_mask = nonzero_mask * covisible_mask * consistent_mask
        if return_relative_depth_error:
            return relative_depth_error, w_kpts0
        else:
            return valid_mask, w_kpts0


    def get_gt_warp(
        self,
        depth1, 
        depth2, 
        T_1to2, 
        K1, 
        K2, 
        depth_interpolation_mode='bilinear', 
        relative_depth_error_threshold=0.05, 
    ):
        B, H, W = depth1.shape

        with torch.no_grad():
            x1_n = torch.meshgrid(
                *[
                    torch.linspace(
                        -1 + 1 / n, 1 - 1 / n, n, device=depth1.device
                    )
                    for n in (B, H, W)
                ],
                indexing='ij'
            )
            x1_n = torch.stack((x1_n[2], x1_n[1]), dim=-1).reshape(B, H * W, 2)
            
            mask, x2_n = self.warp_kpts(
                x1_n.double(),
                depth1.double(),
                depth2.double(),
                T_1to2.double(),
                K1.double(),
                K2.double(),
                depth_interpolation_mode=depth_interpolation_mode,
                relative_depth_error_threshold=relative_depth_error_threshold,
            )

            x1_n = x1_n.reshape(B, H, W, 2)
            x2_n = x2_n.reshape(B, H, W, 2)
            prob = mask.float().reshape(B, H, W)

            return x1_n, x2_n, prob
        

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


    def sample_matches(self, matches, num_samples, img_shape=(1024, 1280), grid_size=32):
        if len(matches) <= num_samples:
            return matches

        H, W = img_shape
        cell_h = H / grid_size
        cell_w = W / grid_size
        
        grid_x = np.clip((matches[:, 0] / cell_w).astype(int), 0, grid_size - 1)
        grid_y = np.clip((matches[:, 1] / cell_h).astype(int), 0, grid_size - 1)
        grid_ids = grid_y * grid_size + grid_x
        
        unique_grids, counts = np.unique(grid_ids, return_counts=True)
        num_active_grids = len(unique_grids)
        
        samples_per_grid = max(1, num_samples // num_active_grids)
        sampled_indices = []

        for g in unique_grids:
            grid_indices = np.where(grid_ids == g)[0]
            
            if len(grid_indices) > samples_per_grid:
                chosen = np.random.choice(grid_indices, samples_per_grid, replace=False)
            else:
                chosen = grid_indices
                
            sampled_indices.extend(chosen)
            
        if len(sampled_indices) < num_samples:
            remaining_needed = num_samples - len(sampled_indices)
            
            all_indices = np.arange(len(matches))
            mask = np.ones(len(matches), dtype=bool)
            mask[sampled_indices] = False
            
            available_indices = all_indices[mask]
            
            if len(available_indices) > 0:
                extra_chosen = np.random.choice(
                    available_indices, 
                    min(remaining_needed, len(available_indices)), 
                    replace=False
                )
                sampled_indices.extend(extra_chosen)
                
        sampled_matches = np.array(matches[sampled_indices], dtype=np.float32)
        np.random.shuffle(sampled_matches)
        final_matches = sampled_matches[:num_samples]
        
        return final_matches


    def extract_exact_matches(
        self,
        drone_data, 
        anchor_data,
        # num_samples,
        threshold=0.05
    ):
        # Depth
        depth_drone_path = drone_data['depth_path']
        depth_anchor_path = anchor_data['depth_path']
        depth_drone = self.load_depth(depth_drone_path)
        depth_anchor = self.load_depth(depth_anchor_path)

        H_d, W_d = depth_drone.shape
        H_a, W_a = depth_anchor.shape

        depth_d = torch.from_numpy(depth_drone).unsqueeze(0).to(self.device)
        depth_a = torch.from_numpy(depth_anchor).unsqueeze(0).to(self.device)

        # Intrinsics
        K_d = torch.tensor(
            drone_data['intrinsics'], dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        K_a = torch.tensor(
            anchor_data['intrinsics'], dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        # Poses
        blender_to_cv = torch.tensor([
            [1,  0,  0, 0],
            [0, -1,  0, 0],
            [0,  0, -1, 0],
            [0,  0,  0, 1]
        ], dtype=torch.float32, device=self.device)

        T_d_cv = blender_to_cv @ torch.linalg.inv(
            torch.tensor(drone_data['poses'], dtype=torch.float32, device=self.device)
        )
        T_a_cv = blender_to_cv @ torch.linalg.inv(
            torch.tensor(anchor_data['poses'], dtype=torch.float32, device=self.device)
        )

        T_1to2 = (T_a_cv @ torch.linalg.inv(T_d_cv))[:3, :].unsqueeze(0)

        x1_norm, x2_norm, prob = self.get_gt_warp(
            depth1=depth_d, 
            depth2=depth_a, 
            T_1to2=T_1to2, 
            K1=K_d, 
            K2=K_a,
            relative_depth_error_threshold=threshold
        )
        
        valid_mask_t = prob.bool().squeeze(0)               # [H_d, W_d]
        x1_valid_norm = x1_norm.squeeze(0)[valid_mask_t]    # [N, 2]
        x2_valid_norm = x2_norm.squeeze(0)[valid_mask_t]    # [N, 2]
        
        # (Norm_Value + 1) * Size / 2 - 0.5
        matches_drone_x = ((x1_valid_norm[:, 0] + 1) * W_d / 2 - 0.5).cpu().numpy()
        matches_drone_y = ((x1_valid_norm[:, 1] + 1) * H_d / 2 - 0.5).cpu().numpy()
        
        matches_anchor_x = ((x2_valid_norm[:, 0] + 1) * W_a / 2 - 0.5).cpu().numpy()
        matches_anchor_y = ((x2_valid_norm[:, 1] + 1) * H_a / 2 - 0.5).cpu().numpy()
        
        matches = np.column_stack(
            (matches_drone_x, matches_drone_y, matches_anchor_x, matches_anchor_y)
        )
        print(f"Found {len(matches)} matches between drone and anchor images.")
        
        filtered_matches = self.filter_matches(matches)
        print(f"Filtered to {len(filtered_matches)} matches after RANSAC.")
        return filtered_matches


    def match(self, num_samples=10_000, k_nearest=10):
        total_drones = len(self.drone_data)
        print(f"Total drone images to process: {total_drones}")
        
        with h5py.File(self.output_path, 'w') as h5f:
            for d_id, d_info in self.drone_data.items():
                nearest_anchors = self.find_top_k_anchors(d_info, k=k_nearest)
                
                for a_id in nearest_anchors:
                    a_info = self.anchor_data[a_id]
                    pair_name = f"{d_id}_{a_id}"
                        
                    try:
                        matches = self.extract_exact_matches(
                            drone_data=d_info,
                            anchor_data=a_info,
                            # num_samples=num_samples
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

    matcher = DroneAnchorMatcher(
        metadata_path=config["metadata_path"],
        match_dir=config["match_dir"]
    )
    matcher.match(num_samples=150_000, k_nearest=1)


    drone_data = {
        "rgb_path": "benchmark/images/drone/drone_0001.jpg",
        "depth_path": "benchmark/depth/drone/drone_0001.exr",
        "gps": {
            "lat": 21.00401129865,
            "lon": 105.5457502,
            "alt_meters": 100.0
        },
        "pose_6dof": {
            "x": 0.0,
            "y": -150.0,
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
                -150.0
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    matches = matcher.extract_exact_matches(
        drone_data=drone_data,
        anchor_data=anchor_data,
    )

    
    img1_path = drone_data['rgb_path']
    img2_path = anchor_data['rgb_path']
    output_path = "outputs/drone_anchor_matches.png"
    visualize_matches(img1_path, img2_path, output_path, matches, num_samples=len(matches))


    # output_h5_path = "benchmark/match/drone_anchor.h5"
    # with h5py.File(output_h5_path, 'r') as h5f:
    #     matches = h5f['drone_0001_anchor_0001'][:]
    #     print(f"Loaded matches shape: {matches.shape}")

    # img1_path = "benchmark/images/drone/drone_0001.jpg"
    # img2_path = "benchmark/images/anchor/anchor_0001.jpg"
    # output_path = "outputs/drone_anchor_matches.png"
    # visualize_matches(img1_path, img2_path, output_path, matches, num_samples=len(matches))