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

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.blender_to_cv = np.array([
            [1,  0,  0, 0],
            [0, -1,  0, 0],
            [0,  0, -1, 0],
            [0,  0,  0, 1]
        ], dtype=np.float32)

        self.drone_data = {}
        self.anchor_data = {}
        self.anchor_ids = []
        self.anchor_coords = []
        self.cached_grid = None
        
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

        for a_id, a_info in self.anchor_data.items():
            x = a_info['pose_6dof']['x']
            y = a_info['pose_6dof']['y']
            self.anchor_coords.append([x, y])

        self.anchor_ids = list(self.anchor_data.keys())
        self.anchor_coords = np.asarray(self.anchor_coords, dtype=np.float32)

        for d_info in self.drone_data.values():
            d_info["K"] = np.asarray(d_info["intrinsics"], dtype=np.float32)
            d_info["T_cv"] = (
                self.blender_to_cv
                @ np.linalg.inv(np.asarray(d_info["poses"], dtype=np.float32))
            )

        for a_info in self.anchor_data.values():
            a_info["K"] = np.asarray(a_info["intrinsics"], dtype=np.float32)
            a_info["T_cv"] = (
                self.blender_to_cv
                @ np.linalg.inv(np.asarray(a_info["poses"], dtype=np.float32))
            )


    def find_top_k_anchors(self, drone_info, k=5):
        d_x = drone_info['pose_6dof']['x']
        d_y = drone_info['pose_6dof']['y']

        d_coord = np.array([[d_x, d_y]], dtype=np.float32)
        dists = np.linalg.norm(d_coord - self.anchor_coords, axis=1)

        actual_k = min(k, len(self.anchor_coords))
        indices = np.argpartition(dists, actual_k - 1)[:actual_k]
        indices = indices[np.argsort(dists[indices])]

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


    def sample_matches(self, matches, num_per_cell, img_shape=(1024, 1280), grid_size=32):
        num_samples = num_per_cell * grid_size * grid_size
        if len(matches) <= num_samples:
            return matches

        H, W = img_shape
        cell_h = H / grid_size
        cell_w = W / grid_size

        grid_x = np.minimum(
            (matches[:, 0] / cell_w).astype(np.int32),
            grid_size - 1
        )
        grid_y = np.minimum(
            (matches[:, 1] / cell_h).astype(np.int32),
            grid_size - 1
        )
        grid_ids = grid_y * grid_size + grid_x

        order = np.argsort(grid_ids)
        sorted_grid_ids = grid_ids[order]

        _, start_idx, counts = np.unique(
            sorted_grid_ids,
            return_index=True,
            return_counts=True
        )

        sampled_indices = []

        for start, count in zip(start_idx, counts):
            idx = order[start:start + count]

            if count > num_per_cell:
                perm = np.random.permutation(count)
                idx = idx[perm[:num_per_cell]]

            sampled_indices.append(idx)

        sampled_indices = np.concatenate(sampled_indices)

        return matches[sampled_indices]


    def extract_batch_matches(self, drone_info, anchor_infos):
        B = len(anchor_infos)
        H = drone_info['resolution']['height']
        W = drone_info['resolution']['width']

        depth_d = self.load_depth(drone_info['depth_path'])
        depth_a = [
            self.load_depth(a_info['depth_path']) 
            for a_info in anchor_infos
        ]

        # CPU
        depth_d = np.repeat(depth_d[None], B, axis=0)
        depth_a = np.stack(depth_a, axis=0)

        K_d = np.repeat(drone_info['K'][None, :, :], B, axis=0)
        K_a = np.stack([a_info['K'] for a_info in anchor_infos], axis=0)

        T_d = np.repeat(drone_info['T_cv'][None, :, :], B, axis=0)
        T_a = np.stack([a_info['T_cv'] for a_info in anchor_infos], axis=0)

        # GPU
        depth_d = torch.from_numpy(depth_d).to(self.device)
        depth_a = torch.from_numpy(depth_a).to(self.device)

        K_d = torch.from_numpy(K_d).to(self.device)
        K_a = torch.from_numpy(K_a).to(self.device)

        T_d = torch.from_numpy(T_d).to(self.device)
        T_a = torch.from_numpy(T_a).to(self.device)

        T_1to2 = T_a @ torch.linalg.inv(T_d)
        T_1to2 = T_1to2[:, :3, :]

        if self.cached_grid is None:
            y, x = torch.meshgrid(
                torch.linspace(-1 + 1 / H, 1 - 1 / H, H, device=self.device),
                torch.linspace(-1 + 1 / W, 1 - 1 / W, W, device=self.device),
                indexing='ij'
            )
            self.cached_grid = torch.stack((x, y), dim=-1).reshape(1, H * W, 2)

        x1_n = self.cached_grid.expand(B, -1, -1)
        mask, x2_n = self.warp_kpts(
            kpts0=x1_n,
            depth0=depth_d,
            depth1=depth_a,
            T_0to1=T_1to2,
            K0=K_d,
            K1=K_a
        )

        x1_norm = x1_n.reshape(B, H, W, 2)
        x2_norm = x2_n.reshape(B, H, W, 2)
        prob = mask.float().reshape(B, H, W)

        results = []
        for b in range(B):
            valid_mask = prob[b].bool()

            x1 = x1_norm[b][valid_mask].cpu().numpy()
            x2 = x2_norm[b][valid_mask].cpu().numpy()

            matches = np.column_stack((
                (x1[:, 0] + 1) * W / 2 - 0.5,
                (x1[:, 1] + 1) * H / 2 - 0.5,
                (x2[:, 0] + 1) * W / 2 - 0.5,
                (x2[:, 1] + 1) * H / 2 - 0.5,
            )).astype(np.float32)

            matches = self.sample_matches(
                matches, 
                num_per_cell=100, 
                img_shape=(H, W), 
                grid_size=32
            )
            results.append(matches)
        return results


    def match(self, k_nearest=5):
        total_drones = len(self.drone_data)
        print(f"Total drone images to process: {total_drones}")
        
        with h5py.File(self.output_path, 'w') as h5f:
            for d_id, d_info in tqdm(
                self.drone_data.items(),
                total=total_drones,
                desc="Drone - Anchor"
            ):
                anchor_ids = self.find_top_k_anchors(d_info, k=k_nearest)
                anchor_infos = [self.anchor_data[a_id] for a_id in anchor_ids]

                batch_matches = self.extract_batch_matches(
                    drone_info=d_info,
                    anchor_infos=anchor_infos
                )
                
                for a_id, matches in zip(anchor_ids, batch_matches):
                    if len(matches) == 0:
                        continue

                    pair_name = f"{d_id}_{a_id}"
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

    matcher = DroneAnchorMatcher(
        metadata_path=config["metadata_path"],
        match_dir=config["match_dir"]
    )
    matcher.match(k_nearest=5)

