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
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.match_dir = os.path.join(output_dir, "matches")
        os.makedirs(self.match_dir, exist_ok=True)
        self.metadata_path = os.path.join(output_dir, "metadata.json")
        self.output_path = os.path.join(self.match_dir, "anchor_drone.h5")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.blender_to_cv = np.array([
            [1,  0,  0, 0],
            [0, -1,  0, 0],
            [0,  0, -1, 0],
            [0,  0,  0, 1]
        ], dtype=np.float32)

        self.anchor_data, self.drone_data = self.load_data()
        self.cached_grid = self.load_cache()


    def load_data(self):
        if not os.path.exists(self.metadata_path):
            print(f"Not found: {self.metadata_path}")
            return

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            try:
                metadata_json = json.load(f)
                anchor_data = metadata_json.get('anchor', {})
                drone_data = metadata_json.get('drone', {})
                if not anchor_data or not drone_data:
                    print(f"Warning: Anchor or Drone data is empty in {self.metadata_path}")
                    return
                return anchor_data, drone_data
            except json.JSONDecodeError:
                print(f"Warning: Failed to decode JSON from {self.metadata_path}")
                return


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
        

    def load_cache(self):
        for a_info in self.anchor_data.values():
            a_info["depth"] = self.load_depth(a_info["depth_path"])
            a_info["K"] = np.asarray(a_info["intrinsics"], dtype=np.float32)
            a_info["T"] = (
                self.blender_to_cv
                @ np.linalg.inv(np.asarray(a_info["poses"], dtype=np.float32))
            )

        for d_info in self.drone_data.values():
            d_info["depth"] = self.load_depth(d_info["depth_path"])
            d_info["K"] = np.asarray(d_info["intrinsics"], dtype=np.float32)
            d_info["T"] = (
                self.blender_to_cv
                @ np.linalg.inv(np.asarray(d_info["poses"], dtype=np.float32))
            )

        H = next(iter(self.anchor_data.values()))["resolution"]["height"]
        W = next(iter(self.anchor_data.values()))["resolution"]["width"]
        y, x = torch.meshgrid(
            torch.linspace(-1 + 1 / H, 1 - 1 / H, H, device=self.device),
            torch.linspace(-1 + 1 / W, 1 - 1 / W, W, device=self.device),
            indexing='ij'
        )
        cached_grid = torch.stack((x, y), dim=-1).reshape(1, H * W, 2)

        return cached_grid
    

    def find_by_point_index(self, anchor_info):
        target_point_index = anchor_info.get("point_index")
        if target_point_index is None:
            raise ValueError("Anchor info must contain 'point_index'.")

        drone_ids = []
        drone_infos = []
        for d_id, d_info in self.drone_data.items():
            drone_point_index = d_info.get("point_index")
            if drone_point_index is None:
                continue

            if drone_point_index == target_point_index:
                drone_ids.append(d_id)
                drone_infos.append(d_info)

        return drone_ids, drone_infos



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


    def extract_batch_matches(self, anchor_info, drone_infos):
        B = len(drone_infos)
        H = anchor_info['resolution']['height']
        W = anchor_info['resolution']['width']

        # CPU
        depth_a = np.repeat(anchor_info['depth'][None], B, axis=0)
        depth_d = np.stack([d_info['depth'] for d_info in drone_infos], axis=0)

        K_a = np.repeat(anchor_info['K'][None, :, :], B, axis=0)
        K_d = np.stack([d_info['K'] for d_info in drone_infos], axis=0)

        T_a = np.repeat(anchor_info['T'][None, :, :], B, axis=0)
        T_d = np.stack([d_info['T'] for d_info in drone_infos], axis=0)

        # GPU
        depth_a = torch.from_numpy(depth_a).to(self.device)
        depth_d = torch.from_numpy(depth_d).to(self.device)

        K_a = torch.from_numpy(K_a).to(self.device)
        K_d = torch.from_numpy(K_d).to(self.device)

        T_a = torch.from_numpy(T_a).to(self.device)
        T_d = torch.from_numpy(T_d).to(self.device)

        T_1to2 = T_d @ torch.linalg.inv(T_a)
        T_1to2 = T_1to2[:, :3, :]

        x1_n = self.cached_grid.expand(B, -1, -1)
        mask, x2_n = self.warp_kpts(
            kpts0=x1_n,
            depth0=depth_a,
            depth1=depth_d,
            T_0to1=T_1to2,
            K0=K_a,
            K1=K_d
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

            results.append(matches)
        return results


    def match(self, k_nearest):
        total_anchors = len(self.anchor_data)
        print(f"Total images to process: {total_anchors}")
        
        with h5py.File(self.output_path, 'w') as h5f:
            for a_id, a_info in tqdm(
                self.anchor_data.items(), 
                total=total_anchors,
                desc="Anchor - Drone"
            ):
                drone_ids, drone_infos = self.find_by_point_index(a_info)

                batch_matches = self.extract_batch_matches(
                    anchor_info=a_info,
                    drone_infos=drone_infos
                )
                
                for d_id, matches in zip(drone_ids, batch_matches):
                    pair_name = f"{a_id}_{d_id}"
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

    matcher = DroneAnchorMatcher(
        output_dir=config["output_dir"]
    )
    matcher.match(k_nearest=16)

