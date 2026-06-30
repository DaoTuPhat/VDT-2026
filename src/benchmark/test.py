import cv2
import torch
import numpy as np
from PIL import Image
from romatch import roma_extre
from romatch.utils.utils import estimate_pose


def estimate_relative_pose(im1_path, im2_path, K1, K2, device='cuda', num_matches=5000):
    """
    Ước tính R, t giữa hai ảnh dựa trên RoMa
    K1, K2: Ma trận nội quan camera (3x3)
    """
    # 1. Khởi tạo model (Nên load model bên ngoài hàm nếu chạy nhiều cặp ảnh)
    model = roma_extre(
        device=device,
        coarse_res=560,
        upsample_res=(864, 1152),
    )

    # 2. Match
    dense_matches, dense_certainty = model.match(im1_path, im2_path, device=device)

    img1 = Image.open(im1_path)
    img2 = Image.open(im2_path)
    w1, h1 = img1.size
    w2, h2 = img2.size    

    for _ in range(5):
        sparse_matches,_ = model.sample(
            dense_matches, dense_certainty, 5_000
        )
        kpts1, kpts2 = model.to_pixel_coordinates(sparse_matches, h1, w1, h2, w2)
        kpts1, kpts2 = kpts1.cpu().numpy(), kpts2.cpu().numpy()
        shuffling = np.random.permutation(np.arange(len(kpts1)))
        kpts1 = kpts1[shuffling]
        kpts2 = kpts2[shuffling]
        try:
            threshold = 0.5 
            norm_threshold = threshold / (np.mean(np.abs(K1[:2, :2])) + np.mean(np.abs(K2[:2, :2])))
            R_est, t_est, mask = estimate_pose(
                kpts1,
                kpts2,
                K1,
                K2,
                norm_threshold,
                conf=0.99999,
            )
            print("Estimated Rotation:\n", R_est)
            print("Estimated Translation:\n", t_est)
        except Exception as e:
            print(repr(e))
            R_est, t_est = None, None






# def benchmark(self, model, model_name = None):
#     with torch.no_grad():
#         data_root = self.data_root
#         tot_e_t, tot_e_R, tot_e_pose = [], [], []
#         thresholds = [5, 10, 20]
#         for scene_ind in range(len(self.scenes)):
#             import os
#             scene_name = os.path.splitext(self.scene_names[scene_ind])[0]
#             scene = self.scenes[scene_ind]
#             pairs = scene["pair_infos"]
#             intrinsics = scene["intrinsics"]
#             poses = scene["poses"]
#             im_paths = scene["image_paths"]
#             pair_inds = range(len(pairs))
#             for pairind in (pbar := tqdm(pair_inds, desc = "Current AUC: ?")):
#                 idx1, idx2 = pairs[pairind][0]
#                 K1 = intrinsics[idx1].copy()
#                 T1 = poses[idx1].copy()
#                 R1, t1 = T1[:3, :3], T1[:3, 3]
#                 K2 = intrinsics[idx2].copy()
#                 T2 = poses[idx2].copy()
#                 R2, t2 = T2[:3, :3], T2[:3, 3]
#                 R, t = compute_relative_pose(R1, t1, R2, t2)
#                 T1_to_2 = np.concatenate((R,t[:,None]), axis=-1)
#                 im_A_path = f"{data_root}/{im_paths[idx1]}"
#                 im_B_path = f"{data_root}/{im_paths[idx2]}"
#                 dense_matches, dense_certainty = model.match(
#                     im_A_path, im_B_path, K1.copy(), K2.copy(), T1_to_2.copy()
#                 )
                
#                 im_A = Image.open(im_A_path)
#                 w1, h1 = im_A.size
#                 im_B = Image.open(im_B_path)
#                 w2, h2 = im_B.size
#                 if True: # Note: we keep this true as it was used in DKM/RoMa papers. There is very little difference compared to setting to False. 
#                     scale1 = 1200 / max(w1, h1)
#                     scale2 = 1200 / max(w2, h2)
#                     w1, h1 = scale1 * w1, scale1 * h1
#                     w2, h2 = scale2 * w2, scale2 * h2
#                     K1, K2 = K1.copy(), K2.copy()
#                     K1[:2] = K1[:2] * scale1
#                     K2[:2] = K2[:2] * scale2
#                 for _ in range(5):
#                     sparse_matches,_ = model.sample(
#                         dense_matches, dense_certainty, 5_000
#                     )
#                     kpts1, kpts2 = model.to_pixel_coordinates(sparse_matches, h1, w1, h2, w2)
#                     kpts1, kpts2 = kpts1.cpu().numpy(), kpts2.cpu().numpy()
#                     shuffling = np.random.permutation(np.arange(len(kpts1)))
#                     kpts1 = kpts1[shuffling]
#                     kpts2 = kpts2[shuffling]
#                     try:
#                         threshold = 0.5 
#                         norm_threshold = threshold / (np.mean(np.abs(K1[:2, :2])) + np.mean(np.abs(K2[:2, :2])))
#                         R_est, t_est, mask = estimate_pose(
#                             kpts1,
#                             kpts2,
#                             K1,
#                             K2,
#                             norm_threshold,
#                             conf=0.99999,
#                         )
#                         T1_to_2_est = np.concatenate((R_est, t_est), axis=-1)  #
#                         e_t, e_R = compute_pose_error(T1_to_2_est, R, t)
#                         e_pose = max(e_t, e_R)
#                     except Exception as e:
#                         print(repr(e))
#                         e_t, e_R = 90, 90
#                         e_pose = max(e_t, e_R)
#                     tot_e_t.append(e_t)
#                     tot_e_R.append(e_R)
#                     tot_e_pose.append(e_pose)
#                     pbar.set_description(f"Current AUC: {pose_auc(tot_e_pose, thresholds)}")

#         tot_e_pose = np.array(tot_e_pose)
#         auc = pose_auc(tot_e_pose, thresholds)
#         acc_5 = (tot_e_pose < 5).mean()
#         acc_10 = (tot_e_pose < 10).mean()
#         acc_15 = (tot_e_pose < 15).mean()
#         acc_20 = (tot_e_pose < 20).mean()
#         map_5 = acc_5
#         map_10 = np.mean([acc_5, acc_10])
#         map_20 = np.mean([acc_5, acc_10, acc_15, acc_20])
#         print(f"{model_name} auc: {auc}")
#         return {
#             "auc_5": auc[0],
#             "auc_10": auc[1],
#             "auc_20": auc[2],
#             "map_5": map_5,
#             "map_10": map_10,
#             "map_20": map_20,
#         }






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

estimate_relative_pose(
    drone_data["rgb_path"],
    anchor_data["rgb_path"],
    np.array(drone_data["intrinsics"]),
    np.array(anchor_data["intrinsics"]),
    device='cuda',
    num_matches=5000
)
