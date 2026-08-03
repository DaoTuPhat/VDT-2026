import torch
from PIL import Image

from src.model.modules.base import Matching
from src.model.Extre.romatch import roma_extre as RoMa_Extre


class Extre(Matching):
    def __init__(self):
        super().__init__()
        ckpt_path = "/home/tts26/.cache/torch/hub/checkpoints/roma_extre.pth"
        self.model = RoMa_Extre(
            self.device, 
            weights=torch.load(ckpt_path), 
            coarse_res=[672,672],
            upsample_res=[1024,1280],
        )
        self.model.symmetric = False
        
        self.name = f"RoMa_Extre"
        print(f"Initialize {self.name}")

    def sample(self, dense_matches, dense_certainty, block_size=4):
        H, W, _ = dense_matches.shape

        if H % block_size != 0 or W % block_size != 0:
            raise ValueError(
                f"Image dimensions must be divisible by block size. Got H={H}, W={W}, block_size={block_size}"
            )

        H_new, W_new = H // block_size, W // block_size
        cert_blocks = dense_certainty.view(H_new, block_size, W_new, block_size)
        cert_blocks = cert_blocks.permute(0, 2, 1, 3).reshape(H_new, W_new, block_size * block_size)
        max_vals, max_indices = torch.max(cert_blocks, dim=-1) # [H_new, W_new]

        match_blocks = dense_matches.view(H_new, block_size, W_new, block_size, 4)
        match_blocks = match_blocks.permute(0, 2, 1, 3, 4).reshape(H_new, W_new, block_size * block_size, 4)

        batch_indices = torch.arange(H_new, device=dense_matches.device)[:, None].expand(H_new, W_new)
        col_indices = torch.arange(W_new, device=dense_matches.device)[None, :].expand(H_new, W_new)
        
        best_matches = match_blocks[batch_indices, col_indices, max_indices] # [H_new, W_new, 4]
        best_confs = max_vals # [H_new, W_new]

        matches_flat = best_matches.reshape(-1, 4)
        mconf_flat = best_confs.reshape(-1)

        return matches_flat, mconf_flat

    def match_pairs(self, im1_path, im2_path):
        W1, H1 = Image.open(im1_path).size
        W2, H2 = Image.open(im2_path).size

        matches, certainty = self.model.match(
            im1_path,
            im2_path,
            device=self.device
        )
        
        matches, certainty = self.sample(matches, certainty, block_size=2)
        kpts1, kpts2 = self.model.to_pixel_coordinates(matches, H1, W1, H2, W2)

        kpts1[:, 0] = torch.clamp(kpts1[:, 0], 0, W1 - 1)
        kpts1[:, 1] = torch.clamp(kpts1[:, 1], 0, H1 - 1)
        kpts2[:, 0] = torch.clamp(kpts2[:, 0], 0, W2 - 1)
        kpts2[:, 1] = torch.clamp(kpts2[:, 1], 0, H2 - 1)
        matches = torch.cat((kpts1, kpts2), dim=1)

        # matches = matches.cpu().numpy()

        return matches, None, None, None
