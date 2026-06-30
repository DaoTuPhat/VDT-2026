import os
import numpy as np
import cv2
from PIL import Image


def visualize_matches(img1_path, img2_path, output_path, matches, num_samples=500):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not os.path.exists(img1_path):
        print(f"Not found: {img1_path}")
        return
    if not os.path.exists(img2_path):
        print(f"Not found: {img2_path}")
        return

    img1 = Image.open(img1_path).convert("RGB")
    img2 = Image.open(img2_path).convert("RGB")
    
    W1, H1 = img1.size
    W2, H2 = img2.size
    
    img1_np = np.array(img1)
    img2_np = np.array(img2)
    vis_img = np.concatenate((img1_np, img2_np), axis=1)
    
    if len(matches) > num_samples:
        indices = np.random.choice(len(matches), num_samples, replace=False)
        sampled_matches = matches[indices]
    else:
        sampled_matches = matches
        
    for match in sampled_matches:
        u1, v1 = int(match[0]), int(match[1])
        u2, v2 = int(match[2]), int(match[3])

        pt1 = (u1, v1)
        pt2 = (u2 + W1, v2)
        
        color = (0, 255, 0)
        cv2.circle(vis_img, pt1, 3, color, -1)
        cv2.circle(vis_img, pt2, 3, color, -1)
        # cv2.line(vis_img, pt1, pt2, color, 1)

    Image.fromarray(vis_img).save(output_path)
    print(f"Save image with matches to: {output_path}")

