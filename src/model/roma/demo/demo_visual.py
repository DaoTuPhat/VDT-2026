import os
import torch
import numpy as np
import cv2
from PIL import Image
from romatch import roma_extre

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


# 1. Cấu hình thiết bị (Device)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.backends.mps.is_available():
    device = torch.device("mps")


# 2. Khởi tạo mô hình MỘT LẦN duy nhất
print("Đang tải mô hình roma_extre...")
roma_model = roma_extre(
    device=device,
    coarse_res=560,
    upsample_res=(864, 1152),
)
H, W = roma_model.get_output_resolution()
print("Tải mô hình thành công!")


# 3. Định nghĩa hàm xử lý và vẽ cặp ảnh
def show_image_pair(im1_path, im2_path, save_path, model, num_matches=500):
    if not os.path.exists(im1_path) or not os.path.exists(im2_path):
        print(f"Bỏ qua: Không tìm thấy ảnh tại {im1_path} hoặc {im2_path}")
        return

    # Tải và thay đổi kích thước ảnh
    im1 = Image.open(im1_path).resize((W, H)).convert("RGB")
    im2 = Image.open(im2_path).resize((W, H)).convert("RGB")

    # Match để tìm điểm khớp
    warp, certainty = model.match(im1_path, im2_path, device=device)
    
    # Trích xuất tọa độ điểm (dạng chuẩn hóa [-1, 1])
    matches, _ = model.sample(warp, certainty, num=num_matches)
    matches = matches.cpu().numpy().reshape(-1, 4)

    # Ghép 2 ảnh theo chiều ngang
    im1_np = np.array(im1)
    im2_np = np.array(im2)
    vis_img = np.concatenate((im1_np, im2_np), axis=1)

    # Vẽ đường nối màu xanh
    color = (0, 255, 0)
    for i in range(matches.shape[0]):
        x1, y1, x2, y2 = matches[i]

        # Giải chuẩn hóa tọa độ từ [-1, 1] sang pixel thực tế
        x1_px = int((x1 + 1.0) * 0.5 * W)
        y1_px = int((y1 + 1.0) * 0.5 * H)
        x2_px = int((x2 + 1.0) * 0.5 * W)
        y2_px = int((y2 + 1.0) * 0.5 * H)

        pt1 = (x1_px, y1_px)
        pt2 = (x2_px + W, y2_px) # Tịnh tiến điểm ảnh 2 sang phải một khoảng W

        # Vẽ chấm tròn và đường nối
        cv2.circle(vis_img, pt1, 3, color, -1)
        cv2.circle(vis_img, pt2, 3, color, -1)
        cv2.line(vis_img, pt1, pt2, color, 1)

    # Lưu kết quả
    Image.fromarray(vis_img).save(save_path)
    print(f"Đã lưu kết quả tại: {save_path}")


if __name__ == "__main__":
    # # 4. Định nghĩa các đường dẫn thư mục
    # drone_dir = "/home/tts26/phatdt/Dataset-Image-Matching/outputs/raw/drone/"
    # satellite_dir = "/home/tts26/phatdt/Dataset-Image-Matching/outputs/raw/satellite/"
    # mapbox_dir = "/home/tts26/phatdt/Dataset-Image-Matching/outputs/raw/mapbox/"
    # visual_dir = "/home/tts26/phatdt/Dataset-Image-Matching/outputs/matches/"

    # # Đảm bảo thư mục đầu ra tồn tại trước khi lưu ảnh
    # os.makedirs(visual_dir, exist_ok=True)

    # # 5. Vòng lặp xử lý hàng loạt
    # for i in range(5):
    #     # Tạo tên file (đảm bảo đúng định dạng số, vd: 0000, 0001, v.v.)
    #     drone_name = f"drone_000{i}.jpg"
    #     satellite_name = f"satellite_000{i}.jpg"
    #     mapbox_name = f"mapbox_000{i}.jpg"

    #     # Cấu trúc đường dẫn đầy đủ
    #     drone_path = os.path.join(drone_dir, drone_name)
    #     satellite_path = os.path.join(satellite_dir, satellite_name)
    #     mapbox_path = os.path.join(mapbox_dir, mapbox_name)

    #     output_path_drone_satellite = os.path.join(visual_dir, f"drone_satellite_000{i}.jpg")
    #     output_path_satellite_mapbox = os.path.join(visual_dir, f"satellite_mapbox_000{i}.jpg")
    #     output_path_drone_mapbox = os.path.join(visual_dir, f"drone_mapbox_000{i}.jpg")

    #     print(f"\n--- Đang xử lý cặp ảnh thứ {i} ---")
    #     # Gọi hàm xử lý cho từng cặp
    #     show_image_pair(drone_path, satellite_path, output_path_drone_satellite, roma_model)
    #     show_image_pair(satellite_path, mapbox_path, output_path_satellite_mapbox, roma_model)
    #     show_image_pair(drone_path, mapbox_path, output_path_drone_mapbox, roma_model)
        
    # print("\nHoàn tất xử lý toàn bộ hình ảnh!")

    anchor_path = "/home/tts26/phatdt/Dataset-Image-Matching/benchmark/images/anchor/anchor_0000.jpg"
    satellite_path = "/home/tts26/phatdt/Dataset-Image-Matching/benchmark/images/satellite/satellite_0000.jpg"
    output_path = "/home/tts26/phatdt/Dataset-Image-Matching/outputs/anchor_satellite_0000.jpg"
    show_image_pair(anchor_path, satellite_path, output_path, roma_model)

