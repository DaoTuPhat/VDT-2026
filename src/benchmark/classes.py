import os
import json
import random
import numpy as np
import itertools


class Benchmark:
    def __init__(
        self, 
        output_dir,
        overlap_thresholds,
        pitch_thresholds,
        scale_thresholds,
        num_pair_per_class
    ):
        self.output_dir = output_dir
        self.class_dir = os.path.join(output_dir, "classes")
        self.pairs_info_path = os.path.join(output_dir, "pairs_info.json")
        os.makedirs(self.class_dir, exist_ok=True)

        self.overlap_thresholds = overlap_thresholds
        self.pitch_thresholds = pitch_thresholds
        self.scale_thresholds = scale_thresholds
        self.num_pair_per_class = num_pair_per_class


    def load_data(self):
        if not os.path.exists(self.pairs_info_path):
            print(f"Not found: {self.pairs_info_path}")
            return

        with open(self.pairs_info_path, 'r', encoding='utf-8') as f:
            try:
                pairs_info = json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Failed to decode JSON from {self.pairs_info_path}")
                return

        return pairs_info


    def print_stats(self, name, arr, unit=""):
        print(f"--- {name} ---")
        print(f"Min   : {np.min(arr):.2f}{unit}")
        print(f"Max   : {np.max(arr):.2f}{unit}")
        print(f"Mean  : {np.mean(arr):.2f}{unit}")

        print(f"5%   : {np.percentile(arr, 5):.2f}{unit}")
        print(f"95%   : {np.percentile(arr, 95):.2f}{unit}")
        lower_bound = np.percentile(arr, 5)
        upper_bound = np.percentile(arr, 95)
        filtered = arr[(arr >= lower_bound) & (arr <= upper_bound)]

        print(f"50%   : {np.percentile(filtered, 50):.2f}{unit}")


    def analyze(self):
        pairs_info = self.load_data()
        if pairs_info is None:
            return
        
        overlaps = []
        pitches = []
        scales = []

        for pair_key, info in pairs_info.items():
            metrics = info.get("metrics", {})
            overlaps.append(metrics.get("overlap_ratio"))
            pitches.append(metrics.get("pitch_diff"))
            scales.append(metrics.get("scale_variation"))

        overlaps = np.array(overlaps)
        pitches = np.array(pitches)
        scales = np.array(scales)

        print(f"Total pairs analyzed: {len(overlaps)}")
        self.print_stats("OVERLAP RATIO", overlaps, "%")
        self.print_stats("PITCH DIFFERENCE", pitches, "°")
        self.print_stats("SCALE VARIATION", scales, "x")


    def split_classes(self):
        pairs_info = self.load_data()
        if pairs_info is None:
            return
        
        class_combinations = list(itertools.product(
            self.overlap_thresholds, 
            self.pitch_thresholds, 
            self.scale_thresholds
        ))

        print(f"Total class combinations: {len(class_combinations)}")

        for idx, (o_range, p_range, s_range) in enumerate(class_combinations):
            class_data = {
                "overlap_ratio": o_range,
                "pitch_difference": p_range,
                "scale_variation": s_range,
                "pairs": {}
            }
            
            matching_pairs = []
            
            for pair_key, info in pairs_info.items():
                metrics = info.get("metrics", {})
                overlap = metrics.get("overlap_ratio", 0.0)
                pitch = metrics.get("pitch_diff", 0.0)
                scale = metrics.get("scale_variation", 1.0)
                
                if (o_range[0] <= overlap <= o_range[1] and
                    p_range[0] <= pitch <= p_range[1] and
                    s_range[0] <= scale <= s_range[1]):
                    
                    matching_pairs.append((pair_key, info))
            
            total_matched = len(matching_pairs)
            print(f"Overlap: {o_range}, Pitch: {p_range}, Scale: {s_range} -> Pairs matched: {total_matched}")
            
        #     if total_matched > self.num_pair_per_class:
        #         sampled_pairs = random.sample(matching_pairs, self.num_pair_per_class)
        #     else:
        #         sampled_pairs = matching_pairs

        #     for pair_key, info in sampled_pairs:
        #         class_data["pairs"][pair_key] = info
            
        #     filename = f"class_{idx}.json"
        #     filepath = os.path.join(self.class_dir, filename)

        #     with open(filepath, 'w', encoding='utf-8') as f:
        #         json.dump(class_data, f, indent=4, ensure_ascii=False)
        #     print(f"Class {idx}, Overlap: {o_range}, Pitch: {p_range}, Scale: {s_range} -> Pairs collected: {len(sampled_pairs)}")

        # print("Class splitting completed.")


    def select_thresholds(self):
        pairs_info = self.load_data()
        if pairs_info is None:
            return

        results = []

        # Chuyển đổi dữ liệu sang dạng mảng NumPy trước để lọc cực nhanh, tránh lặp qua dict nhiều lần
        pair_keys = list(pairs_info.keys())
        metrics_list = []
        for pk in pair_keys:
            m = pairs_info[pk].get("metrics", {})
            metrics_list.append([
                m.get("overlap_ratio", 0.0),
                m.get("pitch_diff", 0.0),
                m.get("scale_variation", 1.0)
            ])
        metrics_array = np.array(metrics_list) # Shape: (N, 3) -> [overlap, pitch, scale]

        # Quét tìm các giá trị overlap và scale phù hợp
        for overlap in range(59, 70, 1):
            for scale in np.arange(3.0, 4.0, 0.1):
                overlap_thresholds = [[float(overlap), 76.0], [52.0, float(overlap)]]
                pitch_thresholds = [[0.0, 15.0], [15.0, 30.0]]
                scale_thresholds = [[2.0, float(scale)], [float(scale), 5.14]]

                class_combinations = list(itertools.product(
                    overlap_thresholds, 
                    pitch_thresholds, 
                    scale_thresholds
                ))

                dict_results = {}
                valid_combination = True

                # Kiểm tra số lượng mẫu cho từng class bằng vector hóa NumPy (nhanh hơn rất nhiều)
                for o_range, p_range, s_range in class_combinations:
                    mask = (
                        (metrics_array[:, 0] >= o_range[0]) & (metrics_array[:, 0] <= o_range[1]) &
                        (metrics_array[:, 1] >= p_range[0]) & (metrics_array[:, 1] <= p_range[1]) &
                        (metrics_array[:, 2] >= s_range[0]) & (metrics_array[:, 2] <= s_range[1])
                    )
                    count = np.sum(mask)
                    
                    # Dùng tuple làm key cho dict_results
                    dict_results[(tuple(o_range), tuple(p_range), tuple(s_range))] = int(count)

                    # Nếu có bất kỳ class nào dưới 100 mẫu thì dừng sớm để tiết kiệm thời gian
                    if count < 100:
                        valid_combination = False
                        break

                # Nếu tất cả các class đều có >= 100 mẫu thì lưu lại
                if valid_combination:
                    results.append({
                        "overlap_thresholds": overlap_thresholds,
                        "pitch_thresholds": pitch_thresholds,
                        "scale_thresholds": scale_thresholds,
                        "class_counts": {str(k): v for k, v in dict_results.items()}
                    })

        if results:
            os.makedirs("config", exist_ok=True)
            with open("config/selected_thresholds.json", 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=4, ensure_ascii=False)
            print(f"Đã lưu thành công {len(results)} cấu hình threshold hợp lệ.")
        else:
            print("Không tìm thấy cấu hình nào thỏa mãn điều kiện (tất cả các class phải >= 100 mẫu). Hãy nới lỏng điều kiện!")
                


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if "output" in cfg:
        output_cfg = cfg["output"]
        output_dir = output_cfg.get("output_dir")

    if "class_splitting" in cfg:
        overlap_thresholds = cfg["class_splitting"].get("overlap_thresholds", [])
        pitch_thresholds = cfg["class_splitting"].get("pitch_thresholds", [])
        scale_thresholds = cfg["class_splitting"].get("scale_thresholds", [])
        num_pair_per_class = cfg["class_splitting"].get("num_pair_per_class", 100)

    return {
        "output_dir": output_dir,
        "overlap_thresholds": overlap_thresholds,
        "pitch_thresholds": pitch_thresholds,
        "scale_thresholds": scale_thresholds,
        "num_pair_per_class": num_pair_per_class
    }


if __name__ == "__main__":
    config_path = "config/config.json"
    config = load_config(config_path)

    benchmark = Benchmark(
        output_dir=config["output_dir"],
        overlap_thresholds=config["overlap_thresholds"],
        pitch_thresholds=config["pitch_thresholds"],
        scale_thresholds=config["scale_thresholds"],
        num_pair_per_class=config["num_pair_per_class"]
    )
    benchmark.analyze()
    # benchmark.split_classes()
    # benchmark.select_thresholds()