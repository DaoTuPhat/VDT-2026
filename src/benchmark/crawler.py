import os
import math
import json
import requests
from dotenv import load_dotenv


class MapboxCrawler:
    def __init__(
        self, 
        mapbox_token, 
        images_dir,
        metadata_path,
        res_x=1280,
        res_y=1024,
        calibration_offset=0.7
    ):
        self.mapbox_token = mapbox_token
        self.images_dir = images_dir
        self.metadata_path = metadata_path

        self.satellite_images_dir = os.path.join(images_dir, "satellite")
        os.makedirs(self.satellite_images_dir, exist_ok=True)
        
        self.res_x = res_x
        self.res_y = res_y
        self.calibration_offset = calibration_offset


    def height_to_mapbox_zoom(self, height_meters):
        if height_meters <= 0:
            return 19.0
        
        zoom = 18 - math.log2(height_meters / 150.0) + self.calibration_offset
        return max(0.0, min(22.0, round(zoom, 2)))


    def download_static_image(self, lat, lon, zoom, width, height, save_path):
        url = f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/{lon},{lat},{zoom},0,0/{width}x{height}?access_token={self.mapbox_token}"
        
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                return True
            else:
                print(f"Error {response.status_code}: {response.text}")
                return False
            
        except Exception as e:
            print(f"Exception occurred: {e}")
            return False


    def run_crawler(self):
        if not os.path.exists(self.metadata_path):
            print(f"Not found: {self.metadata_path}")
            return

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            try:
                metadata_json = json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Failed to decode JSON from {self.metadata_path}")

        if "satellite" not in metadata_json:
            metadata_json["satellite"] = {}

        anchors = metadata_json.get("anchor", {})
        total_images = len(anchors)
        if total_images == 0:
            print("Not found any anchor data in the metadata JSON.")
            return
        print(f"Total images to process: {total_images}")

        success_count = 0

        for idx, (anchor_id, anchor_data) in enumerate(anchors.items()):
            gps = anchor_data.get("gps", {})
            lat = gps.get("lat")
            lon = gps.get("lon")
            alt_meters = gps.get("alt_meters")
            zoom_level = self.height_to_mapbox_zoom(alt_meters)

            if lat is None or lon is None or alt_meters is None:
                print(f"Skipping {anchor_id} due to missing GPS data.")
                success_count += 1
                continue
            
            print(f"[{idx+1}/{total_images}] Downloading image for position (Lat: {lat:.6f}, Lon: {lon:.6f}, Alt: {alt_meters:.2f}m) with zoom level {zoom_level:.2f}.")
            
            id = anchor_id.split('_')[-1]
            item_id = f"satellite_{id}"
            rgb_name = f"{item_id}.jpg"
            rgb_path = os.path.join(self.satellite_images_dir, rgb_name)

            if item_id in metadata_json["satellite"]:
                print(f"Image already exists for {item_id}, skipping download.")
                success_count += 1
                continue

            is_success = self.download_static_image(
                lat=lat, 
                lon=lon, 
                zoom=zoom_level, 
                width=self.res_x, 
                height=self.res_y, 
                save_path=rgb_path
            )

            if is_success:
                print(f"Download successful: {rgb_name}")
                success_count += 1
                
                metadata_json["satellite"][item_id] = {
                    "rgb_path": rgb_path,
                    "resolution": {
                        "width": self.res_x,
                        "height": self.res_y
                    },
                    "gps": {
                        "lat": lat,
                        "lon": lon,
                        "alt_meters": alt_meters,
                        "zoom_level": zoom_level
                    },
                    "intrinsics": anchor_data.get("intrinsics", {}),
                }

        print(f"Updating JSON file...")
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_json, f, indent=4)
            
        print(f"Successfully downloaded {success_count}/{total_images} images.")


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    load_dotenv()
    mapbox_token = os.getenv("MAPBOX_TOKEN")

    if "paths" in cfg:
        images_dir = cfg["paths"].get("images_dir")
        metadata_path = cfg["paths"].get("metadata_path")

    if "resolution" in cfg:
        res_cfg = cfg["resolution"]
        res_x = res_cfg.get("x")
        res_y = res_cfg.get("y")

    if "satellite" in cfg:
        satellite_cfg = cfg["satellite"]
        calibration_offset = satellite_cfg.get("calibration_offset")

    return {
        "mapbox_token": mapbox_token,
        "images_dir": images_dir,
        "metadata_path": metadata_path,
        "res_x": res_x,
        "res_y": res_y,
        "calibration_offset": calibration_offset
    }


if __name__ == "__main__":
    config_path = "config/config.json"
    config = load_config(config_path)

    crawler = MapboxCrawler(
        mapbox_token=config["mapbox_token"],
        images_dir=config["images_dir"],
        metadata_path=config["metadata_path"],
        res_x=config["res_x"],
        res_y=config["res_y"],
        calibration_offset=config["calibration_offset"]
    )
    # crawler.run_crawler()