import os
import math
import json
import requests
from utils import ConfigManager


class MapboxCrawler:
    def __init__(
        self, 
        token, 
        output_dir, 
        json_file_name,
        calibration_offset=0.7,
        res_x=1280,
        res_y=1024
    ):
        self.token = token
        self.output_dir = output_dir
        self.json_file_name = json_file_name

        self.crawl_dir = os.path.join(output_dir, "mapbox")
        self.json_path = os.path.join(output_dir, json_file_name)
        os.makedirs(self.crawl_dir, exist_ok=True)

        self.calibration_offset = calibration_offset
        self.res_x = res_x
        self.res_y = res_y


    def height_to_mapbox_zoom(self, height_meters):
        if height_meters <= 0:
            return 19.0
        
        zoom = 18 - math.log2(height_meters / 150.0) + self.calibration_offset
        return max(0.0, min(22.0, round(zoom, 2)))


    def download_static_image(self, lat, lon, zoom, width, height, save_path):
        url = f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/{lon},{lat},{zoom},0,0/{width}x{height}?access_token={self.token}"
        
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
        if not os.path.exists(self.json_path):
            print(f"Not found: {self.json_path}")
            return

        with open(self.json_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        total_images = len(dataset)
        print(f"Total images to process: {total_images}")

        success_count = 0
    
        for idx, pair in enumerate(dataset):
            image_id = pair.get("image_id")
            gps = pair.get("gps", {})
            lat = gps.get("latitude")
            lon = gps.get("longitude")

            if lat is None or lon is None:
                print(f"Skipping image_id {image_id} due to missing GPS data.")
                continue
            
            satellite_info = pair.get("satellite", {})
            satellite_height = satellite_info.get("z")
            target_zoom = self.height_to_mapbox_zoom(satellite_height)

            print(f"[{idx+1}/{total_images}] Downloading image for position (Lat: {lat:.6f}, Lon: {lon:.6f})")
            
            mapbox_filename = f"mapbox_{image_id:04d}.jpg"
            save_path = os.path.join(self.crawl_dir, mapbox_filename)

            is_success = self.download_static_image(
                lat=lat, 
                lon=lon, 
                zoom=target_zoom, 
                width=self.res_x, 
                height=self.res_y, 
                save_path=save_path
            )

            if is_success:
                print(f"Download successful: {mapbox_filename}")
                success_count += 1
                
                pair["mapbox"] = {
                    "rgb_path": f"mapbox/{mapbox_filename}",
                    "satellite_height": satellite_height,
                    "zoom_level": target_zoom,
                }

        print(f"Updating JSON file...")
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=4)
            
        print(f"Successfully downloaded {success_count}/{total_images} images.")


if __name__ == "__main__":
    config_path = "config.json"
    scene_name = "scene_04"
    cfg = ConfigManager.load_scene_config(config_path, scene_name)

    if "api_keys" in cfg and "mapbox_token" in cfg["api_keys"]:
        mapbox_token = cfg["api_keys"]["mapbox_token"]

    if "paths" in cfg:
        json_name = cfg["paths"].get("json_name")
        output_dir = cfg["paths"].get("raw_dir")

    if "resolution" in cfg:
        res_cfg = cfg["resolution"]
        res_x = res_cfg.get("x")
        res_y = res_cfg.get("y")

    if "mapbox" in cfg:
        mapbox_cfg = cfg["mapbox"]
        calibration_offset = mapbox_cfg.get("calibration_offset", 0.7)

    crawler = MapboxCrawler(
        token=mapbox_token,
        output_dir=output_dir,
        json_file_name=json_name,
        res_x=res_x,
        res_y=res_y,
        calibration_offset=calibration_offset
    )

    crawler.run_crawler()