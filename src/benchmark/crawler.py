import os
import math
import json
import requests
from dotenv import load_dotenv


class MapboxCrawler:
    def __init__(
        self, 
        mapbox_token, 
        output_dir
    ):
        self.mapbox_token = mapbox_token
        self.output_dir = output_dir

        self.satellite_images_dir = os.path.join(output_dir, "images", "satellite")
        self.metadata_path = os.path.join(output_dir, "metadata.json")
        os.makedirs(self.satellite_images_dir, exist_ok=True)


    def height_to_mapbox_zoom(self, height_meters):
        if height_meters <= 0:
            raise ValueError("Height in meters must be positive.")
        
        zoom = 18.65 - math.log2(height_meters / 150.0)
        return max(0.0, min(22.0, round(zoom, 2)))


    def download_static_image(self, lat, lon, zoom, width, height, save_path):
        url = f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/{lon},{lat},{zoom},0,0/{width}x{height}.png?access_token={self.mapbox_token}"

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

                if "satellite" not in metadata_json:
                    metadata_json["satellite"] = {}

                anchors = metadata_json.get("anchor", {})
                total_images = len(anchors)
                if total_images == 0:
                    print("Not found any anchor data in the metadata JSON.")
                    return

            except json.JSONDecodeError:
                print(f"Warning: Failed to decode JSON from {self.metadata_path}")

        print(f"Total images to process: {total_images}")
        success_count = 0

        for idx, (anchor_id, anchor_data) in enumerate(anchors.items()):
            gps = anchor_data.get("gps", {})
            resolution = anchor_data.get("resolution", {})
            if not gps or not resolution:
                print(f"Skipping {anchor_id} due to missing GPS or resolution data.")
                success_count += 1
                continue

            lat = gps.get("lat")
            lon = gps.get("lon")
            alt_meters = gps.get("alt_meters")
            zoom_level = self.height_to_mapbox_zoom(alt_meters)
            width = resolution.get("width")
            height = resolution.get("height")

            print(f"[{idx+1}/{total_images}] Downloading image for position (Lat: {lat:.6f}, Lon: {lon:.6f}, Alt: {alt_meters:.2f}m) with zoom level {zoom_level:.2f}.")
            
            id = anchor_id.split('_')[-1]
            item_id = f"satellite_{id}"
            rgb_name = f"{item_id}.png"
            rgb_path = os.path.join(self.satellite_images_dir, rgb_name)

            if item_id in metadata_json["satellite"]:
                print(f"Image already exists for {item_id}, skipping download.")
                success_count += 1
                continue

            is_success = self.download_static_image(
                lat=lat, 
                lon=lon, 
                zoom=zoom_level, 
                width=width,
                height=height, 
                save_path=rgb_path
            )

            if is_success:
                success_count += 1
                
                metadata_json["satellite"][item_id] = {
                    "point_index": anchor_data.get("point_index", -1),
                    "rgb_path": rgb_path,
                    "resolution": {
                        "width": width,
                        "height": height
                    },
                    "gps": {
                        "lat": lat,
                        "lon": lon,
                        "alt_meters": alt_meters,
                        "zoom_level": zoom_level
                    },
                    "intrinsics": anchor_data.get("intrinsics", {}),
                }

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

    if "output" in cfg:
        output_cfg = cfg["output"]
        output_dir = output_cfg.get("output_dir")

    return {
        "mapbox_token": mapbox_token,
        "output_dir": output_dir
    }


if __name__ == "__main__":
    config_path = "config/config.json"
    config = load_config(config_path)

    crawler = MapboxCrawler(
        mapbox_token=config["mapbox_token"],
        output_dir=config["output_dir"]
    )
    crawler.run_crawler()
