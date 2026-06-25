import os
import json
from dotenv import load_dotenv


class ConfigManager:
    @staticmethod
    def load_scene_config(json_path="config.json", scene_name=None):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Not found: {json_path}")
            
        with open(json_path, 'r', encoding='utf-8') as f:
            raw_config = json.load(f)
            
        if scene_name:
            if scene_name not in raw_config:
                raise KeyError(f"Scene '{scene_name}' not found in {json_path}.")
            config = raw_config[scene_name]
        else:
            return raw_config
        
        load_dotenv()
        config['api_keys'] = {
            "mapbox_token": os.getenv("MAPBOX_TOKEN", "")
        }

        if not config['api_keys']['mapbox_token']:
            print("Error: MAPBOX_TOKEN not found in environment variables.")
            
        return config
