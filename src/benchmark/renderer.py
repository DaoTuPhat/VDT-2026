import os
import math
import json
import cv2
import random
import numpy as np
from tqdm import tqdm
import bpy


class Configurator:
    @staticmethod
    def clear_scene():
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)


    @staticmethod
    def setup_acceleration():
        preferences = bpy.context.preferences
        cycles_preferences = preferences.addons['cycles'].preferences

        cycles_preferences.compute_device_type = 'OPTIX'
        cycles_preferences.get_devices()

        optix_devices = [d for d in cycles_preferences.devices if d.type == 'OPTIX']
        if not optix_devices:
            cycles_preferences.compute_device_type = 'CUDA'
            cycles_preferences.get_devices()

        has_gpu = False
        device_type = cycles_preferences.compute_device_type

        for device in cycles_preferences.devices:
            if device.type == device_type:
                device.use = True
                has_gpu = True
            else:
                device.use = False

        if has_gpu:
            bpy.context.scene.cycles.device = 'GPU'
            print(f"Using GPU for rendering.")
        else:
            bpy.context.scene.cycles.device = 'CPU'
            print("Using CPU for rendering.")


class Environment:    
    def __init__(
        self, 
        obj_path, 
        location,
        latitude,
        longitude,
        bounds = None
    ):
        self.obj_path = obj_path
        self.location = location
        self.latitude = latitude
        self.longitude = longitude

        self.object = self.load_model()
        self.light = self.setup_lighting()

        if bounds is None:
            self.bounds = self.get_bounds(padding_scale=0.9)
        else:
            self.bounds = bounds


    def load_model(self):
        if not os.path.exists(self.obj_path):
            raise FileNotFoundError(f"File not found: {self.obj_path}")
        
        print(f"Loading 3D model: {self.obj_path}")
        print("=" * 100)
        bpy.ops.wm.obj_import(filepath=self.obj_path)
        print("=" * 100)

        if bpy.context.active_object:
            obj = bpy.context.active_object

            obj.location.x = self.location[0]
            obj.location.y = self.location[1]
            obj.location.z = self.location[2]
            
            obj.rotation_mode = 'XYZ'
            
            obj.rotation_euler[0] = 0  # Rotation X
            obj.rotation_euler[1] = 0  # Rotation Y
            obj.rotation_euler[2] = 0  # Rotation Z

            obj.scale.x = 1.0
            obj.scale.y = 1.0
            obj.scale.z = 1.0

            bpy.context.view_layer.update()
            return obj
        else:
            raise RuntimeError("Failed to load the 3D model.")


    def setup_lighting(self):
        light_data = bpy.data.lights.new(name="Global_Sun", type='SUN')
        light_obj = bpy.data.objects.new(name="Global_Sun", object_data=light_data)
        bpy.context.collection.objects.link(light_obj)
        
        light_obj.location.x = 0.0
        light_obj.location.y = 0.0
        light_obj.location.z = 1000.0

        light_obj.rotation_mode = 'XYZ'

        light_obj.rotation_euler[0] = 0  # Rotation X
        light_obj.rotation_euler[1] = 0  # Rotation Y
        light_obj.rotation_euler[2] = 0  # Rotation Z

        light_data.energy = 3.0

        bpy.context.scene.world.use_nodes = True
        bg_node = bpy.context.scene.world.node_tree.nodes.get("Background")
        if bg_node:
            bg_node.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
            bg_node.inputs['Strength'].default_value = 1.0

        return light_obj


    def get_bounds(self, padding_scale=0.9):
        matrix = np.array(self.object.matrix_world)
        verts = np.array([v.co for v in self.object.data.vertices])

        homogenous_verts = np.c_[verts, np.ones(verts.shape[0])]
        world_verts = (homogenous_verts @ matrix.T)[:, :2]

        mean = np.mean(world_verts, axis=0)
        centered = world_verts - mean

        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        components = vh
        
        verts_pca = centered @ components.T
        min_pca = np.quantile(verts_pca, 1.0 - padding_scale, axis=0)
        max_pca = np.quantile(verts_pca, padding_scale, axis=0)

        corners_pca = np.array([
            [min_pca[0], min_pca[1]],
            [max_pca[0], min_pca[1]],
            [max_pca[0], max_pca[1]],
            [min_pca[0], max_pca[1]]
        ])

        corners_world = (corners_pca @ components) + mean
        return corners_world


    def visual_bounds(self, bounds):
        red_material = bpy.data.materials.new(name="Red_Material")
        red_material.use_nodes = True
        bsdf = red_material.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs['Base Color'].default_value = (1.0, 0.0, 0.0, 1.0)
            bsdf.inputs['Roughness'].default_value = 0.2

        for i, coord in enumerate(bounds):
            x, y = coord
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=5.0,
                location=(x, y, 10)
            )
            marker = bpy.context.active_object
            marker.name = f"Map_Corner_{i+1}"
            
            if marker.data.materials:
                marker.data.materials[0] = red_material
            else:
                marker.data.materials.append(red_material)
    

class CameraSensor:    
    def __init__(
        self, 
        width,
        height,
        focal_length,
        sensor_width,
        clip_start,
        clip_end
    ):
        self.width = width
        self.height = height
        self.focal_length = focal_length
        self.sensor_width = sensor_width
        self.clip_start = clip_start
        self.clip_end = clip_end

        self.cam_obj = self.create_camera_entity()


    def create_camera_entity(self):
        cam_data = bpy.data.cameras.new(name="Camera_Sensor")

        cam_data.lens = self.focal_length
        cam_data.sensor_width = self.sensor_width
        cam_data.sensor_fit = 'HORIZONTAL'
        cam_data.clip_start = self.clip_start
        cam_data.clip_end = self.clip_end

        cam_obj = bpy.data.objects.new(name="Camera_Sensor", object_data=cam_data)
        bpy.context.collection.objects.link(cam_obj)
        return cam_obj


    def update_pose(self, x, y, z, pitch_deg, roll_deg, yaw_deg):
        self.cam_obj.location = (x, y, z)
        self.cam_obj.rotation_mode = 'XYZ'
        self.cam_obj.rotation_euler = (
            math.radians(pitch_deg), 
            math.radians(roll_deg), 
            math.radians(yaw_deg)
        )
        bpy.context.scene.camera = self.cam_obj
        bpy.context.view_layer.update()


    def get_intrinsics(self):
        cam_data = self.cam_obj.data
        focal_length = cam_data.lens
        sensor_width = cam_data.sensor_width
        
        fx = (focal_length / sensor_width) * self.width
        fy = fx
        
        cx = self.width / 2.0
        cy = self.height / 2.0
        
        intrinsic_matrix = [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ]
        return intrinsic_matrix


    def get_poses(self):
        matrix = self.cam_obj.matrix_world
        return [list(row) for row in matrix]


class DataRenderer:    
    def __init__(
        self, 
        width,
        height
    ):
        self.width = width
        self.height = height

        self.configure_render_engine()
        self.setup_compositor()


    def configure_render_engine(self):
        scene = bpy.context.scene

        scene.cycles.device = 'GPU'
        scene.cycles.samples = 32

        scene.render.engine = 'CYCLES'
        scene.render.resolution_x = self.width
        scene.render.resolution_y = self.height
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'

        view_layer = scene.view_layers["ViewLayer"]
        view_layer.use_pass_combined = True
        view_layer.use_pass_z = True


    def setup_compositor(self):
        scene = bpy.context.scene
        scene.use_nodes = True

        tree = scene.node_tree
        tree.nodes.clear()

        rlayers_node = tree.nodes.new('CompositorNodeRLayers')

        depth_output_node = tree.nodes.new('CompositorNodeOutputFile')
        depth_output_node.name = 'Depth_Output_Node'

        depth_output_node.format.file_format = 'OPEN_EXR'
        depth_output_node.format.color_depth = '32'
        depth_output_node.format.exr_codec = 'ZIP'
        
        tree.links.new(rlayers_node.outputs["Depth"], depth_output_node.inputs[0])


    def capture_frame(self, target_rgb_path, target_depth_path):
        scene = bpy.context.scene
        tree = scene.node_tree
        depth_node = tree.nodes.get('Depth_Output_Node')

        # Depth
        depth_dir = os.path.dirname(target_depth_path)
        temp_prefix = "temp_depth_render_"
        depth_node.base_path = depth_dir
        depth_node.file_slots[0].path = temp_prefix

        # RGB
        scene.render.filepath = target_rgb_path

        bpy.ops.render.render(write_still=True)

        # Rename the temporary depth file to the target depth path
        current_frame = scene.frame_current
        temp_depth_file = os.path.join(depth_dir, f"{temp_prefix}{current_frame:04d}.exr")

        if os.path.exists(temp_depth_file):
            if os.path.exists(target_depth_path):
                os.remove(target_depth_path)
                
            os.rename(temp_depth_file, target_depth_path)
        else:
            print(f"Error: Temporary depth file not found: {temp_depth_file}")


class DataCollector:    
    def __init__(
        self, 
        output_dir,
        env: Environment,
        sensor: CameraSensor,
        renderer: DataRenderer,
    ):
        self.env = env
        self.sensor = sensor
        self.renderer = renderer

        self.latitude = env.latitude
        self.longitude = env.longitude

        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.depth_dir = os.path.join(output_dir, "depth")
        self.metadata_path = os.path.join(output_dir, "metadata.json")


    def meters_to_latlon(self, dx, dy):
        lat_per_meter = 1.0 / 111111.0
        lon_per_meter = 1.0 / (111111.0 * math.cos(math.radians(self.latitude)))
        
        lat = self.latitude + (dy * lat_per_meter)
        lon = self.longitude + (dx * lon_per_meter)
        return lat, lon


    def collect_dataset(self, waypoints, mode="drone"):
        items = list(waypoints.items())
        print(f"Total waypoints to capture: {len(items)}")

        rgb_dir = os.path.join(self.images_dir, mode)
        depth_dir = os.path.join(self.depth_dir, mode)
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)

        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                try:
                    metadata_json = json.load(f)
                except json.JSONDecodeError:
                    print(f"Warning: Failed to decode JSON from {self.metadata_path}")
        else:
            metadata_json = {
                "drone": {},
                "anchor": {}
            }

        for item_id, info in tqdm(
            items, 
            total=len(items), 
            desc=f"Rendering {mode}"
        ):
            if item_id in metadata_json[mode]:
                print(f"\n Skipping {item_id} as it already exists in metadata.")
                continue

            rgb_name = f"{item_id}.png"
            depth_name = f"{item_id}.exr"
            rgb_path = os.path.join(rgb_dir, rgb_name)
            depth_path = os.path.join(depth_dir, depth_name)

            point_index = info["point_index"]
            x, y, z = info["x"], info["y"], info["z"]
            pitch, roll, yaw = info["pitch"], info["roll"], info["yaw"]
            lat, lon = self.meters_to_latlon(x, y)

            self.sensor.update_pose(x, y, z, pitch, roll, yaw)
            intrinsics = self.sensor.get_intrinsics()
            poses = self.sensor.get_poses()

            self.renderer.capture_frame(rgb_path, depth_path)

            metadata_json[mode][item_id] = {
                "point_index": point_index,
                "rgb_path": rgb_path,
                "depth_path": depth_path,
                "resolution": {
                    "width": self.sensor.width,
                    "height": self.sensor.height
                },
                "gps": {
                    "lat": lat,
                    "lon": lon,
                    "alt_meters": z
                },
                "pose_6dof": {
                    "x": x, "y": y, "z": z,
                    "pitch": pitch, "roll": roll, "yaw": yaw
                },
                "intrinsics": intrinsics,
                "poses": poses
            }

            with open(self.metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata_json, f, indent=4, ensure_ascii=False)

        print(f"Dataset collection completed. Total frames captured: {len(waypoints)}")


class FlightPlanGenerator:
    def __init__(
        self, 
        env, 
        drone_plan_path, 
        anchor_plan_path,
        drone_z_range = None,
        drone_pitch_range = None,
        drone_yaw_range = None,
        anchor_z_range = None
    ):
        self.env = env
        self.bounds = env.bounds

        self.drone_plan_path = drone_plan_path
        self.anchor_plan_path = anchor_plan_path

        self.drone_z_range = drone_z_range
        self.drone_pitch_range = drone_pitch_range
        self.drone_yaw_range = drone_yaw_range
        self.anchor_z_range = anchor_z_range

        self.drone_waypoints = self.load_waypoints(drone_plan_path)
        self.anchor_waypoints = self.load_waypoints(anchor_plan_path)


    def generate_flight_plan(self, spacing=75.0, radius=25.0):
        polygon = np.asarray(self.bounds, dtype=np.float32)
        xmin = polygon[:, 0].min()
        xmax = polygon[:, 0].max()
        ymin = polygon[:, 1].min()
        ymax = polygon[:, 1].max()

        x_start = (xmax - xmin) % spacing / 2.0 + xmin
        y_start = (ymax - ymin) % spacing / 2.0 + ymin
        xs = np.arange(x_start, xmax, spacing)
        ys = np.arange(y_start, ymax, spacing)

        points = []
        for x in xs:
            for y in ys:
                if cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0:
                    points.append([x, y])

        
        anchor_data = {}
        drone_data = {}
        global_anchor_idx = 0
        global_drone_idx = 0

        for index, point in enumerate(points):
            base_x, base_y = point

            for z in self.anchor_z_range:
                anchor_id = f"anchor_{global_anchor_idx:04d}"
                global_anchor_idx += 1

                anchor_data[anchor_id] = {
                    "point_index": index,
                    "x": base_x,
                    "y": base_y,
                    "z": z,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "yaw": 0.0
                }                

            for z_range in self.drone_z_range:
                for pitch_range in self.drone_pitch_range:
                    for yaw_range in self.drone_yaw_range:
                        drone_id = f"drone_{global_drone_idx:04d}"
                        global_drone_idx += 1

                        x = base_x + random.uniform(-radius, radius)
                        y = base_y + random.uniform(-radius, radius)
                        z = random.uniform(z_range[0], z_range[1])
                        pitch = random.uniform(pitch_range[0], pitch_range[1])
                        yaw = random.uniform(yaw_range[0], yaw_range[1])
                        
                        drone_data[drone_id] = {
                            "point_index": index,
                            "x": x,
                            "y": y,
                            "z": z,
                            "pitch": pitch,
                            "roll": 0.0,
                            "yaw": yaw
                        }

        self.drone_waypoints = drone_data
        self.anchor_waypoints = anchor_data
        self.save_waypoints(self.drone_waypoints, self.drone_plan_path)
        self.save_waypoints(self.anchor_waypoints, self.anchor_plan_path)


    def save_waypoints(self, waypoints, filepath):
        if not os.path.exists(os.path.dirname(filepath)):
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(waypoints, f, indent=4)
        print(f"Waypoints saved to {filepath}")


    def load_waypoints(self, filepath):
        if not os.path.exists(filepath):
            return {}

        with open(filepath, 'r', encoding='utf-8') as f:
            waypoints = json.load(f)

        print(f"Loaded {len(waypoints)} waypoints from {filepath}")
        return waypoints


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if "environment" in cfg:
        env_cfg = cfg["environment"]
        obj_path = env_cfg.get("obj_path")
        location = env_cfg.get("location")
        latitude = env_cfg["geographic"].get("latitude")
        longitude = env_cfg["geographic"].get("longitude")
        bounds = env_cfg.get("bounds")

    if "flight_plan" in cfg:
        flight_cfg = cfg["flight_plan"]
        drone_plan_path = flight_cfg.get("drone_plan_path")
        anchor_plan_path = flight_cfg.get("anchor_plan_path")
        drone_z_range = flight_cfg.get("drone_z_range")
        drone_pitch_range = flight_cfg.get("drone_pitch_range")
        drone_yaw_range = flight_cfg.get("drone_yaw_range")
        anchor_z_range = flight_cfg.get("anchor_z_range")

    if "camera" in cfg:
        cam_cfg = cfg["camera"]
        width = cam_cfg.get("width")
        height = cam_cfg.get("height")
        focal_length = cam_cfg.get("focal_length")
        sensor_width = cam_cfg.get("sensor_width")
        clip_start = cam_cfg.get("clip_start")
        clip_end = cam_cfg.get("clip_end")

    if "output" in cfg:
        output_cfg = cfg["output"]
        output_dir = output_cfg.get("output_dir")

    return {
        "obj_path": obj_path,
        "location": location,
        "latitude": latitude,
        "longitude": longitude,
        "bounds": bounds,

        "drone_plan_path": drone_plan_path,
        "anchor_plan_path": anchor_plan_path,
        "drone_z_range": drone_z_range,
        "drone_pitch_range": drone_pitch_range,
        "drone_yaw_range": drone_yaw_range,
        "anchor_z_range": anchor_z_range,

        "width": width,
        "height": height,
        "focal_length": focal_length,
        "sensor_width": sensor_width,
        "clip_start": clip_start,
        "clip_end": clip_end,

        "output_dir": output_dir
    }


if __name__ == "__main__":
    Configurator.clear_scene()
    Configurator.setup_acceleration()

    config_path = "config/config.json"
    config = load_config(config_path)

    env = Environment(
        obj_path=config["obj_path"],
        location=config["location"],
        latitude=config["latitude"],
        longitude=config["longitude"],
        bounds=config["bounds"]
    )

    sensor = CameraSensor(
        width=config["width"],
        height=config["height"],
        focal_length=config["focal_length"],
        sensor_width=config["sensor_width"],
        clip_start=config["clip_start"],
        clip_end=config["clip_end"]
    )

    renderer = DataRenderer(
        width=config["width"],
        height=config["height"]
    )

    collector = DataCollector(
        output_dir=config["output_dir"],
        env=env,
        sensor=sensor,
        renderer=renderer
    )

    flight_plan_generator = FlightPlanGenerator(
        env=env,
        drone_plan_path=config["drone_plan_path"],
        anchor_plan_path=config["anchor_plan_path"],
        drone_z_range=config["drone_z_range"],
        drone_pitch_range=config["drone_pitch_range"],
        drone_yaw_range=config["drone_yaw_range"],
        anchor_z_range=config["anchor_z_range"]
    )
    flight_plan_generator.generate_flight_plan()

    # collector.collect_dataset(
    #     flight_plan_generator.anchor_waypoints, mode="anchor"
    # )
    collector.collect_dataset(
        flight_plan_generator.drone_waypoints, mode="drone"
    )

    # drone_waypoints = [
    #     (0, 0, 1300.0, 0.0, 0.0, 0.0)
    # ]
    # collector.collect_dataset(drone_waypoints, mode="drone")