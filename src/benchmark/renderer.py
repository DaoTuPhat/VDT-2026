import os
import math
import json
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
    def __init__(self, obj_path, rotate_x_deg=90, sun_energy=2.0):
        self.obj_path = obj_path
        self.imported_meshes = []
        self.rotate_x_deg = rotate_x_deg
        self.sun_energy = sun_energy        


    def load_model(self):
        if not os.path.exists(self.obj_path):
            raise FileNotFoundError(f"File not found: {self.obj_path}")
        
        print(f"Loading 3D model: {self.obj_path}")
        bpy.ops.wm.obj_import(filepath=self.obj_path)

        self.imported_meshes = [
            obj 
            for obj in bpy.context.scene.objects 
            if obj.type == 'MESH'
        ]

        self.fix_coordinate_model()
        self.setup_lighting()


    def fix_coordinate_model(self):
        if not self.imported_meshes:
            return
        
        bpy.ops.object.select_all(action='DESELECT')
        for obj in self.imported_meshes:
            obj.select_set(True)
            
        bpy.context.view_layer.objects.active = self.imported_meshes[0]
        bpy.ops.transform.rotate(value=math.radians(self.rotate_x_deg), orient_axis='X')
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


    def setup_lighting(self):
        light_data = bpy.data.lights.new(name="Global_Sun", type='SUN')
        light_obj = bpy.data.objects.new(name="Global_Sun", object_data=light_data)
        bpy.context.collection.objects.link(light_obj)
        
        light_obj.location = (0, 0, 0)
        light_obj.rotation_euler = (math.radians(180), math.radians(30), math.radians(0))
        light_data.energy = self.sun_energy

        bpy.context.scene.world.use_nodes = True
        bg_node = bpy.context.scene.world.node_tree.nodes.get("Background")
        if bg_node:
            bg_node.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
            bg_node.inputs['Strength'].default_value = 1.0


    def get_oriented_bounds(self):
        all_verts = []
        for obj in self.imported_meshes:
            mat = np.array(obj.matrix_world)
            verts = np.array([v.co for v in obj.data.vertices])

            homogenous_verts = np.c_[verts, np.ones(verts.shape[0])]
            world_verts = (homogenous_verts @ mat.T)[:, :2]
            all_verts.append(world_verts)

        all_verts = np.concatenate(all_verts, axis=0)
        mean = np.mean(all_verts, axis=0)
        centered = all_verts - mean
        
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        components = vh
        
        padding_scale = 0.99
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
        
        return corners_world.tolist()
    

    def visualize_bounds(self, corners):
        """
        Tạo 4 quả cầu tại 4 góc tính được để kiểm tra tính chính xác.
        """
        for i, pos in enumerate(corners):
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=5.0, # Điều chỉnh kích thước tùy theo quy mô bản đồ
                location=pos
            )
            sphere = bpy.context.object
            sphere.name = f"Bound_Corner_{i}"
            
            # Gán màu đỏ cho dễ nhìn
            mat = bpy.data.materials.new(name="Corner_Mat")
            mat.diffuse_color = (1, 0, 0, 1) # Red
            sphere.data.materials.append(mat)


class CameraSensor:    
    def __init__(
        self, 
        name="Camera_Sensor",
        focal_length=24.0,
        sensor_width=36.0,
        clip_start=0.001,
        clip_end=10000.0,
        res_x=1280,
        res_y=1024
    ):
        self.name = name

        self.focal_length = focal_length
        self.sensor_width = sensor_width

        self.clip_start = clip_start
        self.clip_end = clip_end

        self.res_x = res_x
        self.res_y = res_y

        self.cam_obj = self._create_camera_entity()


    def _create_camera_entity(self):
        cam_data = bpy.data.cameras.new(name=self.name)

        cam_data.lens = self.focal_length
        cam_data.sensor_width = self.sensor_width
        cam_data.sensor_fit = 'HORIZONTAL'

        cam_data.clip_start = self.clip_start
        cam_data.clip_end = self.clip_end

        cam_obj = bpy.data.objects.new(name=self.name, object_data=cam_data)
        bpy.context.collection.objects.link(cam_obj)
        return cam_obj


    def update_pose(self, x, y, z, pitch_deg, roll_deg, yaw_deg):
        self.cam_obj.location = (x, y, z)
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
        
        fx = (focal_length / sensor_width) * self.res_x
        fy = fx
        
        cx = self.res_x / 2.0
        cy = self.res_y / 2.0
        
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
        res_x=1280, 
        res_y=1024
    ):
        self.res_x = res_x
        self.res_y = res_y
        self._configure_render_engine()
        self._setup_compositor()


    def _configure_render_engine(self):
        scene = bpy.context.scene

        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'GPU'
        scene.cycles.samples = 16

        scene.render.resolution_x = self.res_x
        scene.render.resolution_y = self.res_y
        scene.render.resolution_percentage = 100

        scene.render.image_settings.file_format = 'PNG'

        view_layer = scene.view_layers["ViewLayer"]
        view_layer.use_pass_combined = True
        view_layer.use_pass_z = True


    def _setup_compositor(self):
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
        images_dir,
        depth_dir,
        metadata_path,
        lat_center,
        lon_center,
        env: Environment,
        sensor: CameraSensor,
        renderer: DataRenderer,
    ):
        self.env = env
        self.env.load_model()
        self.sensor = sensor
        self.renderer = renderer

        self.images_dir = images_dir
        self.depth_dir = depth_dir
        self.metadata_path = metadata_path

        self.drone_images_dir = os.path.join(self.images_dir, "drone")
        self.drone_depth_dir = os.path.join(self.depth_dir, "drone")
        self.anchor_images_dir = os.path.join(self.images_dir, "anchor")
        self.anchor_depth_dir = os.path.join(self.depth_dir, "anchor")
        os.makedirs(self.drone_images_dir, exist_ok=True)
        os.makedirs(self.drone_depth_dir, exist_ok=True)
        os.makedirs(self.anchor_images_dir, exist_ok=True)
        os.makedirs(self.anchor_depth_dir, exist_ok=True)

        self.lat_center = lat_center
        self.lon_center = lon_center


    def meters_to_latlon(self, dx, dy):
        lat_per_meter = 1.0 / 111111.0
        lon_per_meter = 1.0 / (111111.0 * math.cos(math.radians(self.lat_center)))
        
        lat = self.lat_center + (dy * lat_per_meter)
        lon = self.lon_center + (dx * lon_per_meter)
        return lat, lon


    def collect_dataset(self, waypoints, mode="drone"):
        print(f"Total waypoints to capture: {len(waypoints)}")

        metadata_json = {
            "drone": {},
            "anchor": {}
        }
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                try:
                    metadata_json = json.load(f)
                except json.JSONDecodeError:
                    print(f"Warning: Failed to decode JSON from {self.metadata_path}")

        for idx, waypoint in tqdm(
            enumerate(waypoints), 
            total=len(waypoints), 
            desc=f"Rendering {mode}"
        ):
            x, y, z, pitch, roll, yaw = waypoint
            lat, lon = self.meters_to_latlon(x, y)

            self.sensor.update_pose(x, y, z, pitch, roll, yaw)
            intrinsics = self.sensor.get_intrinsics()
            poses = self.sensor.get_poses()

            if mode == "drone":
                item_id = f"drone_{idx:04d}"
                rgb_name = f"{item_id}.jpg"
                depth_name = f"{item_id}.exr"

                rgb_path = os.path.join(self.drone_images_dir, rgb_name)
                depth_path = os.path.join(self.drone_depth_dir, depth_name)

                self.renderer.capture_frame(rgb_path, depth_path)

                metadata_json["drone"][item_id] = {
                    "rgb_path": rgb_path,
                    "depth_path": depth_path,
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
            elif mode == "anchor":
                item_id = f"anchor_{idx:04d}"
                rgb_name = f"{item_id}.jpg"
                depth_name = f"{item_id}.exr"

                rgb_path = os.path.join(self.anchor_images_dir, rgb_name)
                depth_path = os.path.join(self.anchor_depth_dir, depth_name)

                self.renderer.capture_frame(rgb_path, depth_path)
                
                metadata_json["anchor"][item_id] = {
                    "rgb_path": rgb_path,
                    "depth_path": depth_path,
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

            else:
                raise ValueError("Mode must be either 'drone' or 'anchor'.")
            
        print(f"Saving dataset JSON to {self.metadata_path}")
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_json, f, indent=4, ensure_ascii=False)

        print(f"Dataset collection completed. Total frames captured: {len(waypoints)}")


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    if "georeference" in cfg:
        lat_center = cfg["georeference"].get("lat_center")
        lon_center = cfg["georeference"].get("lon_center")

    if "paths" in cfg:
        images_dir = cfg["paths"].get("images_dir")
        depth_dir = cfg["paths"].get("depth_dir")
        metadata_path = cfg["paths"].get("metadata_path")

    if "resolution" in cfg:
        res_cfg = cfg["resolution"]
        res_x = res_cfg.get("x")
        res_y = res_cfg.get("y")

    if "environment" in cfg:
        env_cfg = cfg["environment"]
        obj_path = env_cfg.get("obj_path")
        rotate_x_deg = env_cfg.get("rotate_x_deg")
        sun_energy = env_cfg.get("sun_energy")

    if "camera" in cfg:
        cam_cfg = cfg["camera"]
        focal_length = cam_cfg.get("focal_length")
        sensor_width = cam_cfg.get("sensor_width")
        clip_start = cam_cfg.get("clip_start")
        clip_end = cam_cfg.get("clip_end")

    return {
        "lat_center": lat_center,
        "lon_center": lon_center,
        "images_dir": images_dir,
        "depth_dir": depth_dir,
        "metadata_path": metadata_path,
        "res_x": res_x,
        "res_y": res_y,
        "obj_path": obj_path,
        "rotate_x_deg": rotate_x_deg,
        "sun_energy": sun_energy,
        "focal_length": focal_length,
        "sensor_width": sensor_width,
        "clip_start": clip_start,
        "clip_end": clip_end
    }


def generate_flight_plan(
    corners, 
    num_points=3_000,
    altitude_range=(-50.0, -150.0), 
    pitch_range=(140.0, 180.0), 
    roll_range=(-5.0, 5.0), 
    yaw_range=(0.0, 360.0),
):
    corners = np.array(corners)
    v1 = corners[1] - corners[0]
    v2 = corners[3] - corners[0]
    
    # 1. Tính toán tất cả các điểm cùng lúc bằng vector (Vectorization)
    grid_side = math.ceil(math.sqrt(num_points))
    
    # Tạo mảng index ngẫu nhiên cho toàn bộ grid
    total_cells = grid_side * grid_side
    indices = np.random.choice(total_cells, num_points, replace=False)
    i_indices = indices // grid_side
    j_indices = indices % grid_side
    
    # Tính t_i, t_j (thêm jitter ngẫu nhiên)
    t_i = (i_indices + np.random.rand(num_points)) / grid_side
    t_j = (j_indices + np.random.rand(num_points)) / grid_side
    
    # Tính tọa độ X, Y (Bilinear Interpolation dạng vector)
    pos = corners[0] + np.outer(t_i, v1) + np.outer(t_j, v2)
    
    # Tính các thông số pose
    alt = np.random.uniform(altitude_range[0], altitude_range[1], num_points)
    pt  = np.random.uniform(pitch_range[0], pitch_range[1], num_points)
    rl  = np.random.uniform(roll_range[0], roll_range[1], num_points)
    yw  = np.random.uniform(yaw_range[0], yaw_range[1], num_points)
    
    # Kết hợp lại thành list tuple
    waypoints = [
        (float(pos[k,0]), float(pos[k,1]), float(alt[k]), float(pt[k]), float(rl[k]), float(yw[k]))
        for k in tqdm(range(num_points), desc="Generating Waypoints")
    ]
    
    return waypoints


def save_waypoints(waypoints, filepath):
    data = {
        "total": len(waypoints),
        "waypoints": [
            {"x": w[0], "y": w[1], "z": w[2], "pitch": w[3], "roll": w[4], "yaw": w[5]}
            for w in waypoints
        ]
    }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    print(f"Waypoints saved to {filepath}")


def load_waypoints(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    waypoints = [
        (
            wp["x"], wp["y"], wp["z"], 
            wp["pitch"], wp["roll"], wp["yaw"]
        ) 
        for wp in data["waypoints"]
    ]
    
    print(f"Loaded {len(waypoints)} waypoints from {filepath}")
    return waypoints


if __name__ == "__main__":
    Configurator.clear_scene()
    Configurator.setup_acceleration()

    config_path = "config/config.json"
    config = load_config(config_path)

    env = Environment(
        obj_path=config["obj_path"],
        rotate_x_deg=config["rotate_x_deg"],
        sun_energy=config["sun_energy"]
    )

    sensor = CameraSensor(
        name="Camera_Sensor",
        res_x=config["res_x"],
        res_y=config["res_y"],
        focal_length=config["focal_length"],
        sensor_width=config["sensor_width"],
        clip_start=config["clip_start"],
        clip_end=config["clip_end"]
    )

    renderer = DataRenderer(
        res_x=config["res_x"],
        res_y=config["res_y"]
    )

    collector = DataCollector(
        images_dir=config["images_dir"],
        depth_dir=config["depth_dir"],
        metadata_path=config["metadata_path"],
        lat_center=config["lat_center"],
        lon_center=config["lon_center"],
        env=env,
        sensor=sensor,
        renderer=renderer
    )

    # corners = env.get_oriented_bounds()
    # waypoints = generate_flight_plan(corners, num_points=3_000)
    # save_waypoints(waypoints, "config/drone_plan.json")

    # drone_waypoints = load_waypoints("config/drone_plan.json")
    # collector.collect_dataset(drone_waypoints, mode="drone")

    # # (x, y, z, pitch, roll, yaw)
    drone_waypoints = [
        (0.0, 0.0, -150.0, 205.0, 0.0, 0.0),       # KB1: Tâm khu vực, nhìn hướng Bắc
        (0.0, -150.0, -150.0, 205.0, 0.0, 0.0),    # KB2: Rìa Nam, nhìn hướng Bắc
        (0.0, 150.0, -150.0, 205.0, 0.0, 180.0),   # KB3: Rìa Bắc, nhìn hướng Nam
        (150.0, 0.0, -150.0, 205.0, 0.0, 90.0),    # KB4: Rìa Đông, nhìn hướng Tây
        (-150.0, 0.0, -150.0, 205.0, 0.0, -90.0)   # KB5: Rìa Tây, nhìn hướng Đông
    ]

    anchor_waypoints = [
        (0.0, 0.0, -400.0, 180.0, 0.0, 0.0),        # Cặp với KB1
        (0.0, -150.0, -400.0, 180.0, 0.0, 0.0),     # Cặp với KB2
        (0.0, 150.0, -400.0, 180.0, 0.0, 0.0),      # Cặp với KB3
        (150.0, 0.0, -400.0, 180.0, 0.0, 0.0),      # Cặp với KB4
        (-150.0, 0.0, -400.0, 180.0, 0.0, 0.0)      # Cặp với KB5
    ]

    collector.collect_dataset(drone_waypoints, mode="drone")
    collector.collect_dataset(anchor_waypoints, mode="anchor")