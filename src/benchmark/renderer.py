import sys
import os
import math
import json
import bpy

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
from utils import ConfigManager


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
        rotate_x_deg=90,
        sun_energy=2.0
    ):
        self.obj_path = obj_path
        self.rotate_x_deg = rotate_x_deg
        self.sun_energy = sun_energy
        self.imported_meshes = []


    def load_model(self):
        if not os.path.exists(self.obj_path):
            raise FileNotFoundError(f"File not found: {self.obj_path}")
        
        print(f"Loading 3D model: {self.obj_path}")
        bpy.ops.wm.obj_import(filepath=self.obj_path)

        self.imported_meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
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
        light_obj.rotation_euler = (math.radians(15), math.radians(30), math.radians(0))
        light_data.energy = self.sun_energy

        bpy.context.scene.world.use_nodes = True
        bg_node = bpy.context.scene.world.node_tree.nodes.get("Background")
        if bg_node:
            bg_node.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
            bg_node.inputs['Strength'].default_value = 1.0


class CameraSensor:    
    def __init__(
        self, 
        name="Camera_Sensor",
        focal_length=24.0,
        clip_end=1500.0,
        res_x=1280,
        res_y=1024
    ):
        self.name = name
        self.focal_length = focal_length
        self.clip_end = clip_end
        self.res_x = res_x
        self.res_y = res_y
        self.cam_obj = self._create_camera_entity()


    def _create_camera_entity(self):
        cam_data = bpy.data.cameras.new(name=self.name)
        cam_data.lens = self.focal_length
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


    def get_extrinsics(self):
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
        scene.cycles.samples = 128
        scene.render.resolution_x = self.res_x
        scene.render.resolution_y = self.res_y
        scene.render.image_settings.file_format = 'JPEG'
        scene.view_layers["ViewLayer"].use_pass_z = True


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

        tree.links.new(rlayers_node.outputs['Depth'], depth_output_node.inputs[0])


    def capture_frame(self, target_rgb_path, target_depth_path):
        """
        Nhận vào 2 đường dẫn tuyệt đối/tương đối và lưu chính xác vào đó.
        Ví dụ:
        target_rgb_path = "output/drone/drone_0000.jpg"
        target_depth_path = "output/drone/drone_0000.exr"
        """
        scene = bpy.context.scene
        tree = scene.node_tree
        depth_node = tree.nodes.get('Depth_Output_Node')

        # 1. Xử lý đường dẫn cho ảnh Depth
        depth_dir = os.path.dirname(target_depth_path)
        
        # Cấu hình Blender lưu file Depth vào đúng thư mục nhưng với tên tạm thời
        temp_prefix = "temp_depth_render_"
        depth_node.base_path = depth_dir
        depth_node.file_slots[0].path = temp_prefix

        # 2. Cấu hình đường dẫn cho ảnh RGB (Lệnh này lưu đúng tên, không bị thêm số frame)
        scene.render.filepath = target_rgb_path

        # 3. Tiến hành bấm máy chụp
        bpy.ops.render.render(write_still=True)

        # 4. Đổi tên file Depth tạm thành đường dẫn chính xác mà bạn mong muốn
        current_frame = scene.frame_current
        # Blender sẽ lưu file dạng: temp_depth_render_0001.exr (mặc định 4 số 0)
        temp_depth_file = os.path.join(depth_dir, f"{temp_prefix}{current_frame:04d}.exr")

        if os.path.exists(temp_depth_file):
            # Nếu file đích đã tồn tại (do chạy đè), xóa nó đi trước khi đổi tên để tránh lỗi FileExistsError
            if os.path.exists(target_depth_path):
                os.remove(target_depth_path)
                
            os.rename(temp_depth_file, target_depth_path)
        else:
            print(f"Lỗi: Không tìm thấy file Depth tạm tại {temp_depth_file}")


class DataCollector:    
    def __init__(
        self, 
        output_dir,
        json_file_name,
        lat_center,
        lon_center,
        env: Environment,
        sensor: CameraSensor,
        renderer: DataRenderer,
    ):
        self.env = env
        self.env.load_model()
        self.imported_meshes = self.env.imported_meshes

        self.sensor = sensor
        self.renderer = renderer

        self.output_dir = output_dir
        self.json_file_name = json_file_name

        self.drone_dir = os.path.join(output_dir, "drone")
        self.satellite_dir = os.path.join(output_dir, "satellite")
        self.json_path = os.path.join(output_dir, json_file_name)
        os.makedirs(self.drone_dir, exist_ok=True)
        os.makedirs(self.satellite_dir, exist_ok=True)
        
        self.lat_center = lat_center
        self.lon_center = lon_center


    def meters_to_latlon(self, dx, dy):
        lat_per_meter = 1.0 / 111111.0
        lon_per_meter = 1.0 / (111111.0 * math.cos(math.radians(self.lat_center)))
        
        lat = self.lat_center + (dy * lat_per_meter)
        lon = self.lon_center + (dx * lon_per_meter)
        return lat, lon


    def collect_dataset(self, coordinates, mode="drone"):
        print(f"Total waypoints to capture: {len(coordinates)}")

        dataset_json = []
        if os.path.exists(self.json_path):
            with open(self.json_path, 'r', encoding='utf-8') as f:
                try:
                    dataset_json = json.load(f)
                except json.JSONDecodeError:
                    dataset_json = []

        for idx, waypoint in enumerate(coordinates):
            x, y, z, pitch, roll, yaw = waypoint
            lat, lon = self.meters_to_latlon(x, y)

            while len(dataset_json) <= idx:
                dataset_json.append({
                    "image_id": len(dataset_json),
                    "gps": {},
                    "drone": {},
                    "satellite": {},
                    "mapbox": {}
                })

            frame_data = dataset_json[idx]
            frame_data["gps"] = {
                "latitude": lat,
                "longitude": lon
            }

            self.sensor.update_pose(x, y, z, pitch, roll, yaw)
            intrinsics = self.sensor.get_intrinsics()
            extrinsics = self.sensor.get_extrinsics()

            if mode == "drone":
                rgb_img_name = f"drone_{idx:04d}.jpg"
                depth_img_name = f"drone_{idx:04d}.exr"
                rgb_path = os.path.join(self.drone_dir, rgb_img_name)
                depth_path = os.path.join(self.drone_dir, depth_img_name)

                self.renderer.capture_frame(rgb_path, depth_path)

                frame_data["drone"] = {
                    "rgb_path": f"drone/{rgb_img_name}",
                    "depth_path": f"drone/{depth_img_name}",
                    "x": x,
                    "y": y,
                    "z": z,
                    "pitch": pitch,
                    "roll": roll,
                    "yaw": yaw,
                    "intrinsic": intrinsics,
                    "extrinsic": extrinsics
                }
            elif mode == "satellite":
                rgb_img_name = f"satellite_{idx:04d}.jpg"
                depth_img_name = f"satellite_{idx:04d}.exr"
                rgb_path = os.path.join(self.satellite_dir, rgb_img_name)
                depth_path = os.path.join(self.satellite_dir, depth_img_name)

                self.renderer.capture_frame(rgb_path, depth_path)
                
                frame_data["satellite"] = {
                    "rgb_path": f"satellite/{rgb_img_name}",
                    "depth_path": f"satellite/{depth_img_name}",
                    "x": x,
                    "y": y,
                    "z": z,
                    "pitch": pitch,
                    "roll": roll,
                    "yaw": yaw,
                    "intrinsic": intrinsics,
                    "extrinsic": extrinsics
                }

            else:
                raise ValueError("Mode must be either 'drone' or 'satellite'.")
            
        print(f"Saving dataset JSON to {self.json_path}")
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_json, f, indent=4, ensure_ascii=False)

        print(f"Dataset collection completed. Total frames captured: {len(coordinates)}")


if __name__ == "__main__":
    Configurator.clear_scene()
    Configurator.setup_acceleration()

    config_path = "config.json"
    scene_name = "scene_04"
    cfg = ConfigManager.load_scene_config(config_path, scene_name)

    if "georeference" in cfg:
        lat_center = cfg["georeference"].get("lat_center")
        lon_center = cfg["georeference"].get("lon_center")

    if "paths" in cfg:
        json_name = cfg["paths"].get("json_name")
        output_dir = cfg["paths"].get("raw_dir")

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
        clip_end = cam_cfg.get("clip_end")

    env = Environment(
        obj_path=obj_path,
        rotate_x_deg=rotate_x_deg,
        sun_energy=sun_energy
    )

    sensor = CameraSensor(
        name="Camera_Sensor",
        res_x=res_x,
        res_y=res_y,
        focal_length=focal_length,
        clip_end=clip_end
    )

    renderer = DataRenderer(
        res_x=res_x,
        res_y=res_y
    )

    collector = DataCollector(
        output_dir=output_dir,
        json_file_name=json_name,
        lat_center=lat_center,
        lon_center=lon_center,
        env=env,
        sensor=sensor,
        renderer=renderer
    )

    # (x, y, z, pitch, roll, yaw)
    drone_coordinates = [
        (0.0, 0.0, 100.0, 25.0, 0.0, 0.0),       # KB1: Tâm khu vực, nhìn hướng Bắc
        (0.0, -150.0, 100.0, 25.0, 0.0, 0.0),    # KB2: Rìa Nam, nhìn hướng Bắc
        (0.0, 150.0, 100.0, 25.0, 0.0, 180.0),   # KB3: Rìa Bắc, nhìn hướng Nam
        (150.0, 0.0, 100.0, 25.0, 0.0, 90.0),    # KB4: Rìa Đông, nhìn hướng Tây
        (-150.0, 0.0, 100.0, 25.0, 0.0, -90.0)   # KB5: Rìa Tây, nhìn hướng Đông
    ]

    satellite_coordinates = [
        (0.0, 0.0, 300.0, 0.0, 0.0, 0.0),        # Cặp với KB1
        (0.0, -150.0, 300.0, 0.0, 0.0, 0.0),     # Cặp với KB2
        (0.0, 150.0, 300.0, 0.0, 0.0, 0.0),      # Cặp với KB3
        (150.0, 0.0, 300.0, 0.0, 0.0, 0.0),      # Cặp với KB4
        (-150.0, 0.0, 300.0, 0.0, 0.0, 0.0)      # Cặp với KB5
    ]

    collector.collect_dataset(drone_coordinates, mode="drone")
    collector.collect_dataset(satellite_coordinates, mode="satellite")