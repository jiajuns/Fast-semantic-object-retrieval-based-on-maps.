#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 Isaac Sim 的物体扫描和边缘点生成
依次导航所有保存点，执行物体识别扫描，生成物体边缘点（角点）
"""

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import omni.isaac.core.utils.stage as stage_utils
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core import World
from omni.isaac.core.robots import Robot
from omni.isaac.core.utils.prims import create_prim
import omni.isaac.core.utils.prims as prims
import omni.replicator.core as rep

import json
import os
import time
import numpy as np
import cv2
import requests
import math
import random
import threading
import queue

# 键盘监听（与 calibration_to_isaasim.py 一致）
try:
    from pynput import keyboard
    KEYBOARD_AVAILABLE = True
except Exception:
    KEYBOARD_AVAILABLE = False
    print("⚠️ pynput 未安装，键盘控制不可用")

# 键盘状态
pressed_keys = set()
key_lock = threading.Lock()

# 安全导入相机
try:
    from isaacsim.sensors.camera import Camera
except Exception:
    try:
        from omni.isaac.sensor import Camera
    except Exception:
        Camera = None

# 安全导入旋转工具
try:
    import isaacsim.core.utils.numpy.rotations as rot_utils
except Exception:
    class _RotUtils:
        @staticmethod
        def euler_angles_to_quats(eulers, degrees=False):
            eulers = np.array(eulers, dtype=np.float64)
            if eulers.ndim == 1:
                eulers = eulers.reshape(1, -1)
            if degrees:
                eulers = np.deg2rad(eulers)
            quats = []
            for r, p, y in eulers:
                cy, sy = np.cos(y * 0.5), np.sin(y * 0.5)
                cp, sp = np.cos(p * 0.5), np.sin(p * 0.5)
                cr, sr = np.cos(r * 0.5), np.sin(r * 0.5)
                qw = cr * cp * cy + sr * sp * sy
                qx = sr * cp * cy - cr * sp * sy
                qy = cr * sp * cy + sr * cp * sy
                qz = cr * cp * sy - sr * sp * cy
                quats.append([qx, qy, qz, qw])
            return np.array(quats, dtype=np.float64)
    rot_utils = _RotUtils()


# ============ 配置参数 ============
# 定义需要识别的物体类别
COCO_CLASS_NAMES = [
    'dining table', 'couch', 'desk', 'trash bin', 'refrigerator',
    'cabinet', 'bed', 'baby cart', 'shelf', 'Baby stroller'
]

# 物体识别服务的 URL（端口1644）
RECOGNITION_URL = "http://106.12.158.142:1644/predict"
# 文件路径配置
WORKSPACE_PATH = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output'
BASE_DIR = "/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output"

# 原始导航点文件（物理坐标）
NAVIGATION_POINTS_PHYSICAL_FILE = os.path.join(BASE_DIR, "navigation_points_physical.txt")
# 标定数据文件
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration_data.json")

# 扫描结果保存路径
SCAN_MARKERS_FILE = os.path.join(WORKSPACE_PATH, 'slam/scan_markers.json')
OBJECT_ID_COUNT_FILE = os.path.join(WORKSPACE_PATH, 'slam/object_id_count.json')
# EDGES_DATA_FILE 现在根据房间名动态生成

# 创建保存目录
os.makedirs(os.path.join(WORKSPACE_PATH, 'slam'), exist_ok=True)
os.makedirs(os.path.join(WORKSPACE_PATH, 'output'), exist_ok=True)


# ============ 深度内参类 ============
class DepthIntrin:
    def __init__(self, fx, fy, ppx, ppy, width, height):
        self.fx = fx
        self.fy = fy
        self.ppx = ppx
        self.ppy = ppy
        self.width = width
        self.height = height


# ============ Isaac Sim 机器人控制器 ============
class RobotController:
    """机器人控制器（简化版，用于导航）"""

    def __init__(self, robot):
        self.robot = robot
        self.last_active_position = np.array([0.0, 0.0, 0.0])
        self.last_active_rotation = np.array([0.0, 0.0, 0.0, 1.0])
        self.euler_angles = np.array([0.0, 0.0, 0.0])
        self.position = self.last_active_position.copy()
        self.rotation = self.last_active_rotation.copy()

    @staticmethod
    def euler_to_quaternion(roll, pitch, yaw):
        """欧拉角转四元数"""
        cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
        cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
        cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
        return np.array([
            cr * cp * cy + sr * sp * sy,  # qw
            sr * cp * cy - cr * sp * sy,  # qx
            cr * sp * cy + sr * cp * sy,  # qy
            cr * cp * sy - sr * sp * cy   # qz
        ], dtype=np.float64)

    def update_pose(self):
        """更新机器人位姿"""
        position, rotation = self.robot.get_world_pose()
        self.last_active_position = position.copy()
        self.last_active_rotation = rotation.copy()

        # 计算欧拉角
        from scipy.spatial.transform import Rotation as R
        r = R.from_quat([rotation[0], rotation[1], rotation[2], rotation[3]])
        self.euler_angles = r.as_euler('xyz', degrees=False)

    def move_to_position(self, target_position, target_rotation):
        """移动机器人到指定位姿"""
        self.robot.set_world_pose(target_position, target_rotation)
        self.update_pose()
        return True


# ============ 扫描和边缘点生成客户端 ============
class ScanWithEdgesClient:
    """基于 Isaac Sim 的扫描并生成物体边缘点的客户端"""
    
    def __init__(self, world, robot):
        self.world = world
        self.robot = robot
        self.controller = RobotController(robot)

        # 初始化相机
        self.rgb_camera = None
        self.depth_camera = None
        self.depth_annotator = None  # 新增：深度 annotator
        self.render_product = None   # 新增：render product
        self.setup_cameras()

        # 深度内参
        self._depth_intrin = None
        self._detection_initialized = False

        # 标定矩阵
        self.transformation_matrix = None

        # 边缘数据文件路径（默认值，会被 set_edges_data_file 覆盖）
        self.edges_data_file = os.path.join(WORKSPACE_PATH, 'slam/edges_data.json')
        
        # 加载标定数据和导航点数据
        self.load_calibration_data()
        self.saved_navigation_poses = self.load_and_convert_navigation_points()
        self.print_loaded_navigation_data()
        
        # 线程锁
        self.lock = threading.Lock()
        
        # 检测队列（双线程架构，参考 fly_it.py）
        self._detection_queue = queue.Queue(maxsize=10)
        self._detection_result_queue = queue.Queue()
        self._detection_thread = None
        self._detection_thread_running = False
        
        # 巡逻状态（参考 fly_it.py）
        self.patrol_state = {
            "active": False,
            "current_point_idx": 0,
            "rotating": False,
            "rotation_start_yaw": None,
            "rotation_target_yaw": None,
            "last_capture_time": 0,
            "capture_interval": 0.5,  # 每0.5秒拍一次照
            "detected_objects": {},  # 存储检测到的物体和角点
        }
        
        print("✅ ScanWithEdgesClient 初始化完成")
    
    def setup_cameras(self):
        """设置RGB和深度相机（完全参考 fly_it.py）"""
        if Camera is None:
            print("❌ 无法导入相机模块")
            return

        try:
            # 创建RGB相机（与 fly_it.py 完全一致）
            self.rgb_camera = Camera(
                prim_path="/World/RGBCamera",
                position=np.array([0.0, 0.0, 0.1]),
                frequency=30,
                resolution=(1280, 720),
                orientation=rot_utils.euler_angles_to_quats(np.array([0, 0, 0]), degrees=True),
            )
            self.rgb_camera.initialize()

            # 使用 Replicator 创建 render product（与 fly_it.py 完全一致）
            render_product = rep.create.render_product(self.rgb_camera.prim_path, (1280, 720))

            # RGB annotator（与 fly_it.py 完全一致）
            rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb_annotator.attach(render_product)

            # 深度 annotator（distance_to_image_plane）（与 fly_it.py 完全一致）
            self.depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth_annotator.attach(render_product)

            # 深度相机与RGB相机共用（与 fly_it.py 完全一致）
            self.depth_camera = self.rgb_camera

            # 设置裁剪范围（与 fly_it.py 完全一致）
            self.rgb_camera.set_clipping_range(0.1, 100.0)

            print("✅ 相机初始化成功（完全参考 fly_it.py）")
        except Exception as e:
            print(f"❌ 相机初始化失败: {e}")
            import traceback
            traceback.print_exc()

    def update_camera_poses(self):
        """同步机载相机位姿（与 fly_it.py 完全一致）"""
        try:
            pos = self.controller.last_active_position
            rot = self.controller.last_active_rotation
            cam_offset = np.array([0.0, 0.0, 0.25])  # 相机在机器人上方 0.25m

            # 更新机载相机
            if self.rgb_camera is not None:
                self.rgb_camera.set_world_pose(position=pos + cam_offset, orientation=rot)
            if self.depth_camera is not None:
                self.depth_camera.set_world_pose(position=pos + cam_offset, orientation=rot)
        except Exception:
            pass

    def set_edges_data_file(self, scene_asset_path):
        """根据场景文件名设置边缘数据保存路径"""
        # 提取房间名（从路径中获取文件名，去掉扩展名）
        # 例如: /path/to/fnroom1.usd -> fnroom1
        room_name = os.path.splitext(os.path.basename(scene_asset_path))[0]
        # 获取脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # 设置边缘数据文件路径
        self.edges_data_file = os.path.join(script_dir, f"{room_name}_edge.json")
        print(f"✅ 边缘数据将保存到: {self.edges_data_file}")

    ####################################################################
    # 导航相关方法
    ####################################################################
    
    def load_calibration_data(self):
        """加载标定矩阵数据"""
        try:
            if not os.path.exists(CALIBRATION_FILE):
                print(f"❌ 标定文件不存在: {CALIBRATION_FILE}")
                print("   请先运行 calibration_to_isaasim.py 进行坐标标定！")
                return False
            
            with open(CALIBRATION_FILE, 'r') as f:
                data = json.load(f)
            
            self.transformation_matrix = np.array(data["transformation_matrix"])
            
            print("\n" + "="*70)
            print("📐 标定数据加载成功")
            print("="*70)
            print(f"缩放因子: {data['scale']:.6f}")
            print(f"旋转角度: {data['rotation_angle_deg']:.2f}°")
            print(f"平移向量: ({data['translation'][0]:.4f}, {data['translation'][1]:.4f})")
            print("="*70 + "\n")
            return True
            
        except Exception as e:
            print(f"❌ 加载标定数据失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def transform_map_to_sim(self, map_x, map_y, z=0.3):
        """
        将地图坐标转换为仿真坐标
        
        Args:
            map_x, map_y: 地图物理坐标
            z: 高度（默认0.3，机器人飞行高度）
        
        Returns:
            np.array: 仿真坐标 [x, y, z]
        """
        if self.transformation_matrix is None:
            print("❌ 标定矩阵未加载")
            return None
        
        # 构建齐次坐标
        map_point_homo = np.array([map_x, map_y, 0.0, 1.0])
        
        # 应用变换
        sim_point_homo = self.transformation_matrix @ map_point_homo
        sim_point = sim_point_homo[:3]
        sim_point[2] = z  # 设置飞行高度
        
        return sim_point
    
    def load_and_convert_navigation_points(self):
        """加载原始导航点并转换为仿真坐标"""
        try:
            if not os.path.exists(NAVIGATION_POINTS_PHYSICAL_FILE):
                print(f"❌ 导航点文件不存在: {NAVIGATION_POINTS_PHYSICAL_FILE}")
                print("   请先运行地图生成程序生成导航点！")
                return {}
            
            if self.transformation_matrix is None:
                print("❌ 标定矩阵未加载，无法转换坐标")
                return {}
            
            # 读取原始地图坐标
            map_points = []
            with open(NAVIGATION_POINTS_PHYSICAL_FILE, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    try:
                        # 解析 "x: -3.3, y: -2.35" 格式
                        parts = line.split(',')
                        x_str = parts[0].split(':')[1].strip()
                        y_str = parts[1].split(':')[1].strip()
                        x = float(x_str)
                        y = float(y_str)
                        map_points.append((x, y))
                    except Exception as e:
                        print(f"⚠️  解析导航点失败: {line}, 错误: {e}")
                        continue
            
            if len(map_points) == 0:
                print(f"❌ 文件 {NAVIGATION_POINTS_PHYSICAL_FILE} 中没有有效的导航点")
                return {}
            
            print(f"\n✅ 读取到 {len(map_points)} 个原始导航点")
            
            # 转换为仿真坐标
            poses = {}
            for i, (map_x, map_y) in enumerate(map_points):
                sim_point = self.transform_map_to_sim(map_x, map_y, z=0.3)
                
                if sim_point is None:
                    continue
                
                pose_name = f"point_{i+1}"
                poses[pose_name] = {
                    "position": {
                        "x": float(sim_point[0]),
                        "y": float(sim_point[1]),
                        "z": float(sim_point[2])
                    },
                    "orientation": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "w": 1.0
                    },
                    "original_map_coords": {
                        "x": float(map_x),
                        "y": float(map_y)
                    }
                }
            
            print(f"✅ 成功转换 {len(poses)} 个导航点")
            return poses
            
        except Exception as e:
            print(f"❌ 加载和转换导航点失败: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def print_loaded_navigation_data(self):
        """打印加载的所有数据"""
        print("\n" + "=" * 70)
        print("导航点数据（地图坐标 → 仿真坐标）")
        print("=" * 70)
        for pose_name, pose_data in self.saved_navigation_poses.items():
            if 'original_map_coords' in pose_data:
                map_x = pose_data['original_map_coords']['x']
                map_y = pose_data['original_map_coords']['y']
                print(f"{pose_name}: 地图({map_x:.2f}, {map_y:.2f}) → "
                      f"仿真({pose_data['position']['x']:.2f}, "
                      f"{pose_data['position']['y']:.2f}, "
                      f"{pose_data['position']['z']:.2f})")
            else:
                print(f"{pose_name}: 仿真坐标({pose_data['position']['x']:.2f}, "
                      f"{pose_data['position']['y']:.2f}, {pose_data['position']['z']:.2f})")
        print("=" * 70 + "\n")
    
    def navigate_to_pose(self, pose_name):
        """导航到指定位姿（立即设置位置，无需等待）"""
        if pose_name not in self.saved_navigation_poses:
            print(f"❌ 位姿 {pose_name} 不存在！")
            return False
        
        pose_data = self.saved_navigation_poses[pose_name]
        
        print(f"\n{'='*50}")
        print(f"导航到: {pose_name}")
        print(f"目标坐标: ({pose_data['position']['x']:.2f}, "
              f"{pose_data['position']['y']:.2f}, {pose_data['position']['z']:.2f})")
        
        if 'original_map_coords' in pose_data:
            print(f"原始地图坐标: ({pose_data['original_map_coords']['x']:.2f}, "
                  f"{pose_data['original_map_coords']['y']:.2f})")
        print(f"{'='*50}")
        
        # 提取位置和旋转
        target_position = np.array([
            pose_data['position']['x'],
            pose_data['position']['y'],
            pose_data['position']['z']
        ])
        
        target_rotation = np.array([
            pose_data['orientation']['x'],
            pose_data['orientation']['y'],
            pose_data['orientation']['z'],
            pose_data['orientation']['w']
        ])
        
        # 移动机器人（瞬移）
        success = self.controller.move_to_position(target_position, target_rotation)

        # ✅ 关键：导航后更新相机位姿（与 fly_it.py 一致）
        if success:
            self.update_camera_poses()
            print(f"✅ 成功到达 {pose_name}")
            return True
        else:
            print(f"❌ 导航失败: {pose_name}")
            return False
    
    def get_current_pose(self):
        """获取机器人当前位姿"""
        self.controller.update_pose()
        return self.controller.last_active_position, self.controller.last_active_rotation
    
    ####################################################################
    # 相机和物体识别相关方法
    ####################################################################
    
    def get_intrinsics_from_camera(self):
        """从相机获取内参"""
        if self.rgb_camera is None:
            return None
        
        try:
            # 获取相机参数
            focal_length = self.rgb_camera.get_focal_length()
            h_aperture = self.rgb_camera.get_horizontal_aperture()
            v_aperture = self.rgb_camera.get_vertical_aperture()
            
            # 分辨率
            width, height = 1280, 720
            
            # 计算焦距（像素）
            fx = (focal_length * width) / h_aperture
            fy = (focal_length * height) / v_aperture
            
            # 主点（通常在图像中心）
            ppx = width / 2.0
            ppy = height / 2.0
            
            return DepthIntrin(fx, fy, ppx, ppy, width, height)
        except Exception as e:
            print(f"❌ 获取相机内参失败: {e}")
            # 返回默认值
            return DepthIntrin(525.0, 525.0, 640.0, 360.0, 1280, 720)
    
    def init_detection(self):
        """初始化检测系统"""
        if self._detection_initialized:
            return
        
        self._depth_intrin = self.get_intrinsics_from_camera()
        self._detection_initialized = True
        
        print("\n" + "=" * 70)
        print("📷 相机内参")
        print("=" * 70)
        print(f"分辨率: {self._depth_intrin.width} x {self._depth_intrin.height}")
        print(f"焦距: fx={self._depth_intrin.fx:.2f}, fy={self._depth_intrin.fy:.2f}")
        print(f"主点: cx={self._depth_intrin.ppx:.2f}, cy={self._depth_intrin.ppy:.2f}")
        print("=" * 70 + "\n")
    
    def capture_image_and_depth(self):
        """拍摄RGB和深度图像（不保存，返回内存中的数据）"""
        if self.rgb_camera is None:
            print("❌ 相机未初始化")
            return None, None

        try:
            # 更新相机
            self.rgb_camera.get_current_frame()
            rgba = self.rgb_camera.get_rgba()

            if rgba is None:
                print("❌ 无法获取 RGBA 图像")
                return None, None

            # 转换图像格式
            if rgba.dtype == np.float32 or rgba.dtype == np.float64:
                rgb = (rgba[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)
            else:
                rgb = rgba[:, :, :3].astype(np.uint8)

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # 获取深度图（使用 annotator）
            depth_mm = self._capture_depth_mm()

            return bgr, depth_mm

        except Exception as e:
            print(f"❌ 拍摄图像失败: {e}")
            return None, None

    def _capture_depth_mm(self):
        """获取深度图（参考 fly_it.py）"""
        try:
            if self.depth_annotator is not None:
                depth_data = self.depth_annotator.get_data()
                depth = np.array(depth_data, dtype=np.float32)
            else:
                # 回退到使用 camera 的 get_depth 方法
                depth_data = self.rgb_camera.get_depth()
                if depth_data is not None:
                    depth = np.array(depth_data, dtype=np.float32)
                else:
                    depth = np.full((720, 1280), 5.0, dtype=np.float32)
        except Exception:
            depth = np.full((720, 1280), 5.0, dtype=np.float32)

        # 处理深度数据
        depth = np.nan_to_num(depth, nan=100.0, posinf=100.0, neginf=0.0)
        depth = np.clip(depth, 0.05, 100.0)

        if depth.ndim > 2:
            depth = depth[:, :, 0] if depth.shape[2] > 0 else depth.squeeze()

        return (depth * 1000.0).astype(np.uint16)  # 转换为毫米
    
    def visualize_cls_mask_on_image(self, cls_mask_list, color_image, save_path):
        """在图像上可视化识别的物体掩码"""
        visualization_image = color_image.copy()
        
        def random_color():
            return [random.randint(0, 255) for _ in range(3)]
        
        for cls_name, mask_coords in cls_mask_list:
            mask_coords = np.array(mask_coords, dtype=np.int32)
            color = random_color()
            
            # 填充掩码区域
            cv2.fillPoly(visualization_image, [mask_coords], color)
            
            # 添加类别标签
            min_x = np.min(mask_coords[:, 0])
            min_y = np.min(mask_coords[:, 1])
            text_x = min_x + 10
            text_y = min_y + 10
            
            cv2.putText(visualization_image, cls_name, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # 保存可视化图像
        cv2.imwrite(save_path, visualization_image)
        print(f"✅ 可视化图像已保存: {save_path}")
    
    def extract_depth_from_mask(self, cls_mask_list, depth_image):
        """
        从掩码中提取深度信息和边缘点
        
        修正版：为机器人巡航生成正确的矩形角点
        1. 计算物体中心
        2. 估算物体实际尺寸（基于2D边界框和深度）
        3. 在相机坐标系中生成矩形角点
        """
        
        def compute_center_from_mask(mask_coords, image_shape):
            """计算掩码的中心点"""
            h, w = image_shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(mask_coords, dtype=np.int32)], 1)
            
            dist_transform = cv2.distanceTransform(mask, distanceType=cv2.DIST_L2, maskSize=5)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist_transform)
            center_x, center_y = max_loc
            
            return center_x, center_y
        
        def get_bounding_box(mask_coords):
            """计算掩码的2D边界框"""
            mask_coords = np.array(mask_coords, dtype=np.int32)
            min_x = np.min(mask_coords[:, 0])
            max_x = np.max(mask_coords[:, 0])
            min_y = np.min(mask_coords[:, 1])
            max_y = np.max(mask_coords[:, 1])
            return min_x, min_y, max_x, max_y
        
        cls_depth_dict = {}
        
        for cls_name, mask_coords in cls_mask_list:
            mask_coords = np.array(mask_coords)
            
            # 计算2D边界框
            min_x, min_y, max_x, max_y = get_bounding_box(mask_coords)
            bbox_width_px = max_x - min_x
            bbox_height_px = max_y - min_y
            
            if bbox_width_px <= 0 or bbox_height_px <= 0:
                continue
            
            # 计算中心点
            center_x, center_y = compute_center_from_mask(mask_coords, depth_image.shape)
            
            # 获取中心点深度（使用掩码区域内的中位数深度）
            h, w = depth_image.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(mask_coords, dtype=np.int32)], 1)
            mask_depths = depth_image[mask > 0]
            valid_mask_depths = mask_depths[mask_depths > 0]
            center_depth = np.median(valid_mask_depths) if len(valid_mask_depths) > 0 else 0
            
            if center_depth <= 0:
                continue
            
            # 估算物体在相机坐标系中的实际尺寸
            # 使用针孔相机模型: real_size = pixel_size * depth / focal_length
            if self._depth_intrin is None:
                continue
                
            depth_m = center_depth / 1000.0
            
            # 物体实际宽度和高度（米）
            real_width = bbox_width_px * depth_m / self._depth_intrin.fx
            real_height = bbox_height_px * depth_m / self._depth_intrin.fy
            
            # 添加边距（10%）确保巡航区域完全覆盖物体
            margin = 0.1
            half_size_x = real_width / 2.0 * (1 + margin)
            half_size_y = real_height / 2.0 * (1 + margin)
            
            # 计算中心点的相机坐标
            center_co2 = self.convert_to_camera_coordinate(center_depth, center_x, center_y)
            if center_co2 is None:
                continue
            
            cx_cam, cy_cam, cz_cam = center_co2
            
            # 生成四个角点的相机坐标（以中心为原点的矩形）
            # 角点顺序：左上、右上、右下、左下
            edge_points_3d = [
                (cx_cam - half_size_x, cy_cam + half_size_y, cz_cam),  # 左上
                (cx_cam + half_size_x, cy_cam + half_size_y, cz_cam),  # 右上
                (cx_cam + half_size_x, cy_cam - half_size_y, cz_cam),  # 右下
                (cx_cam - half_size_x, cy_cam - half_size_y, cz_cam),  # 左下
            ]
            
            # 原始2D边界框角点（用于可视化）
            bbox_corners = [
                (min_x, min_y),  # 左上
                (max_x, min_y),  # 右上
                (max_x, max_y),  # 右下
                (min_x, max_y),  # 左下
            ]
            
            if cls_name not in cls_depth_dict:
                cls_depth_dict[cls_name] = []
            
            cls_depth_dict[cls_name].append({
                "depth": center_depth,
                "center": (center_x, center_y),
                "center_co2": center_co2.tolist(),
                "edge_points": edge_points_3d,
                "bbox_corners": bbox_corners,
                "size_m": [real_width, real_height]
            })
            
            print(f"   ✅ {cls_name}: 中心=({center_x:.0f}, {center_y:.0f})px, 尺寸=({real_width:.2f}x{real_height:.2f})m")
        
        return cls_depth_dict

    
    def convert_to_camera_coordinate(self, depth, pixel_x, pixel_y):
        """将像素坐标和深度转换为相机坐标系"""
        if self._depth_intrin is None:
            return None
        
        # 将深度从毫米转换为米
        depth_m = depth / 1000.0
        
        # 使用内参进行去投影
        z_cam = depth_m
        x_cam = (pixel_x - self._depth_intrin.ppx) * z_cam / self._depth_intrin.fx
        y_cam = -((pixel_y - self._depth_intrin.ppy) * z_cam / self._depth_intrin.fy)
        
        return np.array([x_cam, y_cam, z_cam])
    
    def camera_to_world(self, point_camera):
        """将相机坐标系转换为世界坐标系"""
        if self.rgb_camera is None:
            return None
        
        camera_position, camera_rotation = self.rgb_camera.get_world_pose()
        
        # ✅ 修复：Isaac Sim 四元数顺序是 [w, x, y, z]，scipy 需要 [x, y, z, w]
        from scipy.spatial.transform import Rotation as R
        # camera_rotation 格式: [w, x, y, z] -> scipy 需要 [x, y, z, w]
        r = R.from_quat([camera_rotation[1], camera_rotation[2], 
                         camera_rotation[3], camera_rotation[0]])
        point_world = r.apply(point_camera) + camera_position
        
        return point_world
    
    def process_objects_and_get_co2(self, cls_depth_dict):
        """
        处理物体并准备相机坐标数据
        
        注意：边缘点现在已经在 extract_depth_from_mask 中计算为相机坐标
        不需要再次转换
        """
        co2_dict = {}
        
        for cls_name, objects in cls_depth_dict.items():
            if cls_name not in COCO_CLASS_NAMES:
                continue
            
            co2_dict[cls_name] = []
            
            for idx, obj in enumerate(objects, start=1):
                center_x, center_y = obj["center"]
                avg_depth = obj["depth"]
                
                # 中心点的相机坐标已经在 extract_depth_from_mask 中计算
                center_co2 = obj.get("center_co2")
                if center_co2 is None:
                    # 兼容旧数据格式
                    center_co2 = self.convert_to_camera_coordinate(avg_depth, center_x, center_y)
                    if center_co2 is None:
                        continue
                    center_co2 = center_co2.tolist()
                
                # 边缘点现在已经是相机坐标格式 (x_cam, y_cam, z_cam)
                edge_co2_data = []
                for edge_point in obj["edge_points"]:
                    # 边缘点已经是相机坐标
                    if isinstance(edge_point, (list, tuple)) and len(edge_point) == 3:
                        edge_co2 = list(edge_point)
                        edge_co2_data.append({
                            "co2": edge_co2
                        })
                
                co2_dict[cls_name].append({
                    "object_id": idx,
                    "center": {"x": center_x, "y": center_y},
                    "depth": avg_depth,
                    "co2": center_co2,
                    "edge_points_co2": edge_co2_data,
                    "size_m": obj.get("size_m", [0, 0])
                })
        
        return co2_dict

    
    ####################################################################
    # 坐标转换和标记生成
    ####################################################################
    
    def quaternion_to_matrix(self, quat, translation=None):
        """将四元数转换为4x4变换矩阵
        
        注意：Isaac Sim 四元数顺序是 [w, x, y, z]
        """
        # ✅ 修复：Isaac Sim 四元数顺序是 [w, x, y, z]
        w, x, y, z = quat
        
        # 归一化四元数
        norm = np.sqrt(x*x + y*y + z*z + w*w)
        if norm != 0:
            x, y, z, w = x/norm, y/norm, z/norm, w/norm
        
        # 计算旋转矩阵元素
        xx, yy, zz = x*x, y*y, z*z
        xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z
        
        rotation_matrix = np.array([
            [1 - 2*(yy + zz),     2*(xy - wz),     2*(xz + wy), 0],
            [    2*(xy + wz), 1 - 2*(xx + zz),     2*(yz - wx), 0],
            [    2*(xz - wy),     2*(yz + wx), 1 - 2*(xx + yy), 0],
            [              0,               0,               0, 1]
        ])
        
        if translation is not None:
            rotation_matrix[:3, 3] = translation[:3]
        
        return rotation_matrix
    
    def convert_base_to_map_coordinate(self, base_x, base_y):
        """将基座标系坐标转换为地图坐标系"""
        obj_base_coordinate_homo = np.array([base_x, base_y, 0, 1])
        
        trans, rot = self.get_current_pose()
        
        T_map_to_base = self.quaternion_to_matrix(rot, trans)
        obj_map_coordinates_homo = T_map_to_base.dot(obj_base_coordinate_homo)
        obj_map_coordinates = obj_map_coordinates_homo[:3]
        
        return obj_map_coordinates[0], obj_map_coordinates[1]
    
    def get_and_update_object_id(self, cls_name):
        """获取并更新物体ID计数"""
        if os.path.exists(OBJECT_ID_COUNT_FILE):
            with open(OBJECT_ID_COUNT_FILE, 'r') as f:
                object_id_count = json.load(f)
            if cls_name in object_id_count:
                return object_id_count[cls_name]
        return 0
    
    def calculate_distance(self, center1, center2):
        """计算两个中心点之间的距离"""
        return math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def merge_similar_objects(self, result_dict, result_dict_new, threshold=1.0):
        """合并相似的物体（距离小于阈值）"""
        updates = []
        new_entries = []
        
        for new_key, new_value in result_dict_new.items():
            cls_prefix = new_key.rsplit('_', 1)[0]
            new_center = new_value['center']
            
            closest_distance = float('inf')
            closest_key = None
            
            # 查找相同类别中最近的物体
            for old_key in result_dict.keys():
                if old_key.startswith(cls_prefix + '_'):
                    old_center = result_dict[old_key]['center']
                    distance = self.calculate_distance(new_center, old_center)
                    
                    if distance < threshold and distance < closest_distance:
                        closest_distance = distance
                        closest_key = old_key
            
            if closest_key:
                # 更新为平均值
                old_center = result_dict[closest_key]['center']
                avg_center = [
                    (new_center[0] + old_center[0]) / 2,
                    (new_center[1] + old_center[1]) / 2
                ]
                updates.append((closest_key, avg_center, new_value['edges']))
            else:
                # 添加为新物体
                new_entries.append((new_key, new_value))
        
        # 应用更新
        for old_key, avg_center, new_edges in updates:
            result_dict[old_key]['center'] = avg_center
            # 合并边缘点
            result_dict[old_key]['edges'].update(new_edges)
        
        # 添加新物体
        for new_key, new_value in new_entries:
            result_dict[new_key] = new_value
        
        return result_dict
    
    def update_object_id_count(self, result_dict):
        """根据结果字典更新物体ID计数"""
        classes_max_id = {}
        
        for key in result_dict.keys():
            parts = key.rsplit('_', 1)
            if len(parts) == 2:
                cls_name, obj_id = parts
                try:
                    obj_id_int = int(obj_id)
                    if cls_name not in classes_max_id:
                        classes_max_id[cls_name] = obj_id_int
                    else:
                        classes_max_id[cls_name] = max(classes_max_id[cls_name], obj_id_int)
                except ValueError:
                    continue
        
        # 更新计数文件
        try:
            with open(OBJECT_ID_COUNT_FILE, 'r') as f:
                object_id_count = json.load(f)
        except FileNotFoundError:
            object_id_count = {}
        
        for cls_name, max_id in classes_max_id.items():
            object_id_count[cls_name] = max_id + 1
        
        with open(OBJECT_ID_COUNT_FILE, 'w') as f:
            json.dump(object_id_count, f, indent=4)
    
    def process_and_generate_markers(self, co2_dict):
        """处理物体并生成标记（包括边缘点）"""
        # 加载现有的扫描标记
        try:
            with open(SCAN_MARKERS_FILE, 'r') as f:
                result_dict = json.load(f)
        except FileNotFoundError:
            result_dict = {}
        
        result_dict_new = {}
        
        # 处理每个类别和物体
        for cls_name, objects in co2_dict.items():
            if cls_name not in COCO_CLASS_NAMES:
                continue
            
            current_object_id = self.get_and_update_object_id(cls_name)
            
            for obj in objects:
                co2 = obj["co2"]
                distance_forward = co2[0]
                distance_side = co2[1]
                
                # 过滤距离过远的物体
                if distance_forward > 3.5 or abs(distance_side) > 3.5:
                    continue
                
                object_name = f"{cls_name}_{current_object_id}"
                
                # 转换中心点到地图坐标
                map_x, map_y = self.convert_base_to_map_coordinate(co2[0], co2[1])
                
                result_dict_new[object_name] = {
                    'center': [map_x, map_y],
                    'edges': {}
                }
                
                print(f"✅ 添加物体: {object_name}, 中心: ({map_x:.2f}, {map_y:.2f})")
                
                # 处理边缘点（现在是2D边界框的4个角点）
                edge_points_co2 = obj.get('edge_points_co2', [])
                
                # 边界框角点已经是4个，无需再筛选
                # 角点顺序：左上、右上、右下、左下
                corner_names = ['corner_top_left', 'corner_top_right', 'corner_bottom_right', 'corner_bottom_left']
                
                edge_counter = 0
                for edge in edge_points_co2:
                    edge_co2 = edge['co2']
                    
                    # 转换边缘点到地图坐标
                    # edge_co2 格式是 [x_cam, y_cam, z_cam] 或 [x_cam, z_cam] (相机坐标系)
                    # convert_base_to_map_coordinate 期望 (forward, side) = (z_cam, x_cam)
                    if len(edge_co2) >= 3:
                        forward = edge_co2[2]  # z_cam = 前方深度
                        side = edge_co2[0]     # x_cam = 左右偏移
                    else:
                        forward = edge_co2[0]  # 兼容旧格式
                        side = edge_co2[1]
                    
                    edge_map_x, edge_map_y = self.convert_base_to_map_coordinate(
                        forward, side
                    )

                    
                    # 使用有意义的角点名称
                    edge_name = corner_names[edge_counter] if edge_counter < len(corner_names) else f"corner_{edge_counter}"
                    result_dict_new[object_name]['edges'][edge_name] = {
                        'x': edge_map_x,
                        'y': edge_map_y
                    }
                    
                    print(f"  └─ 角点 {edge_name}: ({edge_map_x:.2f}, {edge_map_y:.2f})")
                    edge_counter += 1
                
                current_object_id += 1
        
        # 合并相似物体
        result_dict = self.merge_similar_objects(result_dict, result_dict_new, threshold=1.0)
        
        # 保存结果
        with open(SCAN_MARKERS_FILE, 'w') as f:
            json.dump(result_dict, f, indent=4)
        
        # 更新ID计数
        self.update_object_id_count(result_dict)
        
        print(f"✅ 标记已保存到 {SCAN_MARKERS_FILE}")
        
        return result_dict
    
    ####################################################################
    # 检测线程管理（参考 fly_it.py）
    ####################################################################
    
    def start_detection_thread(self):
        """启动后台检测线程"""
        if self._detection_thread is not None and self._detection_thread.is_alive():
            print("检测线程已在运行")
            return
        
        self._detection_thread_running = True
        self._detection_thread = threading.Thread(target=self.detection_worker, daemon=True)
        self._detection_thread.start()
        print("✅ 检测线程已启动")
    
    def stop_detection_thread(self):
        """停止后台检测线程"""
        if self._detection_thread is None or not self._detection_thread.is_alive():
            return
        
        print("正在停止检测线程...")
        self._detection_thread_running = False
        
        # 发送退出信号
        try:
            self._detection_queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        
        # 等待线程结束
        self._detection_thread.join(timeout=3.0)
        print("✅ 检测线程已停止")
    
    def detection_worker(self):
        """后台检测线程工作函数（处理内存中的图像数据）"""
        print("✅ 检测线程开始工作")

        while self._detection_thread_running:
            try:
                task = self._detection_queue.get(timeout=1.0)

                if task is None:
                    break

                # 解包任务（内存中的图像数据）
                point_idx, image_id, bgr, depth_mm, timestamp = task

                print(f"🔍 [检测线程] 处理点位 {point_idx+1}, ID={image_id}")

                # 验证图片
                if bgr is None or bgr.size == 0:
                    print(f"❌ [检测线程] 图像数据无效")
                    self._detection_queue.task_done()
                    continue

                try:
                    # 将 numpy 数组编码为内存中的字节，传递给 API
                    import io
                    is_success, buffer = cv2.imencode(".jpg", bgr)
                    if not is_success:
                        print(f"❌ [检测线程] 图像编码失败")
                        self._detection_queue.task_done()
                        continue

                    # 调用识别API
                    result_json = requests.post(
                        RECOGNITION_URL,
                        files={'image': ('image.jpg', io.BytesIO(buffer.tobytes()), 'image/jpeg')},
                        timeout=30
                    ).json()

                    if result_json and 'cls_mask_list' in result_json:
                        cls_mask_list = result_json['cls_mask_list']

                        print(f"✅ [检测线程] 识别到 {len(cls_mask_list)} 个物体")

                        # 使用内存中的深度图
                        if depth_mm is not None:
                            cls_depth_dict = self.extract_depth_from_mask(cls_mask_list, depth_mm)

                            # 将结果放入结果队列
                            self._detection_result_queue.put({
                                "point_idx": point_idx,
                                "timestamp": timestamp,
                                "cls_depth_dict": cls_depth_dict,
                                "image_id": image_id
                            })
                        else:
                            print(f"⚠️ [检测线程] 深度图数据无效")

                except Exception as e:
                    print(f"❌ [检测线程] 识别出错: {e}")
                    import traceback
                    traceback.print_exc()

                self._detection_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ [检测线程] 错误: {e}")

        print("⏹️ 检测线程已停止")
    
    ####################################################################
    # 旋转和巡逻逻辑（参考 fly_it.py）
    ####################################################################
    
    def rotate_360_tick(self):
        """旋转360度（每帧调用，参考 fly_it.py）"""
        if not self.patrol_state["rotating"]:
            return True

        current_time = time.time()

        # 初始化下一次旋转时间
        if "next_rotate_time" not in self.patrol_state:
            self.patrol_state["next_rotate_time"] = current_time

        # 若当前时间尚未到"下一次旋转时间"，则不旋转
        if current_time < self.patrol_state["next_rotate_time"]:
            return False

        current_yaw = self.controller.euler_angles[2]
        start_yaw = self.patrol_state["rotation_start_yaw"]

        # 计算已旋转角度
        rotated = current_yaw - start_yaw

        # 完成360度
        if rotated >= 2 * np.pi:
            self.controller.euler_angles[2] = (self.controller.euler_angles[2] + np.pi) % (2 * np.pi) - np.pi
            self.patrol_state["rotating"] = False
            self.patrol_state.pop("next_rotate_time", None)

            print(f"   ✅ 旋转360°完成")

            # 更新位姿（使用 controller 的 euler_to_quaternion）
            quat = self.controller.euler_to_quaternion(*self.controller.euler_angles)
            self.controller.rotation = quat
            self.controller.last_active_rotation = quat
            self.robot.set_world_pose(self.controller.last_active_position, self.controller.last_active_rotation)

            # ✅ 关键：更新相机位姿
            self.update_camera_poses()

            return True

        # 每次旋转60度
        rotation_step = np.radians(60)
        self.controller.euler_angles[2] += rotation_step

        # 设置下一次可以旋转的时间（等待检测线程处理）
        self.patrol_state["next_rotate_time"] = current_time + 1.5

        # 旋转进度
        progress = (rotated / (2 * np.pi)) * 100
        print(f"   🔄 旋转进度: {progress:.0f}% ({np.degrees(rotated):.0f}°/360°)")

        # 更新位姿
        quat = self.controller.euler_to_quaternion(*self.controller.euler_angles)
        self.controller.rotation = quat
        self.controller.last_active_rotation = quat
        self.robot.set_world_pose(self.controller.last_active_position, self.controller.last_active_rotation)

        # ✅ 关键：每次旋转后更新相机位姿
        self.update_camera_poses()

        return False
    
    def patrol_update(self):
        """巡逻更新（每帧调用，参考 fly_it.py）"""
        if not self.patrol_state["active"]:
            return

        current_time = time.time()

        # 1. 旋转中
        if self.patrol_state["rotating"]:
            # 持续拍照
            if current_time - self.patrol_state["last_capture_time"] >= self.patrol_state["capture_interval"]:
                self.patrol_state["last_capture_time"] = current_time

                # 拍照并获取内存中的数据
                image_id, image_data = self.capture_and_save_image()

                if image_id is not None and image_data is not None:
                    point_idx = self.patrol_state["current_point_idx"]
                    bgr, depth_mm = image_data

                    try:
                        # 提交检测任务（传递内存中的图像数据）
                        self._detection_queue.put_nowait((point_idx, image_id, bgr, depth_mm, current_time))
                        print(f"📸 [旋转中] 已提交检测任务，点位 {point_idx+1}, ID={image_id}")
                    except queue.Full:
                        print(f"⚠️ 检测队列已满")

            # 检查检测结果
            try:
                result = self._detection_result_queue.get_nowait()

                point_idx = result["point_idx"]
                cls_depth_dict = result["cls_depth_dict"]

                # 转换到相机坐标系
                co2_dict = self.process_objects_and_get_co2(cls_depth_dict)

                # 生成标记（包括角点）
                if co2_dict:
                    self.process_and_generate_markers(co2_dict)

            except queue.Empty:
                pass

            # 执行旋转
            rotation_done = self.rotate_360_tick()
            if rotation_done:
                print(f"✅ 点位 {self.patrol_state['current_point_idx']+1} 扫描完成")
                self.go_to_next_point()

            return

        # 2. 导航中
        # 检查是否到达目标点
        # （简化版：直接设置位置）
        pass
    
    def go_to_next_point(self):
        """前往下一个导航点"""
        self.patrol_state["current_point_idx"] += 1
        
        if self.patrol_state["current_point_idx"] >= len(self.saved_navigation_poses):
            print("\n" + "="*70)
            print("✅ 所有导航点扫描完成！")
            print("="*70)
            self.patrol_state["active"] = False
            
            # 生成边缘数据文件
            print("\n生成边缘数据文件...")
            self.generate_edge_data()
            
            # 输出最终结果
            self.print_final_results()
            return
        
        # 导航到下一个点
        pose_name = list(self.saved_navigation_poses.keys())[self.patrol_state["current_point_idx"]]
        self.navigate_to_pose(pose_name)
        
        # 到达后开始旋转
        time.sleep(1.0)  # 等待稳定
        self.start_rotation_at_point()
    
    def start_rotation_at_point(self):
        """在当前点开始旋转扫描"""
        print(f"\n🔄 开始旋转360°扫描...")
        self.patrol_state["rotating"] = True
        self.patrol_state["rotation_start_yaw"] = self.controller.euler_angles[2]
        self.patrol_state["rotation_target_yaw"] = self.controller.euler_angles[2] + 2 * np.pi
        self.patrol_state["last_capture_time"] = 0
    
    def capture_and_save_image(self):
        """拍照并返回RGB和深度图（不保存到磁盘）"""
        if self.rgb_camera is None:
            return None, None

        try:
            # 更新相机
            self.rgb_camera.get_current_frame()
            rgba = self.rgb_camera.get_rgba()

            if rgba is None:
                return None, None

            # 转换图像格式
            if rgba.dtype == np.float32 or rgba.dtype == np.float64:
                rgb = (rgba[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)
            else:
                rgb = rgba[:, :, :3].astype(np.uint8)

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # 获取深度图（使用 annotator）
            depth_mm = self._capture_depth_mm()

            # 不保存到磁盘，返回内存中的数据
            # 使用唯一标识符代替文件路径
            import datetime
            now = datetime.datetime.now()
            timestamp_str = now.strftime('%Y%m%d_%H%M%S_') + f"{now.microsecond:06d}"

            point_idx = self.patrol_state["current_point_idx"]
            image_id = f'scan_p{point_idx+1}_{timestamp_str}'

            # 返回图像ID和实际数据
            return image_id, (bgr, depth_mm)

        except Exception as e:
            print(f"❌ 拍照失败: {e}")
            return None, None
    
    def print_final_results(self):
        """打印最终的角点数据"""
        try:
            with open(SCAN_MARKERS_FILE, 'r') as f:
                scan_markers = json.load(f)
        except FileNotFoundError:
            print("❌ 扫描结果文件不存在")
            return
        
        print("\n" + "="*70)
        print("📊 最终角点数据")
        print("="*70)
        
        corner_counter = 1
        
        for object_name, data in scan_markers.items():
            # 可以在这里打印物体信息，如果需要的话
            # print(f"\n🎯 {object_name}")
            
            if 'edges' in data and data['edges']:
                # 按照特定顺序或默认顺序遍历角点
                # 这里假设角点是从 visualizer/detector按顺序生成的，或者我们只关心存在即可
                # 如果需要特定顺序（如左上, 右上...），可以排序 keys
                
                # 为了保持确定性，我们可以尝试排序 keys，虽然 edges 是字典
                edge_keys = sorted(data['edges'].keys())
                
                for edge_name in edge_keys:
                    edge_data = data['edges'][edge_name]
                    x = edge_data['x']
                    y = edge_data['y']
                    
                    # 格式：角点1：物体=..., 角点=..., 坐标=(..., ...)
                    print(f"角点{corner_counter}：物体={object_name}, 角点={edge_name}, 坐标=({x:.2f}, {y:.2f})")
                    
                    corner_counter += 1
        
        print("="*70 + "\n")
    
    ####################################################################
    # 主要扫描流程
    ####################################################################
    
    def tinnel_slam(self, pose_name):
        """执行物体扫描和识别"""
        print(f"\n{'='*70}")
        print(f"开始 tinnel_slam: {pose_name}")
        print(f"{'='*70}")
        
        # 确保检测系统已初始化
        if not self._detection_initialized:
            self.init_detection()
        
        # 1. 拍摄图像
        color_image, depth_image = self.capture_image_and_depth()
        
        if color_image is None or depth_image is None:
            print("❌ 图像拍摄失败")
            return None
        
        # 保存图像
        import datetime
        now = datetime.datetime.now()
        timestamp = now.strftime('%Y%m%d_%H%M%S')
        image_path = f'scan_{pose_name}_{timestamp}.jpg'
        cv2.imwrite(image_path, color_image)
        print(f"✅ 图像已保存: {image_path}")
        
        # 2. 发送图像到识别服务
        try:
            with open(image_path, 'rb') as img_file:
                files = {'image': img_file}
                response = requests.post(RECOGNITION_URL, files=files, timeout=30)
            
            result = response.json()
            cls_mask_list = result.get('cls_mask_list', [])
            print(f"✅ 识别到 {len(cls_mask_list)} 个物体")
        except Exception as e:
            print(f"❌ 物体识别失败: {e}")
            return None
        
        # 3. 可视化识别结果
        vis_path = f'vis_{pose_name}_{timestamp}.jpg'
        self.visualize_cls_mask_on_image(cls_mask_list, color_image, vis_path)
        
        # 4. 提取深度信息
        cls_depth_dict = self.extract_depth_from_mask(cls_mask_list, depth_image)
        
        # 5. 转换到相机坐标系
        co2_dict = self.process_objects_and_get_co2(cls_depth_dict)
        
        # 6. 生成标记（包括边缘点）
        result_dict = self.process_and_generate_markers(co2_dict)
        
        print(f"{'='*70}")
        print(f"tinnel_slam 完成: {pose_name}")
        print(f"{'='*70}\n")
        
        return result_dict
    
    def generate_edge_data(self):
        """生成边缘数据文件（从 scan_markers.json 提取边缘点）"""
        try:
            with open(SCAN_MARKERS_FILE, 'r') as f:
                scan_markers = json.load(f)
        except FileNotFoundError:
            print("❌ scan_markers.json 不存在")
            return
        
        edges_data = {}
        
        for object_name, data in scan_markers.items():
            if 'edges' in data and data['edges']:
                edges_data[object_name] = {
                    'center': data['center'],
                    'edges': data['edges']
                }
        
        # 保存边缘数据
        with open(self.edges_data_file, 'w') as f:
            json.dump(edges_data, f, indent=4)

        print(f"✅ 边缘数据已保存到 {self.edges_data_file}")
        print(f"✅ 共 {len(edges_data)} 个物体包含边缘点")
    
    def function_1_scan_all_and_generate_edges(self):
        """依次导航所有保存点并执行 tinnel_slam，最后生成边缘数据"""
        print("\n" + "="*70)
        print("开始巡逻扫描")
        print("="*70)
        print(f"将依次导航 {len(self.saved_navigation_poses)} 个点位\n")
        
        success_count = 0
        fail_count = 0
        
        for pose_name in self.saved_navigation_poses:
            print(f"\n{'─'*70}")
            print(f"[{success_count + fail_count + 1}/{len(self.saved_navigation_poses)}] 导航到点位: {pose_name}")
            print(f"{'─'*70}")
            
            success = self.navigate_to_pose(pose_name)
            
            if success:
                print("✅ 导航成功，开始扫描...")
                time.sleep(0.5)  # 等待机器人稳定
                
                try:
                    self.tinnel_slam(pose_name)
                    success_count += 1
                except Exception as e:
                    print(f"❌ 扫描失败: {e}")
                    import traceback
                    traceback.print_exc()
                    fail_count += 1
            else:
                print("❌ 导航失败，跳过该点")
                fail_count += 1
                continue
            
            # 更新仿真（与 fly_it.py 一致，先更新相机帧）
            for _ in range(5):
                # ✅ 更新相机帧（与 fly_it.py 一致）
                if self.rgb_camera is not None:
                    self.rgb_camera.get_current_frame()
                if self.depth_camera is not None:
                    self.depth_camera.get_current_frame()
                self.world.step(render=True)
        
        print("\n" + "="*70)
        print("巡逻扫描完成")
        print("="*70)
        print(f"成功: {success_count}, 失败: {fail_count}")
        
        # 生成最终的边缘数据
        print("\n生成边缘数据...")
        self.generate_edge_data()
        
        print("\n" + "="*70)
        print("全部任务完成")
        print("="*70 + "\n")


# ============ 主函数 ============
def main():
    """主函数"""
    print("\n" + "="*70)
    print("Isaac Sim 物体扫描和边缘点生成系统")
    print("="*70 + "\n")
    
    try:
        # ============ 资源路径配置（与 calibration_to_isaasim.py 一致）============
        bot_asset_path = "/home/user/sjj_ws/scene.usdc"
        scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom1.usd"
        bot_prim_path = "/World/Bot"
        scene_prim_path = "/World/Scene"
        
        # 创建世界
        world = World()
        
        # 添加光源（与 calibration_to_isaasim.py 一致）
        from omni.isaac.core.utils.prims import create_prim
        create_prim("/World/Light_1", "DistantLight", attributes={
            "inputs:intensity": 2e3,
            "inputs:color": (1.0, 1.0, 1.0)
        })
        
        # ============ 加载机器人和场景模型（与 calibration_to_isaasim.py 一致）============
        print("正在加载机器人模型...")
        add_reference_to_stage(bot_asset_path, bot_prim_path)
        print("正在加载场景模型...")
        add_reference_to_stage(scene_asset_path, scene_prim_path)
        
        # 创建机器人对象（不使用 world.scene.add，与 calibration_to_isaasim.py 一致）
        robot = Robot(prim_path=bot_prim_path, name="Bot")
        world.reset()
        robot.set_world_pose(np.array([0, 0, 0.3]), np.array([1, 0, 0, 0]))
        
        print("✅ 世界和机器人已加载")
        
        # 创建扫描客户端
        client = ScanWithEdgesClient(world, robot)

        # 设置边缘数据文件路径（根据场景文件名）
        client.set_edges_data_file(scene_asset_path)

        # ============ 键盘监听设置（与 calibration_to_isaasim.py 一致）============
        if KEYBOARD_AVAILABLE:
            def on_press(key):
                try:
                    with key_lock:
                        pressed_keys.add(key.char.lower())
                except AttributeError:
                    pass
            
            def on_release(key):
                try:
                    with key_lock:
                        pressed_keys.discard(key.char.lower())
                except AttributeError:
                    pass
            
            keyboard.Listener(on_press=on_press, on_release=on_release).start()
        
        # ============ 主循环：等待按下 T 键开始扫描 ============
        print("\n" + "=" * 70)
        print("🤖 Isaac Sim 物体扫描和边缘点生成系统")
        print("=" * 70)
        print("\n📋 工作流程:")
        print("   1️⃣  程序读取原始导航点（navigation_points_physical.txt）")
        print("   2️⃣  使用标定矩阵（calibration_data.json）转换坐标")
        print("   3️⃣  机器人依次飞到每个转换后的点进行扫描")
        print("   4️⃣  识别物体并生成边缘点数据")
        print("\n⚠️  前置条件:")
        print("   - 已运行 calibration_to_isaasim.py 完成坐标标定")
        print("   - 已生成 navigation_points_physical.txt 导航点文件")
        print(f"\n📊 当前状态:")
        print(f"   导航点数量: {len(client.saved_navigation_poses)} 个")
        print(f"   标定状态: {'✅ 已加载' if client.transformation_matrix is not None else '❌ 未加载'}")
        print("\n⏸️  场景已加载，请调整窗口尺寸...")
        print("🔑 按 T 键开始巡逻扫描")
        print("🔑 按 Q 键退出程序")
        print("=" * 70 + "\n")
        
        scan_started = False
        scan_completed = False
        last_key_time = {'t': 0, 'q': 0}
        key_debounce_interval = 0.5  # 500ms 防抖
        
        while simulation_app.is_running():
            current_time = time.time()

            # 获取当前按键
            with key_lock:
                current_keys = pressed_keys.copy()

            # 处理 T 键：开始扫描
            if 't' in current_keys and not scan_started:
                if current_time - last_key_time['t'] > key_debounce_interval:
                    print("\n✅ 检测到 T 键，开始执行巡逻扫描！\n")
                    scan_started = True
                    last_key_time['t'] = current_time

                    # 启动检测线程
                    client.start_detection_thread()

                    # 开始巡逻扫描
                    if len(client.saved_navigation_poses) > 0:
                        client.patrol_state["active"] = True
                        client.patrol_state["current_point_idx"] = 0

                        # 导航到第一个点
                        pose_name = list(client.saved_navigation_poses.keys())[0]
                        client.navigate_to_pose(pose_name)

                        # 等待稳定后开始旋转
                        for _ in range(10):
                            world.step(render=True)

                        client.start_rotation_at_point()

                        print("✅ 巡逻任务已启动")
                    else:
                        print("❌ 没有可用的导航点")
                        scan_started = False

            # 处理 Q 键：退出程序
            if 'q' in current_keys:
                if current_time - last_key_time['q'] > key_debounce_interval:
                    print("\n✅ 检测到 Q 键，退出程序...")
                    break

            # 更新巡逻状态
            if scan_started and client.patrol_state["active"]:
                client.patrol_update()

            # 检查巡逻是否完成
            if scan_started and not scan_completed and not client.patrol_state["active"]:
                scan_completed = True
                print("\n" + "=" * 70)
                print("✅ 扫描完成！")
                print("🔑 按 Q 键退出程序")
                print("=" * 70 + "\n")

                # 停止检测线程
                client.stop_detection_thread()

            # ✅ 更新相机帧（参考 fly_it.py）
            if client.rgb_camera is not None:
                client.rgb_camera.get_current_frame()
            if client.depth_camera is not None:
                client.depth_camera.get_current_frame()

            # 仿真步进（保持场景渲染）
            world.step(render=True)
        
        print("\n✅ 程序执行完毕")
        
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 确保检测线程被停止
        if 'client' in locals():
            client.stop_detection_thread()
        simulation_app.close()


if __name__ == '__main__':
    main()