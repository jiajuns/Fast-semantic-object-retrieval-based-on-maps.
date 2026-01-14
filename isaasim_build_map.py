
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import omni.isaac.core.utils.stage as stage_utils
import omni.isaac.core.utils.prims as prims_utils
from omni.isaac.core.utils.prims import create_prim
from omni.isaac.core import SimulationContext
from omni.isaac.core.articulations import Articulation
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core import World
from omni.isaac.motion_generation import RmpFlow, ArticulationMotionPolicy
from omni.isaac.core.objects import DynamicCuboid, VisualCuboid
from omni.isaac.franka.controllers.rmpflow_controller import RMPFlowController
from omni.isaac.core.prims import XFormPrim
from omni.isaac.core.robots import Robot
import omni.kit.viewport.utility as vp_utility
from omni.isaac.core.utils.rotations import euler_angles_to_quat

# Isaac Sim imports
import omni
import omni.replicator.core as rep
from isaacsim.core.utils.extensions import enable_extension
import omni.graph.core as og
import usdrt.Sdf
from pxr import Gf, Usd, UsdGeom
from omni.kit.viewport.utility import get_active_viewport
import cv2
import os  # <<< 修复 NameError: os 未定义
import requests
import json  # <<< 补充 json 导入

# 🗑️ 分割窗口变量已移除（不再需要）
# _cv_seg_window_inited = False
# 检测是否有 DISPLAY 环境（无显示时禁用 imshow，防止 Xlib 相关段错误）
_DISPLAY_AVAILABLE = bool(os.environ.get('DISPLAY'))

# ---------------- 安全导入相机与旋转工具，提供回退实现 ----------------
try:
    from isaacsim.sensors.camera import Camera  # 原路径
except Exception:
    try:
        from omni.isaac.sensor import Camera  # 新版扩展路径
    except Exception:
        class _DummyCamera:
            def __init__(self, *a, **k): pass
            def initialize(self): pass
            def get_resolution(self): return (640,480)
            def get_focal_length(self): return 35.0
            def get_horizontal_aperture(self): return 36.0
            def get_vertical_aperture(self): return 24.0
            def get_current_frame(self): pass
            def get_rgba(self): return np.zeros((480,640,4), dtype=np.float32)
            def set_world_pose(self, *a, **k): pass
            def add_depth_to_frame(self): pass
            def add_distance_to_image_plane_to_frame(self): pass
            def set_clipping_range(self, *a, **k): pass
        Camera = _DummyCamera
        # print('⚠️ Camera 模块不可用，使用 _DummyCamera 回退。')

try:
    import isaacsim.core.utils.numpy.rotations as rot_utils
except Exception:
    class _RotUtils:
        @staticmethod
        def euler_angles_to_quats(eulers, degrees=False):
            import numpy as _np
            eulers = _np.array(eulers, dtype=_np.float64)
            if eulers.ndim == 1:
                eulers = eulers.reshape(1, -1)
            if degrees:
                eulers = _np.deg2rad(eulers)
            quats = []
            for r, p, y in eulers:
                cy, sy = _np.cos(y * 0.5), _np.sin(y * 0.5)
                cp, sp = _np.cos(p * 0.5), _np.sin(p * 0.5)
                cr, sr = _np.cos(r * 0.5), _np.sin(r * 0.5)
                qw = cr * cp * cy + sr * sp * sy
                qx = sr * cp * cy - cr * sp * sy
                qy = cr * sp * cy + sr * cp * sy
                qz = cr * cp * sy - sr * sp * cy
                quats.append([qx, qy, qz, qw])
            return _np.array(quats, dtype=_np.float64)
    rot_utils = _RotUtils()
    # print('ℹ️ 使用回退 rot_utils 实现。')

import random
import time
import numpy as np
import warnings
# 确保 DummyCamera 定义中使用的 np 已导入；将其上移不再报未定义
# 键盘与 carb 安全导入
try:
    from pynput import keyboard
except Exception:
    keyboard = None
    # print('⚠️ pynput 未安装，键盘控制禁用。')
# 新增：统一开关以彻底禁用键盘监听，避免 Xlib/record 段错误
ENABLE_KEYBOARD_LISTENER = True  # 改为 True 以允许 pynput 监听；仍有 carb 回退
try:
    import carb
except Exception:
    carb = None

import threading
import cv2
import requests

warnings.filterwarnings("ignore")

# 启用ROS2桥接扩展
enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

# 路径定义
#bot_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/delta_drone.usd"
#bot_asset_path = "/home/user/sjj_ws/Crazyflie/cf2x.usd"
bot_asset_path = "/home/user/sjj_ws/scene.usdc"
#scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom1.usd"
#scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom3.usd"
scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom5.usd"
#scene_asset_path = "/home/user/smw/Simple_Warehouse/full_warehouse.usd"
bot_prim_path = "/World/Bot"
scene_prim_path = "/World/Scene"
gripper_prim_path = "/World/Bot/__31_cf2_delta_robot_fixed_finger_23_6_2/end_effector"
target_prim_path_list = [
    "/World/Scene/Medkit_06/Meshes/Sketchfab_model/_2f4b76aa70e4a269af1f22454fadaa0_fbx/RootNode/Cube/Cube_MedKit_0/Cube_MedKit_0",
    "/World/Scene/Medkit_08/Meshes/Sketchfab_model/_2f4b76aa70e4a269af1f22454fadaa0_fbx/RootNode/Cube/Cube_MedKit_0/Cube_MedKit_0"
]

# 键盘监听（仅在有 DISPLAY 且 pynput 可用时启用，避免段错误）
pressed_keys = set()
lock = threading.Lock()

if _DISPLAY_AVAILABLE and keyboard is not None and ENABLE_KEYBOARD_LISTENER:
    def on_press(key):
        try:
            with lock:
                pressed_keys.add(key.char.upper())
        except AttributeError:
            pass

    def on_release(key):
        try:
            with lock:
                pressed_keys.discard(key.char.upper())
        except AttributeError:
            pass

    try:
        keyboard.Listener(on_press=on_press, on_release=on_release).start()
    except Exception:
        pass
else:
    # print('ℹ️ 键盘监听已禁用（无 DISPLAY 或 pynput 不可用）')
    pass

class DroneController:
    def __init__(self, bot, move_step=0.1, rot_step_deg=2.0):
        self.bot = bot
        # 仅保留无人机本体与姿态控制
        self.position, self.rotation = bot.get_world_pose()
        self.euler_angles = np.array([0.0, 0.0, 0.0])
        self.move_step = move_step
        self.rot_step = np.radians(rot_step_deg)
        self.propeller_indices = np.array([3, 4, 5, 6])  # 桨叶关节索引
        self.propeller_angle = 0.0
        self.start_time = time.time()
        self.last_active_position = np.array(self.position)
        self.last_active_rotation = np.array(self.rotation)

        # 自动导航状态
        self.auto_nav = {"active": False, "p0": None, "p1": None, "t0": 0.0, "t_total": 10.0, "eps": 0.02}

        # 对点导航状态（移除深度避障参数）
        self.point_nav_active = False
        self.point_nav_target = None
        self.point_nav_arrive_eps = 0.12       # 到达判定阈值 (m)
        self.auto_face_motion = True

    # ================== 对点导航接口 ==================
    def set_point_nav_target(self, target_xyz):
        """设置一个新的对点导航目标并启动导航。target_xyz: (x,y,z) 度量单位米。"""
        if target_xyz is None:
            return
        self.point_nav_target = np.array(target_xyz, dtype=np.float64)
        self.point_nav_active = True

    def cancel_point_nav(self):
        if self.point_nav_active:
            # print("[导航] 已取消当前对点导航。")
            pass
        self.point_nav_active = False
        self.point_nav_target = None

    def _point_nav_tick(self):  # 移除 depth_mm 参数
        """在 update 中被调用的单步对点导航 + 简易避障。"""
        if not self.point_nav_active or self.point_nav_target is None:
            return False
        curr = self.last_active_position.copy()
        diff = self.point_nav_target - curr
        dist = float(np.linalg.norm(diff))
        if dist <= self.point_nav_arrive_eps:
            # print(f"[导航] 到达目标点 {self.point_nav_target} (距离 {dist:.3f} m)")
            self.cancel_point_nav()
            return True

        dir_vec = diff / max(dist, 1e-6)

        step = self.move_step
        advance_vec = dir_vec * step
        if np.linalg.norm(advance_vec) > dist:
            advance_vec = diff
        new_pos = curr + advance_vec

        # 应用位置
        self.last_active_position = new_pos
        self.position = new_pos
        # 自动对齐朝向：使用实际水平运动向量，而非目标 diff（这样侧移/绕障也同步相机）
        if self.auto_face_motion:
            horiz = advance_vec.copy(); horiz[2] = 0.0
            if np.linalg.norm(horiz) > 1e-6:
                desired_yaw = np.arctan2(horiz[1], horiz[0])
                dyaw = desired_yaw - self.euler_angles[2]
                dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
                # 点导航阶段稍微快一点跟随
                self.euler_angles[2] += np.clip(dyaw, -0.08, 0.08)
        quat = self.euler_to_quaternion(*self.euler_angles)
        self.rotation = quat
        self.last_active_rotation = quat
        return False

    def update(self, keys):  # 移除 depth_mm 参数
        pos_updated = False
        desired_pos = self.last_active_position.copy()
        # 对点导航优先（已无避障逻辑）
        if self.point_nav_active:
            self._point_nav_tick()
            self.bot.set_world_pose(self.last_active_position, self.last_active_rotation)
            # 螺旋桨动画 + 相机更新
            tnow = time.time() - self.start_time
            self.propeller_angle = np.pi/2 * np.sin(40 * tnow)
            try:
                self.bot.set_joint_positions(positions=np.array([self.propeller_angle]*4, dtype=np.float32), joint_indices=self.propeller_indices)
            except Exception:
                pass
            self.update_camera_poses()
            return  # 直接返回，避免与原 auto_nav/手动冲突
        # 自动导航插值
        if self.auto_nav['active']:
            t = (time.time() - self.auto_nav['t0']) / self.auto_nav['t_total']
            s = self._smoothstep(t)
            p = (1 - s) * self.auto_nav['p0'] + s * self.auto_nav['p1']
            desired_pos = p
            pos_updated = True
            if np.linalg.norm(self.auto_nav['p1'] - p) <= self.auto_nav.get('eps', 0.02) or t >= 1.0:
                desired_pos = self.auto_nav['p1']
                self.auto_nav['active'] = False
                # print('自动导航完成')
        else:
            # 手动键盘控制（改为世界坐标系直接操作，与 slam.py 一致）
            # W/S: X轴移动, A/D: Y轴移动, I/K: Z轴移动, J/L: Yaw旋转
            if 'W' in keys: 
                desired_pos[0] -= self.move_step
                pos_updated = True
            if 'S' in keys: 
                desired_pos[0] += self.move_step
                pos_updated = True
            if 'A' in keys: 
                desired_pos[1] -= self.move_step
                pos_updated = True
            if 'D' in keys: 
                desired_pos[1] += self.move_step
                pos_updated = True
            if 'I' in keys: 
                desired_pos[2] += self.move_step
                pos_updated = True
            if 'K' in keys: 
                desired_pos[2] -= self.move_step
                pos_updated = True
            if 'J' in keys: 
                self.euler_angles[2] -= self.rot_step
                pos_updated = True
            if 'L' in keys: 
                self.euler_angles[2] += self.rot_step
                pos_updated = True
        quat = self.euler_to_quaternion(*self.euler_angles)
        if pos_updated:
            self.position = desired_pos
            self.rotation = quat
            self.last_active_position = desired_pos.copy()
            self.last_active_rotation = quat.copy()
        # 应用姿态
        self.bot.set_world_pose(self.last_active_position, self.last_active_rotation)
        # 螺旋桨简易动画
        tnow = time.time() - self.start_time
        self.propeller_angle = np.pi/2 * np.sin(40 * tnow)
        try:
            self.bot.set_joint_positions(positions=np.array([self.propeller_angle]*4, dtype=np.float32), joint_indices=self.propeller_indices)
        except Exception:
            pass
        self.update_camera_poses()

    @staticmethod
    def _smoothstep(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3 - 2 * x)

    @staticmethod
    def euler_to_quaternion(roll, pitch, yaw):
        cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
        cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
        cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
        return np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy
        ], dtype=np.float64)

    # ---------------- 新增：相机与雷达姿态更新（避免 AttributeError，静默安全） ----------------
    def update_camera_poses(self):
        """同步机载 RGB/Depth 相机、雷达并调用第三人称追踪相机更新。"""
        global rgb_camera, depth_camera, chase_camera, lidar, _viewport_chase_set
        try:
            if '_viewport_chase_set' not in globals():
                _viewport_chase_set = False
            pos = self.last_active_position
            rot = self.last_active_rotation
            if pos is None or rot is None:
                return
            cam_offset = np.array([0.0, 0.0, 0.1])
            lidar_offset = np.array([0.0, 0.0, 0.15])  # 雷达稍高于相机
            try:
                if rgb_camera is not None:
                    rgb_camera.set_world_pose(position=pos + cam_offset, orientation=rot)
            except Exception:
                pass
            try:
                if depth_camera is not None:
                    depth_camera.set_world_pose(position=pos + cam_offset, orientation=rot)
            except Exception:
                pass
            # 同步雷达位置（关键：使雷达随无人机移动）
            try:
                if lidar is not None:
                    lidar.set_world_pose(position=pos + lidar_offset, orientation=rot)
            except Exception:
                pass
            # 追踪相机独立更新（带朝向计算）
            if chase_camera is not None:
                self._update_chase_camera()
        except Exception:
            pass

    def _update_chase_camera(self):
        """第三人称追踪相机：位于无人机后方(+X)并俯视朝向无人机中心。"""
        global chase_camera, _viewport_chase_set
        if chase_camera is None:
            return
        try:
            dist = 4.0   # 后方距离
            height = 2.0 # 上方高度
            drone_pos = self.last_active_position
            yaw = self.euler_angles[2]
            cos_y, sin_y = np.cos(yaw), np.sin(yaw)
            Rz = np.array([[cos_y, -sin_y, 0], [sin_y, cos_y, 0], [0, 0, 1]], dtype=np.float64)
            offset_local = np.array([dist, 0.0, height], dtype=np.float64)  # +X 为后方
            offset_world = Rz @ offset_local
            cam_pos = drone_pos + offset_world
            dir_vec = drone_pos - cam_pos
            horiz_len = np.linalg.norm(dir_vec[:2])
            if horiz_len < 1e-6:
                horiz_len = 1e-6
            yaw_look = np.arctan2(dir_vec[1], dir_vec[0])
            pitch_look = -np.arctan2(dir_vec[2], horiz_len)  # 向下俯视为负
            quat = rot_utils.euler_angles_to_quats(np.array([0.0, np.degrees(pitch_look), np.degrees(yaw_look)]), degrees=True)
            try:
                chase_camera.set_world_pose(position=cam_pos, orientation=quat)
            except Exception:
                pass
            if not _viewport_chase_set:
                try:
                    vp = get_active_viewport()
                    if vp:
                        if hasattr(vp, 'set_active_camera'):
                            vp.set_active_camera(chase_camera.prim_path)
                        elif hasattr(vp, 'set_camera'):
                            vp.set_camera(chase_camera.prim_path)
                        elif hasattr(vp, 'camera_path'):
                            vp.camera_path = chase_camera.prim_path
                        _viewport_chase_set = True
                except Exception:
                    pass
        except Exception:
            pass

# ===================== 目标检测服务器配置 =====================
DETECTION_SERVER_IP = '106.12.158.142'
DETECTION_SERVER_PORT = 9966
_DETECT_URL = f'http://{DETECTION_SERVER_IP}:{DETECTION_SERVER_PORT}/predict'

# 🗑️ 分割服务器配置已移除（不再需要分割功能）
# SEGMENTATION_SERVER_IP = '106.12.158.142'
# SEGMENTATION_SERVER_PORT = 5166
# _SEG_URL = f'http://{SEGMENTATION_SERVER_IP}:{SEGMENTATION_SERVER_PORT}/use_model'

# 控制检测调试输出（已简化）
VERBOSE_DET = False

# ---------------- 检测模块全局变量（必须在主循环前定义） ----------------
_detection_interval = 60  # 每多少帧发送一次检测请求 (约2秒一次,30fps)
_last_send_frame = 0
_detection_initialized = False
_depth_intrin = None
_detection_enabled = True  # 可通过设置为 False 来完全关闭服务器检测

# print(f'ℹ️ 检测功能已启用，每 {_detection_interval} 帧触发一次检测')

# ---------------- 深度内参结构 ----------------
class DepthIntrin:
    def __init__(self, fx, fy, ppx, ppy, width, height, model='pinhole', coeffs=None):
        self.fx = fx; self.fy = fy; self.ppx = ppx; self.ppy = ppy
        self.width = width; self.height = height; self.model = model; self.coeffs = coeffs or [0,0,0,0,0]

# 将类型注解去掉，避免 Camera 为 Dummy 时的类型检查问题
# ---------------- 相机内参获取 ----------------
def get_intrinsics_from_camera(cam):
    W, H = cam.get_resolution()
    f_mm = cam.get_focal_length()
    sensor_w_mm = cam.get_horizontal_aperture()
    sensor_h_mm = cam.get_vertical_aperture()
    fx_px = f_mm / sensor_w_mm * W if sensor_w_mm else W
    fy_px = f_mm / sensor_h_mm * H if sensor_h_mm else H
    cx = W / 2.0; cy = H / 2.0
    return DepthIntrin(fx_px, fy_px, cx, cy, W, H)

# ---------------- 安全 JSON 解析 ----------------
def _safe_parse_json(resp):
    try:
        if resp and resp.headers.get('Content-Type','').startswith('application/json') and resp.text.strip():
            return resp.json()
    except Exception as e:
        # print('JSON 解析失败:', e)
        pass
    return None

# ---------------- 分割功能已移除 ----------------
# 🗑️ 分割和画框功能已完全移除
# 原函数已删除: access_server_seg, visualize_cls_mask_on_image, 
#              find_object_four_points, visualize_depth_data, extract_depth_from_mask
# 这些函数用于处理分割掩码、绘制检测框和提取深度信息，现已不再需要

# ---------------- 坐标转换（完整） ----------------
from scipy.spatial.transform import Rotation as R

def convert(x, y, z, x1, y1, z1, rx, ry, rz):
    rotation_matrix = np.array([[-0.5,-0.866,0],[0.866,-0.5,0],[0,0,1]])
    translation_vector = np.array([0.09827,0.01979,0.033])
    obj_camera_coordinates = np.array([x,y,z])
    end_effector_pose = np.array([x1,y1,z1,rx,ry,rz])
    T_camera_to_end_effector = np.eye(4); T_camera_to_end_effector[:3,:3] = rotation_matrix; T_camera_to_end_effector[:3,3] = translation_vector
    position = end_effector_pose[:3]; orientation = R.from_euler('xyz', end_effector_pose[3:], degrees=False).as_matrix()
    T_base_to_end_effector = np.eye(4); T_base_to_end_effector[:3,:3] = orientation; T_base_to_end_effector[:3,3] = position
    obj_camera_coordinates_homo = np.append(obj_camera_coordinates, [1])
    obj_end_effector_coordinates_homo = T_camera_to_end_effector.dot(obj_camera_coordinates_homo)
    obj_base_coordinates_homo = T_base_to_end_effector.dot(obj_end_effector_coordinates_homo)
    obj_base_coordinates = obj_base_coordinates_homo[:3]
    obj_orientation_matrix = T_base_to_end_effector[:3,:3].dot(rotation_matrix)
    obj_orientation_euler = R.from_matrix(obj_orientation_matrix).as_euler('xyz', degrees=False)
    obj_base_pose = np.hstack((obj_base_coordinates, obj_orientation_euler))
    obj_base_pose[3:] = rx, ry, rz
    return obj_base_pose

def convert_to_end_effector_position(avg_depth, x, y, depth_intrin, c):
    fx = depth_intrin.fx; fy = depth_intrin.fy; cx = depth_intrin.ppx; cy = depth_intrin.ppy
    x_center = int(x); y_center = int(y)
    X = (x_center - cx) * avg_depth / fx
    Y = (y_center - cy) * avg_depth / fy
    Z = avg_depth
    X /= 1000.0; Y /= 1000.0; Z /= 1000.0
    x1,y1,z1,rx,ry,rz = c
    return convert(X,Y,Z,x1,y1,z1,rx,ry,rz)

# ---------------- object id 管理 ----------------
import os

def get_and_update_object_id(cls_name, count_file='object_id_count.txt'):
    if os.path.exists(count_file):
        with open(count_file,'r') as f:
            for line in f.readlines():
                name, count = line.strip().split(':')
                if name == cls_name:
                    return int(count), True
    return 0, False

def update_object_id_count(cls_name, current_count, count_file='object_id_count.txt'):
    if not os.path.exists(count_file):
        open(count_file,'w').close()
    with open(count_file,'r') as f:
        lines = f.readlines()
    found = False
    for i,line in enumerate(lines):
        name,count = line.strip().split(':')
        if name == cls_name:
            lines[i] = f'{cls_name}:{current_count}\n'
            found = True; break
    if not found:
        lines.append(f'{cls_name}:{current_count}\n')
    with open(count_file,'w') as f:
        f.writelines(lines)

# ---------------- 检测相关核心函数（必须在主循环前定义） ----------------
# 简化检测初始化（仅获取或回退内参）
def _init_detection():
    global _detection_initialized, _depth_intrin, rgb_camera
    if _detection_initialized:
        return
    if rgb_camera is None:
        # print('⚠️ 检测初始化跳过：无 RGB 相机')
        return
    try:
        _depth_intrin = get_intrinsics_from_camera(rgb_camera)
    except Exception:
        _depth_intrin = DepthIntrin(525.0, 525.0, 320.0, 240.0, 640, 480)
        # print('⚠️ 使用默认内参回退')
    _detection_initialized = True

# 统一的深度帧获取（使用replicator annotator）
_def_fallback_shape = (480, 640)

def _sanitize_depth_array(arr, fallback_shape=_def_fallback_shape):
    """将任意形态的深度数据整理成二维(H,W)数组；失败返回None。
    支持情况:
      - 2D: 直接返回
      - 3D: 取第一通道或 squeeze
      - 1D: 若长度与 H*W 匹配则 reshape；若可开方成正方形则 reshape(s,s)
    """
    if arr is None or not isinstance(arr, np.ndarray):
        return None
    a = arr
    # 去除NaN/Inf
    a = np.nan_to_num(a, nan=100.0, posinf=100.0, neginf=0.0)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        # 尝试 squeeze
        if 1 in a.shape:
            a2 = np.squeeze(a)
            if a2.ndim == 2:
                return a2
        # 否则取第一通道
        return a[..., 0]
    if a.ndim == 1:
        n = a.size
        fh, fw = fallback_shape
        if n == fh * fw:
            return a.reshape(fh, fw)
        s = int(np.sqrt(n))
        if s * s == n:
            return a.reshape(s, s)
        return None
    return None

def _capture_depth_mm(cam):
    global depth_annotator
    depth = None
    if depth_annotator is not None:
        try:
            depth_data = depth_annotator.get_data()
            if depth_data is not None:
                depth = np.array(depth_data, dtype=np.float32)
        except Exception:
            depth = None
    if depth is None:
        try:
            if hasattr(cam, 'get_depth'):
                depth = cam.get_depth()
            if depth is None and hasattr(cam, 'get_distance_to_image_plane'):
                depth = cam.get_distance_to_image_plane()
        except Exception:
            depth = None
    if depth is None:
        # 回退常量深度
        try:
            w, h = cam.get_resolution()
            h_, w_ = h, w
        except Exception:
            h_, w_ = _def_fallback_shape
        depth = np.full((h_, w_), 5.0, dtype=np.float32)
    # 归一与裁剪
    depth = np.nan_to_num(depth, nan=100.0, posinf=100.0, neginf=0.0)
    depth = np.clip(depth, 0.05, 100.0)
    # 强制二维
    depth2d = _sanitize_depth_array(depth)
    if depth2d is None:
        fh, fw = _def_fallback_shape
        depth2d = np.full((fh, fw), 5.0, dtype=np.float32)
    return (depth2d * 1000.0).astype(np.uint16)

# 处理检测响应（调用分割和距离计算）
def _process_response(result, depth_mm, depth_intrin):
    """处理检测服务器响应（分割和画框功能已移除）"""
    # 🗑️ 全局变量已移除: _seg_frame_counter, _cv_seg_window_inited
    
    # print(f'\n▶ _process_response 被调用')
    # print(f'   - result 类型: {type(result)}')
    # print(f'   - result 内容: {result}')
    
    # if not result:
    #     print('⚠️ 检测结果为空 (result is None or empty)')
    #     return
    
    # if 'detections' not in result:
    #     print(f'⚠️ 检测结果中没有 "detections" 键，现有键: {list(result.keys())}')
    #     return
    
    # detections = result['detections']
    # print(f'✅ 检测结果有效: {len(detections)} 个检测')
    
    # �️ 分割和画框功能已移除
    # 原来这里会调用分割服务器并绘制检测框，现在已删除
    if VERBOSE_DET:
        print('ℹ️  分割和画框功能已禁用')

# 发送当前帧到服务器；失败时安全忽略
def _send_frame_to_server(frame_idx):
    global _last_send_frame, rgb_camera, depth_camera, _depth_intrin, controller
    if not _detection_enabled:
        # print(f'⚠️ [帧 {frame_idx}] 检测功能已禁用')
        return
    if rgb_camera is None or depth_camera is None:
        # print(f'⚠️ [帧 {frame_idx}] 检测跳过：相机未初始化')
        return
    if not _detection_initialized:
        # print(f'ℹ️ [帧 {frame_idx}] 初始化检测模块...')
        _init_detection()
    if not _detection_initialized:
        # print(f'⚠️ [帧 {frame_idx}] 检测初始化失败')
        return
    
    # print(f'\n{"="*60}')
    # print(f'🔍 [帧 {frame_idx}] 开始检测流程...')
    # print(f'{"="*60}')
    
    try:
        # 更新replicator以获取最新帧
        simulation_app.update()
        
        rgb_camera.get_current_frame()
        rgba = rgb_camera.get_rgba()
        if rgba is None:
            # print('⚠️ 检测跳过：无法获取RGB图像')
            return
        # print(f'✅ 获取RGB图像: 形状={rgba.shape}, 类型={rgba.dtype}')
        
        rgb = (rgba[:, :, :3] * 255).clip(0,255).astype(np.uint8) if rgba.dtype != np.uint8 else rgba[:, :, :3]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # 🔧 获取无人机位姿（用于保存和命名）
        drone_pos = controller.last_active_position
        drone_yaw = controller.euler_angles[2]  # Yaw角（弧度）
        drone_roll = controller.euler_angles[0]  # Roll角
        drone_pitch = controller.euler_angles[1]  # Pitch角
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        frame_count = getattr(_send_frame_to_server, '_frame_count', 0)
        _send_frame_to_server._frame_count = frame_count + 1
        
        # 🔍 调试输出：完整姿态信息
        print(f'\n🔍 [调试] 拍照时刻完整姿态:')
        print(f'   位置: X={drone_pos[0]:.3f}m, Y={drone_pos[1]:.3f}m, Z={drone_pos[2]:.3f}m')
        print(f'   姿态: Roll={np.degrees(drone_roll):.1f}°, Pitch={np.degrees(drone_pitch):.1f}°, Yaw={np.degrees(drone_yaw):.1f}°')
        print(f'   相机偏移: [0.0, 0.0, 0.1]m (相对无人机中心)')
        
        # 计算相机实际位置（考虑偏移和旋转）
        cos_yaw, sin_yaw = np.cos(drone_yaw), np.sin(drone_yaw)
        cam_offset_local = np.array([0.0, 0.0, 0.1])  # 相机在无人机坐标系中的偏移
        # 简化：假设无人机水平飞行，只考虑Yaw旋转
        cam_offset_world = np.array([
            cam_offset_local[0] * cos_yaw - cam_offset_local[1] * sin_yaw,
            cam_offset_local[0] * sin_yaw + cam_offset_local[1] * cos_yaw,
            cam_offset_local[2]
        ])
        cam_pos_actual = drone_pos + cam_offset_world
        print(f'   相机实际位置: X={cam_pos_actual[0]:.3f}m, Y={cam_pos_actual[1]:.3f}m, Z={cam_pos_actual[2]:.3f}m')
        
        # 创建保存目录
        base_dir = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/standalone_examples/api/get_frame_photo"
        color_dir = os.path.join(base_dir, "color")
        depth_dir = os.path.join(base_dir, "depth")
        os.makedirs(color_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        
        # 保存RGB图像到指定目录（带时间戳和帧号）
        color_filename = f"color_{timestamp}_{frame_count:06d}.jpg"
        color_path = os.path.join(color_dir, color_filename)
        success_color = cv2.imwrite(color_path, bgr)
        
        # 同时保存到当前目录（兼容旧代码）
        cv2.imwrite('color_image.jpg', bgr)
        
        # 🔧 保存无人机位姿到文件（保存在 get_frame_photo 目录）
        try:
            # 保存位姿到position.txt（追加模式，与图像文件名对应）
            pose_file = os.path.join(base_dir, "position.txt")
            
            with open(pose_file, 'a') as f:
                # 格式: timestamp,frame_count,x,y,z,yaw,color_filename
                f.write(f"{timestamp},{frame_count:06d},{drone_pos[0]:.6f},{drone_pos[1]:.6f},{drone_pos[2]:.6f},{drone_yaw:.6f},{color_filename}\n")
            
            print(f'📍 位姿已保存: pos=[{drone_pos[0]:.3f}, {drone_pos[1]:.3f}, {drone_pos[2]:.3f}], yaw={np.degrees(drone_yaw):.1f}°')
            print(f'   文件: {pose_file}')
        except Exception as e:
            print(f'⚠️  保存位姿失败: {e}')
        
        if success_color:
            print(f'✅ RGB图像已保存: {color_path}')
        else:
            print(f'❌ RGB图像保存失败: {color_path}')
        
        depth_mm = _capture_depth_mm(depth_camera)  # 修复：使用depth_camera而非rgb_camera
        print(f'✅ 获取深度图像: 形状={depth_mm.shape}, 范围=[{depth_mm.min():.1f}, {depth_mm.max():.1f}] mm')
        
        # 🔧 深度图保存：使用16位灰度图保存原始深度值（单位：毫米）
        # 不使用伪彩色，保留原始深度信息供deep.py精确处理
        depth_float = depth_mm.astype(np.float32)
        depth_min = depth_float.min()
        depth_max = depth_float.max()
        
        # 将深度值限制在0-65535mm范围内（16位无符号整数的最大值）
        depth_16bit = np.clip(depth_mm, 0, 65535).astype(np.uint16)
        
        # 可选：生成归一化的8位可视化图（仅用于人眼查看，不用于处理）
        if depth_max > depth_min:
            vis_depth = ((depth_float - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
        else:
            vis_depth = np.clip(depth_mm.astype(np.float32) / 10000.0 * 255, 0, 255).astype(np.uint8)
        
        # 保存深度图像到指定目录
        depth_filename = f"depth_{timestamp}_{frame_count:06d}.png"  # 🔧 改用png保存16位深度
        depth_vis_filename = f"depth_vis_{timestamp}_{frame_count:06d}.jpg"  # 可视化版本
        depth_raw_filename = f"depth_raw_{timestamp}_{frame_count:06d}.npy"
        
        depth_path = os.path.join(depth_dir, depth_filename)
        depth_vis_path = os.path.join(depth_dir, depth_vis_filename)
        depth_raw_path = os.path.join(depth_dir, depth_raw_filename)
        
        # 保存16位原始深度（PNG支持16位灰度）
        cv2.imwrite(depth_path, depth_16bit)
        # 保存8位可视化版本（供人眼查看）
        cv2.imwrite(depth_vis_path, vis_depth)
        # 保存numpy原始数据
        np.save(depth_raw_path, depth_mm)
        
        # 同时保存到当前目录（兼容旧代码）
        cv2.imwrite('depth_image.png', depth_16bit)
        cv2.imwrite('depth_image_vis.jpg', vis_depth)
        np.save('depth_image_raw.npy', depth_mm)
        
        print(f'✅ 深度图像已保存:')
        print(f'   16位深度: {depth_path} (原始深度值，单位:mm)')
        print(f'   可视化: {depth_vis_path} (8位归一化)')
        print(f'   原始数据: {depth_raw_path}')
        print(f'   深度范围: {depth_min:.1f}mm - {depth_max:.1f}mm ({depth_min/1000:.2f}m - {depth_max/1000:.2f}m)')
        
        # 请求检测服务器
        result = {}
        try:
            # print(f'🌐 正在请求检测服务器: {_DETECT_URL}')
            with open('color_image.jpg','rb') as f:
                resp = requests.post(_DETECT_URL, files={'image': f}, timeout=10)
            # print(f'✅ [检测] HTTP状态码={resp.status_code}')
            result = _safe_parse_json(resp) or {}
            if result:
                detections = result.get("detections", [])
                # print(f'✅ 检测服务器响应成功: {len(detections)} 个检测结果')
                # for i, det in enumerate(detections[:3]):  # 显示前3个
                #     print(f'   - 检测 {i+1}: {det}')
                pass
            else:
                # print('⚠️ 检测服务器返回空结果或解析失败')
                pass
        except requests.exceptions.Timeout:
            # print('❌ 检测请求超时 (10秒)')
            pass
        except requests.exceptions.ConnectionError:
            # print(f'❌ 无法连接到检测服务器: {_DETECT_URL}')
            pass
        except Exception as e:
            # print(f'❌ 检测请求失败: {e}')
            pass
        
        # 处理响应（含距离输出）
        if _depth_intrin is None:
            _depth_intrin = DepthIntrin(525.0, 525.0, 320.0, 240.0, 640, 480)
            # print('ℹ️ 使用默认相机内参')
        
        # print(f'\n--- 开始处理检测响应 ---')
        _process_response(result, depth_mm, _depth_intrin)
        # print(f'--- 检测响应处理完成 ---\n')
        _last_send_frame = frame_idx
    except Exception as e:
        # print(f'❌ 发送检测帧异常: {e}')
        # import traceback
        # traceback.print_exc()
        pass

# 若前面插入导致顺序问题，这里再次安全导入 RotatingLidarPhysX（幂等）
try:
    from isaacsim.sensors.physx import RotatingLidarPhysX as _RotatingLidarPhysXImported
    RotatingLidarPhysX = _RotatingLidarPhysXImported
except Exception:
    try:
        from omni.isaac.sensor import RotatingLidarPhysX as _RotatingLidarPhysXImported
        RotatingLidarPhysX = _RotatingLidarPhysXImported
    except Exception:
        if 'RotatingLidarPhysX' not in globals():
            class RotatingLidarPhysX:
                def __init__(self,*a,**k): pass
                def add_point_cloud_data_to_frame(self): pass
                def add_depth_data_to_frame(self): pass
                def enable_visualization(self): pass
                def get_point_cloud_data(self): return None
                def get_current_frame(self): return {}
# 兜底：若下方引用的函数未提前定义，提供空实现（真实实现已在文件后面存在时不会影响）
for _fname in ['process_objects_and_get_co2','filter_co2_data','process_and_generate_markers']:
    if _fname not in globals():
        globals()[_fname] = lambda *a, **k: {}  # 简单回退

# 若 LidarMapper 尚未定义（因为插入位置靠后导致使用前未定义），这里前置真实定义
if 'LidarMapper' not in globals():
    import math, time, numpy as np, os
    MAP_SAVE_DIR = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/maps"
    os.makedirs(MAP_SAVE_DIR, exist_ok=True)
    
    # ==================== 2D 激光建图类（平面扫描专用）====================
    class Lidar2DMapper:
        """
        2D 激光雷达建图器 - 专为平面扫描雷达设计
        功能：
        1. 提取 XY 平面点云（忽略 Z 轴）
        2. 构建 2D 占据栅格地图
        3. 保存为图像格式（PNG/PGM）
        """
        def __init__(self, resolution=0.05, map_size=100):
            """
            Args:
                resolution: 栅格分辨率（米/像素）
                map_size: 地图尺寸（米）
            """
            self.active = False
            self.resolution = resolution  # 米/像素
            self.map_size = map_size      # 地图边长（米）
            self.grid_size = int(map_size / resolution)  # 栅格数量
            self.origin = np.array([map_size/2, map_size/2])  # 地图中心（米）
            
            # 占据栅格地图 (0=未知, 1=自由, 2=占据)
            self.grid_map = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
            
            # 统计信息
            self.scan_count = 0
            self.total_points = 0
            self.last_save_time = 0.0
            
            # 调试：首次打印数据结构
            self._debug_printed = False
            
        def clear(self):
            """清除地图（重置所有累积数据）"""
            self.grid_map.fill(0)
            self.scan_count = 0
            self.total_points = 0
            # 重置调试标志，以便下次累积时重新打印数据结构
            self._debug_printed = False
            print("[2DMapper] 🗑️  地图已完全清除，重新开始累积")
            
        def _world_to_grid(self, x, y):
            """世界坐标转栅格坐标"""
            grid_x = int((x + self.origin[0]) / self.resolution)
            grid_y = int((y + self.origin[1]) / self.resolution)
            return grid_x, grid_y
            
        def _is_valid_grid(self, grid_x, grid_y):
            """检查栅格坐标是否有效"""
            return 0 <= grid_x < self.grid_size and 0 <= grid_y < self.grid_size
            
        def add_scan(self, lidar, drone_pos=None, drone_yaw=0.0):
            """
            添加一次激光扫描
            Args:
                lidar: RotatingLidarPhysX 实例
                drone_pos: 无人机位置 [x, y, z]（必需，用于坐标变换）
                drone_yaw: 无人机朝向角度（弧度），用于旋转点云
            """
            if not self.active or lidar is None:
                return
            
            # 无人机位置是必需的，否则无法正确建图
            if drone_pos is None:
                if not hasattr(self, '_no_pos_warned'):
                    print("[2DMapper] ⚠️  警告：未提供无人机位置，地图将不准确！")
                    self._no_pos_warned = True
                drone_pos = np.array([0.0, 0.0, 0.0])  # 默认原点
            else:
                drone_pos = np.array(drone_pos, dtype=np.float32)
                
            try:
                # 获取当前帧数据
                frame_data = lidar.get_current_frame()
                
                # 【智能首次打印】只在数据非空时打印（避免打印无效的None数据）
                # 但是首次调用时也打印提示信息
                if not self._debug_printed:
                    # 检查数据是否有效（非空）
                    has_valid_data = False
                    if frame_data is not None:
                        if isinstance(frame_data, dict):
                            # 检查是否有非None的点云数据
                            has_valid_data = any(
                                v is not None and (not isinstance(v, np.ndarray) or v.size > 0)
                                for k, v in frame_data.items()
                                if k in ['point_cloud', 'points', 'data', 'azimuth', 'range']
                            )
                        elif isinstance(frame_data, np.ndarray) and frame_data.size > 0:
                            has_valid_data = True
                    
                    if has_valid_data:
                        # 有效数据，打印详细结构
                        print("\n" + "="*70)
                        print("🔍 [2DMapper] Lidar get_current_frame() Data Structure Analysis")
                        print("="*70)
                        print(f"  📦 Raw return type: {type(frame_data)}")
                    else:
                        # 数据为空，只打印简要提示
                        if not hasattr(self, '_empty_data_logged'):
                            print(f"[2DMapper] ⏳ Waiting for lidar data (frame_data={frame_data})...")
                            self._empty_data_logged = True
                        return  # 直接返回，等待下次有数据
                    
                    if frame_data is None:
                        print("  ⚠️  frame_data is None - Lidar may not be initialized")
                    elif isinstance(frame_data, dict):
                        print(f"  ✅ Type: dict with {len(frame_data)} keys")
                        print(f"  📋 Available keys: {list(frame_data.keys())}")
                        print("\n  📊 Detailed breakdown:")
                        for key, value in frame_data.items():
                            if isinstance(value, np.ndarray):
                                print(f"\n    🔹 '{key}':")
                                print(f"       Type: numpy.ndarray")
                                print(f"       Shape: {value.shape}")
                                print(f"       Dtype: {value.dtype}")
                                if value.size > 0:
                                    print(f"       Range: [{value.min():.6f}, {value.max():.6f}]")
                                    print(f"       Mean: {value.mean():.6f}, Std: {value.std():.6f}")
                                    if value.size <= 10:
                                        print(f"       Values: {value}")
                                    else:
                                        print(f"       First 5: {value.flat[:5]}")
                                        print(f"       Last 5: {value.flat[-5:]}")
                                else:
                                    print(f"       ⚠️  Empty array")
                            elif isinstance(value, (list, tuple)):
                                print(f"\n    🔹 '{key}':")
                                print(f"       Type: {type(value).__name__}")
                                print(f"       Length: {len(value)}")
                                if len(value) > 0 and len(value) <= 5:
                                    print(f"       Values: {value}")
                                elif len(value) > 0:
                                    print(f"       First 3: {value[:3]}")
                            else:
                                print(f"\n    🔹 '{key}': {type(value).__name__} = {value}")
                        
                        # 尝试识别点云格式
                        print("\n  🎯 Point cloud format detection:")
                        if 'point_cloud' in frame_data:
                            print("     ✓ Standard 'point_cloud' field found")
                        elif 'points' in frame_data:
                            print("     ✓ Alternative 'points' field found")
                        elif 'azimuth' in frame_data and 'range' in frame_data:
                            print("     ✓ Polar format detected (azimuth + range)")
                        else:
                            print("     ⚠️  No standard point cloud format detected")
                    elif isinstance(frame_data, np.ndarray):
                        print(f"  ℹ️  Type: numpy.ndarray directly (not dict)")
                        print(f"     Shape: {frame_data.shape}")
                        print(f"     Dtype: {frame_data.dtype}")
                    else:
                        print(f"  ⚠️  Unexpected type: {type(frame_data)}")
                        print(f"     Value: {frame_data}")
                    print("="*70 + "\n")
                    self._debug_printed = True
                    # 强制标记为已打印，即使数据为空
                
                # 如果数据为空，直接返回（但已经打印了结构）
                if frame_data is None:
                    return
                    
                # 尝试从不同字段提取点云
                points = None
                source_type = "unknown"
                
                if isinstance(frame_data, dict):
                    # 方法1: 标准点云字段
                    for key in ['point_cloud', 'points', 'data', 'lidar_data']:
                        if key in frame_data:
                            points = frame_data[key]
                            source_type = f"dict['{key}']"
                            break
                    
                    # 方法2: 极坐标格式 (azimuth + range)
                    if points is None and 'azimuth' in frame_data and 'range' in frame_data:
                        azimuth = np.array(frame_data['azimuth'])
                        ranges = np.array(frame_data['range'])
                        
                        # 转换为笛卡尔坐标（XY平面，假设雷达水平扫描）
                        x = ranges * np.cos(azimuth)
                        y = ranges * np.sin(azimuth)
                        z = np.zeros_like(x)
                        points = np.column_stack([x, y, z])
                        source_type = "polar (azimuth+range)"
                        
                        if self.scan_count == 0:
                            print(f"[2DMapper] 📐 Converting polar to cartesian:")
                            print(f"           Azimuth range: [{azimuth.min():.3f}, {azimuth.max():.3f}] rad")
                            print(f"           Range: [{ranges.min():.3f}, {ranges.max():.3f}] m")
                    
                    # 方法3: 尝试直接使用 frame_data 作为数组
                    if points is None and len(frame_data) > 0:
                        # 检查是否所有值都是数组且形状兼容
                        values = list(frame_data.values())
                        if all(isinstance(v, np.ndarray) for v in values):
                            # 尝试拼接所有数组
                            try:
                                points = np.column_stack(values[:3])  # 假设前3个是xyz
                                source_type = "dict values stacked"
                            except:
                                pass
                                
                elif isinstance(frame_data, np.ndarray):
                    # 直接是numpy数组
                    points = frame_data
                    source_type = "numpy array directly"
                        
                # 如果无法提取点云，静默返回（数据结构已在首次打印）
                if points is None:
                    return
                    
                # 转换为 numpy 数组
                points = np.array(points, dtype=np.float32)
                
                # 【关键修复】处理不同的点云形状
                # 官方示例中 point_cloud shape 是 (N, 1, 3) 需要 reshape 为 (N, 3)
                if points.ndim == 3 and points.shape[1] == 1:
                    # 从 (N, 1, 3) reshape 为 (N, 3)
                    points = points.reshape(-1, 3)
                    if self.scan_count == 0:
                        print(f"[2DMapper] 🔧 Reshaped point cloud from (N, 1, 3) to {points.shape}")
                
                # 验证点云形状
                if points.ndim != 2 or points.shape[1] < 2:
                    if self.scan_count == 0:
                        print(f"[2DMapper] ⚠️  Invalid point cloud shape: {points.shape}")
                    return
                
                # 首次成功提取时打印点云信息
                if self.scan_count == 0:
                    print(f"\n[2DMapper] ✅ Point cloud extracted successfully!")
                    print(f"           Source: {source_type}")
                    print(f"           Shape: {points.shape}")
                    print(f"           X range: [{points[:, 0].min():.3f}, {points[:, 0].max():.3f}] m")
                    print(f"           Y range: [{points[:, 1].min():.3f}, {points[:, 1].max():.3f}] m")
                    if points.shape[1] > 2:
                        print(f"           Z range: [{points[:, 2].min():.3f}, {points[:, 2].max():.3f}] m")
                    print()
                    
                # ============ 关键修复：坐标变换 ============
                # 1. 提取 XY 坐标（忽略 Z，因为是2D地图）
                xy_points = points[:, :2].copy()
                
                # 2. 根据无人机朝向旋转点云（从传感器坐标系转到世界坐标系）
                cos_yaw = np.cos(drone_yaw)
                sin_yaw = np.sin(drone_yaw)
                rotation_matrix = np.array([
                    [cos_yaw, -sin_yaw],
                    [sin_yaw,  cos_yaw]
                ])
                xy_points_rotated = xy_points @ rotation_matrix.T
                
                # 3. 平移到无人机世界位置
                xy_points_world = xy_points_rotated + drone_pos[:2]
                
                # 4. 过滤无效点（距离传感器中心过远或过近）
                distances_from_sensor = np.linalg.norm(xy_points, axis=1)
                valid_mask = (distances_from_sensor > 0.1) & (distances_from_sensor < self.map_size / 2)
                xy_points_world = xy_points_world[valid_mask]
                
                if xy_points_world.shape[0] == 0:
                    return
                
                # 5. 调试输出（首次）
                if self.scan_count == 0:
                    print(f"[2DMapper] 🔧 坐标变换:")
                    print(f"           无人机位置: [{drone_pos[0]:.3f}, {drone_pos[1]:.3f}]")
                    print(f"           无人机朝向: {np.degrees(drone_yaw):.1f}°")
                    print(f"           原始点云范围: X[{xy_points[:, 0].min():.3f}, {xy_points[:, 0].max():.3f}], "
                          f"Y[{xy_points[:, 1].min():.3f}, {xy_points[:, 1].max():.3f}]")
                    print(f"           世界坐标范围: X[{xy_points_world[:, 0].min():.3f}, {xy_points_world[:, 0].max():.3f}], "
                          f"Y[{xy_points_world[:, 1].min():.3f}, {xy_points_world[:, 1].max():.3f}]")
                    
                # 6. 更新占据栅格
                for point in xy_points_world:
                    gx, gy = self._world_to_grid(point[0], point[1])
                    if self._is_valid_grid(gx, gy):
                        self.grid_map[gy, gx] = 2  # 标记为占据
                
                # 7. 更新自由空间（射线追踪）
                drone_gx, drone_gy = self._world_to_grid(drone_pos[0], drone_pos[1])
                for point in xy_points_world:
                    point_gx, point_gy = self._world_to_grid(point[0], point[1])
                    # 简化的射线追踪：标记路径上的格子为自由
                    self._mark_ray_free(drone_gx, drone_gy, point_gx, point_gy)
                
                # 统计
                self.scan_count += 1
                self.total_points += xy_points.shape[0]
                
                # 阶段性反馈（帮助用户确认建图正在进行）
                if self.scan_count == 1:
                    print(f"[2DMapper] ✅ 首次扫描成功: {xy_points.shape[0]} 点")
                elif self.scan_count == 10:
                    print(f"[2DMapper] 📊 已累积 {self.scan_count} 次扫描，共 {self.total_points:,} 点")
                elif self.scan_count == 50:
                    print(f"[2DMapper] 📊 已累积 {self.scan_count} 次扫描，共 {self.total_points:,} 点")
                elif self.scan_count % 100 == 0:
                    print(f"[2DMapper] 📊 已累积 {self.scan_count} 次扫描，共 {self.total_points:,} 点")
                    
            except Exception as e:
                # 确保即使出错也打印了数据结构
                if not self._debug_printed:
                    print("\n" + "="*70)
                    print("🔍 [2DMapper] Lidar get_current_frame() - Exception occurred")
                    print("="*70)
                    print(f"  ❌ Error: {e}")
                    import traceback
                    traceback.print_exc()
                    print("="*70 + "\n")
                    self._debug_printed = True
                elif not hasattr(self, '_error_logged'):
                    print(f"[2DMapper] ❌ 处理扫描失败: {e}")
                    self._error_logged = True
                    
        def _mark_ray_free(self, x0, y0, x1, y1):
            """Bresenham 射线追踪算法 - 标记自由空间"""
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            sx = 1 if x0 < x1 else -1
            sy = 1 if y0 < y1 else -1
            err = dx - dy
            
            x, y = x0, y0
            while True:
                if self._is_valid_grid(x, y) and self.grid_map[y, x] == 0:
                    self.grid_map[y, x] = 1  # 标记为自由
                    
                if x == x1 and y == y1:
                    break
                    
                e2 = 2 * err
                if e2 > -dy:
                    err -= dy
                    x += sx
                if e2 < dx:
                    err += dx
                    y += sy
                    
        def save_map(self, prefix="map_2d"):
            """保存 2D 地图为图像"""
            if self.scan_count == 0:
                print("[2DMapper] ⚠️ 没有扫描数据，无法保存")
                return None
                
            ts = time.strftime('%Y%m%d_%H%M%S')
            base_name = f"{prefix}_{ts}"
            
            # 保存路径
            png_path = os.path.join(MAP_SAVE_DIR, base_name + '.png')
            pgm_path = os.path.join(MAP_SAVE_DIR, base_name + '.pgm')
            yaml_path = os.path.join(MAP_SAVE_DIR, base_name + '.yaml')
            npy_path = os.path.join(MAP_SAVE_DIR, base_name + '_grid.npy')
            
            try:
                # 转换为图像格式 (0=黑色/占据, 127=灰色/未知, 255=白色/自由)
                img = np.zeros_like(self.grid_map, dtype=np.uint8)
                img[self.grid_map == 0] = 127  # 未知
                img[self.grid_map == 1] = 255  # 自由
                img[self.grid_map == 2] = 0    # 占据
                
                # 翻转 Y 轴（图像坐标系）
                img = np.flipud(img)
                
                # 保存 PNG（彩色可视化）
                import cv2
                # 创建彩色版本
                img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                img_color[img == 0] = [0, 0, 255]    # 占据=红色
                img_color[img == 127] = [128, 128, 128]  # 未知=灰色
                img_color[img == 255] = [255, 255, 255]  # 自由=白色
                cv2.imwrite(png_path, img_color)
                
                # 保存 PGM（标准格式，ROS兼容）
                with open(pgm_path, 'wb') as f:
                    f.write(b'P5\n')
                    f.write(f'{self.grid_size} {self.grid_size}\n'.encode())
                    f.write(b'255\n')
                    f.write(img.tobytes())
                
                # 保存 YAML（地图元数据，ROS兼容）
                with open(yaml_path, 'w') as f:
                    f.write(f"image: {base_name}.pgm\n")
                    f.write(f"resolution: {self.resolution}\n")
                    f.write(f"origin: [{-self.origin[0]}, {-self.origin[1]}, 0.0]\n")
                    f.write("negate: 0\n")
                    f.write("occupied_thresh: 0.65\n")
                    f.write("free_thresh: 0.196\n")
                
                # 保存原始栅格数据（NumPy）
                np.save(npy_path, self.grid_map)
                
                # 计算统计信息
                occupied_count = np.count_nonzero(self.grid_map == 2)
                free_count = np.count_nonzero(self.grid_map == 1)
                unknown_count = np.count_nonzero(self.grid_map == 0)
                total_cells = self.grid_size * self.grid_size
                
                occupied_area = occupied_count * self.resolution * self.resolution
                free_area = free_count * self.resolution * self.resolution
                explored_ratio = (occupied_count + free_count) / total_cells * 100
                
                print(f"\n{'='*60}")
                print(f"[2DMapper] ✅ 2D地图保存成功")
               
                print(f"{'='*60}")
                print(f"📁 文件路径:")
                print(f"   �️  PNG (彩色): {os.path.basename(png_path)}")
                print(f"   📄 PGM (灰度): {os.path.basename(pgm_path)}")
                print(f"   ⚙️  YAML (元数据): {os.path.basename(yaml_path)}")
                print(f"   💾 NPY (原始数据): {os.path.basename(npy_path)}")
                print(f"\n� 地图统计:")
                print(f"   分辨率: {self.resolution}m/pixel ({self.resolution*100:.1f}cm)")
                print(f"   地图大小: {self.map_size}x{self.map_size}m ({self.grid_size}x{self.grid_size} pixels)")
                print(f"   扫描次数: {self.scan_count:,}")
                print(f"   总点数: {self.total_points:,}")
                print(f"\n🗺️  栅格占用:")
                print(f"   🔴 占据: {occupied_count:,} cells ({occupied_area:.2f} m²) - {occupied_count/total_cells*100:.2f}%")
                print(f"   ⚪ 自由: {free_count:,} cells ({free_area:.2f} m²) - {free_count/total_cells*100:.2f}%")
                print(f"   ⚫ 未知: {unknown_count:,} cells - {unknown_count/total_cells*100:.2f}%")
                print(f"   📈 探索率: {explored_ratio:.2f}%")
                print(f"{'='*60}\n")
                
                return png_path
                
            except Exception as e:
                print(f"[2DMapper] ❌ 保存地图失败: {e}")
                import traceback
                traceback.print_exc()
                return None
        
        def visualize_map(self, window_name="2D Map", scale=2):
            """
            实时显示地图（调试用）
            Args:
                window_name: 窗口名称
                scale: 显示缩放倍数
            """
            if not _DISPLAY_AVAILABLE:
                return
                
            try:
                import cv2
                # 创建可视化图像
                img = np.zeros_like(self.grid_map, dtype=np.uint8)
                img[self.grid_map == 0] = 127  # 未知=灰色
                img[self.grid_map == 1] = 255  # 自由=白色
                img[self.grid_map == 2] = 0    # 占据=黑色
                
                # 翻转Y轴
                img = np.flipud(img)
                
                # 彩色版本
                img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                img_color[img == 0] = [0, 0, 255]    # 占据=红色
                img_color[img == 127] = [128, 128, 128]  # 未知=灰色
                img_color[img == 255] = [255, 255, 255]  # 自由=白色
                
                # 缩放显示
                if scale != 1:
                    h, w = img_color.shape[:2]
                    img_color = cv2.resize(img_color, (w*scale, h*scale), 
                                          interpolation=cv2.INTER_NEAREST)
                
                cv2.imshow(window_name, img_color)
                cv2.waitKey(1)
            except Exception as e:
                pass
                
    # ==================== 3D 点云建图类（原有）====================
    class LidarMapper:
        def __init__(self, voxel_size=0.05, max_points=2_000_000):
            self.active = False
            self.points_world = []
            self.voxel_size = voxel_size
            self.max_points = max_points
            self.last_save_time = 0.0
        def clear(self):
            self.points_world.clear()
        def _quat_to_rot(self, q):
            x,y,z,w = q
            return np.array([
                [1-2*(y*y+z*z), 2*(x*y - z*w),   2*(x*z + y*w)],
                [2*(x*y + z*w),   1-2*(x*x+z*z), 2*(y*z - x*w)],
                [2*(x*z - y*w),   2*(y*z + x*w), 1-2*(x*x+y*y)]
            ], dtype=np.float32)
        def add_scan(self, lidar, drone_pos=None, drone_quat=None, local_offset=None):
            """
            添加激光扫描到3D地图
            Args:
                lidar: RotatingLidarPhysX 实例
                drone_pos: 无人机位置 [x, y, z]
                drone_quat: 无人机姿态四元数 [w, x, y, z]
                local_offset: 雷达相对无人机的偏移（可选）
            """
            if not self.active or lidar is None:
                return
            pts = None
            try:
                # 尝试多种方式获取点云数据
                if hasattr(lidar, 'get_point_cloud_data'):
                    pts = lidar.get_point_cloud_data()
                if pts is None and hasattr(lidar, 'get_current_frame'):
                    frame = lidar.get_current_frame()
                    if isinstance(frame, dict):
                        pts = frame.get('point_cloud') or frame.get('points')
            except Exception as e:
                if not hasattr(self, '_error_logged'):
                    print(f"[3DMapper] Error getting point cloud: {e}")
                    self._error_logged = True
                pts = None
            if pts is None:
                return
            try:
                pts = np.array(pts, dtype=np.float32)
                
                # 【关键修复】处理 (N, 1, 3) 形状的点云
                if pts.ndim == 3 and pts.shape[1] == 1:
                    pts = pts.reshape(-1, 3)
                    if not hasattr(self, '_reshape_logged'):
                        print(f"[3DMapper] Reshaped point cloud from (N, 1, 3) to {pts.shape}")
                        self._reshape_logged = True
                
                if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0:
                    return
                
                # ============ 关键修复：坐标变换 ============
                # 如果提供了无人机位置和姿态，进行坐标变换
                if drone_pos is not None and drone_quat is not None:
                    # 将点云从传感器坐标系转换到世界坐标系
                    
                    # 1. 应用传感器偏移（如果有）
                    if local_offset is not None:
                        pts = pts + np.array(local_offset, dtype=np.float32)
                    
                    # 2. 应用姿态旋转
                    rot_matrix = self._quat_to_rotation_matrix(drone_quat)
                    pts_rotated = pts @ rot_matrix.T
                    
                    # 3. 应用位置平移
                    world_pts = pts_rotated + np.array(drone_pos, dtype=np.float32)
                    
                    # 首次变换时输出日志
                    if not hasattr(self, '_transform_logged'):
                        print(f"[3DMapper] ✓ 坐标变换已启用")
                        print(f"           无人机位置: {drone_pos}")
                        print(f"           无人机姿态: {drone_quat}")
                        print(f"           原始点云范围: X[{pts[:, 0].min():.3f}, {pts[:, 0].max():.3f}]")
                        print(f"           世界点云范围: X[{world_pts[:, 0].min():.3f}, {world_pts[:, 0].max():.3f}]")
                        self._transform_logged = True
                else:
                    # 没有提供变换参数，假设已在世界坐标系（可能不准确）
                    world_pts = pts[:, :3].astype(np.float32)
                    if not hasattr(self, '_no_transform_warned'):
                        print(f"[3DMapper] ⚠️  未提供无人机位姿，点云可能不准确")
                        self._no_transform_warned = True
                self.points_world.append(world_pts)
                total = sum(arr.shape[0] for arr in self.points_world)
                # 首次获取点云时输出日志
                if not hasattr(self, '_first_scan_logged'):
                    print(f"[Mapper] First scan received: {pts.shape[0]} points")
                    self._first_scan_logged = True
                if total > self.max_points:
                    concat = np.vstack(self.points_world)
                    idx = np.random.choice(concat.shape[0], self.max_points, replace=False)
                    self.points_world = [concat[idx]]
            except Exception as e:
                if not hasattr(self, '_proc_error_logged'):
                    print(f"[Mapper] Error processing point cloud: {e}")
                    self._proc_error_logged = True
                pass
        def get_all_points(self):
            if not self.points_world:
                return np.empty((0,3), dtype=np.float32)
            return np.vstack(self.points_world)
        def _voxel_downsample(self, pts):
            if pts.shape[0] == 0:
                return pts
            vs = self.voxel_size
            keys = np.floor(pts / vs).astype(np.int32)
            d = {}
            for i,k in enumerate(keys):
                t = (int(k[0]), int(k[1]), int(k[2]))
                if t not in d:
                    d[t] = pts[i]
            return np.vstack(list(d.values())).astype(np.float32)
        def save_map(self, prefix="map"):
            pts = self.get_all_points()
            if pts.shape[0] == 0:
                return None
            pts_ds = self._voxel_downsample(pts)
            ts = time.strftime('%Y%m%d_%H%M%S')
            base = f"{prefix}_{ts}"
            npy_path = os.path.join(MAP_SAVE_DIR, base + '.npy')
            ply_path = os.path.join(MAP_SAVE_DIR, base + '.ply')
            vox_path = os.path.join(MAP_SAVE_DIR, base + '_voxel.npy')
            try:
                np.save(npy_path, pts)
                np.save(vox_path, pts_ds)
                with open(ply_path, 'w') as f:
                    f.write("ply\nformat ascii 1.0\n")
                    f.write(f"element vertex {pts_ds.shape[0]}\n")
                    f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
                    for p in pts_ds:
                        f.write(f"{p[0]} {p[1]} {p[2]}\n")
                return ply_path
            except Exception:
                return None

# 主程序入口
# 主入口
if __name__ == "__main__":
    world = World()
    # 确保导航输入锁与状态变量存在
    if '_nav_input_lock' not in globals():
        _nav_input_lock = threading.Lock()
    if '_pending_nav_target' not in globals():
        _pending_nav_target = {"new": False, "xyz": None}
    if '_first_target_set' not in globals():
        _first_target_set = False

    create_prim("/World/Light_1", "DistantLight", attributes={
        "inputs:intensity": 2e3,
        "inputs:color": (1.0, 1.0, 1.0)
    })

    add_reference_to_stage(bot_asset_path, bot_prim_path)
    add_reference_to_stage(scene_asset_path, scene_prim_path)
    
    # 相机传感器对象
    rgb_camera = None
    depth_camera = None
    rgb_annotator = None  # 添加annotator引用
    depth_annotator = None
    
    bot = Robot(prim_path=bot_prim_path, name="Bot")
    
    # 添加旋转激光雷达（在 reset 之前创建，但在 reset 之后配置）
    lidar = None
    try:
        if RotatingLidarPhysX is not None:
            print("[Lidar] 📡 Creating RotatingLidarPhysX...")
            # 创建独立的雷达prim（不使用子节点路径）
            # 注意：RotatingLidarPhysX 的参数可能因版本而异，只使用基本参数
            lidar = RotatingLidarPhysX(
                prim_path="/World/DroneLidar",  # 独立路径，类似相机
                name="drone_lidar",
                position=np.array([0.0, 0.0, 1.15]),  # 初始位置（稍高于无人机）
                orientation=rot_utils.euler_angles_to_quats(np.array([0, 0, 0]), degrees=True),
            )
            print(f"[Lidar] ✓ Lidar created at {lidar.prim_path}")
            # 将雷达添加到场景
            world.scene.add(lidar)
            print("[Lidar] ✓ Lidar added to scene")
        else:
            print("[Lidar] RotatingLidarPhysX class not available")
    except Exception as e:
        print(f"[Lidar] Failed to create lidar: {e}")
        import traceback
        traceback.print_exc()
        lidar = None
    
    # 重要：先 reset，再配置传感器数据输出
    world.reset()

    # ✅ 按照 fly_it.py 的方式初始化机器人（不调用 initialize 和 disable_gravity）
    # bot.initialize()  # ❌ 移除，避免 "_physics_view is_homogeneous" 错误
    # bot.disable_gravity()  # ❌ 移除
    bot.set_world_pose(np.array([0, 0, 1]), np.array([1, 0, 0, 0]))
    
    # 在 reset 之后配置雷达数据输出（这是关键！）
    if lidar is not None:
        try:
            print("[Lidar] 🔧 Configuring lidar data output after reset...")
            # 添加点云和深度数据到帧（必须在 reset 之后）
            lidar.add_depth_data_to_frame()
            lidar.add_point_cloud_data_to_frame()
            lidar.enable_visualization()
            
            # 立即同步雷达到无人机初始位置
            bot_pos, bot_rot = bot.get_world_pose()
            lidar_offset = np.array([0.0, 0.0, 0.15])
            lidar.set_world_pose(position=bot_pos + lidar_offset, orientation=bot_rot)
            
            print("[Lidar] ✅ RotatingLidarPhysX configured at /World/DroneLidar")
            print("[Lidar] 📊 Point cloud and depth data enabled")
            print("[Lidar] ⏳ Waiting for sensor to warm up (may take a few frames)...")
        except Exception as e:
            print(f"[Lidar] Failed to configure lidar: {e}")
            import traceback
            traceback.print_exc()
            lidar = None
    
    # 恢复相机与 Replicator annotator 初始化
    try:
        rgb_camera = Camera(
            prim_path="/World/RGBCamera",
            position=np.array([0.0, 0.0, 0.1]),
            frequency=30,
            resolution=(640, 480),
            orientation=rot_utils.euler_angles_to_quats(np.array([0, 0, 0]), degrees=True),
        )
        rgb_camera.initialize()
        render_product = rep.create.render_product(rgb_camera.prim_path, (640, 480))
        rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_annotator.attach(render_product)
        depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); depth_annotator.attach(render_product)
        depth_camera = rgb_camera
        rgb_camera.set_clipping_range(0.1, 100.0)
        # 追踪相机
        try:
            chase_camera = Camera(
                prim_path="/World/ChaseCamera",
                position=np.array([-3.0, 0.0, 1.5]),
                frequency=30,
                resolution=(1280, 720),
                orientation=rot_utils.euler_angles_to_quats(np.array([0, -20, 0]), degrees=True),
            )
            chase_camera.initialize()
            _viewport_chase_set = False
        except Exception:
            chase_camera = None
    except Exception:
        rgb_camera = None; depth_camera = None; chase_camera = None
    controller = DroneController(bot)
    # 运行状态变量初始化（防止 NameError）
    if 'last_status_time' not in globals():
        last_status_time = time.time()
    if 'frame_counter' not in globals():
        frame_counter = 0
    # 添加 2D mapper 实例并自动开始建图（平面扫描雷达专用）
    mapper = Lidar2DMapper(resolution=0.05, map_size=100)  # 5cm分辨率，100x100米地图
    _global_mapper = mapper  # 设为全局，供信号处理使用
    mapper.active = True  # 自动开始建图
    mapping_status_print_time = 0.0
    
    # 打印启动信息和操作说明
    print("\n" + "="*70)
    print("🚁 Isaac Sim 2D SLAM - 无人机平面激光建图系统")
    print("="*70)
    print("✅ 2D平面建图自动启动中...")
    print("   分辨率: 5cm/pixel | 地图大小: 100x100m | 保存目录: maps/")
    print("\n⌨️  键盘控制:")
    print("   W/A/S/D  - 前/左/后/右移动 (世界坐标系)")
    print("   I/K      - 上升/下降")
    print("   J/L      - 左转/右转 (Yaw旋转)")
    print("\n� 拍照检测:")
    print("   F        - 📸 手动拍照并发送到检测服务器")
    print("              (自动保存RGB图像、深度图和无人机位姿)")
    print("\n�🗺️  建图控制:")
    print("   G        - 暂停/继续建图 (默认自动开始)")
    print("   M        - 💾 保存当前完整SLAM地图 (包含所有累积扫描)")
    print("   C+C      - 🗑️  清除地图 (需连续按两次确认，防止误操作)")
    print("   V        - 实时显示2D地图预览窗口")
    print("   T        - 显示无人机状态")
    print("\n📊 建图流程:")
    print("   1️⃣  程序启动后自动开始累积扫描数据")
    print("   2️⃣  移动无人机探索环境，系统自动建图")
    print("   3️⃣  按 M 键随时保存完整SLAM地图")
    print("   4️⃣  每5秒自动显示累积的扫描和点数")
    print("\n⚠️  注意事项:")
    print("   - 雷达需要预热10-20帧才开始输出数据")
    print("   - 第一次获取数据时会打印详细的数据结构")
    print("   - 保存的地图包含所有累积的扫描，不是单帧")
    print("="*70 + "\n")
    
    # 传感器预热：运行几步让雷达初始化
    if lidar is not None:
        print("[Lidar] 🔄 Warming up sensor (20 frames)...")
        for i in range(20):
            world.step(render=True)
            if i % 5 == 0:
                try:
                    frame_data = lidar.get_current_frame()
                    print(f"[Lidar] Frame {i}: data type={type(frame_data)}, "
                          f"keys={list(frame_data.keys()) if isinstance(frame_data, dict) else 'N/A'}")
                    if frame_data and isinstance(frame_data, dict):
                        pc = frame_data.get('point_cloud')
                        print(f"         point_cloud type={type(pc)}, "
                              f"is_none={pc is None}, "
                              f"size={pc.size if isinstance(pc, np.ndarray) else 'N/A'}")
                        if pc is not None and isinstance(pc, np.ndarray) and pc.size > 0:
                            print(f"[Lidar] ✅ Sensor ready at frame {i}! Point cloud shape: {pc.shape}")
                            break
                except Exception as e:
                    print(f"[Lidar] Frame {i}: Error: {e}")
        print("[Lidar] ✅ Warmup complete, starting main loop\n")
    else:
        print("[Lidar] ⚠️ Lidar is None, skipping warmup\n")
    
    while simulation_app.is_running():
        # 新增：使用 carb 输入接口获取按键（提高可靠性）
        carb_keys = set()
        try:
            app = omni.kit.app.get_app()
            if app and carb is not None and hasattr(app, 'get_input_interface'):
                inp = app.get_input_interface()
                # 只要按着就记录
                key_map = {
                    'W': carb.input.Key.W,
                    'A': carb.input.Key.A,
                    'S': carb.input.Key.S,
                    'D': carb.input.Key.D,
                    'I': carb.input.Key.I,
                    'K': carb.input.Key.K,
                    'J': carb.input.Key.J,
                    'L': carb.input.Key.L,
                    'G': carb.input.Key.G,  # 开始/停止建图
                    'M': carb.input.Key.M,  # 保存地图
                    'C': carb.input.Key.C,  # 清除当前累积
                    'V': carb.input.Key.V,  # 显示/隐藏2D地图预览
                    'F': carb.input.Key.F,  # 拍照并检测
                    'T': carb.input.Key.T   # 显示状态
                }
                for k, kv in key_map.items():
                    if inp.is_key_down(kv):
                        carb_keys.add(k)
        except Exception:
            pass
        with lock:
            current_keys = pressed_keys.copy()
        # 合并 carb 与 pynput
        current_keys |= carb_keys
        
        # 调试：检测到特殊按键时立即打印（帮助诊断误触发）
        if 'C' in current_keys or 'M' in current_keys or 'G' in current_keys:
            if not hasattr(mapper, '_last_special_key_log'):
                mapper._last_special_key_log = 0
            if time.time() - mapper._last_special_key_log > 1.0:
                print(f"[Debug] Special key detected: {current_keys & {'C', 'M', 'G', 'V'}}")
                mapper._last_special_key_log = time.time()
        
        # 建图控制逻辑（带防抖）
        current_time = time.time()
        
        # 初始化按键防抖时间戳
        if not hasattr(mapper, '_last_key_time'):
            mapper._last_key_time = {'G': 0, 'M': 0, 'C': 0, 'V': 0, 'F': 0}
        
        if 'G' in current_keys:
            # 切换建图状态（防抖）
            if current_time - mapper._last_key_time['G'] > 0.5:
                mapper.active = not mapper.active
                status = "✅ 开始建图" if mapper.active else "⏸️  暂停建图"
                print(f"[2DMap] {status}")
                mapper._last_key_time['G'] = current_time
                
        if 'C' in current_keys:
            # 清除地图（需要双重确认：连续按两次C键，间隔0.5-2秒）
            if not hasattr(mapper, '_clear_confirm_time'):
                mapper._clear_confirm_time = 0
                
            time_since_last_c = current_time - mapper._clear_confirm_time
            
            # 第一次按C键：进入确认等待状态
            if time_since_last_c > 2.0:  # 超过2秒重置确认状态
                mapper._clear_confirm_time = current_time
                print(f"[2DMap] ⚠️  清除地图需要确认！请在2秒内再次按C键确认清除")
                print(f"         当前已累积: {mapper.scan_count:,} 次扫描, {mapper.total_points:,} 点")
            # 第二次按C键：在0.5-2秒内，执行清除
            elif 0.5 <= time_since_last_c <= 2.0:
                old_scans = mapper.scan_count
                old_points = mapper.total_points
                mapper.clear()
                print(f"[2DMap] 🗑️  地图已清除 (之前: {old_scans:,} 扫描, {old_points:,} 点)")
                mapper._clear_confirm_time = 0  # 重置确认状态
                mapper._last_key_time['C'] = current_time
            # 按得太快：提示慢一点
            elif time_since_last_c < 0.5:
                print(f"[2DMap] ⚠️  请稍等片刻再确认 ({time_since_last_c:.1f}秒太快)")
                mapper._clear_confirm_time = current_time
                
        if 'M' in current_keys:
            # 保存地图（防抖）
            if current_time - mapper._last_key_time['M'] > 1.0:
                print(f"[2DMap] 🗺️ 正在保存地图...")
                saved = mapper.save_map(prefix="map")
                if saved:
                    print(f"[2DMap] ✅ 地图保存成功")
                else:
                    print(f"[2DMap] ⚠️ 地图保存失败或无数据")
                mapper._last_key_time['M'] = current_time
                
        if 'V' in current_keys:
            # 显示2D地图预览（实时可视化，无需防抖，每帧更新）
            mapper.visualize_map(window_name="2D SLAM Map", scale=2)
        
        # F键拍照并检测
        if 'F' in current_keys:
            # 拍照并发送到检测服务器（防抖1秒）
            if current_time - mapper._last_key_time['F'] > 1.0:
                print(f"\n{'='*60}")
                print(f"📷 [手动拍照] 按下F键，正在拍照...")
                print(f"{'='*60}")
                _send_frame_to_server(frame_counter)
                mapper._last_key_time['F'] = current_time
                print(f"✅ 拍照完成！图像和位姿已保存")
                print(f"{'='*60}\n")
        
        # T键显示状态
        if 'T' in current_keys:
            current_time = time.time()
            if current_time - last_status_time > 1.0:  # 防抖
                # print('\n=== 当前状态 ===')
                # print(f'位置: {controller.last_active_position}')
                # print(f'自动导航: {"激活" if controller.auto_nav["active"] else "未激活"}')
                last_status_time = current_time

        # 若有新的导航输入，启动对点导航
        if _pending_nav_target["new"]:
            with _nav_input_lock:
                tgt = _pending_nav_target["xyz"]
                _pending_nav_target["new"] = False
            controller.set_point_nav_target(tgt)

        # 移除深度避障采集，直接更新
        controller.update(current_keys)
        
        # 若雷达可用，同步位置并建图
        if 'lidar' in globals() and lidar is not None:
            try:
                # 先同步雷达位置到无人机当前位置（确保点云在正确的世界坐标）
                bot_pos, bot_rot = bot.get_world_pose()
                lidar_offset = np.array([0.0, 0.0, 0.15])
                lidar.set_world_pose(position=bot_pos + lidar_offset, orientation=bot_rot)
                
                # 【修复：持续建图，无论 _debug_printed 状态】
                # 只要 mapper.active=True（默认启动时就是True），就持续累积扫描
                if mapper.active:
                    drone_pos = controller.last_active_position
                    drone_yaw = controller.euler_angles[2]  # 获取无人机的yaw角（Z轴旋转）
                    mapper.add_scan(lidar, drone_pos=drone_pos, drone_yaw=drone_yaw)
                    
                    # 前50帧进行详细诊断（帮助调试）
                    if frame_counter < 50 and frame_counter % 10 == 0:
                        try:
                            test_data = lidar.get_current_frame()
                            if frame_counter == 0:
                                print(f"[Debug] Frame {frame_counter}: First scan attempt...")
                            if isinstance(test_data, dict):
                                pc = test_data.get('point_cloud')
                                if isinstance(pc, np.ndarray) and pc.size > 0:
                                    if frame_counter == 0 or frame_counter == 20:
                                        print(f"[Debug] Frame {frame_counter}: ✅ Point cloud shape={pc.shape}, size={pc.size}")
                        except Exception as e:
                            if frame_counter < 10:
                                print(f"[Debug] Frame {frame_counter}: Error: {e}")
            except Exception as e:
                if frame_counter < 10:  # 只在开始时打印错误
                    print(f"[Lidar] Error updating: {e}")
        # 低频打印建图状态（2D mapper 使用不同的统计方式）
        if time.time() - mapping_status_print_time > 5.0:
            mapping_status_print_time = time.time()
            occupied_cells = np.count_nonzero(mapper.grid_map == 2)
            free_cells = np.count_nonzero(mapper.grid_map == 1)
            total_points_str = f"{mapper.total_points:,}" if mapper.total_points > 0 else "0"
            status_icon = "🟢" if mapper.active else "⏸️"
            print(f"[2DMap] {status_icon} Active={mapper.active} | Scans={mapper.scan_count:,} | Points={total_points_str} | Occupied={occupied_cells:,} | Free={free_cells:,} | Pos={controller.last_active_position}")
        frame_counter += 1
        # 🔧 注释掉自动检测，改为按F键手动拍照
        # if frame_counter - _last_send_frame >= _detection_interval and _first_target_set:
        #     _send_frame_to_server(frame_counter)
        #     _last_send_frame = frame_counter
        # 更新相机帧
        if rgb_camera is not None:
            rgb_camera.get_current_frame()
        if depth_camera is not None:
            depth_camera.get_current_frame()
        # 注：雷达的 get_current_frame() 已在建图部分调用，无需重复
        world.step(render=True)
    # 退出前自动保存完整SLAM地图
    print("\n" + "="*70)
    print("🛑 程序退出中...")
    print("="*70)
    try:
        if mapper.scan_count > 0:
            print(f"[2DMapper] 💾 正在保存完整SLAM地图...")
            print(f"           累积扫描: {mapper.scan_count:,} 次")
            print(f"           累积点数: {mapper.total_points:,} 个")
            saved_path = mapper.save_map(prefix="final_map")
            if saved_path:
                print(f"[2DMapper] ✅ 完整地图已保存")
            else:
                print("[2DMapper] ⚠️ 地图保存失败")
        else:
            print("[2DMapper] ⚠️ 无扫描数据，跳过保存")
    except Exception as e:
        print(f"[2DMapper] ❌ 保存地图时出错: {e}")
        import traceback
        traceback.print_exc()
    print("="*70 + "\n")
    # 清理
    simulation_app.close()