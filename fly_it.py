from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import omni.isaac.core.utils.stage as stage_utils
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core import World
from omni.isaac.core.robots import Robot
from omni.isaac.core.utils.prims import create_prim
import omni.replicator.core as rep
from pxr import Usd, UsdGeom
import cv2
import os
import requests
import time
import numpy as np
import threading
import queue
import os
import omni.isaac.core.utils.prims as prims
prims.create_prim("/World/Light", "DomeLight")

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

# 安全导入 carb
try:
    import carb.input as carb_input
    import omni.appwindow as appwindow_mod
except Exception:
    carb_input = None

# 导入 viewport 工具（用于追踪相机）
try:
    from omni.kit.viewport.utility import get_active_viewport
except Exception:
    get_active_viewport = None

# 创建保存检测结果的文件夹
BOXES_SAVE_DIR = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/boxes"
os.makedirs(BOXES_SAVE_DIR, exist_ok=True)
POSE_SAVE_DIR = "/home/user/pos"
os.makedirs(POSE_SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(POSE_SAVE_DIR, "rgb"), exist_ok=True)
os.makedirs(os.path.join(POSE_SAVE_DIR, "depth"), exist_ok=True)
os.makedirs(os.path.join(POSE_SAVE_DIR, "pose"), exist_ok=True)
# ============ 全局变量 ============
lock = threading.Lock()
_key_states = set()
_detection_queue = queue.Queue(maxsize=10)  # 检测任务队列
_detection_result_queue = queue.Queue()     # 检测结果队列
_detection_thread = None
_detection_thread_running = False
APPROACH_ADVANCE_DISTANCE = 0.5  # 单位：米，确认目标后沿朝向前进的距离
# _current_detection_image = None  # ✅ 新增：缓存当前检测用的图像
# _image_lock = threading.Lock()   # ✅ 新增：图像访问锁
_detection_queue = queue.Queue(maxsize=10)
_detection_result_queue = queue.Queue()
_detection_thread = None
_detection_thread_running = False
SAVE_IMAGE = True
_capture_frames = {}  # {capture_id: {image_path, depth_mm, camera_pose, robot_pose, timestamp}}
_capture_frames_lock = threading.Lock()
_capture_id_counter = 0
_max_capture_frames = 20  # 最多保留20帧，防止内存溢出

# 家具位置定义
FURNITURE_LOCATIONS = {
    "床": {
        #"corners": [[-5.100, 3.000], [-5.100, 5.100], [-3.100, 5.100], [-3.100, 2.900]],
        "corners": [[8.809, -0.061], [8.782, 0.312], [8.359, 0.283], [8.385, -0.091]],
        "description": "卧室的床"
    },
    "货架": {
        "corners": [[-3.43, 9.659], [-3.617, 9.598], [-3.521, 9.301], [-3.334, 9.362]],
        "description": "仓库货架区域"
    },
    "桌子": {
        "corners": [[2.622, -2.266], [2.635, -1.892], [2.207, -1.877], [2.193, -2.251]],
        "description": "客厅的桌子"
    },
    "盆栽": {
        "corners": [[8.891, -1.019], [8.891, -0.278], [8.399, -0.278], [8.399, -1.019]],
        "description": "客厅的盆栽"
    },
    "灰色床": {
        "corners": [[1.5, -3.665], [1.853, -3.523], [1.736, -3.233], [1.383, -3.376]],
        "description": "灰色的床"
    },
}

# 巡逻状态
_patrol_mission_state = {
    "active": False,
    "furniture_name": None,
    "target_object": None,
    "target_name_cn": None,
    "corner_waypoints": [],
    "current_corner_idx": 0,
    "found_object": False,
    "waiting_for_detection": False,
    "pause_start_time": None,
    "paused": False,
    "last_capture_time": 0,
    #"capture_interval": 0.1,
    "capture_interval": 1,
    "confirming": False,
    "pending_detection_result": None,
    "detection_started": False,
    "rotating": False,
    "rotation_start_yaw": None,
    "rotation_target_yaw": None,
    "waiting_for_rotation_detection": False,  #  新增：旋转完成后等待检测结果
    "rotation_wait_start_time": None,         #  新增：等待开始时间
    "rotation_detection_submitted": 0,        #  新增：旋转期间提交的检测任务数
    "returning_for_confirmation": False,   # 正在回到命中帧的位姿
    "return_target_capture_id": None,      # 命中帧的 capture_id
    "approaching_object": False,           # 是否在朝物体飞行
    "approach_target": None,               # 逼近的目标位置
    #"approach_stop_distance": 1.0,         # 与物体保持的安全距离
    "confirm_resume_state": None,          # 确认失败后恢复的信息
    "final_aligning": False,               # 是否在最终旋转对齐
    "final_align_direction": 0,            # 最终对齐旋转方向
    "final_align_rotated": 0.0,            # 已旋转角度
    "final_align_max_rotation": np.radians(90),  # 最大允许旋转角度
    "final_align_last_capture": 0.0,
    "final_align_capture_interval": 0.6,
}


# 物体库（P键检测用）
_saved_objects = []
_max_saved_objects = 50

# 检测变量
_detection_initialized = False
_depth_intrin = None


# ============ 深度内参类 ============
class DepthIntrin:
    def __init__(self, fx, fy, ppx, ppy, width, height):
        self.fx = fx
        self.fy = fy
        self.ppx = ppx
        self.ppy = ppy
        self.width = width
        self.height = height


def visualize_and_save_boxes(image_path, boxes, scores, labels=None, save_name=None):
    """
    在图片上画出检测框并保存到指定文件夹
    """
    try:
        print(f"\n📷 [可视化] 开始处理: {image_path}")
        
        # 检查文件是否存在
        if not os.path.exists(image_path):
            print(f"❌ [可视化] 文件不存在: {image_path}")
            return None
        
        file_size = os.path.getsize(image_path)
        print(f"   [可视化] 文件大小: {file_size} 字节")
        
        # 读取原始图片
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"❌ [可视化] cv2.imread 返回 None")
            
            # 尝试用 PIL 读取来诊断问题
            try:
                from PIL import Image
                pil_img = Image.open(image_path)
                print(f"   [可视化] PIL 读取成功: 模式={pil_img.mode}, 大小={pil_img.size}")
                
                # 转换为 numpy 数组
                img = np.array(pil_img)
                
                print(f"   [可视化] PIL转numpy: shape={img.shape}, dtype={img.dtype}")
                
                if len(img.shape) == 2:  # 灰度图
                    print(f"   [可视化] 检测到灰度图，转换为BGR")
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif img.shape[2] == 4:  # RGBA
                    print(f"   [可视化] 检测到RGBA，转换为BGR")
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                elif img.shape[2] == 3 and pil_img.mode == 'RGB':
                    print(f"   [可视化] 检测到RGB，转换为BGR")
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            except Exception as pil_e:
                print(f"❌ [可视化] PIL 也无法读取: {pil_e}")
                return None
        
        print(f"✅ [可视化] 图像读取成功: shape={img.shape}, dtype={img.dtype}, "
              f"min={img.min()}, max={img.max()}, mean={img.mean():.2f}")
        
        # ✅ 验证图像是否正常
        if img.shape[2] != 3:
            print(f"❌ [可视化] 图像通道数错误: {img.shape[2]} (期望3)")
            return None
        
        if img.mean() < 1.0:
            print(f"⚠️ [可视化] 图像可能异常 (mean={img.mean():.2f})")
        
        # 复制图片用于绘制
        img_vis = img.copy()
        
        # 定义颜色列表（BGR格式）
        colors = [
            (0, 255, 0),    # 绿色
            (255, 0, 0),    # 蓝色
            (0, 0, 255),    # 红色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 品红
            (0, 255, 255),  # 黄色
        ]
        
        # 绘制每个检测框
        print(f"   [可视化] 开始绘制 {len(boxes)} 个检测框")
        for i, (box, score) in enumerate(zip(boxes, scores)):
            x1, y1, x2, y2 = map(int, box)
            
            # 选择颜色
            color = colors[i % len(colors)]
            
            # 绘制矩形框（线宽3）
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 3)
            
            # 准备标签文本
            if labels and i < len(labels):
                label_text = f"{labels[i]} {score:.2f}"
            else:
                label_text = f"Object {i+1} {score:.2f}"
            
            # 计算文本尺寸
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
            
            # 绘制文本背景（矩形）
            cv2.rectangle(img_vis, 
                         (x1, y1 - text_h - 10), 
                         (x1 + text_w, y1), 
                         color, 
                         -1)  # 填充矩形
            
            # 绘制文本（白色）
            cv2.putText(img_vis, 
                       label_text, 
                       (x1, y1 - 5), 
                       font, 
                       font_scale, 
                       (255, 255, 255),  # 白色文字
                       thickness)
            
            # 在检测框中心绘制圆点
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(img_vis, (cx, cy), 5, color, -1)
        
        # 在图片顶部添加统计信息
        info_text = f"Detected: {len(boxes)} objects"
        cv2.putText(img_vis, 
                   info_text, 
                   (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 
                   1.0, 
                   (0, 255, 0), 
                   2)
        
        # 生成保存文件名
        if save_name is None:
            import datetime
            now = datetime.datetime.now()
            timestamp = now.strftime('%Y%m%d_%H%M%S_') + f"{now.microsecond:06d}"
            save_name = f"detection_{timestamp}.jpg"
        
        # 保存到指定文件夹
        save_path = os.path.join(BOXES_SAVE_DIR, save_name)
        if SAVE_IMAGE:
            success = cv2.imwrite(save_path, img_vis)
        
        if success:
            # ✅ 验证保存的文件
            verify_saved = cv2.imread(save_path)
            if verify_saved is not None and SAVE_IMAGE:
                print(f"✅ [可视化] 检测结果已保存: {save_path}")
                print(f"   [可视化] 保存文件验证: shape={verify_saved.shape}, "
                      f"size={os.path.getsize(save_path)} 字节")
                return save_path
            else:
                print(f"❌ [可视化] 保存的文件无法读取: {save_path}")
                return None
        else:
            print(f"❌ [可视化] cv2.imwrite 返回 False: {save_path}")
            return None
    
    except Exception as e:
        print(f"❌ [可视化] 异常: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============ 新增：主线程拍照函数 ============
def capture_image_for_detection():
    """在主线程中拍照，返回 capture_id（携带完整上下文）"""
    global rgb_camera, depth_camera, controller
    global _capture_frames, _capture_frames_lock, _capture_id_counter
    global _detection_initialized, _depth_intrin
    
    if rgb_camera is None:
        return None
    
    # 确保检测系统已初始化
    if not _detection_initialized:
        _init_detection()
    
    try:
        # 更新相机（必须在主线程）
        rgb_camera.get_current_frame()
        rgba = rgb_camera.get_rgba()
        
        if rgba is None:
            print("❌ [拍照] 无法获取 RGBA 图像")
            return None
        
        # 转换图像格式
        if rgba.dtype == np.float32 or rgba.dtype == np.float64:
            rgb = (rgba[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)
        else:
            rgb = rgba[:, :, :3].astype(np.uint8)
        
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # 生成唯一文件名
        import datetime
        now = datetime.datetime.now()
        timestamp_str = now.strftime('%Y%m%d_%H%M%S_') + f"{now.microsecond:06d}"
        
        # ✅ 生成唯一 capture_id
        with _capture_frames_lock:
            _capture_id_counter += 1
            capture_id = _capture_id_counter
        
        image_path = f'detection_cid{capture_id}_{timestamp_str}.jpg'
        
        # 保存图像
        success = False
        if SAVE_IMAGE:
            success = cv2.imwrite(image_path, bgr)
        
        if not success:
            if not SAVE_IMAGE:
                 print(f"⚠️ [拍照] SAVE_IMAGE=False, 未保存图像")
            else:
                 print(f"❌ [拍照] 保存失败")
            return None
        
        # 验证图像
        verify_img = cv2.imread(image_path)
        if verify_img is None or len(verify_img.shape) != 3 or verify_img.shape[2] != 3:
            print(f"❌ [拍照] 保存的图像无效")
            return None
        
        print(f"✅ [拍照] capture_id={capture_id}, 文件={image_path}")
        
        # ✅ 获取当前帧的深度图
        depth_mm = _capture_depth_mm(depth_camera)
        
        # ✅ 获取当前帧的相机位姿（世界坐标系）
        camera_position = rgb_camera.get_world_pose()[0]
        camera_rotation = rgb_camera.get_world_pose()[1]
        
        # ✅ 获取当前帧的机器人位姿
        robot_position = controller.last_active_position.copy()
        robot_rotation = controller.last_active_rotation.copy()
        robot_euler = controller.euler_angles.copy()
        
        # ✅ 存储完整的拍照上下文
        with _capture_frames_lock:
            _capture_frames[capture_id] = {
                "capture_id": capture_id,
                "image_path": image_path,
                "depth_mm": depth_mm.copy(),  # 深度图（uint16）
                "camera_position": camera_position.copy(),
                "camera_rotation": camera_rotation.copy(),
                "robot_position": robot_position,
                "robot_rotation": robot_rotation,
                "robot_euler": robot_euler,
                "timestamp": time.time(),
                "timestamp_str": timestamp_str
            }
            
            # 限制缓存数量（删除最旧的）
            if len(_capture_frames) > _max_capture_frames:
                oldest_id = min(_capture_frames.keys())
                old_frame = _capture_frames.pop(oldest_id)
                # 删除旧图片文件
                try:
                    if os.path.exists(old_frame["image_path"]):
                        os.remove(old_frame["image_path"])
                except Exception:
                    pass
        
        return capture_id
    
    except Exception as e:
        print(f"❌ [拍照] 错误: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============ 修改：3D计算函数使用 capture_id ============
def calculate_3d_position_from_capture(capture_id, box):
    global _capture_frames, _capture_frames_lock, _depth_intrin
    
    with _capture_frames_lock:
        if capture_id not in _capture_frames:
            print(f"❌ [3D计算] capture_id={capture_id} 不存在")
            return None
        frame_data = _capture_frames[capture_id]

    if _depth_intrin is None:
        print(f"❌ [3D计算] 相机内参未初始化")
        return None

    try:
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        depth_mm = frame_data["depth_mm"]
        if cy < 0 or cx < 0 or cy >= depth_mm.shape[0] or cx >= depth_mm.shape[1]:
            print(f"⚠️ [3D计算] 坐标超出范围: ({cx}, {cy})")
            return None

        depth_value = depth_mm[cy, cx]
        if depth_value <= 0 or depth_value > 10000:
            print(f"⚠️ [3D计算] 深度值无效: {depth_value}mm")
            return None

        z_cam = depth_value / 1000.0
        x_cam = (cx - _depth_intrin.ppx) * z_cam / _depth_intrin.fx
        y_cam = -((cy - _depth_intrin.ppy) * z_cam / _depth_intrin.fy)
        p_cam = np.array([x_cam, y_cam, z_cam])

        # 临时把相机设到拍照时的位姿，用 cam_to_world
        cam_pos_backup, cam_rot_backup = rgb_camera.get_world_pose()
        rgb_camera.set_world_pose(frame_data["camera_position"], frame_data["camera_rotation"])
        obj_position_world = cam_to_world(rgb_camera.prim_path, p_cam)
        rgb_camera.set_world_pose(cam_pos_backup, cam_rot_backup)

        print(f"✅ [3D计算] capture_id={capture_id}, 世界坐标={obj_position_world}")
        return obj_position_world

    except Exception as e:
        print(f"❌ [3D计算] 错误: {e}")
        import traceback; traceback.print_exc()
        return None
# ============ 修改初始化检测系统：打印完整内参 ============
def _init_detection():
    global _detection_initialized, _depth_intrin, rgb_camera
    if _detection_initialized or rgb_camera is None:
        return
    try:
        _depth_intrin = get_intrinsics_from_camera(rgb_camera)
        _detection_initialized = True
        
        # ✅ 打印完整内参
        print("\n" + "=" * 70)
        print("📷 相机内参 (Camera Intrinsics)")
        print("=" * 70)
        print(f"分辨率 (Resolution):")
        print(f"   宽度 (Width):  {_depth_intrin.width} 像素")
        print(f"   高度 (Height): {_depth_intrin.height} 像素")
        print(f"\n焦距 (Focal Length):")
        print(f"   fx: {_depth_intrin.fx:.2f} 像素")
        print(f"   fy: {_depth_intrin.fy:.2f} 像素")
        print(f"\n主点 (Principal Point):")
        print(f"   ppx (cx): {_depth_intrin.ppx:.2f} 像素")
        print(f"   ppy (cy): {_depth_intrin.ppy:.2f} 像素")
        print(f"\n相机矩阵 (Camera Matrix K):")
        print(f"   ┌                           ┐")
        print(f"   │ {_depth_intrin.fx:8.2f}    0.00   {_depth_intrin.ppx:7.2f} │")
        print(f"   │    0.00   {_depth_intrin.fy:8.2f}  {_depth_intrin.ppy:7.2f} │")
        print(f"   │    0.00      0.00      1.00 │")
        print(f"   └                           ┘")
        
        # 计算视场角
        import math
        fov_x = 2 * math.atan(_depth_intrin.width / (2 * _depth_intrin.fx)) * 180 / math.pi
        fov_y = 2 * math.atan(_depth_intrin.height / (2 * _depth_intrin.fy)) * 180 / math.pi
        print(f"\n视场角 (Field of View):")
        print(f"   水平 FOV: {fov_x:.1f}°")
        print(f"   垂直 FOV: {fov_y:.1f}°")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"⚠️ 相机内参初始化失败: {e}")
        # 使用默认内参
        _depth_intrin = DepthIntrin(525.0, 525.0, 320.0, 240.0, 1280, 720)
        print("\n⚠️ 使用默认内参 (1280x720, fx=fy=525)")
def print_camera_intrinsics():
    """打印当前相机的完整内参信息"""
    global _depth_intrin, rgb_camera
    
    if not _detection_initialized:
        print("\n⚠️ 检测系统未初始化，正在初始化...")
        _init_detection()
    
    if _depth_intrin is None:
        print("\n❌ 无法获取相机内参")
        return
    
    print("\n" + "=" * 70)
    print("📷 相机完整内参 (Full Camera Intrinsics)")
    print("=" * 70)
    
    # 基本参数
    print(f"\n【分辨率】")
    print(f"   宽度 (Width):  {_depth_intrin.width} 像素")
    print(f"   高度 (Height): {_depth_intrin.height} 像素")
    print(f"   宽高比 (Aspect Ratio): {_depth_intrin.width / _depth_intrin.height:.3f}")
    
    # 焦距
    print(f"\n【焦距 (Focal Length)】")
    print(f"   fx: {_depth_intrin.fx:.6f} 像素")
    print(f"   fy: {_depth_intrin.fy:.6f} 像素")
    print(f"   焦距比 (fx/fy): {_depth_intrin.fx / _depth_intrin.fy:.6f}")
    
    # 主点
    print(f"\n【主点 (Principal Point)】")
    print(f"   ppx (cx): {_depth_intrin.ppx:.6f} 像素")
    print(f"   ppy (cy): {_depth_intrin.ppy:.6f} 像素")
    print(f"   偏移量: ({_depth_intrin.ppx - _depth_intrin.width/2:.2f}, "
          f"{_depth_intrin.ppy - _depth_intrin.height/2:.2f}) 像素")
    # 相机矩阵
    print(f"\n【相机矩阵 K (3x3)】")
    print(f"   ┌                                      ┐")
    print(f"   │ {_depth_intrin.fx:12.6f}    0.000000   {_depth_intrin.ppx:10.6f} │")
    print(f"   │    0.000000   {_depth_intrin.fy:12.6f}  {_depth_intrin.ppy:10.6f} │")
    print(f"   │    0.000000      0.000000      1.000000 │")
    print(f"   └                                      ┘")
    
    # 视场角
    import math
    fov_x = 2 * math.atan(_depth_intrin.width / (2 * _depth_intrin.fx)) * 180 / math.pi
    fov_y = 2 * math.atan(_depth_intrin.height / (2 * _depth_intrin.fy)) * 180 / math.pi
    fov_diag = 2 * math.atan(math.sqrt(_depth_intrin.width**2 + _depth_intrin.height**2) / 
                               (2 * math.sqrt(_depth_intrin.fx**2 + _depth_intrin.fy**2))) * 180 / math.pi
    
    print(f"\n【视场角 (Field of View)】")
    print(f"   水平 FOV: {fov_x:.2f}°")
    print(f"   垂直 FOV: {fov_y:.2f}°")
    print(f"   对角 FOV: {fov_diag:.2f}°")
    if rgb_camera is not None:
        try:
            sensor_w_mm = rgb_camera.get_horizontal_aperture()
            sensor_h_mm = rgb_camera.get_vertical_aperture()
            focal_length_mm = rgb_camera.get_focal_length()
            
            print(f"\n【物理参数】")
            print(f"   传感器宽度: {sensor_w_mm:.3f} mm")
            print(f"   传感器高度: {sensor_h_mm:.3f} mm")
            print(f"   焦距 (物理): {focal_length_mm:.3f} mm")
            
            # 计算像素尺寸
            pixel_size_x = sensor_w_mm / _depth_intrin.width
            pixel_size_y = sensor_h_mm / _depth_intrin.height
            print(f"   像素尺寸: {pixel_size_x:.6f} mm/px × {pixel_size_y:.6f} mm/px")
        except Exception:
            pass
    
    # 投影公式
    print(f"\n【投影公式】")
    print(f"   像素坐标 → 归一化坐标:")
    print(f"      x_norm = (u - {_depth_intrin.ppx:.2f}) / {_depth_intrin.fx:.2f}")
    print(f"      y_norm = (v - {_depth_intrin.ppy:.2f}) / {_depth_intrin.fy:.2f}")
    print(f"\n   归一化坐标 → 3D相机坐标 (深度 Z):")
    print(f"      X_cam = x_norm × Z")
    print(f"      Y_cam = y_norm × Z")
    print(f"      Z_cam = Z")
# ============ 新增：主线程计算3D坐标函数 ============
def calculate_3d_position(box, depth_mm):
    """在主线程中计算物体的3D世界坐标"""
    global rgb_camera, _depth_intrin, controller
    
    # ✅ 确保检测系统已初始化
    if not _detection_initialized or _depth_intrin is None:
        print(f"⚠️ [3D计算] 检测系统未初始化，正在初始化...")
        _init_detection()
        
        # 再次检查
        if _depth_intrin is None:
            print(f"❌ [3D计算] 相机内参初始化失败")
            return None
    
    try:
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        
        # 检查坐标是否在图像范围内
        if cy >= depth_mm.shape[0] or cx >= depth_mm.shape[1]:
            print(f"⚠️ [3D计算] 坐标超出图像范围: ({cx}, {cy})")
            return None
        
        if cy < 0 or cx < 0:
            print(f"⚠️ [3D计算] 坐标为负值: ({cx}, {cy})")
            return None
        
        depth_value = depth_mm[cy, cx]
        if depth_value <= 0 or depth_value > 10000:
            print(f"⚠️ [3D计算] 深度值无效: {depth_value}mm")
            return None
        
        z_cam = depth_value / 1000.0
        x_cam = (cx - _depth_intrin.ppx) * z_cam / _depth_intrin.fx
        #y_cam = (cy - _depth_intrin.ppy) * z_cam / _depth_intrin.fy
        y_cam = -((cy - _depth_intrin.ppy) * z_cam / _depth_intrin.fy)
        obj_position_camera = np.array([x_cam, y_cam, z_cam])
        obj_position_world = cam_to_world(rgb_camera.prim_path, obj_position_camera)
        
        return obj_position_world
    
    except Exception as e:
        print(f"❌ [3D计算] 错误: {e}")
        import traceback
        traceback.print_exc()
        return None

    
# ============ 检测线程工作函数 ============
def detection_worker():
    """后台检测线程，只负责API调用，不访问仿真器"""
    global _detection_thread_running, _detection_queue, _detection_result_queue
    
    print("✅ 检测线程已启动")
    
    while _detection_thread_running:
        try:
            task = _detection_queue.get(timeout=1.0)
            
            if task is None:
                break
            
            # ✅ 解包任务（包含 capture_id）
            corner_idx, target_object_en, target_object_cn, image_path, capture_id = task
            
            print(f"🔍 [检测线程] capture_id={capture_id}, 目标={target_object_cn}")
            
            # 验证图片
            test_img = cv2.imread(image_path)
            if test_img is None:
                print(f"❌ [检测线程] 无法读取图片")
                _detection_result_queue.put({
                    "corner_idx": corner_idx,
                    "target_cn": target_object_cn,
                    "capture_id": capture_id,  # ✅ 携带 capture_id
                    "box": None,
                    "timestamp": time.time(),
                    "error": "图片读取失败"
                })
                _detection_queue.task_done()
                continue
            
            try:
                # 调用API
                result_json = access_server_seg(
                    image_path, 
                    'to_CoCo', 
                    [target_object_en], 
                    ['它在哪里？']
                )
                
                if result_json and 'boxes' in result_json:
                    boxes = result_json['boxes']
                    scores = result_json['scores']
                    labels = result_json.get('labels', [])
                    
                    # 可视化
                    save_name = f"cid{capture_id}_c{corner_idx+1}_{target_object_cn}.jpg"
                    visualize_and_save_boxes(image_path, boxes, scores, labels, save_name)
                    
                    # 找到最高分
                    valid_idx = None
                    max_score = 0
                    for i, score in enumerate(scores):
                        if score > max_score and score >= 0.6:
                            max_score = score
                            valid_idx = i
                    
                    if valid_idx is not None:
                        _detection_result_queue.put({
                            "corner_idx": corner_idx,
                            "target_cn": target_object_cn,
                            "target_en": target_object_en,
                            "box": boxes[valid_idx],
                            "confidence": max_score,
                            "capture_id": capture_id,  # ✅ 携带 capture_id
                            "timestamp": time.time()
                        })
                        
                        print(f"✅ [检测线程] capture_id={capture_id}, 找到 {target_object_cn}，置信度={max_score:.2f}")
                    else:
                        _detection_result_queue.put({
                            "corner_idx": corner_idx,
                            "target_cn": target_object_cn,
                            "capture_id": capture_id,  # ✅ 携带 capture_id
                            "box": None,
                            "timestamp": time.time()
                        })
                        print(f"❌ [检测线程] capture_id={capture_id}, 未找到 {target_object_cn}")
                else:
                    _detection_result_queue.put({
                        "corner_idx": corner_idx,
                        "target_cn": target_object_cn,
                        "capture_id": capture_id,  # ✅ 携带 capture_id
                        "box": None,
                        "timestamp": time.time()
                    })
            
            except Exception as e:
                print(f"⚠️ [检测线程] capture_id={capture_id}, 检测出错: {e}")
                _detection_result_queue.put({
                    "corner_idx": corner_idx,
                    "target_cn": target_object_cn,
                    "capture_id": capture_id,  # ✅ 携带 capture_id
                    "box": None,
                    "timestamp": time.time(),
                    "error": str(e)
                })
            
            _detection_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            print(f"❌ [检测线程] 错误: {e}")
    
    print("⏹️ 检测线程已停止")
# ============ 停止检测线程 ============
def stop_detection_thread():
    """停止后台检测线程"""
    global _detection_thread, _detection_thread_running, _detection_queue
    
    if _detection_thread is None or not _detection_thread.is_alive():
        return
    
    print("正在停止检测线程...")
    _detection_thread_running = False
    
    # 发送退出信号
    try:
        _detection_queue.put(None, timeout=1.0)
    except queue.Full:
        pass
    
    # 等待线程结束（最多3秒）
    _detection_thread.join(timeout=3.0)
    print("检测线程已停止")

# ============ 启动检测线程 ============
def start_detection_thread():
    """启动后台检测线程"""
    global _detection_thread, _detection_thread_running
    
    if _detection_thread is not None and _detection_thread.is_alive():
        print("检测线程已在运行")
        return
    
    _detection_thread_running = True
    _detection_thread = threading.Thread(target=detection_worker, daemon=True)
    _detection_thread.start()
    print("检测线程已启动")

# ============ 相机坐标转世界坐标 ============
def cam_to_world(cam_prim_path, p_cam):
    try:
        stage = stage_utils.get_current_stage()
        if stage is None:
            return p_cam
        
        prim = stage.GetPrimAtPath(cam_prim_path)
        if not prim or not prim.IsValid():
            return p_cam
        
        xformable = UsdGeom.Xformable(prim)
        mat = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        M = np.array(mat)
        R = M[:3, :3]
        t = M[:3, 3]
        return R @ p_cam + t
    except Exception:
        return p_cam

# ============ 获取相机内参 ============
def get_intrinsics_from_camera(cam):
    W, H = cam.get_resolution()
    f_mm = cam.get_focal_length()
    sensor_w_mm = cam.get_horizontal_aperture()
    sensor_h_mm = cam.get_vertical_aperture()
    fx_px = f_mm / sensor_w_mm * W if sensor_w_mm else W
    fy_px = f_mm / sensor_h_mm * H if sensor_h_mm else H
    return DepthIntrin(fx_px, fy_px, W/2.0, H/2.0, W, H)

# ============ 初始化检测系统 ============
def _init_detection():
    global _detection_initialized, _depth_intrin, rgb_camera
    if _detection_initialized or rgb_camera is None:
        return
    try:
        _depth_intrin = get_intrinsics_from_camera(rgb_camera)
        _detection_initialized = True
    except Exception:
        _depth_intrin = DepthIntrin(525.0, 525.0, 320.0, 240.0, 1280, 720)

# ============ 获取深度图 ============
def _capture_depth_mm(cam):
    global depth_annotator
    try:
        depth_data = depth_annotator.get_data()
        depth = np.array(depth_data, dtype=np.float32)
    except Exception:
        depth = np.full((720, 1280), 5.0, dtype=np.float32)

    depth = np.nan_to_num(depth, nan=100.0, posinf=100.0, neginf=0.0)
    depth = np.clip(depth, 0.05, 100.0)
    
    if depth.ndim > 2:
        depth = depth[:, :, 0] if depth.shape[2] > 0 else depth.squeeze()
    
    return (depth * 1000.0).astype(np.uint16)

# ============ 调用检测API ============
def access_server_seg(image_path, api_key, object_names, questions):
    """
    调用检测API（最终修复版 - 支持两种响应格式）
    """
    url = 'http://106.12.158.142:5166/use_model'
    
    str_names = ''
    for s in object_names:
        str_names = str_names + s
        str_names = str_names + ','

    str_questions = ''
    for q in questions:
        str_questions = str_questions + q
        str_questions = str_questions + ','
    
    # ✅ 修复：使用"检测"模式（而不是"分割"）
    data = {
        'model': 'perception',
        'api_key': api_key,
        'object_names': str_names,
        'questions': str_questions,
        'threshold': '0.30',          # ✅ 降低阈值到 0.30
        'nms_threshold': '0.30',      # ✅ 降低 NMS 阈值
        'img_type': '2D',
        'func': '检测',              # ✅ 改为"检测"
    }
    
    try:
        files = {
            'image': open(image_path, 'rb'),
        }
            
        print(f"   [API] 发送请求:")
        print(f"      物体: {object_names}")
        print(f"      阈值: threshold={data['threshold']}, nms={data['nms_threshold']}")
        print(f"      功能: {data['func']}")
            
        response = requests.post(url, files=files, data=data, timeout=30)
        
        print(f"   [API] 响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            result_json = response.json()
            
            print(f"   [API] 原始响应键: {list(result_json.keys())}")
            
            # ========== ✅ 处理"检测"模式（直接返回 boxes）==========
            if 'boxes' in result_json and 'scores' in result_json:
                boxes = result_json['boxes']
                scores = result_json['scores']
                labels = result_json.get('labels', object_names * len(boxes) if len(boxes) > 0 else [])
                
                print(f"   [API] 检测模式: boxes={len(boxes)}, scores={scores[:5] if len(scores) > 5 else scores}")
                
                if len(boxes) == 0:
                    print(f"   [API] ❌ 未检测到任何物体 (boxes 为空)")
                    print(f"   [API] 建议:")
                    print(f"      1. 降低阈值 (当前: {data['threshold']})")
                    print(f"      2. 检查图像是否清晰")
                    print(f"      3. 确认物体在画面中")
                    return None
                
                # 过滤低置信度结果
                filtered_boxes = []
                filtered_scores = []
                filtered_labels = []
                
                for i, (box, score) in enumerate(zip(boxes, scores)):
                    if score >= 0.30:  # ✅ 阈值改为 0.30
                        filtered_boxes.append(box)
                        filtered_scores.append(score)
                        filtered_labels.append(labels[i] if i < len(labels) else object_names[0])
                        print(f"   [API] ✅ {labels[i] if i < len(labels) else object_names[0]}: "
                              f"box={box}, score={score:.2f}")
                
                if len(filtered_boxes) == 0:
                    print(f"   [API] ⚠️ 所有检测结果置信度都低于 0.30")
                    return None
                
                print(f"   [API] 过滤后: boxes={len(filtered_boxes)}, labels={filtered_labels}")
                
                result_json['boxes'] = filtered_boxes
                result_json['scores'] = filtered_scores
                result_json['labels'] = filtered_labels
                
                return result_json
            
            # ========== ✅ 处理"分割"模式（返回 cls_mask_list）==========
            elif 'cls_mask_list' in result_json:
                cls_mask_list = result_json['cls_mask_list']
                print(f"   [API] 分割模式: cls_mask_list 类型={type(cls_mask_list)}, 长度={len(cls_mask_list)}")
                
                if len(cls_mask_list) == 0:
                    print(f"   [API] ❌ cls_mask_list 为空")
                    return None
                
                # 打印前3个元素
                if len(cls_mask_list) > 0:
                    print(f"   [API] 前3个元素预览:")
                    for i, item in enumerate(cls_mask_list[:3]):
                        print(f"      [{i}] 类型={type(item)}, 长度={len(item) if hasattr(item, '__len__') else 'N/A'}")
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            print(f"           类别={item[0]}, 掩码点数={len(item[1]) if isinstance(item[1], list) else 'N/A'}")
                
                boxes, scores, labels = [], [], []
                
                for item in cls_mask_list:
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        print(f"   [API] ⚠️ 跳过无效元素: {item}")
                        continue
                    
                    class_name = str(item[0])
                    mask_points = item[1]
                    
                    if not isinstance(mask_points, list) or len(mask_points) == 0:
                        print(f"   [API] ⚠️ {class_name} 的掩码点为空")
                        continue
                    
                    # 检查掩码点是否全为0
                    try:
                        points_flat = np.array(mask_points).flatten()
                        if points_flat.sum() == 0:
                            print(f"   [API] ⚠️ {class_name} 的掩码点全为0（分割失败）")
                            continue
                    except Exception:
                        pass
                    
                    try:
                        points = np.array(mask_points, dtype=np.float32)
                        
                        if points.ndim != 2 or points.shape[1] != 2:
                            print(f"   [API] ⚠️ {class_name} 的掩码点形状错误: {points.shape}")
                            continue
                        
                        x_min, y_min = points.min(axis=0)
                        x_max, y_max = points.max(axis=0)
                        
                        if x_max <= x_min or y_max <= y_min:
                            print(f"   [API] ⚠️ {class_name} 的边界框无效: [{x_min}, {y_min}, {x_max}, {y_max}]")
                            continue
                        
                        boxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])
                        scores.append(0.9)
                        labels.append(class_name)
                        
                        print(f"   [API] ✅ 解析成功: {class_name} -> box=[{x_min:.1f}, {y_min:.1f}, {x_max:.1f}, {y_max:.1f}]")
                    
                    except Exception as e:
                        print(f"   [API] ❌ 解析 {class_name} 失败: {e}")
                        continue
                
                print(f"   [API] 最终解析: boxes={len(boxes)}, labels={labels}")
                
                result_json['boxes'] = boxes
                result_json['scores'] = scores
                result_json['labels'] = labels
                
                return result_json if len(boxes) > 0 else None
            
            else:
                print(f"   [API] ❌ 响应中既没有 'boxes' 也没有 'cls_mask_list'")
                print(f"   [API] 完整响应: {result_json}")
                return None
        else:
            print(f"   [API] ❌ HTTP错误: {response.status_code}")
            print(f"   [API] 响应内容: {response.text[:500]}")
            return None
    
    except FileNotFoundError:
        print(f"   [API] ❌ 文件不存在: {image_path}")
        return None
    except requests.exceptions.Timeout:
        print(f"   [API] ❌ 请求超时（30秒）")
        return None
    except Exception as e:
        print(f"   [API] ❌ 异常: {e}")
        import traceback
        traceback.print_exc()
        return None
# ============ 分割API调用（用于获取角点） ============
def access_server_seg_for_segmentation(image_path, object_names=None):
    """
    调用分割API，获取物体掩码（cls_mask_list）
    端口1644的API只需要传图片，会自动识别物体并返回cls_mask_list
    参考 get_edge_point.py 的调用方式
    """
    url = 'http://106.12.158.142:1644/predict'
    
    try:
        print(f"   [分割API] 发送请求到端口1644...")
        
        with open(image_path, 'rb') as img_file:
            files = {'image': img_file}
            response = requests.post(url, files=files, timeout=30)
        
        if response.status_code == 200:
            result_json = response.json()
            
            if 'cls_mask_list' in result_json:
                cls_mask_list = result_json['cls_mask_list']
                print(f"   [分割API] 检测到 {len(cls_mask_list)} 个物体掩码")
                
                # 打印检测到的物体类别
                if len(cls_mask_list) > 0:
                    detected_classes = [item[0] for item in cls_mask_list if isinstance(item, (list, tuple)) and len(item) >= 2]
                    print(f"   [分割API] 物体类别: {detected_classes}")
                
                return cls_mask_list
            else:
                print(f"   [分割API] ❌ 响应中没有 cls_mask_list")
                print(f"   [分割API] 响应键: {list(result_json.keys())}")
                return None
        else:
            print(f"   [分割API] ❌ HTTP错误: {response.status_code}")
            return None
    
    except Exception as e:
        print(f"   [分割API] ❌ 异常: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============ 掩码角点提取与转换 ============
def get_bounding_box_corners_from_mask(mask_coords):
    """
    从掩码坐标计算2D边界框的四个角点
    返回: [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
    依次为：左上、右上、右下、左下
    """
    mask_coords = np.array(mask_coords, dtype=np.int32)
    
    min_x = np.min(mask_coords[:, 0])
    max_x = np.max(mask_coords[:, 0])
    min_y = np.min(mask_coords[:, 1])
    max_y = np.max(mask_coords[:, 1])
    
    corners = [
        (min_x, min_y),  # 左上
        (max_x, min_y),  # 右上
        (max_x, max_y),  # 右下
        (min_x, max_y),  # 左下
    ]
    return corners


def get_mask_median_depth(mask_coords, depth_mm):
    """
    获取掩码区域内的中位数深度（毫米）
    """
    h, w = depth_mm.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(mask_coords, dtype=np.int32)], 1)
    
    mask_depths = depth_mm[mask > 0]
    valid_depths = mask_depths[mask_depths > 0]
    
    if len(valid_depths) > 0:
        return np.median(valid_depths)
    return 0


def get_camera_transform_matrix(camera_prim_path):
    """
    获取相机的变换矩阵（用于保存拍照时的位姿）
    
    Returns:
        4x4 变换矩阵 np.array
    """
    try:
        stage = stage_utils.get_current_stage()
        if stage is None:
            return np.eye(4)
        
        prim = stage.GetPrimAtPath(camera_prim_path)
        if not prim or not prim.IsValid():
            return np.eye(4)
        
        xformable = UsdGeom.Xformable(prim)
        mat = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array(mat)
    except Exception:
        return np.eye(4)


def pixel_to_camera_coordinate(pixel_x, pixel_y, depth_mm_value, depth_intrin):
    """
    将像素坐标和深度转换为相机坐标系（机器人坐标系）
    
    相机坐标系定义（与机器人坐标系对齐）:
    - X轴: 向右
    - Y轴: 向下 (在图像中是向下，但转换后取负变为向上)
    - Z轴: 向前（深度方向）
    
    Args:
        pixel_x, pixel_y: 像素坐标
        depth_mm_value: 深度值（毫米）
        depth_intrin: 相机内参对象
    
    Returns:
        相机坐标 np.array([x_cam, y_cam, z_cam]) 或 None
        - x_cam: 左右偏移（正值=右，负值=左）
        - y_cam: 上下偏移（正值=上，负值=下）
        - z_cam: 前方深度（正值=前方）
    """
    if depth_intrin is None or depth_mm_value <= 0:
        return None
    
    # 从毫米转米
    z_cam = depth_mm_value / 1000.0  # 前方深度
    x_cam = (pixel_x - depth_intrin.ppx) * z_cam / depth_intrin.fx  # 左右偏移
    y_cam = -((pixel_y - depth_intrin.ppy) * z_cam / depth_intrin.fy)  # 上下偏移（取负使向上为正）
    
    return np.array([x_cam, y_cam, z_cam])


def camera_to_world_with_robot_pose(x_cam, z_cam, robot_position, robot_yaw):
    """
    使用机器人位姿将相机坐标转换为世界坐标
    
    物体在机器人前方，所以:
    - z_cam 是向前的距离
    - x_cam 是左右偏移
    
    根据机器人yaw角旋转后得到世界坐标
    
    Args:
        x_cam: 相机坐标系中的左右偏移（米）
        z_cam: 相机坐标系中的前方深度（米）
        robot_position: 机器人世界坐标 [x, y, z]
        robot_yaw: 机器人yaw角（弧度）
    
    Returns:
        世界坐标 [world_x, world_y]
    """
    # 旋转相机坐标到世界坐标
    # 机器人前方是 cos(yaw), sin(yaw) 方向
    # 机器人右侧是 cos(yaw+90°), sin(yaw+90°) = -sin(yaw), cos(yaw) 方向
    
    cos_yaw = np.cos(robot_yaw)
    sin_yaw = np.sin(robot_yaw)
    
    # 世界坐标 = 机器人位置 + 前方偏移(z_cam) + 右侧偏移(x_cam)
    world_x = robot_position[0] + z_cam * cos_yaw + x_cam * (-sin_yaw)
    world_y = robot_position[1] + z_cam * sin_yaw + x_cam * cos_yaw
    
    return world_x, world_y


def calculate_object_corners_in_world(center_x_cam, center_z_cam, half_width, half_height, 
                                       robot_position, robot_yaw, ground_z=0.3):
    """
    计算物体在世界坐标系中的四个角点
    
    在相机坐标系中，物体是一个矩形区域:
    - 中心: (center_x_cam, center_z_cam)
    - 宽度: 2 * half_width (左右方向)
    - 高度: 2 * half_height (前后方向，在水平面上)
    
    Args:
        center_x_cam: 物体中心在相机坐标系中的左右偏移
        center_z_cam: 物体中心在相机坐标系中的前方深度
        half_width: 物体半宽（米，左右方向）
        half_height: 物体半高（米，前后方向）
        robot_position: 机器人世界坐标
        robot_yaw: 机器人yaw角（弧度）
        ground_z: 地面高度（机器人飞行高度）
    
    Returns:
        四个角点的世界坐标 [[x,y,z], [x,y,z], [x,y,z], [x,y,z]]
        顺序：左前、右前、右后、左后（相对于机器人视角）
    """
    # 在相机坐标系中的四个角点
    corners_cam = [
        (center_x_cam - half_width, center_z_cam + half_height),  # 左前
        (center_x_cam + half_width, center_z_cam + half_height),  # 右前
        (center_x_cam + half_width, center_z_cam - half_height),  # 右后
        (center_x_cam - half_width, center_z_cam - half_height),  # 左后
    ]
    
    # 转换每个角点到世界坐标
    corners_world = []
    for x_cam, z_cam in corners_cam:
        world_x, world_y = camera_to_world_with_robot_pose(x_cam, z_cam, robot_position, robot_yaw)
        corners_world.append([world_x, world_y, ground_z])
    
    return corners_world



def visualize_segmentation_masks(bgr_image, cls_mask_list, corner_results, save_dir=None):
    """
    在图像上绘制分割掩码和角点
    
    Args:
        bgr_image: BGR格式的原始图像
        cls_mask_list: 分割API返回的 [(cls_name, mask_coords), ...]
        corner_results: 角点计算结果列表
        save_dir: 保存目录，默认为当前脚本目录下的image文件夹
    
    Returns:
        保存的图像路径
    """
    import random
    
    # 默认保存目录
    if save_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(script_dir, "image")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 复制图像用于绘制
    vis_image = bgr_image.copy()
    
    # 为每个物体分配颜色
    colors = {}
    
    for item in cls_mask_list:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        
        cls_name = str(item[0])
        mask_coords = item[1]
        
        if not isinstance(mask_coords, list) or len(mask_coords) == 0:
            continue
        
        try:
            mask_coords_arr = np.array(mask_coords, dtype=np.int32)
            
            if mask_coords_arr.ndim != 2 or mask_coords_arr.shape[1] != 2:
                continue
            
            # 生成随机颜色
            if cls_name not in colors:
                colors[cls_name] = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
            color = colors[cls_name]
            
            # 创建透明掩码
            mask_overlay = vis_image.copy()
            cv2.fillPoly(mask_overlay, [mask_coords_arr], color)
            
            # 混合原图和掩码
            alpha = 0.4
            vis_image = cv2.addWeighted(vis_image, 1 - alpha, mask_overlay, alpha, 0)
            
            # 绘制边界框
            min_x = int(np.min(mask_coords_arr[:, 0]))
            max_x = int(np.max(mask_coords_arr[:, 0]))
            min_y = int(np.min(mask_coords_arr[:, 1]))
            max_y = int(np.max(mask_coords_arr[:, 1]))
            
            cv2.rectangle(vis_image, (min_x, min_y), (max_x, max_y), color, 2)
            
            # 绘制类别标签
            label = f"{cls_name}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            # 标签背景
            cv2.rectangle(vis_image, (min_x, min_y - text_h - 10), (min_x + text_w + 10, min_y), color, -1)
            cv2.putText(vis_image, label, (min_x + 5, min_y - 5), font, font_scale, (255, 255, 255), thickness)
            
        except Exception as e:
            print(f"   ⚠️ 可视化 {cls_name} 失败: {e}")
            continue
    
    # 在图像上标注角点信息
    y_offset = 30
    for i, obj in enumerate(corner_results):
        obj_name = obj["name"]
        corners = obj["corners_world"]
        size_m = obj.get("size_m", [0, 0])
        
        info_text = f"{obj_name}: {size_m[0]:.2f}x{size_m[1]:.2f}m"
        cv2.putText(vis_image, info_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y_offset += 20
    
    # 生成文件名
    import datetime
    now = datetime.datetime.now()
    timestamp = now.strftime('%Y%m%d_%H%M%S')
    filename = f"seg_mask_{timestamp}.jpg"
    save_path = os.path.join(save_dir, filename)
    
    # 保存图像
    cv2.imwrite(save_path, vis_image)
    print(f"   📷 分割可视化已保存: {save_path}")
    
    return save_path


def process_segmentation_and_get_corners(cls_mask_list, depth_mm, depth_intrin, robot_position, robot_yaw):
    """
    处理分割结果，提取角点并转换为世界坐标
    
    使用机器人位姿（位置 + yaw角）进行坐标转换：
    1. 计算物体中心在相机坐标系中的位置（x=左右偏移，z=前方深度）
    2. 使用机器人yaw角旋转到世界坐标系
    3. 加上机器人位置得到世界坐标
    4. 生成以物体中心为原点的矩形角点
    
    Args:
        cls_mask_list: 分割API返回的 [(cls_name, mask_coords), ...]
        depth_mm: 深度图（毫米，uint16）
        depth_intrin: 相机内参
        robot_position: 机器人位置 [x, y, z]
        robot_yaw: 机器人yaw角（弧度）
    
    Returns:
        List of dicts: [{"name": "物体名", "corners_world": [[x,y,z], ...]}]
    """
    results = []
    ground_z = robot_position[2] if robot_position is not None else 0.3  # 使用机器人高度作为地面高度
    
    print(f"   📍 机器人位置: ({robot_position[0]:.2f}, {robot_position[1]:.2f}, {robot_position[2]:.2f})")
    print(f"   📐 机器人yaw角: {np.degrees(robot_yaw):.1f}°")
    
    for item in cls_mask_list:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        
        cls_name = str(item[0])
        mask_coords = item[1]
        
        if not isinstance(mask_coords, list) or len(mask_coords) == 0:
            continue
        
        try:
            mask_coords_arr = np.array(mask_coords, dtype=np.float32)
            
            if mask_coords_arr.ndim != 2 or mask_coords_arr.shape[1] != 2:
                continue
            
            # 检查掩码是否有效（非全零）
            if mask_coords_arr.sum() == 0:
                continue
            
            # 获取2D边界框
            min_x = int(np.min(mask_coords_arr[:, 0]))
            max_x = int(np.max(mask_coords_arr[:, 0]))
            min_y = int(np.min(mask_coords_arr[:, 1]))
            max_y = int(np.max(mask_coords_arr[:, 1]))
            
            # 2D边界框尺寸
            bbox_width_px = max_x - min_x
            bbox_height_px = max_y - min_y
            
            if bbox_width_px <= 0 or bbox_height_px <= 0:
                continue
            
            # 计算2D中心点像素坐标
            center_x_px = (min_x + max_x) / 2.0
            center_y_px = (min_y + max_y) / 2.0
            
            # 获取掩码区域的中位数深度
            median_depth = get_mask_median_depth(mask_coords_arr, depth_mm)
            
            if median_depth <= 0:
                print(f"   ⚠️ {cls_name}: 无法获取有效深度")
                continue
            
            # 将像素坐标转换为相机坐标系
            center_cam = pixel_to_camera_coordinate(center_x_px, center_y_px, median_depth, depth_intrin)
            
            if center_cam is None:
                print(f"   ⚠️ {cls_name}: 无法计算相机坐标")
                continue
            
            # 相机坐标：x_cam=左右偏移，z_cam=前方深度
            x_cam = center_cam[0]
            z_cam = center_cam[2]  # 这是前方距离
            
            # 使用机器人位姿转换到世界坐标
            world_x, world_y = camera_to_world_with_robot_pose(x_cam, z_cam, robot_position, robot_yaw)
            
            # 估算物体实际尺寸
            depth_m = median_depth / 1000.0
            real_width = bbox_width_px * depth_m / depth_intrin.fx   # 左右方向的尺寸
            real_height = bbox_height_px * depth_m / depth_intrin.fy  # 上下方向的尺寸，投影到水平面作为前后尺寸
            
            # 添加边距（10%）
            margin = 0.1
            half_width = real_width / 2.0 * (1 + margin)
            half_height = real_height / 2.0 * (1 + margin)
            
            # 生成四个角点（使用机器人位姿进行旋转）
            corners_world = calculate_object_corners_in_world(
                x_cam, z_cam, half_width, half_height,
                robot_position, robot_yaw, ground_z
            )
            
            # 详细调试输出
            print(f"   ✅ {cls_name}:")
            print(f"      2D中心: ({center_x_px:.0f}, {center_y_px:.0f})px")
            print(f"      2D边界框: {bbox_width_px}x{bbox_height_px}px")
            print(f"      深度: {median_depth:.0f}mm = {depth_m:.3f}m")
            print(f"      相机坐标: (x={x_cam:.3f}, z={z_cam:.3f})m")
            print(f"      实际尺寸: {real_width:.3f}m x {real_height:.3f}m")
            print(f"      世界中心: ({world_x:.3f}, {world_y:.3f})")
            print(f"      角点:")
            corner_names = ["左前", "右前", "右后", "左后"]
            for i, (corner, name) in enumerate(zip(corners_world, corner_names)):
                print(f"         {name}: [{corner[0]:.3f}, {corner[1]:.3f}]")
            
            results.append({
                "name": cls_name,
                "corners_world": corners_world,
                "corners_2d": [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)],
                "center_world": [world_x, world_y, ground_z],
                "center_cam": [x_cam, z_cam],
                "size_m": [real_width, real_height],
                "depth_mm": float(median_depth),
                "bbox_px": [bbox_width_px, bbox_height_px]
            })
            
        except Exception as e:
            print(f"   ⚠️ 处理 {cls_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    return results


# ============ 检测物体并计算位置 ============
def detect_object_and_position(object_name):
    """仅用于P键手动检测（同步方式，主线程调用）"""
    global rgb_camera, depth_camera, _depth_intrin, controller
    
    if rgb_camera is None or depth_camera is None:
        return None
    
    if not _detection_initialized:
        _init_detection()
    
    try:
        rgb_camera.get_current_frame()
        rgba = rgb_camera.get_rgba()
        
        if rgba is None:
            return None
        
        # 修复：正确转换图像
        if rgba.dtype == np.float32 or rgba.dtype == np.float64:
            rgb = (rgba[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)
        else:
            rgb = rgba[:, :, :3].astype(np.uint8)
        
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        depth_mm = _capture_depth_mm(depth_camera)
        
        # 修复：使用正确的时间戳
        import datetime
        now = datetime.datetime.now()
        timestamp = now.strftime('%Y%m%d_%H%M%S_') + f"{now.microsecond:06d}"
        image_path = f'confirm_detect_{timestamp}.jpg'
        if SAVE_IMAGE:
            cv2.imwrite(image_path, bgr)
        
        result_json = access_server_seg(image_path, 'to_CoCo', [object_name], ['它在哪里？'])
        
        if not result_json or 'boxes' not in result_json:
            return None
        
        boxes = result_json['boxes']
        scores = result_json['scores']
        labels = result_json.get('labels', [object_name] * len(boxes))
        
        # 可视化并保存确认检测结果
        save_name = f"confirm_{object_name}_{timestamp}.jpg"
        visualize_and_save_boxes(image_path, boxes, scores, labels, save_name)
        
        valid_idx = None
        max_score = 0
        for i, score in enumerate(scores):
            if score > max_score and score >= 0.65:
                max_score = score
                valid_idx = i
        
        if valid_idx is None:
            return None
        
        box = boxes[valid_idx]
        obj_position_world = calculate_3d_position(box, depth_mm)
        
        if obj_position_world is None:
            return None
        
        return {
            "object_position_world": obj_position_world.tolist(),
            "confidence": max_score,
            "box": box,
        }
    
    except Exception as e:
        print(f"[检测] 错误: {e}")
        return None
# ============ 修改：P键改为分割检测并输出角点 ============
def manual_detect_object():
    """
    手动分割检测当前视野中的物体（按 P 键触发）
    - 注释掉保存图片和位姿的逻辑
    - 使用分割API获取物体掩码
    - 转换为角点坐标并输出到终端
    - 输出格式：物体名称 + 角点坐标（用于机器人巡航）
    """
    global rgb_camera, depth_camera, _depth_intrin, controller, _saved_objects
    
    if rgb_camera is None or depth_camera is None:
        print(f"[手动检测] 相机未初始化")
        return

    if not _detection_initialized:
        _init_detection()
    
    if _depth_intrin is None:
        print(f"[手动检测] 相机内参初始化失败")
        return
    
    # 用于分割检测的物体列表（参考 get_edge_point.py 的 COCO_CLASS_NAMES）
    common_objects = [
        # 家具类
        'dining table', 'couch', 'desk', 'trash bin', 'refrigerator',
        'cabinet', 'bed', 'baby cart', 'shelf', 'Baby stroller',
        # 常见物品
        'chair', 'table', 'sofa', 'tv', 'laptop', 'keyboard', 'mouse',
        'cup', 'bottle', 'book', 'vase', 'clock', 'plant', 'pillow',
        'box', 'backpack', 'bag', 'suitcase', 'handbag',
        # 厨房类
        'microwave', 'oven', 'toaster', 'sink', 'bowl',
        # 卧室/客厅
        'lamp', 'mirror', 'curtain', 'rug', 'carpet',
    ]
    
    print("\n" + "=" * 70)
    print("🔍 [P键分割检测] 分割当前视野中的物体并提取角点...")
    print("=" * 70)
    
    # 获取机器人当前位姿（仅用于显示，不保存）
    drone_pos = controller.last_active_position
    drone_rot = controller.last_active_rotation
    euler = controller.euler_angles
    
    print(f"\n🤖 【机器人位姿】")
    print(f"   位置: [{drone_pos[0]:.3f}, {drone_pos[1]:.3f}, {drone_pos[2]:.3f}]")
    print(f"   欧拉角: [roll={np.degrees(euler[0]):.1f}°, pitch={np.degrees(euler[1]):.1f}°, yaw={np.degrees(euler[2]):.1f}°]")

    try:
        # 更新相机并获取图像
        simulation_app.update()
        rgb_camera.get_current_frame()
        rgba = rgb_camera.get_rgba()

        if rgba is None:
            print(f"[手动检测] 无法获取RGB图像")
            return

        # 转换图像
        if rgba.dtype == np.float32 or rgba.dtype == np.float64:
            rgb = (rgba[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)
        else:
            rgb = rgba[:, :, :3].astype(np.uint8)
        
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        depth_mm = _capture_depth_mm(depth_camera)
        
        # ✅ 关键：在拍照时保存机器人位姿（使用位置 + yaw角）
        robot_position = drone_pos.copy() if hasattr(drone_pos, 'copy') else list(drone_pos)
        robot_yaw = euler[2]  # yaw角（弧度）
        print(f"   📷 已保存拍照时的机器人位姿")
        print(f"      位置: [{robot_position[0]:.3f}, {robot_position[1]:.3f}, {robot_position[2]:.3f}]")
        print(f"      yaw角: {np.degrees(robot_yaw):.1f}°")


        # 生成时间戳（用于临时文件名）
        import datetime
        now = datetime.datetime.now()
        timestamp = now.strftime('%Y%m%d_%H%M%S_') + f"{now.microsecond:06d}"
        
        # ========== 注释掉保存 RGB/深度/位姿 ==========
        # print(f"\n📦 [保存数据] 正在保存到 {POSE_SAVE_DIR}...")
        # 
        # # 保存 RGB
        # rgb_filename = f"manual_{timestamp}.jpg"
        # rgb_path = os.path.join(POSE_SAVE_DIR, "rgb", rgb_filename)
        # if SAVE_IMAGE:
        #     cv2.imwrite(rgb_path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        #     print(f"   ✅ RGB:   {rgb_filename} ({os.path.getsize(rgb_path)} 字节)")
        # 
        # # 保存深度图
        # depth_filename = f"manual_{timestamp}.png"
        # depth_path = os.path.join(POSE_SAVE_DIR, "depth", depth_filename)
        # if SAVE_IMAGE:
        #     cv2.imwrite(depth_path, depth_mm)
        #     print(f"   ✅ Depth: {depth_filename} ({os.path.getsize(depth_path)} 字节)")
        # 
        # # 保存位姿矩阵
        # pose_filename = f"manual_{timestamp}.txt"
        # pose_path = os.path.join(POSE_SAVE_DIR, "pose", pose_filename)
        # x, y, z = drone_pos
        # qw, qx, qy, qz = drone_rot
        # R = np.array([
        #     [1 - 2*(qy**2 + qz**2),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        #     [    2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2),     2*(qy*qz - qx*qw)],
        #     [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)]
        # ])
        # T = np.eye(4)
        # T[:3, :3] = R
        # T[:3, 3] = [x, y, z]
        # with open(pose_path, 'w') as f:
        #     for row in T:
        #         f.write(" ".join(f"{val:.6f}" for val in row) + "\n")
        # print(f"   ✅ Pose:  {pose_filename}")
        # print(f"✅ [保存数据] 成功！")
        
        # ========== 使用分割API ==========
        # 临时保存图像用于API调用
        temp_image_path = f'/tmp/seg_detect_{timestamp}.jpg'
        cv2.imwrite(temp_image_path, bgr)
        
        print(f"\n🔍 [分割API] 正在分割画面中的物体...")
        
        # 调用分割API
        cls_mask_list = access_server_seg_for_segmentation(temp_image_path, common_objects)
        
        # 清理临时文件
        try:
            os.remove(temp_image_path)
        except:
            pass
        
        if cls_mask_list is None or len(cls_mask_list) == 0:
            print(f"\n❌ [分割检测] 未检测到任何物体")
            print(f"   可能原因:")
            print(f"   1. 画面中没有可识别的物体")
            print(f"   2. 分割API返回空结果")
            print(f"   3. 网络连接问题")
            return
        
        # 处理分割结果，提取角点并转换为世界坐标（使用拍照时的机器人位姿）
        corner_results = process_segmentation_and_get_corners(
            cls_mask_list, 
            depth_mm, 
            _depth_intrin, 
            robot_position,  # ✅ 使用机器人位置
            robot_yaw        # ✅ 使用机器人yaw角
        )
        
        # ========== 可视化分割结果并保存 ==========
        visualize_segmentation_masks(bgr, cls_mask_list, corner_results)
        
        if len(corner_results) == 0:
            print(f"\n⚠️ [分割检测] 分割成功但无法计算角点坐标")
            return
        
        # ========== 调试信息：相机内参 ==========
        print(f"\n📐 【相机内参】")
        print(f"   分辨率: {_depth_intrin.width}x{_depth_intrin.height}")
        print(f"   焦距: fx={_depth_intrin.fx:.1f}, fy={_depth_intrin.fy:.1f}")
        print(f"   主点: cx={_depth_intrin.ppx:.1f}, cy={_depth_intrin.ppy:.1f}")
        
        # ========== 输出角点坐标（用于机器人巡航）==========
        print(f"\n" + "=" * 70)
        print(f"🎯 [分割检测结果] 检测到 {len(corner_results)} 个物体")
        print(f"   格式：物体名称 + 角点坐标（左上、右上、右下、左下）")
        print(f"=" * 70)
        
        for i, obj in enumerate(corner_results):
            obj_name = obj["name"]
            corners = obj["corners_world"]
            depth_val = obj["depth_mm"]
            
            print(f"\n📦 物体 #{i+1}: {obj_name}")
            print(f"   深度: {depth_val:.1f} mm ({depth_val/1000:.2f} m)")
            print(f"   角点坐标 (世界坐标系，单位: m):")
            
            corner_names = ["左上", "右上", "右下", "左下"]
            for j, (corner, name) in enumerate(zip(corners, corner_names)):
                print(f"      {name}: [{corner[0]:.3f}, {corner[1]:.3f}, {corner[2]:.3f}]")
            
            # 输出巡航格式（只保留XY，用于2D平面巡航）
            print(f"\n   🚁 巡航角点 (仅XY坐标):")
            corners_2d = [[c[0], c[1]] for c in corners]
            print(f"      {obj_name}: {corners_2d}")
        
        # ========== 汇总输出（便于复制） ==========
        print(f"\n" + "=" * 70)
        print(f"📋 【巡航角点汇总】（可直接用于机器人巡航）")
        print(f"=" * 70)
        
        for obj in corner_results:
            obj_name = obj["name"]
            corners = obj["corners_world"]
            corners_2d = [[round(c[0], 3), round(c[1], 3)] for c in corners]
            print(f"  \"{obj_name}\": {{")
            print(f"      \"corners\": {corners_2d},")
            print(f"      \"description\": \"分割检测到的{obj_name}\"")
            print(f"  }},")
        
        print(f"=" * 70 + "\n")

    except Exception as e:
        print(f"❌ [分割检测] 发生错误: {e}")
        import traceback
        traceback.print_exc()

# ============ 启动巡逻任务 ============

def start_patrol_furniture(furniture_name, target_object_en, target_object_cn):
    global _patrol_mission_state, controller
    
    if furniture_name not in FURNITURE_LOCATIONS:
        print(f"\n❌ 未找到家具: {furniture_name}")
        return False
    
    furniture = FURNITURE_LOCATIONS[furniture_name]
    corners_2d = furniture["corners"]
    
    drone_height = controller.last_active_position[2]
    waypoints = [[c[0], c[1], drone_height] for c in corners_2d]
    
    # 重置状态
    _patrol_mission_state["active"] = True
    _patrol_mission_state["furniture_name"] = furniture_name
    _patrol_mission_state["target_object"] = target_object_en
    _patrol_mission_state["target_name_cn"] = target_object_cn
    _patrol_mission_state["corner_waypoints"] = waypoints
    _patrol_mission_state["current_corner_idx"] = 0
    _patrol_mission_state["found_object"] = False
    _patrol_mission_state["waiting_for_detection"] = False
    _patrol_mission_state["pause_start_time"] = None
    _patrol_mission_state["paused"] = False
    _patrol_mission_state["last_capture_time"] = 0
    _patrol_mission_state["confirming"] = False
    _patrol_mission_state["pending_detection_result"] = None
    _patrol_mission_state["detection_started"] = False  # ✅ 重置检测标志
    _patrol_mission_state["returning_for_confirmation"] = False
    _patrol_mission_state["return_target_capture_id"] = None
    _patrol_mission_state["approaching_object"] = False
    _patrol_mission_state["approach_target"] = None
    _patrol_mission_state["confirm_resume_state"] = None
    _patrol_mission_state["final_aligning"] = False
    _patrol_mission_state["final_align_direction"] = 0
    _patrol_mission_state["final_align_rotated"] = 0.0
    _patrol_mission_state["final_align_last_capture"] = 0.0
    _patrol_mission_state["final_aligning"] = False
    _patrol_mission_state["final_align_direction"] = 0
    _patrol_mission_state["final_align_rotated"] = 0.0
    _patrol_mission_state["final_align_last_capture"] = 0.0
    
    print(f"\n🚁 开始{furniture_name}角点巡逻")
    print(f"   目标: {target_object_cn} ({target_object_en})")
    print(f"   共{len(waypoints)}个角点，高度: {drone_height:.2f}m")
    print(f"   策略: 到达角点1 → 开始持续拍照检测（每{_patrol_mission_state['capture_interval']}秒）")
    print(f"         检测到目标 → 停止2秒 → 飞到前方 → 最终确认")
    
    controller.set_point_nav_target(waypoints[0])
    return True

# ============ 巡逻更新 ============
def patrol_update(controller):
    """巡逻任务更新（每帧调用）"""
    global _patrol_mission_state, _detection_queue, _detection_result_queue
    global _capture_frames, _capture_frames_lock, _depth_intrin
    
    if not _patrol_mission_state["active"]:
        return
    
    current_time = time.time()
    
    # ========== 1. 逼近阶段 ==========
    if _patrol_mission_state["approaching_object"]:
        if controller.point_nav_active:
            return
        target_cn = _patrol_mission_state["target_name_cn"]
        _patrol_mission_state["approaching_object"] = False
        _patrol_mission_state["approach_target"] = None
        direction = _patrol_mission_state.get("final_align_direction", 0)
        if direction != 0:
            print(f"\n🏁 已到达 {target_cn} 附近，准备根据命中帧朝向微调旋转")
            _start_final_alignment()
        else:
            print(f"\n🏁 已到达 {target_cn} 附近，结束任务")
            _patrol_mission_state["active"] = False
        return

    if _patrol_mission_state.get("final_aligning", False):
        _final_alignment_update(controller)
        return

    # ========== 2. 确认阶段 ==========
    if _patrol_mission_state["confirming"]:
        if controller.point_nav_active:
            return
        
        target_en = _patrol_mission_state["target_object"]
        target_cn = _patrol_mission_state["target_name_cn"]
        
        if _patrol_mission_state["returning_for_confirmation"]:
            capture_id = _patrol_mission_state.get("return_target_capture_id")
            frame = None
            if capture_id is not None:
                with _capture_frames_lock:
                    frame = _capture_frames.get(capture_id)
            if frame is not None:
                controller.last_active_position = np.array(frame["robot_position"], dtype=np.float64)
                controller.position = controller.last_active_position.copy()
                controller.euler_angles = np.array(frame["robot_euler"], dtype=np.float64)
                controller.last_active_rotation = np.array(frame["robot_rotation"], dtype=np.float64)
                controller.rotation = controller.last_active_rotation.copy()
                controller.bot.set_world_pose(controller.last_active_position, controller.last_active_rotation)
                controller.update_camera_poses()
                print(f"\n📍 已回到 capture_id={capture_id} 的位姿，准备确认 {target_cn}")
            else:
                print(f"\n⚠️ 无法获取 capture_id={capture_id} 的位姿信息，直接进行确认")
            _patrol_mission_state["returning_for_confirmation"] = False

        print(f"\n📸 到达指定位姿，进行最终确认...")
        capture_id = capture_image_for_detection()
        if capture_id is None:
            print(f"⚠️ 确认拍照失败，任务结束")
            _patrol_mission_state["active"] = False
            _patrol_mission_state["confirming"] = False
            return
        
        print(f"🔍 确认检测 {target_cn} (capture_id={capture_id})...")
        result = detect_object_and_position_with_capture_id(target_en, capture_id)
        
        if result is not None and result['confidence'] > 0.5:
            obj_world = np.array(result['object_position_world'], dtype=np.float64)
            detection_capture_id = _patrol_mission_state.get("return_target_capture_id")
            detection_frame = None
            confirm_frame = None
            with _capture_frames_lock:
                if detection_capture_id is not None:
                    detection_frame = _capture_frames.get(detection_capture_id)
                confirm_frame = _capture_frames.get(capture_id)
            
            if detection_frame is not None:
                start_pos = np.array(detection_frame["robot_position"], dtype=np.float64)
                yaw = detection_frame["robot_euler"][2]
                print(f"\n✅ 确认成功！沿命中帧 capture_id={detection_capture_id} 的朝向逼近")
            elif confirm_frame is not None:
                start_pos = np.array(confirm_frame["robot_position"], dtype=np.float64)
                yaw = confirm_frame["robot_euler"][2]
                print(f"\n✅ 确认成功！未找到命中帧数据，改用确认帧 capture_id={capture_id} 的朝向")
            else:
                start_pos = controller.last_active_position.copy()
                yaw = controller.euler_angles[2]
                print(f"\n✅ 确认成功！未找到姿态缓存，直接使用当前朝向")
            
            # ✅ 计算前进方向（单位向量）
            forward = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
            forward_norm = np.linalg.norm(forward[:2])
            if forward_norm < 1e-6:
                forward = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                forward[:2] /= forward_norm
            
            advance = APPROACH_ADVANCE_DISTANCE

            # ✅ 修复：只计算水平距离
            horizontal_diff = obj_world[:2] - start_pos[:2]  # 只取 X/Y
            horizontal_distance = float(np.linalg.norm(horizontal_diff))
            
            # ✅ 计算物体在前进方向上的投影距离
            forward_2d = forward[:2]
            projection = np.dot(horizontal_diff, forward_2d)  # 投影到前进方向
            
            # ✅ 使用投影距离（而不是直线距离）
            if projection > 0:
                # 物体在前方
                distance_along_forward = projection
            else:
                # 物体在后方或侧面，使用水平距离
                distance_along_forward = horizontal_distance
            
            # stop_distance = _patrol_mission_state.get("approach_stop_distance", 1.0)
            
            # # ✅ 计算前进距离（确保不超过视野）
            # max_forward = min(distance_along_forward - stop_distance, 1.5)  # 最多前进1.5米
            # advance = max(max_forward, 0.0)
            
            # ✅ 计算目标位置
            approach_target = start_pos.copy()
            approach_target[0] += forward[0] * advance
            approach_target[1] += forward[1] * advance
            # approach_target[2] 保持不变（高度不变）
            
            print(f"   目标世界坐标: [{obj_world[0]:.2f}, {obj_world[1]:.2f}, {obj_world[2]:.2f}]")
            print(f"   起始位姿: [{start_pos[0]:.2f}, {start_pos[1]:.2f}, {start_pos[2]:.2f}], yaw={np.degrees(yaw):.1f}°")
            print(f"   水平距离: {horizontal_distance:.2f}m")
            print(f"   前进方向投影: {distance_along_forward:.2f}m")
            print(f"   计划前进: {advance:.2f}m (最大1.5m)")
            print(f"   逼近目标点: [{approach_target[0]:.2f}, {approach_target[1]:.2f}, {approach_target[2]:.2f}]")
            
            # 记录最终旋转方向
            direction = 0
            frame_width = None
            if confirm_frame is not None and "depth_mm" in confirm_frame:
                frame_width = confirm_frame["depth_mm"].shape[1]
            elif _depth_intrin is not None:
                frame_width = _depth_intrin.width
            box = result.get("box")
            if box is not None and frame_width:
                center_x = (box[0] + box[2]) / 2.0
                offset = center_x - frame_width / 2.0
                threshold = frame_width * 0.02
                if offset > threshold:
                    direction = -1
                    print(f"   框偏右 ({offset:.1f}px)，最终阶段将向左旋转寻找目标")
                elif offset < -threshold:
                    direction = 1
                    print(f"   框偏左 ({offset:.1f}px)，最终阶段将向右旋转寻找目标")
                else:
                    print("   框接近中心，最终阶段无需额外旋转")
            else:
                print("   无法计算框偏移，最终阶段默认不旋转")
            
            _patrol_mission_state["final_align_direction"] = direction
            _patrol_mission_state["final_aligning"] = False
            _patrol_mission_state["final_align_rotated"] = 0.0
            
            _patrol_mission_state["approach_target"] = approach_target
            controller.set_point_nav_target(approach_target)
            _patrol_mission_state["approaching_object"] = True
            _patrol_mission_state["confirming"] = False
            _patrol_mission_state["confirm_resume_state"] = None
            _patrol_mission_state["return_target_capture_id"] = None
        else:
            if result is None:
                print(f"\n⚠️ 确认失败：检测函数返回空结果")
            else:
                print(f"\n⚠️ 确认失败：未检测到 {target_cn}")
            _resume_detection_after_confirm_failure()
        
        return
    
    # ========== 2. 暂停状态 ==========
    if _patrol_mission_state["paused"]:
        elapsed = time.time() - _patrol_mission_state["pause_start_time"]
        if elapsed >= 2.0:
            print(f"\n⏸️ 暂停结束")
            _patrol_mission_state["paused"] = False
            
            detection_data = _patrol_mission_state.get("pending_detection_result")
            
            if detection_data and detection_data.get("capture_id") is not None:
                capture_id = detection_data["capture_id"]
                with _capture_frames_lock:
                    frame = _capture_frames.get(capture_id)
                
                if frame is None:
                    print(f"⚠️ 找不到 capture_id={capture_id} 的姿态记录")
                    _resume_detection_after_confirm_failure()
                    return
                else:
                    print(f"📍 返回到 capture_id={capture_id} 的拍照位置以确认目标")
                    controller.set_point_nav_target(frame["robot_position"])
                    _patrol_mission_state["confirming"] = True
                    _patrol_mission_state["returning_for_confirmation"] = True
                    _patrol_mission_state["return_target_capture_id"] = capture_id
                    _patrol_mission_state["pending_detection_result"] = None
                    return
            
            _patrol_mission_state["confirm_resume_state"] = None
            _go_to_next_corner_or_finish()
        return
    
    # ========== 3. 等待旋转检测结果 ==========
    if _patrol_mission_state["waiting_for_rotation_detection"]:
        elapsed = current_time - _patrol_mission_state["rotation_wait_start_time"]
        if elapsed > 5.0:
            print(f"\n⏰ 等待检测结果超时")
            _patrol_mission_state["waiting_for_rotation_detection"] = False
            _go_to_next_corner_or_finish()
            return
        
        try:
            detection_result = _detection_result_queue.get_nowait()
            
            # ✅ 验证检测结果是否来自当前角点
            result_corner_idx = detection_result.get("corner_idx", -1)
            current_corner_idx = _patrol_mission_state["current_corner_idx"]
            
            if result_corner_idx != current_corner_idx:
                # ⚠️ 忽略来自其他角点的旧结果
                print(f"⚠️ [等待中] 忽略角点{result_corner_idx+1}的旧检测结果（当前在角点{current_corner_idx+1}）")
                # 不减少 rotation_detection_submitted（因为这是旧结果）
            elif detection_result.get("box") is not None:
                # ✅ 来自当前角点的有效检测
                target_cn = detection_result['target_cn']
                confidence = detection_result['confidence']
                capture_id = detection_result['capture_id']
                
                print(f"\n🎯 [旋转后] 检测到 {target_cn}！(capture_id={capture_id}, 置信度={confidence:.2%})")
                print(f"   暂停 2 秒...")
                
                _patrol_mission_state["waiting_for_rotation_detection"] = False
                _patrol_mission_state["paused"] = True
                _patrol_mission_state["pause_start_time"] = time.time()
                _patrol_mission_state["pending_detection_result"] = detection_result
                _patrol_mission_state["confirm_resume_state"] = {
                    "mode": "rotation"
                }
            else:
                # ✅ 来自当前角点，但未检测到
                _patrol_mission_state["rotation_detection_submitted"] -= 1
                
                if _patrol_mission_state["rotation_detection_submitted"] <= 0:
                    print(f"   所有检测都已返回，未找到目标")
                    _patrol_mission_state["waiting_for_rotation_detection"] = False
                    _go_to_next_corner_or_finish()
        
        except queue.Empty:
            pass
        
        return
    
    # ========== 4. 旋转中 ==========
    if _patrol_mission_state["rotating"]:
        # 持续拍照
        if current_time - _patrol_mission_state["last_capture_time"] >= _patrol_mission_state["capture_interval"]:
            _patrol_mission_state["last_capture_time"] = current_time
            
            # ✅ 拍照并获取 capture_id
            capture_id = capture_image_for_detection()
            
            if capture_id is not None:
                target_en = _patrol_mission_state["target_object"]
                target_cn = _patrol_mission_state["target_name_cn"]
                idx = _patrol_mission_state["current_corner_idx"]
                
                # ✅ 获取拍照时的图片路径
                with _capture_frames_lock:
                    if capture_id in _capture_frames:
                        image_path = _capture_frames[capture_id]["image_path"]
                    else:
                        print(f"⚠️ capture_id={capture_id} 不存在")
                        return
                
                try:
                    # ✅ 提交任务时携带 capture_id
                    _detection_queue.put_nowait((idx, target_en, target_cn, image_path, capture_id))
                    _patrol_mission_state["rotation_detection_submitted"] += 1
                    print(f"📸 [旋转中] capture_id={capture_id}, 已提交检测 (总数: {_patrol_mission_state['rotation_detection_submitted']})")
                except queue.Full:
                    pass
        
        # 检查检测结果
        try:
            detection_result = _detection_result_queue.get_nowait()
            
            if detection_result.get("box") is not None:
                target_cn = detection_result['target_cn']
                confidence = detection_result['confidence']
                capture_id = detection_result['capture_id']  # ✅ 获取 capture_id
                
                print(f"\n🎯 [旋转中] 检测到 {target_cn}！(capture_id={capture_id}, 置信度={confidence:.2%})")
                print(f"   停止旋转，暂停 2 秒...")
                
                _patrol_mission_state["rotating"] = False
                _patrol_mission_state["waiting_for_rotation_detection"] = False
                _patrol_mission_state["paused"] = True
                _patrol_mission_state["pause_start_time"] = time.time()
                _patrol_mission_state["pending_detection_result"] = detection_result
                _patrol_mission_state["confirm_resume_state"] = {
                    "mode": "rotation"
                }
            else:
                _patrol_mission_state["rotation_detection_submitted"] -= 1
        except queue.Empty:
            pass
        
        # 执行旋转
        rotation_done = rotate_360_tick(controller)
        if rotation_done:
            pending_count = _patrol_mission_state["rotation_detection_submitted"]
            
            if pending_count > 0:
                print(f"\n   ⏳ 旋转完成，等待 {pending_count} 个检测结果...")
                _patrol_mission_state["waiting_for_rotation_detection"] = True
                _patrol_mission_state["rotation_wait_start_time"] = time.time()
            else:
                print(f"\n   旋转完成，未检测到目标")
                _go_to_next_corner_or_finish()
        
        return
    
    # ========== 5. 导航中 ==========
    if controller.point_nav_active:
        if _patrol_mission_state["detection_started"]:
            # 拍照部分保持不变
            # ...existing code...
            
            # ✅ 修复：检查检测结果时验证角点索引
            try:
                detection_result = _detection_result_queue.get_nowait()
                
                # ✅ 验证检测结果是否来自当前角点
                result_corner_idx = detection_result.get("corner_idx", -1)
                current_corner_idx = _patrol_mission_state["current_corner_idx"]
                
                if result_corner_idx != current_corner_idx:
                    # ⚠️ 忽略来自其他角点的旧结果
                    print(f"⚠️ [导航中] 忽略角点{result_corner_idx+1}的旧检测结果（当前在角点{current_corner_idx+1}）")
                elif detection_result.get("box") is not None:
                    # ✅ 来自当前角点的有效检测
                    target_cn = detection_result['target_cn']
                    confidence = detection_result['confidence']
                    capture_id = detection_result['capture_id']
                    
                    print(f"\n🎯 检测到 {target_cn}！(capture_id={capture_id}, 置信度={confidence:.2%})")
                    print(f"   立即停止，暂停 2 秒...")
                    
                    resume_target = None
                    if controller.point_nav_target is not None:
                        resume_target = controller.point_nav_target.copy()
                    else:
                        resume_target = np.array(_patrol_mission_state["corner_waypoints"][current_corner_idx], dtype=np.float64)
                    
                    controller.cancel_point_nav()
                    _patrol_mission_state["paused"] = True
                    _patrol_mission_state["pause_start_time"] = time.time()
                    _patrol_mission_state["pending_detection_result"] = detection_result
                    _patrol_mission_state["confirm_resume_state"] = {
                        "mode": "navigation",
                        "target": resume_target
                    }
            except queue.Empty:
                pass
        
        return
    
    # ========== 6. 到达角点 ==========
    idx = _patrol_mission_state["current_corner_idx"]
    
    print(f"\n✅ 到达角点 [{idx+1}/4]")
    
    if idx == 0 and not _patrol_mission_state["detection_started"]:
        _patrol_mission_state["detection_started"] = True
        print(f"🚀 开始持续拍照检测！")
    
    print(f"🔄 开始旋转360°...")
    _patrol_mission_state["rotating"] = True
    _patrol_mission_state["rotation_start_yaw"] = controller.euler_angles[2]
    _patrol_mission_state["rotation_target_yaw"] = controller.euler_angles[2] + 2 * np.pi
    _patrol_mission_state["rotation_detection_submitted"] = 0

def detect_object_and_position_with_capture_id(object_name, capture_id):
    """
    使用指定 capture_id 的帧进行检测和3D定位
    
    Args:
        object_name: 目标物体名称（英文）
        capture_id: 拍照帧的唯一标识
    
    Returns:
        dict: {"object_position_world": [...], "confidence": 0.xx, "box": [...]}
        None: 检测失败
    """
    global _capture_frames, _capture_frames_lock
    
    # 获取拍照帧数据
    with _capture_frames_lock:
        if capture_id not in _capture_frames:
            print(f"❌ capture_id={capture_id} 不存在")
            return None
        
        frame_data = _capture_frames[capture_id]
        image_path = frame_data["image_path"]
    
    try:
        # 调用API检测
        result_json = access_server_seg(image_path, 'to_CoCo', [object_name], ['它在哪里？'])
        
        if not result_json or 'boxes' not in result_json:
            return None
        
        boxes = result_json['boxes']
        scores = result_json['scores']
        labels = result_json.get('labels', [object_name] * len(boxes))
        
        # 可视化
        save_name = f"confirm_cid{capture_id}_{object_name}.jpg"
        visualize_and_save_boxes(image_path, boxes, scores, labels, save_name)
        
        # 找到最高分
        valid_idx = None
        max_score = 0
        for i, score in enumerate(scores):
            if score > max_score and score >= 0.5:
                max_score = score
                valid_idx = i
        
        if valid_idx is None:
            return None
        
        box = boxes[valid_idx]
        
        # ✅ 使用指定 capture_id 的帧数据计算3D坐标
        obj_position_world = calculate_3d_position_from_capture(capture_id, box)
        
        if obj_position_world is None:
            return None
        
        return {
            "object_position_world": obj_position_world.tolist(),
            "confidence": max_score,
            "box": box,
            "capture_id": capture_id
        }
    
    except Exception as e:
        print(f"[检测] 错误: {e}")
        return None
# ============ 新增辅助函数：前往下一个角点或结束任务 ============
def _go_to_next_corner_or_finish():
    """前往下一个角点或结束任务"""
    global _patrol_mission_state, controller
    
    _patrol_mission_state["current_corner_idx"] += 1
    idx = _patrol_mission_state["current_corner_idx"]
    
    if idx >= 4:
        target_cn = _patrol_mission_state["target_name_cn"]
        print(f"\n⚠️ 已巡逻完4个角点，未找到{target_cn}")
        _patrol_mission_state["active"] = False
        return
    
    next_wp = _patrol_mission_state["corner_waypoints"][idx]
    print(f"➡️ 前往角点 [{idx+1}/4]: [{next_wp[0]:.2f}, {next_wp[1]:.2f}]")
    controller.set_point_nav_target(next_wp)

def _start_final_alignment():
    """开始最终旋转对齐阶段"""
    global _patrol_mission_state
    _patrol_mission_state["final_aligning"] = True
    _patrol_mission_state["final_align_rotated"] = 0.0
    _patrol_mission_state["final_align_last_capture"] = 0.0

def _final_alignment_update(controller):
    """逼近后原地旋转并持续检测，直到再次看到目标"""
    global _patrol_mission_state
    direction = _patrol_mission_state.get("final_align_direction", 0)
    if direction == 0:
        # 无需旋转，直接结束
        _patrol_mission_state["final_aligning"] = False
        _patrol_mission_state["active"] = False
        return
    
    current_time = time.time()
    interval = _patrol_mission_state.get("final_align_capture_interval", 0.6)
    
    # 旋转一步
    yaw_step = np.radians(5.0) * np.sign(direction)
    controller.euler_angles[2] += yaw_step
    controller.euler_angles[2] = (controller.euler_angles[2] + np.pi) % (2 * np.pi) - np.pi
    quat = controller.euler_to_quaternion(*controller.euler_angles)
    controller.rotation = quat
    controller.last_active_rotation = quat
    controller.bot.set_world_pose(controller.last_active_position, controller.last_active_rotation)
    controller.update_camera_poses()
    
    _patrol_mission_state["final_align_rotated"] += abs(yaw_step)
    
    max_rot = _patrol_mission_state.get("final_align_max_rotation", np.radians(90))
    if _patrol_mission_state["final_align_rotated"] >= max_rot:
        # ✅ 旋转超出限制，恢复到确认失败的流程
        target_cn = _patrol_mission_state.get("target_name_cn", "目标")
        print(f"⚠️ 最终旋转对齐超出限制（{np.degrees(max_rot):.0f}°），未再次找到 {target_cn}")
        print(f"↩️ 恢复检测任务...")
        
        _patrol_mission_state["final_aligning"] = False
        _patrol_mission_state["final_align_direction"] = 0
        _patrol_mission_state["final_align_rotated"] = 0.0
        
        # ✅ 调用恢复函数（与确认失败后的逻辑相同）
        _resume_detection_after_confirm_failure()
        return
    
    # 定期拍照检测
    if current_time - _patrol_mission_state["final_align_last_capture"] >= interval:
        capture_id = capture_image_for_detection()
        _patrol_mission_state["final_align_last_capture"] = current_time
        if capture_id is not None:
            target_en = _patrol_mission_state["target_object"]
            target_cn = _patrol_mission_state["target_name_cn"]
            print(f"🔄 [最终对齐] capture_id={capture_id}，检测 {target_cn} ...")
            result = detect_object_and_position_with_capture_id(target_en, capture_id)
            if result is not None and result["confidence"] > 0.5:
                print(f"✅ 最终对齐成功，再次看到 {target_cn}，结束任务")
                _patrol_mission_state["final_aligning"] = False
                _patrol_mission_state["active"] = False
                _patrol_mission_state["final_align_direction"] = 0

def _resume_detection_after_confirm_failure():
    """确认失败后恢复之前的检测任务"""
    global _patrol_mission_state, controller
    
    resume = _patrol_mission_state.get("confirm_resume_state")
    _patrol_mission_state["confirm_resume_state"] = None
    _patrol_mission_state["return_target_capture_id"] = None
    _patrol_mission_state["returning_for_confirmation"] = False
    _patrol_mission_state["pending_detection_result"] = None
    _patrol_mission_state["confirming"] = False
    _patrol_mission_state["paused"] = False
    _patrol_mission_state["approaching_object"] = False
    _patrol_mission_state["approach_target"] = None
    _patrol_mission_state["final_align_direction"] = 0
    _patrol_mission_state["final_aligning"] = False
    _patrol_mission_state["final_align_rotated"] = 0.0
    
    if resume is None:
        print("↩️ 未保存恢复状态，继续前往下一个角点")
        _go_to_next_corner_or_finish()
        return
    
    mode = resume.get("mode", "rotation")
    if mode == "navigation":
        target = resume.get("target")
        if target is None:
            print("↩️ 无法恢复导航目标，改为前往下一个角点")
            _go_to_next_corner_or_finish()
            return
        print("↩️ 确认失败，恢复角点导航继续检测")
        controller.set_point_nav_target(target)
        return
    
    # 默认恢复旋转检测
    print("↩️ 确认失败，重新开始原地旋转检测")
    _patrol_mission_state["rotating"] = True
    _patrol_mission_state["rotation_start_yaw"] = controller.euler_angles[2]
    _patrol_mission_state["rotation_target_yaw"] = controller.euler_angles[2] + 2 * np.pi
    _patrol_mission_state["rotation_detection_submitted"] = 0
    _patrol_mission_state["waiting_for_rotation_detection"] = False
    _patrol_mission_state.pop("next_rotate_time", None)
    _patrol_mission_state["paused"] = False
    _patrol_mission_state["last_capture_time"] = time.time()


# ============ 辅助函数：前往下一个角点 ============
def _go_to_next_corner(controller):
    """前往下一个角点"""
    global _patrol_mission_state
    
    _patrol_mission_state["current_corner_idx"] += 1
    idx = _patrol_mission_state["current_corner_idx"]
    
    if idx >= 4:
        target_cn = _patrol_mission_state["target_name_cn"]
        print(f"\n 已巡逻完4个角点，未找到{target_cn}")
        _patrol_mission_state["active"] = False
        return
    
    next_wp = _patrol_mission_state["corner_waypoints"][idx]
    print(f"\n 前往角点 [{idx+1}/4]: [{next_wp[0]:.2f}, {next_wp[1]:.2f}]")
    controller.set_point_nav_target(next_wp)

# ============ 修改启动巡逻函数 ============
def start_patrol_furniture(furniture_name, target_object_en, target_object_cn):
    global _patrol_mission_state, controller
    
    if furniture_name not in FURNITURE_LOCATIONS:
        print(f"\n❌ 未找到家具: {furniture_name}")
        return False
    
    furniture = FURNITURE_LOCATIONS[furniture_name]
    corners_2d = furniture["corners"]
    
    drone_height = controller.last_active_position[2]
    waypoints = [[c[0], c[1], drone_height] for c in corners_2d]
    
    # 完整重置所有状态变量
    _patrol_mission_state["active"] = True
    _patrol_mission_state["furniture_name"] = furniture_name
    _patrol_mission_state["target_object"] = target_object_en
    _patrol_mission_state["target_name_cn"] = target_object_cn
    _patrol_mission_state["corner_waypoints"] = waypoints
    _patrol_mission_state["current_corner_idx"] = 0
    _patrol_mission_state["found_object"] = False
    _patrol_mission_state["waiting_for_detection"] = False
    _patrol_mission_state["pause_start_time"] = None
    _patrol_mission_state["paused"] = False
    _patrol_mission_state["last_capture_time"] = 0
    _patrol_mission_state["confirming"] = False
    _patrol_mission_state["pending_detection_result"] = None
    _patrol_mission_state["detection_started"] = False
    _patrol_mission_state["rotating"] = False
    _patrol_mission_state["rotation_start_yaw"] = None
    _patrol_mission_state["rotation_target_yaw"] = None
    _patrol_mission_state["waiting_for_rotation_detection"] = False  # ✅ 重置
    _patrol_mission_state["rotation_wait_start_time"] = None         # ✅ 重置
    _patrol_mission_state["rotation_detection_submitted"] = 0        # ✅ 重置
    _patrol_mission_state["returning_for_confirmation"] = False
    _patrol_mission_state["return_target_capture_id"] = None
    _patrol_mission_state["approaching_object"] = False
    _patrol_mission_state["approach_target"] = None
    _patrol_mission_state["confirm_resume_state"] = None
    
    print(f"\n🚁 开始{furniture_name}角点巡逻")
    print(f"   目标: {target_object_cn} ({target_object_en})")
    print(f"   共{len(waypoints)}个角点，高度: {drone_height:.2f}m")
    print(f"   策略: 到达角点1 → 开始持续拍照检测（每{_patrol_mission_state['capture_interval']}秒）")
    print(f"         检测到目标 → 停止2秒 → 飞到前方 → 最终确认")
    
    print(f"➡️ 前往第一个角点: [{waypoints[0][0]:.2f}, {waypoints[0][1]:.2f}]")
    controller.set_point_nav_target(waypoints[0])
    return True
# ============ 无人机控制器（含追踪相机）============
class DroneController:
    def __init__(self, bot, move_step=0.1, rot_step_deg=2.0):
        self.bot = bot
        self.position, self.rotation = bot.get_world_pose()
        self.euler_angles = np.array([0.0, 0.0, 0.0])
        self.move_step = move_step
        self.rot_step = np.radians(rot_step_deg)
        self.last_active_position = np.array(self.position)
        self.last_active_rotation = np.array(self.rotation)
        
        self.point_nav_active = False
        self.point_nav_target = None
        self.point_nav_arrive_eps = 0.01
        self.auto_face_motion = True
    
    def set_point_nav_target(self, target):
        """设置导航目标（支持2D或3D坐标）"""
        if target is None:
            return
        
        target = np.array(target, dtype=np.float64)
        
        # ✅ 如果是2D坐标，自动补充Z坐标
        if target.shape[0] == 2:
            current_z = self.last_active_position[2]
            target = np.array([target[0], target[1], current_z], dtype=np.float64)
        elif target.shape[0] != 3:
            print(f"⚠️ 目标坐标维度错误: {target.shape}")
            return
        
        self.point_nav_target = target
        self.point_nav_active = True
        print(f"🎯 导航目标: [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}]")
    
    
    def cancel_point_nav(self):
        self.point_nav_active = False
        self.point_nav_target = None
    
    def _point_nav_tick(self):
        if not self.point_nav_active or self.point_nav_target is None:
            return False
        
        curr = self.last_active_position.copy()
        if curr.shape[0] != 3 or self.point_nav_target.shape[0] != 3:
            print(f"⚠️ 坐标维度不匹配: curr={curr.shape}, target={self.point_nav_target.shape}")
            self.cancel_point_nav()
            return False
        diff = self.point_nav_target - curr
        dist = float(np.linalg.norm(diff))
        
        if dist <= self.point_nav_arrive_eps:
            self.cancel_point_nav()
            return True
        
        dir_vec = diff / max(dist, 1e-6)
        step = min(self.move_step, dist * 0.3)
        advance_vec = dir_vec * step
        
        if np.linalg.norm(advance_vec) > dist:
            advance_vec = diff
        
        new_pos = curr + advance_vec
        self.last_active_position = new_pos
        self.position = new_pos
        
        if self.auto_face_motion:
            horiz = advance_vec.copy()
            horiz[2] = 0.0
            if np.linalg.norm(horiz) > 1e-6:
                desired_yaw = np.arctan2(horiz[1], horiz[0])
                dyaw = desired_yaw - self.euler_angles[2]
                dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
                self.euler_angles[2] += np.clip(dyaw, -0.10, 0.10)
        
        quat = self.euler_to_quaternion(*self.euler_angles)
        self.rotation = quat
        self.last_active_rotation = quat
        return False
    
    def update(self, keys):
        if self.point_nav_active:
            self._point_nav_tick()
            self.bot.set_world_pose(self.last_active_position, self.last_active_rotation)
            self.update_camera_poses()
            return
        
        pos_updated = False
        desired_pos = self.last_active_position.copy()
        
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
        
        self.bot.set_world_pose(self.last_active_position, self.last_active_rotation)
        self.update_camera_poses()
    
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

        return np.array([qx, qy, qz, qw], dtype=np.float64)
    
    def update_camera_poses(self):
        """同步机载相机和追踪相机"""
        global rgb_camera, depth_camera, chase_camera, _viewport_chase_set
        try:
            if '_viewport_chase_set' not in globals():
                _viewport_chase_set = False
            
            pos = self.last_active_position
            rot = self.last_active_rotation
            cam_offset = np.array([0.0, 0.0, 0.25])

            # 更新机载相机
            if rgb_camera is not None:
                rgb_camera.set_world_pose(position=pos + cam_offset, orientation=rot)
            if depth_camera is not None:
                depth_camera.set_world_pose(position=pos + cam_offset, orientation=rot)

            # 更新追踪相机
            if chase_camera is not None:
                self._update_chase_camera()
        except Exception:
            pass

    def _update_chase_camera(self):
        """第三人称追踪相机"""
        global chase_camera, _viewport_chase_set
        if chase_camera is None:
            return
        try:
            dist = 4.0
            height = 2.0
            drone_pos = self.last_active_position
            yaw = self.euler_angles[2]
            
            cos_y, sin_y = np.cos(yaw), np.sin(yaw)
            Rz = np.array([[cos_y, -sin_y, 0], [sin_y, cos_y, 0], [0, 0, 1]])
            offset_local = np.array([dist, 0.0, height])
            offset_world = Rz @ offset_local
            cam_pos = drone_pos + offset_world
            
            dir_vec = drone_pos - cam_pos
            horiz_len = np.linalg.norm(dir_vec[:2])
            if horiz_len < 1e-6:
                horiz_len = 1e-6
            yaw_look = np.arctan2(dir_vec[1], dir_vec[0])
            pitch_look = -np.arctan2(dir_vec[2], horiz_len)
            
            quat = rot_utils.euler_angles_to_quats(
                np.array([0.0, np.degrees(pitch_look), np.degrees(yaw_look)]),
                degrees=True
            )
            
            chase_camera.set_world_pose(position=cam_pos, orientation=quat)
            
            if not _viewport_chase_set and get_active_viewport is not None:
                try:
                    vp = get_active_viewport()
                    if vp and hasattr(vp, 'set_active_camera'):
                        vp.set_active_camera(chase_camera.prim_path)
                        _viewport_chase_set = True
                except Exception:
                    pass
        except Exception:
            pass
# ============ 修复：旋转360°函数 ============
def rotate_360_tick(controller):
    """每转一点停0.2秒，让检测线程有时间处理"""
    global _patrol_mission_state
    
    if not _patrol_mission_state["rotating"]:
        return True
    
    current_time = time.time()

    # 初始化下一次旋转时间
    if "next_rotate_time" not in _patrol_mission_state:
        _patrol_mission_state["next_rotate_time"] = current_time

    # 若当前时间尚未到“下一次旋转时间”，则不旋转，让检测线程有机会处理
    if current_time < _patrol_mission_state["next_rotate_time"]:
        return False

    current_yaw = controller.euler_angles[2]
    start_yaw = _patrol_mission_state["rotation_start_yaw"]
    
    # 计算累计旋转角度（不归一化）
    rotated = current_yaw - start_yaw
    
    # 完成 360°
    if rotated >= 2 * np.pi:
        controller.euler_angles[2] = (controller.euler_angles[2] + np.pi) % (2 * np.pi) - np.pi
        
        _patrol_mission_state["rotating"] = False
        _patrol_mission_state["rotation_start_yaw"] = None
        _patrol_mission_state["rotation_target_yaw"] = None
        _patrol_mission_state.pop("next_rotate_time", None)

        print(f"   ✅ 旋转360°完成 ({np.degrees(rotated):.1f}°)")
        
        quat = controller.euler_to_quaternion(*controller.euler_angles)
        controller.rotation = quat
        controller.last_active_rotation = quat
        controller.bot.set_world_pose(controller.last_active_position, controller.last_active_rotation)
        controller.update_camera_poses()
        
        return True
    
    # ================================
    # ⭐ 每次旋转 10°（≈0.035 rad）
    # ================================
    #rotation_step = np.radians(2)
    rotation_step = np.radians(20)

    controller.euler_angles[2] += rotation_step

    # 设置下一次可以旋转的时间 → 等待检测线程
    #_patrol_mission_state["next_rotate_time"] = current_time + 0.2  # ← 等待 0.2 秒
    _patrol_mission_state["next_rotate_time"] = current_time + 1.5

    # 旋转进度输出
    progress = (rotated / (2 * np.pi)) * 100
    print(f"   🔄 旋转进度: {progress:.0f}% ({np.degrees(rotated):.0f}°/360°)")
    
    quat = controller.euler_to_quaternion(*controller.euler_angles)
    controller.rotation = quat
    controller.last_active_rotation = quat
    controller.bot.set_world_pose(controller.last_active_position, controller.last_active_rotation)
    controller.update_camera_poses()
    
    return False

# ============ 键盘事件回调 ============
def _on_keyboard_event(event, *args, **kwargs):
    global _key_states
    etype = event.type
    key = event.input
    
    with lock:
        if etype in (carb_input.KeyboardEventType.KEY_PRESS, carb_input.KeyboardEventType.KEY_REPEAT):
            if key == carb_input.KeyboardInput.W:
                _key_states.add("W")
            elif key == carb_input.KeyboardInput.A:
                _key_states.add("A")
            elif key == carb_input.KeyboardInput.S:
                _key_states.add("S")
            elif key == carb_input.KeyboardInput.D:
                _key_states.add("D")
            elif key == carb_input.KeyboardInput.I:
                _key_states.add("I")
            elif key == carb_input.KeyboardInput.K:
                _key_states.add("K")
            elif key == carb_input.KeyboardInput.J:
                _key_states.add("J")
            elif key == carb_input.KeyboardInput.L:
                _key_states.add("L")
            elif key == carb_input.KeyboardInput.B:
                _key_states.add("B")
            elif key == carb_input.KeyboardInput.V:
                _key_states.add("V")
            elif key == carb_input.KeyboardInput.U:
                _key_states.add("U")
            elif key == carb_input.KeyboardInput.Y:
                _key_states.add("Y")
            elif key == carb_input.KeyboardInput.R:
                _key_states.add("R")
            elif key == carb_input.KeyboardInput.E:
                _key_states.add("E")
            elif key == carb_input.KeyboardInput.P:
                _key_states.add("P")
            elif key == carb_input.KeyboardInput.M:
                _key_states.add("M")
            elif key == carb_input.KeyboardInput.X:  # ✅ 新增 X 键
                _key_states.add("X")
        
        elif etype == carb_input.KeyboardEventType.KEY_RELEASE:
            _key_states.discard(key_to_str(key))

def key_to_str(key):
    key_map = {
        carb_input.KeyboardInput.W: "W", carb_input.KeyboardInput.A: "A",
        carb_input.KeyboardInput.S: "S", carb_input.KeyboardInput.D: "D",
        carb_input.KeyboardInput.I: "I", carb_input.KeyboardInput.K: "K",
        carb_input.KeyboardInput.J: "J", carb_input.KeyboardInput.L: "L",
        carb_input.KeyboardInput.B: "B", carb_input.KeyboardInput.V: "V",
        carb_input.KeyboardInput.U: "U", carb_input.KeyboardInput.Y: "Y",
        carb_input.KeyboardInput.R: "R", carb_input.KeyboardInput.E: "E",
        carb_input.KeyboardInput.P: "P", carb_input.KeyboardInput.M: "M",
        carb_input.KeyboardInput.X: "X",
    }
    return key_map.get(key, "")
# ============ 新增：显示物体库菜单 ============
def display_saved_objects_menu():
    """显示物体库中所有物体的详细信息（按 M 键触发）"""
    global _saved_objects, controller
    
    print("\n" + "=" * 70)
    print("📦 物体库 (Saved Objects Database)")
    print("=" * 70)
    
    if len(_saved_objects) == 0:
        print("⚠️ 物体库为空")
        print("   提示: 按 P 键检测当前视野中的物体并保存")
        print("=" * 70 + "\n")
        return
    
    print(f"共保存 {len(_saved_objects)} 个物体:\n")
    
    # 获取当前机器人位置
    current_pos = controller.last_active_position
    
    for i, obj in enumerate(_saved_objects, 1):
        obj_pos = np.array(obj["position"])
        distance_now = float(np.linalg.norm(obj_pos - current_pos))
        
        print(f"【物体 #{i}】")
        print(f"   名称: {obj['name']}")
        print(f"   世界坐标: [{obj_pos[0]:.3f}, {obj_pos[1]:.3f}, {obj_pos[2]:.3f}]")
        print(f"   检测时距离: {obj['distance']:.3f}m")
        print(f"   当前距离: {distance_now:.3f}m")
        print(f"   置信度: {obj['confidence']:.2%}")
        
        # 时间信息
        import datetime
        timestamp = datetime.datetime.fromtimestamp(obj['timestamp'])
        print(f"   检测时间: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 检测时的机器人位姿
        robot_pose = obj.get("robot_pose", {})
        if robot_pose:
            pos = robot_pose.get("position", [0, 0, 0])
            euler = robot_pose.get("euler_deg", [0, 0, 0])
            print(f"   检测位姿: pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}], "
                  f"yaw={euler[2]:.1f}°")
        
        print()
    
    print("=" * 70)
    print(f"💡 提示:")
    print(f"   • 按 P 键继续检测并保存新物体")
    print(f"   • 物体库最多保存 {_max_saved_objects} 个物体")
    print(f"   • 超出限制时会自动删除最旧的物体")
    print("=" * 70 + "\n")
# ============ 主程序 ============
if __name__ == "__main__":
    # 路径配置
    bot_asset_path = "/home/user/sjj_ws/scene.usdc"
    #B -ok
    #scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom1.usd"
    
    #U -ok
    #scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom2.usd"

    #R -ok
    #scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom5.usd"
    
    #V -ok
    #scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/Simple_Warehouse/full_warehouse.usd"
    
    #Y -ok
    scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom3.usd"
    
    # #bot_asset_path = "/home/user/sjj_ws/Crazyflie/cf2x.usd"
    # bot_asset_path = "/home/user/sjj_ws/scene.usdc"
    bot_prim_path = "/World/Bot"
    scene_prim_path = "/World/Scene"
    start_detection_thread()
    # 初始化世界
    world = World()
    
    # 创建场景
    create_prim("/World/Light_1", "DistantLight", attributes={
        "inputs:intensity": 2e3,
        "inputs:color": (1.0, 1.0, 1.0)
    })
    
    add_reference_to_stage(bot_asset_path, bot_prim_path)
    add_reference_to_stage(scene_asset_path, scene_prim_path)
    
    # 初始化机器人
    bot = Robot(prim_path=bot_prim_path, name="Bot")
    world.reset()
    bot.set_world_pose(np.array([0, 0, 0.3]), np.array([1, 0, 0, 0]))
    
    # 初始化相机
    rgb_camera = Camera(
        prim_path="/World/RGBCamera",
        position=np.array([0.0, 0.0, 0.1]),
        frequency=30,
        resolution=(1280, 720),
        orientation=rot_utils.euler_angles_to_quats(np.array([0, 0, 0]), degrees=True),
    )
    rgb_camera.initialize()

    render_product = rep.create.render_product(rgb_camera.prim_path, (1280, 720))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach(render_product)
    depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    depth_annotator.attach(render_product)
    depth_camera = rgb_camera
    rgb_camera.set_clipping_range(0.1, 100.0)
    _init_detection()
    # 初始化追踪相机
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
        print("✅ 追踪相机已初始化")
    except Exception as e:
        chase_camera = None
        print(f"⚠️ 追踪相机初始化失败: {e}")
    
    # 初始化控制器
    controller = DroneController(bot)
    
    # 订阅键盘事件
    if carb_input is not None:
        try:
            appwindow = appwindow_mod.get_default_app_window()
            _input_iface = carb_input.acquire_input_interface()
            if appwindow and _input_iface:
                kb = appwindow.get_keyboard()
                _input_iface.subscribe_to_keyboard_events(kb, _on_keyboard_event)
                print("✅ 键盘事件已订阅")
        except Exception as e:
            print(f"❌ 键盘订阅失败: {e}")
    
    # 打印帮助信息
    print("\n" + "=" * 70)
    print("家具角点巡逻系统 + 物体库 + 追踪相机")
    print("=" * 70)
    print("⌨️  键盘控制:")
    print("   W/A/S/D  - 前/左/后/右移动")
    print("   I/K      - 上升/下降")
    print("   J/L      - 左转/右转")
    print("\n🔍 家具巡逻:")
    print("   B        - 去床找枕头 (4个角点)")
    print("   V        - 去货架找箱子 (4个角点)")
    print("   U        - 去桌子找杯子 (4个角点)")
    print("   Y        - 去盆栽找杯子 (4个角点)")
    print("   R        - 去灰色床找枕头 (4个角点)")
    print("   E        - 停止巡逻")
    print("\n📦 物体库:")
    print("   P        - 手动检测当前视野中的物体（保存到物体库）")
    print("   M        - 显示物体库菜单")
    print("\n📹 追踪相机: 自动跟随无人机（后上方视角）")
    print("=" * 70 + "\n")
    
    # 防抖时间戳
    controller._last_key_time = {
        'B': 0, 'V': 0, 'U': 0, 'Y': 0, 'R': 0, 'E': 0, 'P': 0, 'M': 0, 'X': 0
    }
    
    # 主循环
    while simulation_app.is_running():
        # 获取按键
        with lock:
            current_keys = _key_states.copy()
        
        current_time = time.time()
        
        # B键: 去床找枕头
        if 'B' in current_keys:
            if current_time - controller._last_key_time['B'] > 2.0:
                controller._last_key_time['B'] = current_time
                if not _patrol_mission_state["active"]:
                    start_patrol_furniture("床", "pillow", "枕头")
                with lock:
                    _key_states.discard('B')
        
        # V键: 去货架找箱子
        if 'V' in current_keys:
            if current_time - controller._last_key_time['V'] > 2.0:
                controller._last_key_time['V'] = current_time
                if not _patrol_mission_state["active"]:
                    start_patrol_furniture("货架", "box", "箱子")
                with lock:
                    _key_states.discard('V')
        
        # U键: 去桌子找杯子
        if 'U' in current_keys:
            if current_time - controller._last_key_time['U'] > 2.0:
                controller._last_key_time['U'] = current_time
                if not _patrol_mission_state["active"]:
                    start_patrol_furniture("桌子", "pillow", "枕头")
                with lock:
                    _key_states.discard('U')
        
        # Y键: 去盆栽找杯子
        if 'Y' in current_keys:
            if current_time - controller._last_key_time['Y'] > 2.0:
                controller._last_key_time['Y'] = current_time
                if not _patrol_mission_state["active"]:
                    start_patrol_furniture("盆栽", "pillow", "枕头")
                with lock:
                    _key_states.discard('Y')
        
        # R键: 去灰色床找枕头
        if 'R' in current_keys:
            if current_time - controller._last_key_time['R'] > 2.0:
                controller._last_key_time['R'] = current_time
                if not _patrol_mission_state["active"]:
                    start_patrol_furniture("灰色床", "pillow", "枕头")
                with lock:
                    _key_states.discard('R')
        
        # E键: 停止巡逻
        if 'E' in current_keys:
            if current_time - controller._last_key_time['E'] > 2.0:
                controller._last_key_time['E'] = current_time
                if _patrol_mission_state["active"]:
                    print(f"\n⏹️ 已停止巡逻")
                    _patrol_mission_state["active"] = False
                    controller.cancel_point_nav()
                with lock:
                    _key_states.discard('E')
        
        # P键: 手动检测物体
        if 'P' in current_keys:
            if current_time - controller._last_key_time['P'] > 2.0:
                controller._last_key_time['P'] = current_time
                manual_detect_object()
                with lock:
                    _key_states.discard('P')
        
        # M键: 显示物体库菜单
        if 'M' in current_keys:
            if current_time - controller._last_key_time['M'] > 2.0:
                controller._last_key_time['M'] = current_time
                display_saved_objects_menu()
                with lock:
                    _key_states.discard('M')
        # X键: 打印相机内参
        if 'X' in current_keys:
            if current_time - controller._last_key_time['X'] > 2.0:
                controller._last_key_time['X'] = current_time
                print_camera_intrinsics()
                with lock:
                    _key_states.discard('X')
        
        # 更新控制器和巡逻状态
        controller.update(current_keys)
        patrol_update(controller)
        
        # 更新相机帧
        rgb_camera.get_current_frame()
        depth_camera.get_current_frame()
        
        # 仿真步进
        world.step(render=True)
    stop_detection_thread()
    simulation_app.close()