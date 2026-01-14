#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交互式坐标标定机器人
支持键盘操控机器人移动到标定点，按Q键自动记录位姿并完成标定
"""

import numpy as np
import threading
import time
import os
import warnings
from coordinate_calibration import CoordinateCalibrator, convert_navigation_points

# Isaac Sim imports
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

from omni.isaac.core.utils.prims import create_prim
from omni.isaac.core import World
from omni.isaac.core.robots import Robot
from omni.isaac.core.utils.stage import add_reference_to_stage
import omni.replicator.core as rep

# 相机导入 (与 fly.py 一致)
try:
    from isaacsim.sensors.camera import Camera
except Exception:
    try:
        from omni.isaac.sensor import Camera
    except Exception:
        Camera = None

# 旋转工具 (与 fly.py 一致)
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

# viewport 工具 (用于追踪相机, 与 fly.py 一致)
try:
    from omni.kit.viewport.utility import get_active_viewport
except Exception:
    get_active_viewport = None

# 键盘监听
try:
    from pynput import keyboard
    KEYBOARD_AVAILABLE = True
except Exception:
    KEYBOARD_AVAILABLE = False
    print("⚠️ pynput 未安装，键盘控制不可用")

warnings.filterwarnings("ignore")
bot_asset_path = "/home/user/sjj_ws/scene.usdc"
# 路径定义 (与 fly.py 一致)
scene_asset_path = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/assets/fnroom1.usd"
bot_prim_path = "/World/Bot"
scene_prim_path = "/World/Scene"

# 键盘状态
pressed_keys = set()
lock = threading.Lock()


class CalibrationRobotController:
    """标定机器人控制器"""
    
    def __init__(self, bot, move_step=0.1, rot_step_deg=2.0):
        self.bot = bot
        self.position, self.rotation = bot.get_world_pose()
        self.euler_angles = np.array([0.0, 0.0, 0.0])
        self.move_step = move_step
        self.rot_step = np.radians(rot_step_deg)
        
        # 标定相关
        self.calibrator = CoordinateCalibrator()
        self.recorded_positions = []  # 存储已记录的仿真位姿
        self.map_points = []  # 对应的地图坐标
        
        # 从文件加载地图点（如果存在）
        self.load_map_points()
        
        print("\n" + "="*70)
        print("🤖 交互式坐标标定机器人")
        print("="*70)
        print("\n⌨️  键盘控制:")
        print("   W/A/S/D  - 前/左/后/右移动 (世界坐标系)")
        print("   I/K      - 上升/下降")
        print("   J/L      - 左转/右转 (Yaw旋转)")
        print("   T        - 📊 显示当前位姿和标定进度")
        print("\n📍 标定操作:")
        print("   Q        - ✅ 记录当前位姿作为标定点")
        print("   R        - 🔄 重置标定数据")
        print("   C        - 🧮 计算变换矩阵并保存")
        print("\n📋 标定流程:")
        print("   1️⃣  程序自动从 output/navigation_points_physical.txt 加载导航点")
        print("   2️⃣  依次移动机器人到每个导航点对应的仿真位置")
        print("   3️⃣  到达位置后按 Q 键记录（会显示当前是第几个点）")
        print("   4️⃣  至少标定3个点（建议全部标定以提高精度）")
        print("   5️⃣  按 C 键计算变换矩阵并保存到 calibration_data.json")
        print("   6️⃣  运行 4-scan_with_edges_isaac.py 自动应用坐标转换")
        print("="*70 + "\n")
    
    def load_map_points(self):
        """从文件加载地图标定点（从 navigation_points_physical.txt）"""
        map_file = "/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output/navigation_points_physical.txt"
        
        if not os.path.exists(map_file):
            print(f"❌ 未找到导航点文件: {map_file}")
            print("   请先运行地图生成程序 (1-map_target_137.py) 生成导航点！")
            print(f"\n📝 生成步骤：")
            print(f"   1. 运行: python 1-map_target_137.py")
            print(f"   2. 确保生成了 output/navigation_points_physical.txt")
            print(f"   3. 重新运行本程序\n")
            return
        
        # 读取地图点
        self.map_points = []
        try:
            with open(map_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    try:
                        # 解析格式: "x: -3.3, y: -2.35"
                        parts = line.split(',')
                        x_str = parts[0].split(':')[1].strip()
                        y_str = parts[1].split(':')[1].strip()
                        x = float(x_str)
                        y = float(y_str)
                        self.map_points.append((x, y))
                    except Exception as e:
                        print(f"⚠️  第 {line_num} 行解析失败: {line}")
                        print(f"   错误: {e}")
        except Exception as e:
            print(f"❌ 读取文件失败: {e}")
            return
        
        if len(self.map_points) == 0:
            print(f"❌ 文件 {map_file} 中没有有效的导航点")
            return
        
        print("\n" + "="*70)
        print(f"📍 成功加载 {len(self.map_points)} 个导航点 (来自: {map_file})")
        print("="*70)
        for i, (x, y) in enumerate(self.map_points, 1):
            print(f"   点 {i}/{len(self.map_points)}: 地图坐标 ({x:.3f}, {y:.3f})")
        print("="*70)
        print(f"\n➡️  请移动机器人到第 1/{len(self.map_points)} 个点")
        print(f"   目标地图坐标: ({self.map_points[0][0]:.3f}, {self.map_points[0][1]:.3f})")
        print(f"   到达后按 Q 键记录\n")
    
    def record_position(self):
        """记录当前位姿作为标定点"""
        if len(self.map_points) == 0:
            print("\n❌ 未加载导航点，无法记录标定位姿")
            print("   请确保 output/navigation_points_physical.txt 文件存在\n")
            return
        
        if len(self.recorded_positions) >= len(self.map_points):
            print("\n❌ 已记录所有导航点对应的位姿，无需继续记录")
            print("   如需重新标定，请按 R 键重置\n")
            return
        
        # 获取当前位姿
        pos = self.position.copy()
        
        # 匹配对应的地图点
        idx = len(self.recorded_positions)
        map_x, map_y = self.map_points[idx]
        
        # 添加到标定器
        self.calibrator.add_calibration_point(
            map_x, map_y,
            pos[0], pos[1], pos[2]
        )
        
        self.recorded_positions.append(pos)
        
        print("\n" + "="*70)
        print(f"✅ 已记录标定点 {idx + 1}/{len(self.map_points)}")
        print("="*70)
        print(f"📍 地图坐标: ({map_x:.3f}, {map_y:.3f})")
        print(f"📍 仿真坐标: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        print("="*70)
        
        if len(self.recorded_positions) >= 3 and len(self.recorded_positions) < len(self.map_points):
            print(f"💡 提示: 已记录 {len(self.recorded_positions)} 个点")
            print(f"   可以继续标定剩余点，或按 C 键提前计算变换矩阵")
        
        if len(self.recorded_positions) < len(self.map_points):
            next_idx = len(self.recorded_positions)
            next_map = self.map_points[next_idx]
            print(f"\n➡️  下一个: 第 {next_idx + 1}/{len(self.map_points)} 个点")
            print(f"   目标地图坐标: ({next_map[0]:.3f}, {next_map[1]:.3f})")
            print(f"   请移动机器人到该位置，然后按 Q 键记录")
        else:
            print("\n🎉 所有导航点已标定完成！")
            print("   按 C 键计算变换矩阵")
        print()
    
    def reset_calibration(self):
        """重置标定数据"""
        self.calibrator = CoordinateCalibrator()
        self.recorded_positions = []
        print("\n🔄 标定数据已重置\n")
    
    def calculate_transformation(self):
        """计算变换矩阵"""
        if len(self.recorded_positions) < 3:
            print(f"\n❌ 至少需要3个标定点，当前只有 {len(self.recorded_positions)} 个\n")
            return False
        
        print("\n" + "="*70)
        print("🧮 开始计算变换矩阵...")
        print("="*70 + "\n")
        
        if self.calibrator.calculate_transformation():
            self.calibrator.save_calibration("calibration_data.json")
            print("\n" + "="*70)
            print("✅ 标定完成！")
            print("="*70)
            print("📄 变换矩阵已保存到: calibration_data.json")
            print("📝 下一步:")
            print("   运行 python 4-scan_with_edges_isaac.py")
            print("   程序将自动读取标定数据并转换坐标")
            print("="*70 + "\n")
            return True
        
        return False
    
    def show_status(self):
        """显示当前状态"""
        pos = self.position
        euler_deg = np.degrees(self.euler_angles)
        
        print("\n" + "="*70)
        print("📊 机器人状态")
        print("="*70)
        print(f"🤖 当前位置: X={pos[0]:.3f}m, Y={pos[1]:.3f}m, Z={pos[2]:.3f}m")
        print(f"🧭 当前姿态: Roll={euler_deg[0]:.1f}°, Pitch={euler_deg[1]:.1f}°, Yaw={euler_deg[2]:.1f}°")
        print("-"*70)
        print(f"📍 标定进度: {len(self.recorded_positions)}/{len(self.map_points)} 点")
        
        if len(self.map_points) == 0:
            print("   ⚠️  未加载导航点")
        elif len(self.recorded_positions) < len(self.map_points):
            next_idx = len(self.recorded_positions)
            next_map = self.map_points[next_idx]
            print(f"➡️  当前目标: 第 {next_idx + 1}/{len(self.map_points)} 个点")
            print(f"   目标地图坐标: ({next_map[0]:.3f}, {next_map[1]:.3f})")
            print(f"   到达后按 Q 键记录")
        else:
            print("   ✅ 所有点已标定完成")
            if self.calibrator.transformation_matrix is None:
                print("   按 C 键计算变换矩阵")
            else:
                print("   ✅ 标定已完成，可运行 4-scan_with_edges_isaac.py")
        
        print("="*70 + "\n")
    
    def update(self, keys):
        """更新机器人状态"""
        desired_pos = self.position.copy()
        pos_updated = False
        
        # 键盘控制（世界坐标系）
        if 'w' in keys:
            desired_pos[0] += self.move_step
            pos_updated = True
        if 's' in keys:
            desired_pos[0] -= self.move_step
            pos_updated = True
        if 'a' in keys:
            desired_pos[1] += self.move_step
            pos_updated = True
        if 'd' in keys:
            desired_pos[1] -= self.move_step
            pos_updated = True
        if 'i' in keys:
            desired_pos[2] += self.move_step
            pos_updated = True
        if 'k' in keys:
            desired_pos[2] -= self.move_step
            pos_updated = True
        
        # 旋转控制
        if 'j' in keys:
            self.euler_angles[2] += self.rot_step
        if 'l' in keys:
            self.euler_angles[2] -= self.rot_step
        
        # 更新位姿
        if pos_updated:
            self.position = desired_pos
        
        # 使用 rot_utils 转换欧拉角到四元数 (与 fly.py 一致)
        quat = rot_utils.euler_angles_to_quats(
            np.degrees(self.euler_angles).reshape(1, -1), 
            degrees=True
        )[0]
        self.rotation = quat
        self.bot.set_world_pose(self.position, self.rotation)


def main():
    """主函数"""
    # 键盘监听
    if KEYBOARD_AVAILABLE:
        def on_press(key):
            try:
                with lock:
                    pressed_keys.add(key.char.lower())
            except AttributeError:
                pass
        
        def on_release(key):
            try:
                with lock:
                    pressed_keys.discard(key.char.lower())
            except AttributeError:
                pass
        
        keyboard.Listener(on_press=on_press, on_release=on_release).start()
    
    # 创建世界
    world = World()
    
    # 添加光源 (与 fly.py 一致)
    create_prim("/World/Light_1", "DistantLight", attributes={
        "inputs:intensity": 2e3,
        "inputs:color": (1.0, 1.0, 1.0)
    })
    
    # 加载机器人和场景 (与 fly.py 顺序一致)
    add_reference_to_stage(bot_asset_path, bot_prim_path)
    add_reference_to_stage(scene_asset_path, scene_prim_path)
    
    # 初始化机器人 (与 fly.py 一致)
    bot = Robot(prim_path=bot_prim_path, name="Bot")
    world.reset()
    bot.set_world_pose(np.array([0, 0, 0.3]), np.array([1, 0, 0, 0]))
    
    # 初始化 RGB/深度相机 (与 fly.py 完全一致)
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
    
    print("✅ RGB/深度相机已初始化")
    
    # 初始化追踪相机 (与 fly.py 一致)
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
    
    # 创建控制器
    controller = CalibrationRobotController(bot)
    
    # 用于防抖的变量
    last_key_time = {
        'q': 0, 'r': 0, 'c': 0, 't': 0
    }
    key_debounce_interval = 0.5  # 500ms 防抖
    
    # 主循环
    frame_count = 0
    while simulation_app.is_running():
        current_time = time.time()
        
        # 获取当前按键
        with lock:
            current_keys = pressed_keys.copy()
        
        # 处理特殊按键（带防抖）
        if 'q' in current_keys:
            if current_time - last_key_time['q'] > key_debounce_interval:
                controller.record_position()
                last_key_time['q'] = current_time
        
        if 'r' in current_keys:
            if current_time - last_key_time['r'] > key_debounce_interval:
                controller.reset_calibration()
                last_key_time['r'] = current_time
        
        if 'c' in current_keys:
            if current_time - last_key_time['c'] > key_debounce_interval:
                controller.calculate_transformation()
                last_key_time['c'] = current_time
        
        if 't' in current_keys:
            if current_time - last_key_time['t'] > key_debounce_interval:
                controller.show_status()
                last_key_time['t'] = current_time
        
        # 更新机器人
        controller.update(current_keys)
        
        # 更新追踪相机 (与 fly.py 一致)
        if chase_camera is not None:
            frame_count += 1
            if frame_count % 5 == 0:  # 每5帧更新一次，减少计算开销
                try:
                    # 获取机器人位置
                    bot_pos, bot_rot = bot.get_world_pose()
                    
                    # 计算追踪相机位置（机器人后上方）
                    offset = np.array([-3.0, 0.0, 1.5])
                    chase_pos = bot_pos + offset
                    
                    # 计算朝向机器人的姿态
                    direction = bot_pos - chase_pos
                    direction_norm = np.linalg.norm(direction[:2])
                    
                    if direction_norm > 0.01:
                        yaw = np.arctan2(direction[1], direction[0])
                        pitch = np.arctan2(-direction[2], direction_norm)
                        chase_orientation = rot_utils.euler_angles_to_quats(
                            np.array([0, np.degrees(pitch), np.degrees(yaw)]), 
                            degrees=True
                        )
                        chase_camera.set_world_pose(chase_pos, chase_orientation[0])
                        
                        # 设置为活动视口相机 (首次)
                        if not _viewport_chase_set and get_active_viewport is not None:
                            try:
                                vp = get_active_viewport()
                                if vp:
                                    vp.set_active_camera(chase_camera.prim_path)
                                    _viewport_chase_set = True
                            except Exception:
                                pass
                except Exception as e:
                    pass  # 静默处理追踪相机更新错误
        
        # 仿真步进
        world.step(render=True)
    
    # 清理
    simulation_app.close()


if __name__ == "__main__":
    main()
