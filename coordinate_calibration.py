#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
坐标系校准工具
用于校准地图坐标系和 Isaac Sim 世界坐标系之间的变换关系
"""

import numpy as np
import json
import os
from scipy.spatial.transform import Rotation as R

# ==================== 配置区域 ====================
# 所有文件路径配置（使用绝对路径）
BASE_DIR = "/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output"

# 默认文件路径
DEFAULT_CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration_data.json")
DEFAULT_INPUT_FILE = os.path.join(BASE_DIR, "output/navigation_points_physical.txt")
DEFAULT_OUTPUT_FILE = os.path.join(BASE_DIR, "output/saved_poses.json")

# 确保输出目录存在
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ==================================================


class CoordinateCalibrator:
    """坐标系校准器"""
    
    def __init__(self):
        self.calibration_points = []  # 存储标定点对 [(map_point, sim_point), ...]
        self.transformation_matrix = None  # 4x4 变换矩阵
        self.scale = None
        self.rotation_angle = None
        self.translation = None
        
    def add_calibration_point(self, map_x, map_y, sim_x, sim_y, sim_z=None):
        """
        添加一个标定点对
        
        Args:
            map_x, map_y: 地图坐标系中的坐标（从 navigation_points_physical.txt）
            sim_x, sim_y: Isaac Sim 世界坐标系中测量的实际坐标
            sim_z: 高度（可选，默认为1.0）
        """
        if sim_z is None:
            sim_z = 1.0
        
        map_point = np.array([map_x, map_y, 0.0])
        sim_point = np.array([sim_x, sim_y, sim_z])
        
        self.calibration_points.append((map_point, sim_point))
        print(f"✅ 添加标定点 #{len(self.calibration_points)}: 地图({map_x:.2f}, {map_y:.2f}) -> 仿真({sim_x:.2f}, {sim_y:.2f}, {sim_z:.2f})")
    
    def calculate_transformation(self):
        """
        计算变换矩阵（至少需要3个标定点）
        使用 Umeyama 算法计算最优的相似变换（包含旋转、缩放、平移）
        """
        if len(self.calibration_points) < 3:
            print("❌ 至少需要3个标定点来计算变换矩阵")
            return False
        
        # 提取地图点和仿真点
        map_points = np.array([p[0][:2] for p in self.calibration_points])  # Nx2
        sim_points = np.array([p[1][:2] for p in self.calibration_points])  # Nx2
        
        # 1. 计算质心
        map_centroid = np.mean(map_points, axis=0)
        sim_centroid = np.mean(sim_points, axis=0)
        
        # 2. 中心化
        map_centered = map_points - map_centroid
        sim_centered = sim_points - sim_centroid
        
        # 3. 计算协方差矩阵 (源点到目标点的变换: map -> sim)
        # 正确公式: H = sim_centered.T @ map_centered
        H = sim_centered.T @ map_centered
        
        # 4. SVD 分解
        U, S, Vt = np.linalg.svd(H)
        
        # 5. 计算旋转矩阵
        rotation_2d = U @ Vt
        
        # 确保是旋转矩阵（行列式为1，避免反射）
        if np.linalg.det(rotation_2d) < 0:
            # 修正反射问题
            U[:, -1] *= -1
            rotation_2d = U @ Vt
        
        # 6. 计算缩放因子 (使用两组点的方差比)
        var_map = np.sum(np.linalg.norm(map_centered, axis=1)**2)
        var_sim = np.sum(np.linalg.norm(sim_centered, axis=1)**2)
        self.scale = np.sqrt(var_sim / var_map) if var_map > 1e-6 else 1.0
        
        # 7. 计算平移向量
        self.translation = sim_centroid - self.scale * (rotation_2d @ map_centroid)
        
        # 8. 提取旋转角度
        self.rotation_angle = np.arctan2(rotation_2d[1, 0], rotation_2d[0, 0])
        
        # 9. 构建4x4变换矩阵
        self.transformation_matrix = np.eye(4)
        self.transformation_matrix[:2, :2] = self.scale * rotation_2d
        self.transformation_matrix[:2, 3] = self.translation
        
        # 打印变换参数
        print("\n" + "="*70)
        print("📐 坐标变换参数计算完成")
        print("="*70)
        print(f"缩放因子: {self.scale:.6f}")
        print(f"旋转角度: {np.degrees(self.rotation_angle):.2f}°")
        print(f"平移向量: ({self.translation[0]:.4f}, {self.translation[1]:.4f})")
        print(f"\n变换矩阵 (4x4):")
        print(self.transformation_matrix)
        print("="*70 + "\n")
        
        # 验证标定点误差
        print("📊 标定点验证:")
        total_error = 0.0
        for i, (map_pt, sim_pt) in enumerate(self.calibration_points):
            predicted = self.transform_point(map_pt[0], map_pt[1])
            error = np.linalg.norm(predicted[:2] - sim_pt[:2])
            total_error += error
            print(f"  点 {i+1}: 误差 = {error:.4f}m "
                  f"(预测: [{predicted[0]:.2f}, {predicted[1]:.2f}], "
                  f"实际: [{sim_pt[0]:.2f}, {sim_pt[1]:.2f}])")
        
        avg_error = total_error / len(self.calibration_points)
        print(f"\n✅ 平均误差: {avg_error:.4f}m")
        print("="*70 + "\n")
        
        return True
    
    def transform_point(self, map_x, map_y, z=1.0):
        """
        将地图坐标转换为仿真坐标
        
        Args:
            map_x, map_y: 地图坐标系中的点
            z: 高度（默认为1.0）
        
        Returns:
            np.array: 仿真坐标系中的点 [x, y, z]
        """
        if self.transformation_matrix is None:
            print("❌ 未计算变换矩阵，请先调用 calculate_transformation()")
            return None
        
        # 构建齐次坐标
        map_point_homo = np.array([map_x, map_y, 0.0, 1.0])
        
        # 应用变换
        sim_point_homo = self.transformation_matrix @ map_point_homo
        sim_point = sim_point_homo[:3]
        sim_point[2] = z  # 设置高度
        
        return sim_point
    
    def transform_points_batch(self, map_points, z=1.0):
        """
        批量转换地图坐标到仿真坐标
        
        Args:
            map_points: Nx2 的 numpy 数组或列表 [(x1,y1), (x2,y2), ...]
            z: 高度（默认为1.0）
        
        Returns:
            np.array: Nx3 的仿真坐标数组
        """
        if self.transformation_matrix is None:
            print("❌ 未计算变换矩阵，请先调用 calculate_transformation()")
            return None
        
        map_points = np.array(map_points)
        if map_points.ndim == 1:
            map_points = map_points.reshape(-1, 2)
        
        sim_points = []
        for map_x, map_y in map_points:
            sim_pt = self.transform_point(map_x, map_y, z)
            sim_points.append(sim_pt)
        
        return np.array(sim_points)
    
    def save_calibration(self, filename=None):
        """保存标定数据"""
        if filename is None:
            filename = DEFAULT_CALIBRATION_FILE
        
        if self.transformation_matrix is None:
            print("❌ 未计算变换矩阵")
            return False
        
        data = {
            "calibration_points": [
                {
                    "map": [float(mp[0]), float(mp[1])],
                    "sim": [float(sp[0]), float(sp[1]), float(sp[2])]
                }
                for mp, sp in self.calibration_points
            ],
            "transformation_matrix": self.transformation_matrix.tolist(),
            "scale": float(self.scale),
            "rotation_angle_rad": float(self.rotation_angle),
            "rotation_angle_deg": float(np.degrees(self.rotation_angle)),
            "translation": [float(self.translation[0]), float(self.translation[1])]
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        
        print(f"✅ 标定数据已保存到 {filename}")
        return True
    
    def load_calibration(self, filename=None):
        """加载标定数据"""
        if filename is None:
            filename = DEFAULT_CALIBRATION_FILE
        
        if not os.path.exists(filename):
            print(f"❌ 文件不存在: {filename}")
            return False
        
        with open(filename, 'r') as f:
            data = json.load(f)
        
        # 恢复标定点
        self.calibration_points = [
            (np.array(pt["map"] + [0.0]), np.array(pt["sim"]))
            for pt in data["calibration_points"]
        ]
        
        # 恢复变换参数
        self.transformation_matrix = np.array(data["transformation_matrix"])
        self.scale = data["scale"]
        self.rotation_angle = data["rotation_angle_rad"]
        self.translation = np.array(data["translation"])
        
        print(f"✅ 标定数据已从 {filename} 加载")
        print(f"   缩放: {self.scale:.6f}, 旋转: {np.degrees(self.rotation_angle):.2f}°")
        return True


def convert_navigation_points(input_file, output_file, calibrator):
    """
    转换导航点文件
    
    Args:
        input_file: 输入的地图坐标文件（navigation_points_physical.txt）
        output_file: 输出的仿真坐标文件（saved_poses.json）
        calibrator: 校准器对象
    """
    if not os.path.exists(input_file):
        print(f"❌ 输入文件不存在: {input_file}")
        return False
    
    if calibrator.transformation_matrix is None:
        print("❌ 未计算变换矩阵")
        return False
    
    # 读取地图坐标点
    map_points = []
    with open(input_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # 解析 "x: -3.3, y: -2.35" 格式
            parts = line.split(',')
            x_str = parts[0].split(':')[1].strip()
            y_str = parts[1].split(':')[1].strip()
            x = float(x_str)
            y = float(y_str)
            map_points.append((x, y))
    
    print(f"\n📍 读取到 {len(map_points)} 个导航点")
    
    # 转换坐标
    sim_points = calibrator.transform_points_batch(map_points, z=1.0)
    
    # 生成 saved_poses.json 格式
    poses = {}
    for i, (map_pt, sim_pt) in enumerate(zip(map_points, sim_points)):
        pose_name = f"point_{i+1}"
        poses[pose_name] = {
            "position": {
                "x": float(sim_pt[0]),
                "y": float(sim_pt[1]),
                "z": float(sim_pt[2])
            },
            "orientation": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "w": 1.0
            },
            "original_map_coords": {
                "x": float(map_pt[0]),
                "y": float(map_pt[1])
            }
        }
        
        print(f"  {pose_name}: 地图({map_pt[0]:.2f}, {map_pt[1]:.2f}) -> "
              f"仿真({sim_pt[0]:.2f}, {sim_pt[1]:.2f}, {sim_pt[2]:.2f})")
    
    # 保存
    with open(output_file, 'w') as f:
        json.dump(poses, f, indent=4)
    
    print(f"\n✅ 转换后的导航点已保存到 {output_file}")
    return True


def interactive_calibration():
    """交互式标定流程"""
    print("\n" + "="*70)
    print("🎯 坐标系交互式标定工具")
    print("="*70)
    print("\n说明：")
    print("1. 你需要在 Isaac Sim 中手动测量至少3个对应点的坐标")
    print("2. 建议选择地图四角和中心的特征点（如墙角、柱子等）")
    print("3. 点数越多，标定越准确（建议4-6个点）")
    print("\n操作步骤：")
    print("  a) 在地图上选择一个特征点，记录其地图坐标 (map_x, map_y)")
    print("  b) 在 Isaac Sim 中移动机器人到该点，按T键查看实际坐标 (sim_x, sim_y)")
    print("  c) 输入这对坐标")
    print("  d) 重复步骤a-c，至少标定3个点")
    print("="*70 + "\n")
    
    calibrator = CoordinateCalibrator()
    
    # 检查是否有已保存的标定数据
    if os.path.exists(DEFAULT_CALIBRATION_FILE):
        use_saved = input(f"发现已保存的标定数据 ({DEFAULT_CALIBRATION_FILE})，是否加载？(y/n): ").strip().lower()
        if use_saved == 'y':
            if calibrator.load_calibration():
                return calibrator
    
    # 手动输入标定点
    point_count = 0
    while True:
        print(f"\n--- 标定点 #{point_count + 1} ---")
        
        try:
            map_x = float(input("地图坐标 X (navigation_points_physical.txt): "))
            map_y = float(input("地图坐标 Y (navigation_points_physical.txt): "))
            sim_x = float(input("仿真坐标 X (Isaac Sim 实际测量): "))
            sim_y = float(input("仿真坐标 Y (Isaac Sim 实际测量): "))
            sim_z = input("仿真坐标 Z (默认1.0，直接回车跳过): ").strip()
            sim_z = float(sim_z) if sim_z else 1.0
            
            calibrator.add_calibration_point(map_x, map_y, sim_x, sim_y, sim_z)
            point_count += 1
            
        except ValueError:
            print("❌ 输入无效，请重新输入")
            continue
        
        if point_count < 3:
            print(f"⚠️  至少需要 {3 - point_count} 个点才能计算变换")
            continue
        
        more = input("\n继续添加标定点？(y/n，推荐至少4个点): ").strip().lower()
        if more != 'y':
            break
    
    # 计算变换矩阵
    if calibrator.calculate_transformation():
        # 保存标定数据
        calibrator.save_calibration()
        return calibrator
    
    return None


def main():
    """主函数"""
    print("\n" + "="*70)
    print("🗺️  地图坐标 ↔️ Isaac Sim 坐标转换工具")
    print("="*70)
    print(f"\n📁 工作目录: {BASE_DIR}")
    print(f"📄 默认标定文件: {DEFAULT_CALIBRATION_FILE}")
    print(f"📄 默认输入文件: {DEFAULT_INPUT_FILE}")
    print(f"📄 默认输出文件: {DEFAULT_OUTPUT_FILE}\n")
    print("="*70 + "\n")
    
    print("选择模式：")
    print("1. 交互式标定（首次使用或重新标定）")
    print("2. 使用已保存的标定数据转换导航点")
    print("3. 快速测试（使用示例数据）")
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    if choice == '1':
        # 交互式标定
        calibrator = interactive_calibration()
        
        if calibrator:
            # 询问是否转换导航点
            convert = input("\n是否转换导航点文件？(y/n): ").strip().lower()
            if convert == 'y':
                input_file = input(f"输入文件路径 (默认: {DEFAULT_INPUT_FILE}，直接回车使用默认): ").strip()
                if not input_file:
                    input_file = DEFAULT_INPUT_FILE
                
                output_file = input(f"输出文件路径 (默认: {DEFAULT_OUTPUT_FILE}，直接回车使用默认): ").strip()
                if not output_file:
                    output_file = DEFAULT_OUTPUT_FILE
                
                convert_navigation_points(input_file, output_file, calibrator)
    
    elif choice == '2':
        # 使用已保存的标定数据
        calibrator = CoordinateCalibrator()
        if calibrator.load_calibration():
            input_file = input(f"\n输入文件路径 (默认: {DEFAULT_INPUT_FILE}，直接回车使用默认): ").strip()
            if not input_file:
                input_file = DEFAULT_INPUT_FILE
            
            output_file = input(f"输出文件路径 (默认: {DEFAULT_OUTPUT_FILE}，直接回车使用默认): ").strip()
            if not output_file:
                output_file = DEFAULT_OUTPUT_FILE
            
            convert_navigation_points(input_file, output_file, calibrator)
    
    elif choice == '3':
        # 快速测试
        print("\n🧪 使用示例数据进行测试...")
        calibrator = CoordinateCalibrator()
        
        # 添加示例标定点（你需要替换为实际测量的数据）
        calibrator.add_calibration_point(-3.3, -2.35, 0.0, 0.0, 1.0)
        calibrator.add_calibration_point(5.75, -0.4, 8.0, 2.0, 1.0)
        calibrator.add_calibration_point(6.05, -3.75, 8.5, -1.5, 1.0)
        
        if calibrator.calculate_transformation():
            # 测试转换
            test_point = (0.75, -3.5)
            result = calibrator.transform_point(test_point[0], test_point[1])
            print(f"\n测试转换: 地图({test_point[0]}, {test_point[1]}) -> "
                  f"仿真({result[0]:.2f}, {result[1]:.2f}, {result[2]:.2f})")


if __name__ == "__main__":
    main()