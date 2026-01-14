import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from PIL import Image
from collections import deque
from skimage.morphology import disk
import json
import math
from scipy.ndimage import label, binary_dilation, distance_transform_edt
from skimage.morphology import disk
from sklearn.cluster import KMeans
import os
import yaml

import matplotlib
matplotlib.use("Agg")   # 使用无需GUI的后端




#遍历导航点
yaml_file = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/maps/map_20251214_150745.yaml"
with open(yaml_file, "r") as f:
    yaml_data = yaml.safe_load(f)

# 获取 pgm 的绝对路径（关键）
yaml_dir = os.path.dirname(yaml_file)
pgm_file = os.path.join(yaml_dir, yaml_data["image"])

def generate_navigation_points(pgm_file, output_file, txt_file, png_file, path_txt_file,
                               n_clusters=50, obstacle_radius=5, threshold=250):
    # 读取PGM图像
    img = Image.open(pgm_file)
    img_array = np.array(img)

    # 膨胀障碍物
    obstacle_area = img_array <= threshold  # 障碍物（黑色和灰色）
    round_kernel = disk(obstacle_radius)
    dilated_obstacle_area = binary_dilation(obstacle_area, structure=round_kernel).astype(int)

    # 可行走区域 = 非障碍区域
    binary_map = 1 - dilated_obstacle_area

    # 取最大连通区域
    labeled_map, num_features = label(binary_map)
    if num_features == 0:
        print("⚠ 没有找到可达区域！")
        return None, None, None

    max_region = 0
    max_size = 0
    for region in range(1, num_features + 1):
        size = np.sum(labeled_map == region)
        if size > max_size:
            max_size = size
            max_region = region

    largest_area = (labeled_map == max_region)

    # 计算距离变换：离障碍越远值越大
    dist_map = distance_transform_edt(largest_area)

    # 提取候选点（所有可行走区域的像素）
    walkable_area = np.column_stack(np.where(largest_area))

    # 用距离值作为权重做KMeans采样
    weights = dist_map[walkable_area[:, 0], walkable_area[:, 1]]
    # 去掉权重很小的点（靠近边缘）
    mask = weights > np.percentile(weights, 30)  # 去掉30%最靠近边缘的点
    filtered_area = walkable_area[mask]

    if len(filtered_area) < n_clusters:
        print("⚠ 有效点不足，直接用全部点")
        filtered_area = walkable_area

    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(filtered_area)
    navigation_points = np.round(kmeans.cluster_centers_).astype(int)

    # 标记导航点到图像（复制一份）
    output_img_array = np.copy(img_array)
    for y, x in navigation_points:
        if 0 <= y < output_img_array.shape[0] and 0 <= x < output_img_array.shape[1]:
            output_img_array[y, x] = 0  # 黑点标记

    # 保存新的PGM图像
    Image.fromarray(output_img_array).save(output_file)

    # 保存导航点到TXT
    with open(txt_file, 'w') as f:
        for y, x in navigation_points:
            f.write(f"{y}, {x}\n")

    # 生成巡航路径
    reachable_points, reachable_path, path_indices = generate_cruise_path(navigation_points, img_array)

    # 保存路径到TXT
    with open(path_txt_file, 'w') as f:
        for y, x in reachable_path:
            f.write(f"{y}, {x}\n")

    # 可视化
    plt.figure(figsize=(8, 8))
    plt.imshow(img_array, cmap='gray')

    # 可达区域用绿色显示
    plt.imshow(largest_area, cmap='Greens', alpha=0.3)

    # 导航点
    plt.scatter(reachable_points[:, 1], reachable_points[:, 0], color='red', s=5, label='Navigation Points')

    # 巡航路径
    path_x, path_y = zip(*reachable_path)
    plt.plot(path_y, path_x, color='blue', linewidth=2, label='Cruise Path')

    # 标注点坐标
    for i, (y, x) in enumerate(navigation_points):
        plt.annotate(f"({x},{y})", (x, y), textcoords="offset points", xytext=(0, 5),
                     ha='center', fontsize=6, color='yellow')

    plt.legend()
    plt.title(f"Navigation Points and Cruise Path ({n_clusters} points)")
    plt.savefig(png_file, dpi=300)
    plt.close()

    return reachable_points, reachable_path, path_indices





def generate_cruise_path(navigation_points, img_array):
    """
    使用最近邻算法生成自动巡航路径，并生成可达点的环形路径
    """
    def is_reachable(p1, p2, img_array):
        """ 判断两点是否可达，检查它们之间是否有障碍物 """
        y1, x1 = p1
        y2, x2 = p2
        # 直接检查两点之间的直线是否有障碍物（可以使用Bresenham算法）
        line_points = bresenham(x1, y1, x2, y2)
        for (x, y) in line_points:
            if img_array[y, x] == 0:  # 检查该位置是否为障碍物
                return False
        return True

    def bresenham(x1, y1, x2, y2):
        """ Bresenham算法计算直线上的所有像素点 """
        points = []
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        while True:
            points.append((x1, y1))
            if x1 == x2 and y1 == y2:
                break
            e2 = err * 2
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
        return points

    # 构建图（邻接矩阵或邻接列表）
    graph = {}
    for i, p1 in enumerate(navigation_points):
        graph[i] = []
        for j, p2 in enumerate(navigation_points):
            if i != j and is_reachable(p1, p2, img_array):
                graph[i].append(j)

    # 使用最近邻算法生成路径
    visited = [False] * len(navigation_points)
    start_index = 0  # 从第一个点开始
    path = [start_index]
    visited[start_index] = True

    current_index = start_index
    while len(path) < len(navigation_points):
        nearest_index = -1
        min_distance = float('inf')
        # 查找当前点最近的一个未访问的点
        for neighbor in graph[current_index]:
            if not visited[neighbor]:
                distance = np.linalg.norm(np.array(navigation_points[current_index]) - np.array(navigation_points[neighbor]))
                if distance < min_distance:
                    nearest_index = neighbor
                    min_distance = distance
        
        # 检查是否找到有效的邻接点
        if nearest_index != -1:
            path.append(nearest_index)
            visited[nearest_index] = True
            current_index = nearest_index
        else:
            # 如果没有找到有效的邻接点，则跳过该点
            break

    # 如果路径少于导航点数量，补充剩余点
    remaining_points = [i for i in range(len(navigation_points)) if not visited[i]]
    path.extend(remaining_points)

    # 将路径闭环
    path.append(path[0])  # 让路径成为环形

    # 返回可达点、路径和路径索引
    path_coords = [navigation_points[i] for i in path]
    path_indices = path  # 返回路径索引
    return np.array(path_coords), path_coords, path_indices

def convert_pixel_to_physical_coords(txt_file, output_txt_file, resolution=0.05, origin=[-100.0, -100.0], image_size =[179,314]):
    """
    Convert pixel coordinates to physical coordinates and save to txt file.
    """

    # 图片原点在左上，x右y下。yaml中原点是图片左下角在地图坐标系的位置，地图坐标系无旋转时x右y上

    # 读取txt文件中的像素坐标
    pixel_coords = []
    with open(txt_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            x, y = map(int, line.strip().split(','))
            pixel_coords.append((x, y))
    
    # 转换像素坐标到物理坐标
    physical_coords = []
    for x_pixel, y_pixel in pixel_coords:
        # 将像素坐标转换为物理坐标
        x_physical = origin[0] + (y_pixel * resolution)  # 横坐标转换
        y_physical = origin[1] + ((image_size[0] - x_pixel) * resolution)  # 纵坐标转换
        physical_coords.append((x_physical, y_physical))

    # 将物理坐标保存到txt文件
    with open(output_txt_file, 'w') as f:
        for x_physical, y_physical in physical_coords:
            f.write(f'x: {x_physical}, y: {y_physical}\n')  # 每行写入物理坐标
    
    print(f"Converted physical coordinates saved to {output_txt_file}")
    return physical_coords

# def convert(path_txt_file, resolution=0.05, origin=[-100.0, -100.0], image_size = [314, 179])

def convert_cruise_path_to_physical_coords(path_txt_file, output_txt_file, resolution=0.05, origin=[-100.0, -100.0], image_size = [179,314], physical_coords=None):
    """
    Convert cruise path pixel coordinates to physical coordinates and return the index of closest physical coordinates.
    """
    # 读取路径文件中的像素坐标
    path_coords = []
    with open(path_txt_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            x, y = map(int, line.strip().split(','))
            path_coords.append((x, y))
    
    # 转换路径点的像素坐标到物理坐标
    path_physical_coords = []
    path_indices = []  # 存储每个路径点在physical_coords中的索引
    for x_pixel, y_pixel in path_coords:
        # 将路径点像素坐标转换为物理坐标
        x_physical = origin[0] + (y_pixel * resolution)  # 横坐标转换
        y_physical = origin[1] + ((image_size[0] - x_pixel) * resolution)  # 纵坐标转换
        physical_coords.append((x_physical, y_physical))

        # 查找最相似的物理坐标
        min_distance = float('inf')
        closest_index = -1
        for idx, (x, y) in enumerate(physical_coords):
            # 计算欧几里得距离
            distance = np.sqrt((x_physical - x) ** 2 + (y_physical - y) ** 2)
            if distance < min_distance:
                min_distance = distance
                closest_index = idx
        path_indices.append(closest_index)

    # 将物理坐标保存到txt文件
    with open(output_txt_file, 'w') as f:
        for i, (x_physical, y_physical) in enumerate(path_physical_coords):
            f.write(f'{x_physical}, {y_physical}, index: {path_indices[i]}\n')  # 保存路径点的物理坐标和在physical_coords中的索引
    
    print(f"Converted cruise path physical coordinates saved to {output_txt_file}")
    return path_physical_coords, path_indices

def euler_to_quaternion(roll, pitch, yaw):
    """
    Convert Euler angles to quaternion.
    """
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return qx, qy, qz, qw

def save_cruise_path_to_json(path_physical_coords, path_indices, physical_coords, json_file):
    """
    Save the cruise path points and their indices to a JSON file.
    Now with 3 different orientations (separated by 120 degrees) for each position.
    """
    data = {}
    point_counter = 1
    
    for i, index in enumerate(path_indices):
        # 从physical_coords获取与路径点最接近的坐标
        point = physical_coords[index]
        
        # Create 3 poses for this position with different orientations
        for j in range(4):
            # Calculate yaw angle (0°, 120°, 240°)
            yaw_angle = math.radians(j * 90)
            
            # Convert to quaternion
            qx, qy, qz, qw = euler_to_quaternion(0.0, 0.0, yaw_angle)
            
            data[f"point{point_counter}"] = {
                "position": {
                    "x": point[0],  # x位置为文件中的y坐标
                    "y": point[1],  # y位置为文件中的x坐标（反转）
                    "z": 0.0
                },
                "orientation": {
                    "x": qx,
                    "y": qy,
                    "z": qz,
                    "w": qw
                }
            }
            point_counter += 1
    
    # 将数据写入JSON文件
    with open(json_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"JSON data has been written to {json_file}")

# 使用示例
ws = '/home/ysc/lite_cog/nav/'

pgm_file = '/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/maps/map_20251214_150745.pgm'  # 输入文件路径
output_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/map_with_navigation.pgm'  # 输出文件路径
txt_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/navigation_points.txt'  # 导航点输出txt文件路径
png_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/navigation_points.png'  # 导航点图像保存为PNG文件路径
path_txt_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/cruise_path.txt'  # 自动巡航路径输出文件路径

reachable_points, reachable_path, path_indices = generate_navigation_points(pgm_file, output_file, txt_file, png_file, path_txt_file, n_clusters=6, obstacle_radius=1)

print("Generated Reachable Points:")
print(reachable_points)
print("Cruise Path with Indices:")
print(path_indices)

output_txt_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/navigation_points_physical.txt'  # 输出的物理坐标txt文件路径
json_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/saved_poses.json'  # JSON文件路径

# 转换像素坐标到物理坐标并保存，同时保存为JSON文件
import yaml
from PIL import Image  # 用来读取 pgm 图片尺寸

yaml_file = "/home/user/smw/isaac-sim-standalone@4.5.0-rc.36+release.19112.f59b3005.gl.linux-x86_64.release/maps/map_20251214_150745.yaml"

# 读取 yaml 文件
with open(yaml_file, "r") as f:
    yaml_data = yaml.safe_load(f)

with open(yaml_file, "r") as f:
    yaml_data = yaml.safe_load(f)

# 获取 pgm 的绝对路径（关键）
yaml_dir = os.path.dirname(yaml_file)
pgm_file = os.path.join(yaml_dir, yaml_data["image"])

# pgm_file = yaml_data["image"]
resolution = yaml_data["resolution"]
origin = yaml_data["origin"][:2]  # 只取 [x, y]

# 获取 pgm 图片大小
with Image.open(pgm_file) as img:
    image_size = img.size  # (width, height)
print(image_size)
img_size=[0,0]
img_size[0]=image_size[1]
img_size[1]=image_size[0]
# 转换巡航点
physical_coords = convert_pixel_to_physical_coords(
    txt_file,
    output_txt_file,
    resolution=resolution,
    origin=origin,
    image_size=img_size
)

# 转换巡航路径
output_path_txt_file = '/home/user/文档/xwechat_files/wxid_7nyb5elqbw7522_d389/msg/file/2025-11/1/output3/cruise_path_physical.txt'

path_physical_coords, path_indices = convert_cruise_path_to_physical_coords(
    path_txt_file,
    output_path_txt_file,
    resolution=resolution,
    origin=origin,
    image_size=img_size,
    physical_coords=physical_coords
)
# 保存路径点到JSON文件
save_cruise_path_to_json(path_physical_coords, path_indices, physical_coords, json_file)

print("Converted Physical Coordinates:")
for coord in physical_coords:
    print(coord)

print("Converted Cruise Path Coordinates with Indices:")
for i, (path_coord, idx) in enumerate(zip(path_physical_coords, path_indices)):
    print(f"Path Point {i}: {path_coord} -> Index in physical_coords: {idx}")
