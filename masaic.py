import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# --- 全局字体设置 (在程序最开始定义) ---
# 检查并设置中文字体为仿宋
try:
    font_manager.findfont('SimSun')
    plt.rcParams['font.sans-serif'] = ['SimSun', 'DejaVu Sans']  # 优先使用仿宋
    print("中文字体 'SimSun' (仿宋) 设置成功。")
except FileNotFoundError:
    try:
        font_manager.findfont('Microsoft YaHei')
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']  # fallback to 微软雅黑
        print("警告：未找到 'SimSun' (仿宋)，已 fallback 至 'Microsoft YaHei' (微软雅黑)。")
    except FileNotFoundError:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        print("警告：未找到中文字体，图表中的中文可能无法正常显示。")

# 设置英文字体为新罗马
try:
    font_manager.findfont('Times New Roman')
    plt.rcParams['font.family'] = 'Times New Roman'
    print("英文字体 'Times New Roman' (新罗马) 设置成功。")
except FileNotFoundError:
    print("警告：未找到 'Times New Roman' (新罗马)，将使用默认英文字体。")

# 解决坐标轴负号显示问题
plt.rcParams['axes.unicode_minus'] = False

# --- 字体设置结束 ---

import rasterio
from rasterio.merge import merge
from rasterio.plot import show

# ===================== 1. 拼接多个DEM文件 =====================
# 读取需要拼接的DEM文件路径（使用原始字符串r""避免转义错误）
dem_files = [
    r"G:\wind data\wind predict\precdict wind data\elevation\ASTGTMV003_N29E121\ASTGTMV003_N29E121_dem.tif",
    r"G:\wind data\wind predict\precdict wind data\elevation\ASTGTMV003_N29E122\ASTGTMV003_N29E122_dem.tif",
    r"G:\wind data\wind predict\precdict wind data\elevation\ASTGTMV003_N30E121\ASTGTMV003_N30E121_dem.tif",
    r"G:\wind data\wind predict\precdict wind data\elevation\ASTGTMV003_N30E122\ASTGTMV003_N30E122_dem.tif"
]

# 打开所有DEM文件
srcs = [rasterio.open(f) for f in dem_files]

# 拼接DEM
merged_dem, out_transform = merge(srcs)

# 保存拼接后的DEM
with rasterio.open(
        "merged_dem.tif",
        "w",
        driver="GTiff",
        height=merged_dem.shape[1],
        width=merged_dem.shape[2],
        count=1,
        dtype=merged_dem.dtype,
        crs=srcs[0].crs,
        transform=out_transform
) as dst:
    dst.write(merged_dem)

# 关闭所有源文件
for src in srcs:
    src.close()

print("DEM拼接完成，保存为 merged_dem.tif")

# ===================== 2. 裁剪拼接后的DEM到研究区范围 =====================
# 定义西堠门水道的经纬度范围：东经121.5°-122.0°，北纬30.0°-30.5°
west, south, east, north = 121.5, 30.0, 122.0, 30.5

with rasterio.open("merged_dem.tif") as src:
    # 检查研究区是否在数据范围内
    dataset_bounds = src.bounds
    if not (dataset_bounds.left <= east and dataset_bounds.right >= west and
            dataset_bounds.bottom <= north and dataset_bounds.top >= south):
        raise ValueError("研究区范围超出DEM数据范围，请调整经纬度范围")

    # 计算裁剪窗口的像素坐标
    left, top = src.index(west, north)
    right, bottom = src.index(east, south)

    # 确保坐标为整数并调整顺序
    col_start = int(min(left, right))
    col_end = int(max(left, right))
    row_start = int(min(top, bottom))
    row_end = int(max(top, bottom))

    # 确保裁剪窗口有效
    if col_start >= col_end or row_start >= row_end:
        raise ValueError("裁剪窗口无效，可能是经纬度范围设置错误或数据不完整")

    # 裁剪DEM
    window = ((row_start, row_end), (col_start, col_end))
    cropped_dem = src.read(1, window=window)

    # 计算裁剪后的地理变换
    cropped_transform = src.window_transform(window)

# 保存裁剪后的DEM
with rasterio.open(
        "cropped_dem.tif",
        "w",
        driver="GTiff",
        height=cropped_dem.shape[0],
        width=cropped_dem.shape[1],
        count=1,
        dtype=cropped_dem.dtype,
        crs=src.crs,
        transform=cropped_transform
) as dst:
    dst.write(cropped_dem, 1)

print(f"DEM裁剪完成，保存为 cropped_dem.tif（尺寸：{cropped_dem.shape[0]}x{cropped_dem.shape[1]}）")

# ===================== 3. 可视化裁剪结果 =====================
# 由于已设置全局字体，此处无需再单独设置
with rasterio.open("merged_dem.tif") as src:
    plt.figure(figsize=(12, 8))

    # 显示DEM地形
    im = show(src, cmap="terrain", ax=plt.gca())

    # 设置标题和坐标轴标签
    plt.title("西堠门水道研究区数字高程模型（DEM）", fontsize=16, pad=20)
    plt.xlabel("经度（°E）", fontsize=12)
    plt.ylabel("纬度（°N）", fontsize=12)

    # 添加颜色条
    cbar = plt.colorbar(im.get_images()[0], shrink=0.8)
    cbar.set_label("高程（m）", fontsize=12, rotation=270, labelpad=20)

    # 调整布局
    plt.tight_layout()
    plt.show()

with rasterio.open("cropped_dem.tif") as src:
    plt.figure(figsize=(12, 8))

    # 显示DEM地形
    im = show(src, cmap="terrain", ax=plt.gca())

    # 设置标题和坐标轴标签
    plt.title("西堠门水道研究区数字高程模型（DEM）", fontsize=16, pad=20)
    plt.xlabel("经度（°E）", fontsize=12)
    plt.ylabel("纬度（°N）", fontsize=12)

    # 添加颜色条
    cbar = plt.colorbar(im.get_images()[0], shrink=0.8)
    cbar.set_label("高程（m）", fontsize=12, rotation=270, labelpad=20)

    # 调整布局
    plt.tight_layout()
    plt.show()