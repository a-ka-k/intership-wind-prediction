import xarray as xr
import os
import shutil
import time
import rasterio
import numpy as np
import torch
from rasterio import features
from tqdm import tqdm

# --- 1. 定义路径（根据你的实际路径修改） ---
# 已生成的分块文件所在目录
TEMP_CHUNK_DIR = r"temp_reproj_chunks"  # 这里填你分块文件的实际目录
DEM_PATH = r"cropped_dem.tif"
OUTPUT_FILE = r"wind_prediction_processed_data_2023.pt"
TEMP_REPROJ_FILE = r"temp_reprojected_data.nc"


# --- 2. 加载DEM元数据（后续特征工程需要） ---
print("加载DEM元数据...")
with rasterio.open(DEM_PATH) as src:
    dem = src.read(1)
    dem_transform = src.transform
    dem_crs = src.crs
    dem_shape = dem.shape
    dem_meta = src.meta


# --- 3. 直接合并已有的分块文件 ---
print("=" * 50)
print("开始合并所有分块文件...")
start_time = time.time()

# 获取所有分块文件并排序
chunk_files = sorted([os.path.join(TEMP_CHUNK_DIR, f) for f in os.listdir(TEMP_CHUNK_DIR) if f.endswith('.nc')])
print(f"找到 {len(chunk_files)} 个分块文件")

if not chunk_files:
    raise ValueError("错误：未找到任何分块文件进行合并！")

# 合并分块文件（使用h5netcdf引擎+并行读取）
combined = xr.open_mfdataset(
    chunk_files,
    concat_dim='time',
    combine='nested',
    chunks={'time': 24},
    parallel=True,
    engine='h5netcdf'
)

# 保存合并后的完整数据
combined.to_netcdf(TEMP_REPROJ_FILE, mode='w', engine='h5netcdf')
combined.close()

print(f"分块文件合并完成！耗时: {time.time() - start_time:.2f} 秒")
print(f"合并后的数据保存在: {TEMP_REPROJ_FILE}")

# （可选）如果不需要保留分块文件，可删除临时目录
# shutil.rmtree(TEMP_CHUNK_DIR)
# print(f"临时分块目录 '{TEMP_CHUNK_DIR}' 已删除。")
print("=" * 50)


# --- 4. 后续处理（特征工程、数据划分等） ---
print("开始加载重投影后的数据并进行特征工程...")
start_time = time.time()

data_reproj = xr.open_dataset(TEMP_REPROJ_FILE, chunks={'time': 24}, engine='h5netcdf')

# 添加地形高程与坡度特征
print("添加地形特征...")
data_reproj["elevation"] = (("y", "x"), dem)
slope = features.slope(dem, transform=dem_transform, units='degrees')
data_reproj["slope"] = (("y", "x"), slope)

# 生成衍生气象特征
print("生成气象特征...")
data_reproj["wind_speed"] = np.sqrt(data_reproj["u100"] ** 2 + data_reproj["v100"] ** 2)
data_reproj["wind_direction"] = np.arctan2(data_reproj["v100"], data_reproj["u100"]) * (180 / np.pi)

# 添加时间特征
print("添加时间特征...")
data_reproj["hour"] = data_reproj["time"].dt.hour
data_reproj["month"] = data_reproj["time"].dt.month
data_reproj["dayofweek"] = data_reproj["time"].dt.dayofweek

# 添加滚动统计特征
print("添加滚动统计特征...")
rolling_window = 6
data_reproj['wind_speed_6h_mean'] = data_reproj['wind_speed'].rolling(time=rolling_window, min_periods=1).mean()
data_reproj['pressure_6h_mean'] = data_reproj['surface_pressure'].rolling(time=rolling_window, min_periods=1).mean()

# 添加气压变化率
print("添加气压变化特征...")
data_reproj['pressure_change'] = data_reproj['surface_pressure'].diff(dim='time')
time_diff_hours = data_reproj['time'].diff(dim='time').dt.total_seconds() / 3600
data_reproj['pressure_change_rate'] = data_reproj['pressure_change'] / time_diff_hours

# 添加物理机理特征（位温）
print("添加位温特征...")
P0 = 100000.0
R_d = 287.0
Cp_d = 1005.0
data_reproj["potential_temperature"] = data_reproj["temperature"] * (P0 / data_reproj["surface_pressure"]) ** (
        R_d / Cp_d)

# 删除可能产生的NaN值
print("处理NaN值...")
data_reproj = data_reproj.dropna(dim='time', how='all')

print(f"特征工程完成！耗时: {time.time() - start_time:.2f} 秒")
print("=" * 50)

# 定义最终用于模型的特征列表
features = [
    "u100", "v100", "geopotential", "temperature", "surface_pressure",
    "wind_speed", "wind_direction", "elevation", "slope",
    "hour", "month", "dayofweek",
    "wind_speed_6h_mean", "pressure_6h_mean", "pressure_change_rate",
    "potential_temperature"
]
data = data_reproj[features].copy()

# --- 5. 数据划分、标准化与时空序列构建 ---
print("开始数据划分与标准化...")
start_time = time.time()

total_samples = data.sizes['time']
split_idx = int(total_samples * 0.8)
train_data = data.isel(time=slice(0, split_idx))
test_data = data.isel(time=slice(split_idx, None))

print(f"总样本数: {total_samples}, 训练样本数: {split_idx}, 测试样本数: {total_samples - split_idx}")

print("计算标准化统计量...")
norm_params = {}
for var in tqdm(features, desc="计算标准化参数"):
    mean_val = train_data[var].mean().compute().values
    std_val = train_data[var].std().compute().values
    if std_val < 1e-6:
        std_val = 1e-6
    norm_params[var] = (mean_val, std_val)

print("对数据进行标准化...")
data_norm = data.copy()
for var in tqdm(features, desc="标准化数据"):
    mean, std = norm_params[var]
    data_norm[var] = (data_norm[var] - mean) / std

print(f"数据标准化完成！耗时: {time.time() - start_time:.2f} 秒")
print("=" * 50)


# 生成滑动窗口样本
def create_sliding_samples_from_dask(ds, input_len=24, output_len=6, step=1):
    X, y = [], []
    time_steps = ds.sizes['time']

    if time_steps < input_len + output_len:
        raise ValueError(f"数据量不足，需要至少 {input_len + output_len} 个时间步，当前只有 {time_steps} 个")

    total_samples = time_steps - input_len - output_len + 1
    print(f"需要创建 {total_samples} 个滑动窗口样本...")

    for i in tqdm(range(0, total_samples, step), desc="创建滑动窗口"):
        input_win_dask = ds.isel(time=slice(i, i + input_len))
        input_win_np = input_win_dask.to_array().values
        input_win_np = np.transpose(input_win_np, (1, 0, 2, 3))

        output_win_dask = ds[["u100", "v100"]].isel(time=slice(i + input_len, i + input_len + output_len))
        output_win_np = output_win_dask.to_array().values
        output_win_np = np.transpose(output_win_np, (1, 0, 2, 3))

        X.append(input_win_np)
        y.append(output_win_np)

        # 每处理100个样本清理一次内存
        if i % 100 == 0 and i > 0:
            X = [np.array(X[:-100])]
            y = [np.array(y[:-100])]

    # 合并所有批次
    if len(X) > 1:
        X = np.concatenate(X)
        y = np.concatenate(y)
    else:
        X = np.array(X[0])
        y = np.array(y[0])

    return X, y


print("开始创建训练集滑动窗口样本...")
train_start_time = time.time()
X_train, y_train = create_sliding_samples_from_dask(data_norm.isel(time=slice(0, split_idx)))
print(f"训练集样本创建完成！耗时: {time.time() - train_start_time:.2f} 秒")

print("开始创建测试集滑动窗口样本...")
test_start_time = time.time()
test_start_idx = split_idx
test_end_idx = data_norm.sizes['time']
X_test, y_test = create_sliding_samples_from_dask(data_norm.isel(time=slice(test_start_idx, test_end_idx)))
print(f"测试集样本创建完成！耗时: {time.time() - test_start_time:.2f} 秒")

print(f"训练集样本数: {len(X_train)}, 测试集样本数: {len(X_test)}")
print(f"输入张量形状: {X_train.shape}")
print(f"输出张量形状: {y_train.shape}")
print("=" * 50)

# 转换为PyTorch张量
print("转换为PyTorch张量...")
start_time = time.time()

X_train_tensor = torch.from_numpy(X_train).float()
y_train_tensor = torch.from_numpy(y_train).float()
X_test_tensor = torch.from_numpy(X_test).float()
y_test_tensor = torch.from_numpy(y_test).float()

print(f"张量转换完成！耗时: {time.time() - start_time:.2f} 秒")
print(f"训练集输入形状: {X_train_tensor.shape}, 输出形状: {y_train_tensor.shape}")
print(f"测试集输入形状: {X_test_tensor.shape}, 输出形状: {y_test_tensor.shape}")
print("=" * 50)

# --- 6. 保存处理后的数据并清理 ---
print(f"数据处理完成！正在保存到 {OUTPUT_FILE}...")
start_time = time.time()

torch.save({
    "X_train": X_train_tensor, "y_train": y_train_tensor,
    "X_test": X_test_tensor, "y_test": y_test_tensor,
    "norm_params": norm_params, "features": features,
    "dem_meta": dem_meta, "time_coords": data_norm.time.values
}, OUTPUT_FILE)

print(f"文件保存成功！耗时: {time.time() - start_time:.2f} 秒")

# 清理临时文件
if os.path.exists(TEMP_REPROJ_FILE):
    os.remove(TEMP_REPROJ_FILE)
    print(f"临时文件 {TEMP_REPROJ_FILE} 已删除。")

print("=" * 50)
print("所有数据处理步骤完成！")