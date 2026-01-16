import xarray as xr
import rioxarray
import rasterio
import numpy as np
import torch
import os
import shutil
import time
from tqdm import tqdm
from rasterio import features

# 全局配置（适配你的文件路径和目标区域）
CONFIG = {
    "ERA5_WIND_PATH": r"wind.nc",
    "ERA5_GEO_PATH": r"geo.nc",
    "ERA5_TEMP_PATH": r"temp.nc",
    "ERA5_SP_PATH": r"sp.nc",
    "DEM_PATH": r"cropped_dem.tif",
    "OUTPUT_FILE": r"wind_dataset.pt",
    "TEMP_CHUNK_DIR": r"temp_reproj_chunks",
    "TEMP_REPROJ_FILE": r"temp_reprojected_data.nc",
    "TARGET_REGION": {"west": 121.5, "east": 122.0, "south": 30.0, "north": 30.5},
    "INPUT_STEPS": 24,
    "PREDICT_STEPS": 6,
    "CHUNK_SIZE": 24
}


# 辅助函数：处理多余维度和pressure_level
def extract_2d_or_3d(da, dims_to_keep=['time', 'latitude', 'longitude']):
    da = da.copy()
    if 'valid_time' in da.dims:
        da = da.rename({'valid_time': 'time'})
    current_dims = list(da.dims)
    dims_to_remove = [dim for dim in current_dims if dim not in dims_to_keep]

    if 'pressure_level' in da.coords:
        da = da.drop_vars('pressure_level', errors='ignore')

    if not dims_to_remove:
        return da

    print(f"警告: 检测到多余的维度 {dims_to_remove}，将尝试处理...")
    if len(dims_to_remove) == 1:
        extra_dim = dims_to_remove[0]
        if extra_dim in ['level', 'pressure_level']:
            if hasattr(da, extra_dim) and 1000.0 in da[extra_dim].values:
                da = da.sel(**{extra_dim: 1000.0}, method='nearest')
            else:
                print(f"未找到 1000.0 hPa，选择 {extra_dim} 第一个值")
                da = da.isel(**{extra_dim: 0})
            da = da.drop_vars(extra_dim, errors='ignore')
        else:
            da = da.isel(**{extra_dim: 0})
            da = da.drop_vars(extra_dim, errors='ignore')
    else:
        raise ValueError(f"无法处理多个多余维度: {dims_to_remove}")
    return da


# 加载并合并ERA5多变量数据
def load_era5_data():
    print("加载ERA5多变量数据...")
    # 加载各数据文件
    ds_wind = xr.open_dataset(CONFIG["ERA5_WIND_PATH"], chunks={'valid_time': CONFIG["CHUNK_SIZE"]})
    ds_geo = xr.open_dataset(CONFIG["ERA5_GEO_PATH"], chunks={'valid_time': CONFIG["CHUNK_SIZE"]})
    ds_temp = xr.open_dataset(CONFIG["ERA5_TEMP_PATH"], chunks={'valid_time': CONFIG["CHUNK_SIZE"]})
    ds_sp = xr.open_dataset(CONFIG["ERA5_SP_PATH"], chunks={'valid_time': CONFIG["CHUNK_SIZE"]})

    # 提取核心变量并处理维度
    u100 = extract_2d_or_3d(ds_wind['u100']).rename('u100')
    v100 = extract_2d_or_3d(ds_wind['v100']).rename('v100')
    geopotential = extract_2d_or_3d(ds_geo['z']).rename('geopotential')
    temperature = extract_2d_or_3d(ds_temp['t']).rename('temperature')
    surface_pressure = extract_2d_or_3d(ds_sp['sp']).rename('surface_pressure')

    # 合并数据集
    datasets_to_merge = [u100, v100, geopotential, temperature, surface_pressure]
    datasets_to_merge = [ds.drop_vars('pressure_level', errors='ignore') for ds in datasets_to_merge]
    ds_combined = xr.merge(datasets_to_merge, compat='override', join='outer').rio.write_crs("EPSG:4326")

    # 裁剪目标区域
    ds_combined = ds_combined.sel(
        longitude=slice(CONFIG["TARGET_REGION"]["west"], CONFIG["TARGET_REGION"]["east"]),
        latitude=slice(CONFIG["TARGET_REGION"]["south"], CONFIG["TARGET_REGION"]["north"])
    )

    # 关闭原始数据集
    ds_wind.close()
    ds_geo.close()
    ds_temp.close()
    ds_sp.close()
    return ds_combined


# 重投影数据到DEM网格
def reproject_to_dem(ds_era5):
    print("开始数据重投影...")
    os.makedirs(CONFIG["TEMP_CHUNK_DIR"], exist_ok=True)

    # 加载DEM元数据
    with rasterio.open(CONFIG["DEM_PATH"]) as src:
        dem = src.read(1)
        target_proj = src.crs
        target_shape = dem.shape
        target_transform = src.transform

    # 分块重投影
    total_time_steps = ds_era5.sizes['time']
    for i in tqdm(range(0, total_time_steps, CONFIG["CHUNK_SIZE"]), desc="分块重投影"):
        end_idx = min(i + CONFIG["CHUNK_SIZE"], total_time_steps)
        ds_chunk = ds_era5.isel(time=slice(i, end_idx))

        # 重投影
        ds_reproj = ds_chunk.rio.reproject(
            target_proj,
            transform=target_transform,
            shape=target_shape
        )

        # 保存分块
        chunk_filename = os.path.join(CONFIG["TEMP_CHUNK_DIR"], f"chunk_{i:06d}.nc")
        ds_reproj.to_netcdf(chunk_filename, mode='w', engine='h5netcdf')

    # 合并分块
    print("合并重投影分块...")
    chunk_files = sorted(
        [os.path.join(CONFIG["TEMP_CHUNK_DIR"], f) for f in os.listdir(CONFIG["TEMP_CHUNK_DIR"]) if f.endswith('.nc')])
    ds_merged = xr.open_mfdataset(
        chunk_files,
        concat_dim='time',
        combine='nested',
        chunks={'time': CONFIG["CHUNK_SIZE"]},
        parallel=True,
        engine='h5netcdf'
    )
    ds_merged.to_netcdf(CONFIG["TEMP_REPROJ_FILE"], mode='w', engine='h5netcdf')
    ds_merged.close()

    # 清理临时目录
    shutil.rmtree(CONFIG["TEMP_CHUNK_DIR"])
    return CONFIG["TEMP_REPROJ_FILE"]


# 特征工程（添加地形、时间、物理特征）
def feature_engineering(reproj_file):
    print("执行特征工程...")
    # 加载重投影后的数据
    ds_reproj = xr.open_dataset(reproj_file, chunks={'time': CONFIG["CHUNK_SIZE"]}, engine='h5netcdf')

    # 加载DEM并计算地形特征
    with rasterio.open(CONFIG["DEM_PATH"]) as src:
        dem = src.read(1)
        dem_transform = src.transform
        slope = features.slope(dem, transform=dem_transform, units='degrees')
        dx, dy = np.gradient(dem)
        aspect = np.arctan2(dy, dx) * 180 / np.pi
        aspect[aspect < 0] += 360

    # 添加地形特征
    ds_reproj["elevation"] = (("y", "x"), dem)
    ds_reproj["slope"] = (("y", "x"), slope)
    ds_reproj["aspect"] = (("y", "x"), aspect)

    # 衍生气象特征
    ds_reproj["wind_speed"] = np.sqrt(ds_reproj["u100"] ** 2 + ds_reproj["v100"] ** 2)
    ds_reproj["wind_direction"] = np.arctan2(ds_reproj["v100"], ds_reproj["u100"]) * (180 / np.pi)

    # 时间特征
    ds_reproj["hour"] = ds_reproj["time"].dt.hour.expand_dims(dim={"y": ds_reproj.y, "x": ds_reproj.x}, axis=[1, 2])
    ds_reproj["month"] = ds_reproj["time"].dt.month.expand_dims(dim={"y": ds_reproj.y, "x": ds_reproj.x}, axis=[1, 2])

    # 滚动统计特征
    rolling_window = 6
    ds_reproj['wind_speed_6h_mean'] = ds_reproj['wind_speed'].rolling(time=rolling_window, min_periods=1).mean()
    ds_reproj['pressure_6h_mean'] = ds_reproj['surface_pressure'].rolling(time=rolling_window, min_periods=1).mean()

    # 物理特征（位温）
    P0, R_d, Cp_d = 100000.0, 287.0, 1005.0
    ds_reproj["potential_temperature"] = ds_reproj["temperature"] * (P0 / ds_reproj["surface_pressure"]) ** (R_d / Cp_d)

    # 处理缺失值
    ds_reproj = ds_reproj.dropna(dim='time', how='all')
    return ds_reproj


# 滑动窗口采样
def sliding_window_sample(ds_processed):
    print("生成滑动窗口样本...")
    # 选择核心特征（适配6维输入+衍生特征）
    core_features = [
        "u100", "v100", "geopotential", "temperature", "surface_pressure", "elevation",
        "slope", "aspect", "wind_speed", "hour", "month", "potential_temperature"
    ]
    ds_features = ds_processed[core_features].copy()

    # 标准化
    norm_params = {}
    for var in core_features:
        mean = ds_features[var].mean().compute().values
        std = ds_features[var].std().compute().values
        if std < 1e-6:
            std = 1e-6
        norm_params[var] = (mean, std)
        ds_features[var] = (ds_features[var] - mean) / std

    # 生成样本
    time_steps = ds_features.sizes['time']
    total_samples = time_steps - CONFIG["INPUT_STEPS"] - CONFIG["PREDICT_STEPS"] + 1
    samples, labels = [], []

    for i in tqdm(range(total_samples), desc="采样进度"):
        # 输入：24小时特征
        input_data = ds_features.isel(time=slice(i, i + CONFIG["INPUT_STEPS"]))
        input_arr = input_data.to_array(dim="feature").transpose("time", "y", "x", "feature").values

        # 输出：6小时风速u/v
        label_data = ds_processed[["u100", "v100"]].isel(
            time=slice(i + CONFIG["INPUT_STEPS"], i + CONFIG["INPUT_STEPS"] + CONFIG["PREDICT_STEPS"]))
        label_arr = label_data.to_array(dim="component").transpose("time", "y", "x", "component").values

        samples.append(input_arr)
        labels.append(label_arr)

    # 转换为张量并保存
    samples_tensor = torch.tensor(np.array(samples), dtype=torch.float32)
    labels_tensor = torch.tensor(np.array(labels), dtype=torch.float32)

    torch.save({
        "samples": samples_tensor,
        "labels": labels_tensor,
        "norm_params": norm_params,
        "features": core_features,
        "latitude": ds_processed.latitude.values,
        "longitude": ds_processed.longitude.values,
        "time": ds_processed.time.values[:total_samples]
    }, CONFIG["OUTPUT_FILE"])

    print(f"数据预处理完成！")
    print(f"样本数：{total_samples}，输入形状：{samples_tensor.shape}，输出形状：{labels_tensor.shape}")


# 主流程
def main():
    # 1. 加载ERA5数据
    ds_era5 = load_era5_data()
    # 2. 重投影到DEM网格
    reproj_file = reproject_to_dem(ds_era5)
    # 3. 特征工程
    ds_processed = feature_engineering(reproj_file)
    # 4. 滑动窗口采样
    sliding_window_sample(ds_processed)
    # 5. 清理临时文件
    if os.path.exists(CONFIG["TEMP_REPROJ_FILE"]):
        os.remove(CONFIG["TEMP_REPROJ_FILE"])


if __name__ == "__main__":
    main()