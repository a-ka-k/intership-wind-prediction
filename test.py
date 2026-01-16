import xarray as xr
import numpy as np
import os
import tempfile
import shutil
from rasterio import open as rio_open
from rasterio.transform import from_origin


def create_test_data():
    """创建测试数据（模拟ERA5和高程数据）"""
    test_dir = tempfile.mkdtemp(prefix="test_wind_data_")
    dem_path = os.path.join(test_dir, "test_dem.tif")
    chunk_dir = os.path.join(test_dir, "temp_reproj_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    # 生成DEM测试数据（10x10网格）
    spatial_size = 10
    dem_data = np.random.randn(spatial_size, spatial_size)
    transform = from_origin(121.5, 30.5, 0.05, 0.05)
    with rio_open(dem_path, 'w', driver='GTiff', height=spatial_size, width=spatial_size,
                  count=1, dtype=np.float32, transform=transform) as dst:
        dst.write(dem_data, 1)

    # 生成ERA5测试数据（3个分块，每个分块2个时间步）
    n_chunks = 3
    chunk_size = 2
    for i in range(n_chunks):
        time = pd.date_range(start="2023-01-01", periods=chunk_size, freq="H")
        lon = np.linspace(121.5, 122.0, spatial_size)
        lat = np.linspace(30.0, 30.5, spatial_size)
        ds = xr.Dataset(
            {
                "u100": (("time", "latitude", "longitude"), np.random.randn(chunk_size, spatial_size, spatial_size)),
                "v100": (("time", "latitude", "longitude"), np.random.randn(chunk_size, spatial_size, spatial_size)),
                "z": (("time", "latitude", "longitude"), np.random.randn(chunk_size, spatial_size, spatial_size)),
                "t": (("time", "latitude", "longitude"), np.random.randn(chunk_size, spatial_size, spatial_size)),
                "sp": (("time", "latitude", "longitude"), np.random.randn(chunk_size, spatial_size, spatial_size))
            },
            coords={"time": time, "latitude": lat, "longitude": lon}
        )
        ds.to_netcdf(os.path.join(chunk_dir, f"test_chunk_{i}.nc"))

    return test_dir, dem_path, chunk_dir


def test_data_pipeline():
    """测试数据处理流程"""
    print("创建测试数据...")
    test_dir, dem_path, chunk_dir = create_test_data()

    # 测试加载函数
    from data_prepare_v3 import load_era5_data, load_elevation_data, sliding_window_sample
    ds_era5 = load_era5_data(chunk_dir)
    ds_ele = load_elevation_data(dem_path)

    print(f"ERA5数据形状：time={len(ds_era5.time)}, lat={len(ds_era5.latitude)}, lon={len(ds_era5.longitude)}")
    print(f"高程数据形状：lat={len(ds_ele.latitude)}, lon={len(ds_ele.longitude)}")

    # 测试滑动窗口采样
    sliding_window_sample(ds_era5, ds_ele, "./test_output")

    # 清理测试数据
    shutil.rmtree(test_dir)
    shutil.rmtree("./test_output")
    print("测试完成！")


if __name__ == "__main__":
    test_data_pipeline()